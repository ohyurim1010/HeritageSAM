# Image-Based Damage Segmentation in Korean Wooden Architectural Heritage using Class-Aware Verification

```
requirements.txt         pinned dependencies
configs/lora_sam3.yaml   training configuration
code/                    training, inference, verifier, evaluation
prompts/                 every prompt the verifier sends
sam3/                    Meta's SAM 3 package, not included; see Requirements
sample_data/             annotation-format example, not the full dataset
```

Six damage categories, given to the model as English text prompts:
`wood check` · `component separation` · `plaster crack` · `plaster loss` ·
`wood discoloration` · `insect exit hole`.

## Pipeline

```
train_sam3_lora_native.py    LoRA fine-tuning                  -> lora.pt
infer_heritage_benchmark.py  inference + candidate export       -> candidates.jsonl
render_verifier_views.py     two images per candidate, per stage
verify_stage1.py             what surface is this on?          -> stage1.jsonl
verify_stage2.py             what is at the marked place?      -> stage2.jsonl
eval_masks.py                pixel and centreline metrics
```

`cand_id` (e.g. `pc_0007_03`) joins every step. A candidate is one JSON line:

```json
{"cand_id": "pc_0007_03", "class_key": "plaster_crack",
 "file_name": "pc_test_img002.jpg", "score": 0.83,
 "rle": {"size": [1792, 3410], "counts": "..."}}
```

### Training

```bash
python code/train_sam3_lora_native.py --config configs/lora_sam3.yaml --device 0
```

LoRA (rank 8, alpha 16) on the vision encoder and mask decoder only: 134
modules, 4,546,560 trainable parameters (0.54 %). AdamW at a constant 5e-5, no
scheduler or warmup, weight decay 0.01, batch size 2, fp32, 40 epochs. No RNG
seed is set, so runs are not bit-reproducible.

Labels are non-exhaustive, so a category absent from an image is not used as a
negative; negatives are three per image from a fixed generic object pool.

### Inference

```bash
python code/infer_heritage_benchmark.py --lora-config configs/lora_sam3.yaml \
    --lora-weights <ckpt>.pt --data-root <test_dir> --save-candidates cands.jsonl
```

Score threshold 0.3, NMS IoU 0.7, 100 detections per image. Omit the two
`--lora-*` flags for the base model. `--data-root` takes the benchmark's
one-directory-per-class layout or a single COCO directory holding every class.

`--save-candidates` writes the surviving predictions for the verifier: masks
upsampled from the model's 288×288 output to the photograph's own resolution
and thresholded at 0.5, since the verifier crops its views from the original
photograph. Only the text-prompt pass is exported — the other prompt modes are
given ground-truth boxes.

### Verifier views

```bash
python code/render_verifier_views.py --candidates cands.jsonl \
    --images <test_dir> --out-dir renders
```

Each candidate gets a context view (whole photograph, square-padded, location
dotted) and a detail view. The marker never covers the candidate: Stage 1
outlines the mask in cyan, Stage 2 draws a cyan box outside it. Crop width
follows the question — Stage 1 crops wide (4× the bbox, floored at 0.35 of the
short edge) to keep neighbouring members in frame, Stage 2 crops tight (3×)
with magnification capped. Component separation instead gets two dots either
side of the gap, at a fixed on-screen spacing.

Stage 2 picks one of three box variants per class (`STAGE2_VARIANT_BY_CLASS`),
differing in crop floor, output size and box padding.

### Verification

```bash
python code/verify_stage1.py --candidates cands.jsonl --views renders/render_meta.json \
    --out stage1.jsonl --endpoint http://localhost:8000/v1/chat/completions --model <name>
python code/verify_stage2.py --candidates cands.jsonl --views renders/render_meta.json \
    --stage1 stage1.jsonl --out stage2.jsonl --endpoint <url> --model <name>
```

Neither stage asks the model to name or classify a damage category: the
questions are about surfaces and appearances, and the rule tables in the two
scripts (`STAGE1_RULES`, `STAGE2_RULES`) decide what an answer implies.

Stage 1 asks which surface the candidate sits on and rejects only what it can
positively rule out — "cannot be determined" keeps the candidate, since recall
removed here cannot be recovered later. Stage 2 asks what is at the marked
place, offering the target-damage description as option 1 and visually
confusable alternatives as the others, and keeps only a positive option 1. An unparseable reply rejects in
both. The prediction is the union of the candidates both stages kept.

Both take `--dry-run` (compose and print, call nothing) and resume from their
output file. The reported runs served Qwen3-VL-32B-Instruct with vLLM; the
request is the standard `/v1/chat/completions` shape at `temperature=0`.

### Ablation baselines

```bash
python code/verify_ablation.py --arm direct  --candidates cands.jsonl \
    --views renders/render_meta.json --out direct.jsonl --endpoint <url> --model <name>
python code/verify_ablation.py --arm critic  ... --min-score 4
python code/verify_ablation.py --arm rea2seg ... --images <dir> --min-score 50
```

`direct` asks yes or no, `critic` asks for a 1–5 correctness score, `rea2seg`
shows a whole photograph's candidates in one call and asks each one's IoU on a
0–100 scale. All three name the class and give its definition;
`--class-name-only` withholds the definition. Thresholds are `--min-score`, so
an arm can be re-cut without asking the model again.

### Evaluation

```bash
python code/eval_masks.py --coco <benchmark>/_annotations.coco.json \
    --candidates cands.jsonl --keep stage1.jsonl stage2.jsonl --out metrics.json
```

Each `--keep` file is one stage of the cascade; with none, the raw detector
output is scored, so the ablation rows come from the same command.

The prediction for one image and one class is the union of the surviving masks,
scored against the union of that image's ground-truth polygons — nothing is
matched instance to instance, because one crack may be drawn as one polygon or
as three. Reported per class and macro averaged: `pixP`, `pixR`, `pixF1`,
`pixIoU`. Wood check and plaster crack also get `clDice` and `clIoU@2` /
`clIoU@4`, which score the centreline instead: a hairline crack traced a pixel
off centre scores near zero in pixel IoU while having found the crack.

## Prompts

```
prompts/stage1/surface.txt              A/B/C/D surface question, five classes
prompts/stage1/two_point_relation.txt   component separation
prompts/stage2/_frame.txt               shared frame, two slots
prompts/stage2/<class>.txt              that class's numbered options
prompts/ablation/                       the three baseline prompts + class definitions
```

Stage 1 is two whole prompts, shared across classes, that differ only in which
answers each class's rule accepts. Stage 2 is one frame plus per-class options:
`{options}`, and optionally `{criterion}` for a class whose options alone do
not settle what to judge on. Option 1 always keeps a candidate and the last
option is always "cannot be told"; the loader checks the option count against
the rule table, so an edit that shifts the numbering fails at load time.

## Data

COCO layout, one directory per split, images sitting directly in it beside
`_annotations.coco.json`. `segmentation` holds polygons in absolute pixels;
each `images` entry carries a non-standard `primary_category_id`, the category
its filename prefix denotes. Category ids are 0-indexed in the order listed
above, with prefixes `wc`, `cs`, `pc`, `pl`, `wd`, `ieh`.

`sample_data/` has 6 training images (43 polygons), one per category. All
polygons of an image are kept, so an image may carry other categories too. It
runs the training script: a `valid` split is loaded only if one is present, so
training proceeds without validation. It is far too small to reproduce the
reported model.

## Not included

Trained LoRA weights; the SAM3 base checkpoint, which is fetched from its
authors' release; the full dataset.

## Requirements

```bash
pip install -r requirements.txt
```

The code imports Meta's SAM 3 package (`sam3/`; training uses its losses,
matcher and collator). We used the copy in Sompote/SAM3_LoRA at commit
`663dce1`. Place it in the repository root:

```bash
git clone https://github.com/Sompote/SAM3_LoRA.git
git -C SAM3_LoRA checkout 663dce1
cp -r SAM3_LoRA/sam3 .
```

Python 3.11.9, CUDA 13.0. `requirements.txt` pins the versions the reported
runs used; install `torch`/`torchvision` from the index matching your CUDA
version.

## License and attribution

- `code/train_sam3_lora_native.py`, `code/lora_layers.py`, `code/coco_utils.py`
  are adapted from [Sompote/SAM3_LoRA](https://github.com/Sompote/SAM3_LoRA),
  licensed under the Apache License, Version 2.0. Per-file headers record what
  we changed.
- `sam3/` (not redistributed here) is Meta's SAM 3, under the SAM License. Checkpoints
  are not redistributed and must be obtained from
  [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3).
- `configs/`, `prompts/`, `sample_data/` and this README are ours.