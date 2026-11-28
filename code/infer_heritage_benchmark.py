#!/usr/bin/env python3
"""Runs a SAM3 model over the heritage damage benchmark and scores it.

Evaluates one model (base, or LoRA-adapted with --lora-config/--lora-weights)
across the six damage classes and the three prompt modes -- text, text+box, box
-- reporting COCO segm mAP, cgF1 precision/recall/F1, and a greedy IoU-matched
TP/FP/FN count as a cross-check on those.

With --save-candidates it also writes the surviving predictions as verifier
candidates; see save_candidates below.
"""

import argparse
import contextlib
import json
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image as PILImage
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import pycocotools.mask as mask_utils
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from tqdm import tqdm

from sam3.model_builder import build_sam3_image_model
from sam3.model.model_misc import SAM3Output
from sam3.model.box_ops import box_xyxy_to_cxcywh
from sam3.model.utils.misc import copy_data_to_device
from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    Image,
    Object,
    FindQueryLoaded,
    InferenceMetadata,
)
from sam3.eval.cgf1_eval import CGF1Evaluator
from lora_layers import LoRAConfig, apply_lora_to_model, load_lora_weights

from coco_utils import (apply_sam3_nms, create_coco_gt_per_prompt,
                        convert_predictions_to_coco_format)
from render_verifier_views import CLASS_KEY_ABBR

REPO_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(os.environ.get("HERITAGE_DATA_ROOT", "data"))

# Old benchmark folder category name -> final fixed terminology used to train the LoRA models
# (confirmed present verbatim in Dataset/heritage_damage_split/{train,valid}/_annotations.coco.json)
CATEGORY_TO_FINAL_TERM = {
    "check": "wood check",
    "crack": "plaster crack",
    "discoloration": "wood discoloration",
    "gap": "component separation",
    "material loss": "plaster loss",
    "insect hole": "insect exit hole",
}

BENCHMARK_DIRS = {
    "check": "heritage_benchmark_check",
    "crack": "heritage_benchmark_crack",
    "discoloration": "heritage_benchmark_discoloration",
    "gap": "heritage_benchmark_gap",
    "insect_hole": "heritage_benchmark_insect_hole",
    "material_loss": "heritage_benchmark_material_loss",
}


# Class keys and cand_id prefixes used downstream by the verifier and the
# evaluation script. The prefixes follow the dataset's own file naming, and they
# are what makes a cand_id unique: each benchmark folder is a separate COCO file
# whose image ids start at 0, so "0007_03" alone would collide across classes.
FINAL_TERM_TO_CLASS_KEY = {term: term.replace(" ", "_") for term in CATEGORY_TO_FINAL_TERM.values()}
BENCHMARK_DIR_TERM = {
    "check": "wood check",
    "crack": "plaster crack",
    "discoloration": "wood discoloration",
    "gap": "component separation",
    "insect_hole": "insect exit hole",
    "material_loss": "plaster loss",
}


PROMPT_MODES = ["text", "text_box", "box"]


class BenchmarkDataset(Dataset):
    """COCO-polygon benchmark loader with selectable prompt mode.

    Same preprocessing as the training dataset (resize-to-1008,
    same box/mask normalization) but (a) maps category names to the final fixed
    terminology and (b) can attach GT boxes as a geometry prompt.
    """

    def __init__(self, data_dir, prompt_mode, only_term=None):
        assert prompt_mode in PROMPT_MODES
        self.data_dir = Path(data_dir)
        self.prompt_mode = prompt_mode
        self.only_term = only_term
        self.resolution = 1008

        ann_file = self.data_dir / "_annotations.coco.json"
        with open(ann_file, "r", encoding="utf-8") as f:
            self.coco_data = json.load(f)

        self.images = {img["id"]: img for img in self.coco_data["images"]}
        self.image_ids = sorted(self.images.keys())

        self.img_to_anns = defaultdict(list)
        for ann in self.coco_data["annotations"]:
            self.img_to_anns[ann["image_id"]].append(ann)

        self.categories = {c["id"]: c["name"] for c in self.coco_data["categories"]}

        # One benchmark directory per class is the layout of the full dataset. A
        # single directory holding every class works too: keep the images that
        # carry this class, so each run still sees one class's image set.
        if only_term is not None:
            wanted = {cid for cid, name in self.categories.items()
                      if CATEGORY_TO_FINAL_TERM.get(name.lower(), name.lower()) == only_term}
            self.image_ids = [i for i in self.image_ids
                              if any(a["category_id"] in wanted
                                     for a in self.img_to_anns.get(i, []))]

        print(
            f"[Dataset] {data_dir} (mode={prompt_mode}) "
            f"images={len(self.image_ids)} anns={len(self.coco_data['annotations'])} "
            f"categories={self.categories}"
        )

        self.transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]

        img_path = self.data_dir / img_info["file_name"]
        pil_image = PILImage.open(img_path).convert("RGB")
        orig_w, orig_h = pil_image.size
        pil_image_resized = pil_image.resize((self.resolution, self.resolution), PILImage.BILINEAR)
        image_tensor = self.transform(pil_image_resized)

        annotations = self.img_to_anns.get(img_id, [])
        scale_w = self.resolution / orig_w
        scale_h = self.resolution / orig_h

        objects = []
        object_class_names = {}
        for i, ann in enumerate(annotations):
            bbox_coco = ann.get("bbox")
            if bbox_coco is None:
                continue
            category_id = ann.get("category_id", 0)
            class_name = self.categories.get(category_id, "object").lower()

            x, y, w, h = bbox_coco
            box_tensor = torch.tensor([x, y, x + w, y + h], dtype=torch.float32)
            box_tensor[0::2] *= scale_w
            box_tensor[1::2] *= scale_h
            box_tensor_norm_xyxy = box_tensor / self.resolution

            segment = None
            segmentation = ann.get("segmentation")
            if segmentation:
                try:
                    if isinstance(segmentation, dict):
                        mask_np = mask_utils.decode(segmentation)
                    elif isinstance(segmentation, list):
                        rles = mask_utils.frPyObjects(segmentation, orig_h, orig_w)
                        rle = mask_utils.merge(rles)
                        mask_np = mask_utils.decode(rle)
                    else:
                        mask_np = None
                    if mask_np is not None:
                        mask_t = torch.from_numpy(mask_np).float().unsqueeze(0).unsqueeze(0)
                        mask_t = torch.nn.functional.interpolate(
                            mask_t, size=(self.resolution, self.resolution), mode="nearest"
                        )
                        segment = mask_t.squeeze() > 0.5
                except Exception as e:
                    print(f"[WARN] mask decode failed image={img_id} ann_idx={i}: {e}")
                    segment = None

            obj = Object(
                bbox=box_tensor_norm_xyxy,
                area=float(
                    (box_tensor_norm_xyxy[2] - box_tensor_norm_xyxy[0])
                    * (box_tensor_norm_xyxy[3] - box_tensor_norm_xyxy[1])
                ),
                object_id=i,
                segment=segment,
            )
            objects.append(obj)
            object_class_names[i] = class_name

        image_obj = Image(data=image_tensor, objects=objects, size=(self.resolution, self.resolution))

        id_to_obj = {obj.object_id: obj for obj in objects}
        class_to_object_ids = defaultdict(list)
        for oid, cname in object_class_names.items():
            class_to_object_ids[cname].append(oid)

        queries = []
        for class_name, obj_ids in class_to_object_ids.items():
            final_term = CATEGORY_TO_FINAL_TERM.get(class_name, class_name)

            input_bbox = None
            input_bbox_label = None
            if self.prompt_mode in ("text_box", "box"):
                boxes_xyxy = torch.stack([id_to_obj[oid].bbox for oid in obj_ids])
                input_bbox = box_xyxy_to_cxcywh(boxes_xyxy)
                input_bbox_label = torch.ones(len(obj_ids), dtype=torch.long)

            query_text = "" if self.prompt_mode == "box" else final_term

            queries.append(
                FindQueryLoaded(
                    query_text=query_text,
                    image_id=0,
                    object_ids_output=obj_ids,
                    is_exhaustive=True,
                    query_processing_order=0,
                    input_bbox=input_bbox,
                    input_bbox_label=input_bbox_label,
                    inference_metadata=InferenceMetadata(
                        coco_image_id=img_id,
                        original_image_id=idx,  # position index -> used by create_coco_gt_per_prompt as dataset[src_idx]
                        original_category_id=0,
                        original_size=(orig_h, orig_w),
                        object_id=-1,
                        frame_index=-1,
                    ),
                )
            )

        return Datapoint(find_queries=queries, images=[image_obj], raw_images=[pil_image_resized])


def load_model(lora_config=None, lora_weights=None, device=None):
    """Build SAM3 and, if a LoRA config/weight pair is given, adapt it.

    Passing neither returns the unmodified base model.
    """
    print("[Model] Building base SAM3 backbone...")
    model = build_sam3_image_model(
        device=device.type,
        compile=False,
        load_from_HF=True,
        bpe_path=str(REPO_ROOT / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        eval_mode=True,
    )

    if lora_config is not None:
        with open(lora_config, "r") as f:
            config = yaml.safe_load(f)
        lora_cfg = config["lora"]
        lora_config = LoRAConfig(
            rank=lora_cfg["rank"],
            alpha=lora_cfg["alpha"],
            dropout=0.0,
            target_modules=lora_cfg["target_modules"],
            apply_to_vision_encoder=lora_cfg["apply_to_vision_encoder"],
            apply_to_text_encoder=lora_cfg["apply_to_text_encoder"],
            apply_to_geometry_encoder=lora_cfg["apply_to_geometry_encoder"],
            apply_to_detr_encoder=lora_cfg["apply_to_detr_encoder"],
            apply_to_detr_decoder=lora_cfg["apply_to_detr_decoder"],
            apply_to_mask_decoder=lora_cfg["apply_to_mask_decoder"],
        )
        model = apply_lora_to_model(model, lora_config)
        print(f"[Model] Loading LoRA weights from {lora_weights}...")
        load_lora_weights(model, str(lora_weights))

    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def run_inference(model, ds, device, num_workers=2):
    def collate_fn(batch):
        return collate_fn_api(batch, dict_key="input", with_seg_masks=True)

    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_predictions = []
    all_image_ids = []
    all_eval_units = []
    use_amp = device.type == "cuda"

    for batch_dict in tqdm(loader, desc=f"infer[{ds.prompt_mode}]"):
        input_batch = batch_dict["input"]
        input_batch = copy_data_to_device(input_batch, device, non_blocking=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                outputs_list = model(input_batch)
        else:
            outputs_list = model(input_batch)

        with SAM3Output.iteration_mode(
            outputs_list, iter_mode=SAM3Output.IterMode.ALL_STEPS_PER_STAGE
        ) as outputs_iter:
            final_stage = list(outputs_iter)[-1]
            final_outputs = final_stage[-1]
            num_prompts = final_outputs["pred_logits"].shape[0]

            meta = input_batch.find_metadatas[0]
            tgt = input_batch.find_targets[0]
            src_img_ids = meta.original_image_id
            num_boxes = tgt.num_boxes
            obj_ids_padded = tgt.object_ids_padded

            for i in range(num_prompts):
                eval_id = len(all_predictions)
                src_idx = int(src_img_ids[i])
                n = int(num_boxes[i])
                obj_ids = [int(o) for o in obj_ids_padded[i][:n].tolist()] if n > 0 else []

                all_image_ids.append(eval_id)
                all_eval_units.append({"eval_id": eval_id, "src_idx": src_idx, "obj_ids": obj_ids})
                # presence_logit_dec is SAM3's prompt-level "is this concept in the
                # image at all" head. The official PostProcessImage multiplies it
                # into every query score (sam3/model/sam3_image_processor.py:195);
                # scoring on pred_logits alone lets a prompt for an absent class
                # emit confident detections. Carried through so the two scorings
                # can be compared instead of assumed.
                pres = final_outputs.get("presence_logit_dec", None)
                rec = {
                    "pred_logits": final_outputs["pred_logits"][i].detach().cpu(),
                    "pred_boxes": final_outputs["pred_boxes"][i].detach().cpu(),
                    "pred_masks": final_outputs["pred_masks"][i].detach().cpu(),
                }
                if pres is not None:
                    rec["presence_logit"] = pres[i].detach().cpu().reshape(-1)[0]
                all_predictions.append(rec)

    return all_predictions, all_image_ids, all_eval_units


def prompt_terms(ds, idx):
    """The class terms `ds[idx]` turns into queries, in the order it emits them.

    BenchmarkDataset groups an image's annotations by category and emits one
    text prompt per category present, so an image filed under one class still
    produces prompts for any other class annotated on it. Reconstructing that
    order here -- from the same annotations, with the same skip rule -- is what
    lets a prediction be labelled with the class it was prompted for, without
    decoding the image again.
    """
    img_id = ds.image_ids[idx]
    terms = []
    for ann in ds.img_to_anns.get(img_id, []):
        if ann.get("bbox") is None:
            continue
        name = ds.categories.get(ann.get("category_id", 0), "object").lower()
        term = CATEGORY_TO_FINAL_TERM.get(name, name)
        if term not in terms:
            terms.append(term)
    return terms


def save_candidates(ds, predictions, eval_units, class_key, out_path,
                    prob_threshold, nms_iou, max_detections):
    """Write the surviving predictions as verifier candidates, one JSON line each.

    This is the file the rest of the pipeline runs on -- rendering, both
    verifier stages and eval_masks.py all join on `cand_id`:

        {"cand_id": "wc_0007_03", "class_key": "wood_check",
         "file_name": "...png", "score": 0.83, "rle": {...}}

    The model predicts masks at 288x288; a candidate is that mask bilinearly
    upsampled to the photograph's own resolution and thresholded at 0.5, which
    is the same path the reported metrics take. It has to be the original
    resolution here, because the verifier crops its views out of the original
    photograph.

    Only the prompts belonging to `class_key` are written. Predictions from a
    prompt for another class are that class's business and are exported when
    its own benchmark folder is processed, so this does not duplicate them.
    """
    seen_per_image = defaultdict(int)
    n_written = 0
    with open(out_path, "a", encoding="utf-8") as fh:
        for unit, pred in zip(eval_units, predictions):
            src_idx = unit["src_idx"]
            query_index = seen_per_image[src_idx]
            seen_per_image[src_idx] += 1

            terms = prompt_terms(ds, src_idx)
            if query_index >= len(terms):
                continue
            if FINAL_TERM_TO_CLASS_KEY.get(terms[query_index]) != class_key:
                continue

            img_id = ds.image_ids[src_idx]
            info = ds.images[img_id]
            height, width = int(info["height"]), int(info["width"])

            masks, scores, _boxes = apply_sam3_nms(
                pred_logits=pred["pred_logits"],
                pred_masks=pred["pred_masks"],
                pred_boxes=pred["pred_boxes"],
                prob_threshold=prob_threshold,
                nms_iou_threshold=nms_iou,
                max_detections=max_detections,
            )
            for k, (mask, score) in enumerate(zip(masks, scores.tolist())):
                full = torch.nn.functional.interpolate(
                    mask[None, None].float(), size=(height, width),
                    mode="bilinear", align_corners=False)[0, 0]
                binary = np.asfortranarray((full > 0.5).cpu().numpy().astype(np.uint8))
                if binary.sum() == 0:
                    continue
                rle = mask_utils.encode(binary)
                rle["counts"] = rle["counts"].decode("ascii")
                fh.write(json.dumps({
                    "cand_id": f"{CLASS_KEY_ABBR[class_key]}_{img_id:04d}_{k:02d}",
                    "class_key": class_key,
                    "file_name": info["file_name"],
                    "score": round(float(score), 5),
                    "rle": rle,
                }, ensure_ascii=False) + "\n")
                n_written += 1
    print(f"[Candidates] {class_key}: {n_written} -> {out_path}")
    return n_written


def compute_greedy_matching(coco_gt_dict, coco_predictions, iou_thresh=0.5):
    """Simple, transparent greedy TP/FP/FN + mean matched IoU, independent of cgF1's
    internal (oracle multi-GT) matching logic -- a literal cross-check on IoU/P/R."""
    gt_by_image = defaultdict(list)
    for ann in coco_gt_dict["annotations"]:
        gt_by_image[ann["image_id"]].append(ann["segmentation"])
    pred_by_image = defaultdict(list)
    for p in coco_predictions:
        pred_by_image[p["image_id"]].append((p["segmentation"], p["score"]))

    ious_matched = []
    tp = fp = fn = 0
    for image in coco_gt_dict["images"]:
        img_id = image["id"]
        gts = gt_by_image.get(img_id, [])
        preds = sorted(pred_by_image.get(img_id, []), key=lambda x: -x[1])

        if not gts and not preds:
            continue
        if not preds:
            fn += len(gts)
            continue
        if not gts:
            fp += len(preds)
            continue

        pred_rles = [p[0] for p in preds]
        iou_matrix = mask_utils.iou(pred_rles, gts, [0] * len(gts))

        matched_gt = set()
        for pi in range(len(preds)):
            best_gi, best_iou = -1, 0.0
            for gi in range(len(gts)):
                if gi in matched_gt:
                    continue
                v = iou_matrix[pi][gi]
                if v > best_iou:
                    best_iou = v
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_thresh:
                matched_gt.add(best_gi)
                ious_matched.append(float(best_iou))
                tp += 1
            else:
                fp += 1
        fn += len(gts) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    mean_iou = float(np.mean(ious_matched)) if ious_matched else 0.0
    return {
        "greedy_tp": tp,
        "greedy_fp": fp,
        "greedy_fn": fn,
        "greedy_precision_50": precision,
        "greedy_recall_50": recall,
        "greedy_mean_iou_50": mean_iou,
    }


def score_run(ds, predictions, image_ids, eval_units, prob_threshold, nms_iou, max_detections=100):
    # max_detections is a top-k-per-image cutoff, not an IoU threshold. It is
    # applied by truncating the prediction list before scoring: COCOeval honours
    # only params.maxDets[2] and CGF1Eval ignores its maxDet argument, so
    # truncating upstream is the only way to cap both.
    result = {
        "max_det": max_detections,
        "num_gt_instances": sum(len(u["obj_ids"]) for u in eval_units),
        "num_images": len(eval_units),
    }

    coco_gt_dict = create_coco_gt_per_prompt(ds, eval_units, mask_resolution=288)
    coco_predictions = convert_predictions_to_coco_format(
        predictions,
        image_ids,
        resolution=288,
        prob_threshold=prob_threshold,
        nms_iou_threshold=nms_iou,
        max_detections=max_detections,
    )
    result["num_pred_after_filter"] = len(coco_predictions)

    default_zero = {
        "mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0,
        "cgF1": 0.0, "cgF1_50": 0.0, "cgF1_75": 0.0,
        "precision_50": 0.0, "recall_50": 0.0, "F1_50": 0.0,
        "precision_75": 0.0, "recall_75": 0.0, "F1_75": 0.0,
        "IL_precision": 0.0, "IL_recall": 0.0, "IL_F1": 0.0,
    }

    if len(coco_predictions) == 0:
        result.update(default_zero)
        result.update(compute_greedy_matching(coco_gt_dict, coco_predictions))
        return result

    temp_dir = tempfile.mkdtemp(prefix="heritage_eval_")
    gt_file = os.path.join(temp_dir, "gt.json")
    pred_file = os.path.join(temp_dir, "pred.json")
    try:
        with open(gt_file, "w") as f:
            json.dump(coco_gt_dict, f)
        with open(pred_file, "w") as f:
            json.dump(coco_predictions, f)

        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stdout(devnull):
                coco_gt = COCO(gt_file)
                coco_dt = coco_gt.loadRes(pred_file)
                coco_eval = COCOeval(coco_gt, coco_dt, "segm")
                coco_eval.params.useCats = False
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()

        result["mAP"] = float(coco_eval.stats[0])
        result["mAP50"] = float(coco_eval.stats[1])
        result["mAP75"] = float(coco_eval.stats[2])

        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stdout(devnull):
                cgf1_evaluator = CGF1Evaluator(gt_path=gt_file, iou_type="segm", verbose=False)
                cgf1_results = cgf1_evaluator.evaluate(pred_file)

        pfx = "cgF1_eval_segm_"
        result["cgF1"] = float(cgf1_results.get(f"{pfx}cgF1", 0.0))
        result["cgF1_50"] = float(cgf1_results.get(f"{pfx}cgF1@0.5", 0.0))
        result["cgF1_75"] = float(cgf1_results.get(f"{pfx}cgF1@0.75", 0.0))
        result["precision_50"] = float(cgf1_results.get(f"{pfx}precision@0.5", 0.0))
        result["recall_50"] = float(cgf1_results.get(f"{pfx}recall@0.5", 0.0))
        result["F1_50"] = float(cgf1_results.get(f"{pfx}F1@0.5", 0.0))
        result["precision_75"] = float(cgf1_results.get(f"{pfx}precision@0.75", 0.0))
        result["recall_75"] = float(cgf1_results.get(f"{pfx}recall@0.75", 0.0))
        result["F1_75"] = float(cgf1_results.get(f"{pfx}F1@0.75", 0.0))
        result["IL_precision"] = float(cgf1_results.get(f"{pfx}IL_precision", 0.0))
        result["IL_recall"] = float(cgf1_results.get(f"{pfx}IL_recall", 0.0))
        result["IL_F1"] = float(cgf1_results.get(f"{pfx}IL_F1", 0.0))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    result.update(compute_greedy_matching(coco_gt_dict, coco_predictions))
    return result


def print_summary_table(all_results, out_path=None):
    lines = []
    lines.append("\n" + "=" * 100)
    lines.append("PER (model, mode, class, maxDet) RESULTS  [maxDet = top-k predictions/image, IoU thr fixed at 0.5]")
    lines.append("=" * 100)
    header = f"{'model':13} {'mode':9} {'class':14} {'maxDet':>6} {'mAP50':>7} {'P@50':>7} {'R@50':>7} {'F1@50':>7} {'IoU@50':>7} {'IL_P':>6} {'IL_R':>6} {'nGT':>5} {'nPred':>6}"
    lines.append(header)
    for r in all_results:
        lines.append(
            f"{r['model']:13} {r['mode']:9} {r['class']:14} {r['max_det']:6d} "
            f"{r['mAP50']:7.3f} {r['precision_50']:7.3f} {r['recall_50']:7.3f} {r['F1_50']:7.3f} "
            f"{r['greedy_mean_iou_50']:7.3f} {r['IL_precision']:6.3f} {r['IL_recall']:6.3f} "
            f"{r['num_gt_instances']:5d} {r['num_pred_after_filter']:6d}"
        )

    lines.append("\n" + "=" * 100)
    lines.append("HEADLINE: averaged over the 6 classes, per (model, mode, maxDet)")
    lines.append("=" * 100)
    agg = defaultdict(list)
    for r in all_results:
        agg[(r["model"], r["mode"], r["max_det"])].append(r)
    lines.append(f"{'model':13} {'mode':9} {'maxDet':>6} {'mAP50':>7} {'P@50':>7} {'R@50':>7} {'F1@50':>7} {'IoU@50':>7} {'IL_P':>6} {'IL_R':>6}")
    for (model, mode, max_det), rows in agg.items():
        def avg(k):
            return sum(r[k] for r in rows) / len(rows)
        lines.append(
            f"{model:13} {mode:9} {max_det:6d} {avg('mAP50'):7.3f} {avg('precision_50'):7.3f} {avg('recall_50'):7.3f} "
            f"{avg('F1_50'):7.3f} {avg('greedy_mean_iou_50'):7.3f} {avg('IL_precision'):6.3f} {avg('IL_recall'):6.3f}"
        )

    text = "\n".join(lines)
    print(text)
    if out_path:
        with open(out_path, "w") as f:
            f.write(text + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora-config", type=str, default=None,
                        help="training config the checkpoint was produced with; omit to run the base model")
    parser.add_argument("--lora-weights", type=str, default=None,
                        help="LoRA checkpoint (.pt); required with --lora-config")
    parser.add_argument("--tag", type=str, default=None,
                        help="name used in the result filenames (default: base, or the checkpoint stem)")
    parser.add_argument("--data-root", type=str, default=str(DATASET_ROOT),
                        help="directory holding the per-class benchmark folders, or a "
                             "single COCO directory holding every class")
    parser.add_argument("--modes", type=str, default="all", help="comma list of text,text_box,box or 'all'")
    parser.add_argument("--classes", type=str, default="all", help="comma list of class keys or 'all'")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--prob-threshold", type=float, default=0.3)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--max-dets", type=str, default="100", help="comma list of top-k-predictions-per-image cutoffs to evaluate at, e.g. '1,5,100' (NOT the IoU threshold, which stays fixed at 0.5/0.75)")
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "results" / "heritage_benchmark"))
    parser.add_argument("--save-candidates", type=str, default=None,
                        help="also write the surviving predictions as verifier candidates "
                             "(JSON lines, original resolution). Text-prompt pass only: the "
                             "other two modes prompt with ground-truth boxes, so their "
                             "predictions are not a detector output the verifier may consume.")
    parser.add_argument("--num-images", type=int, default=None, help="debug cap on images per class")
    args = parser.parse_args()

    if (args.lora_config is None) != (args.lora_weights is None):
        parser.error("--lora-config and --lora-weights must be given together")
    tag = args.tag or (Path(args.lora_weights).stem if args.lora_weights else "base")
    data_root = Path(args.data_root)
    modes = PROMPT_MODES if args.modes == "all" else args.modes.split(",")
    classes = list(BENCHMARK_DIRS.keys()) if args.classes == "all" else args.classes.split(",")
    max_dets_list = [int(x) for x in args.max_dets.split(",")]

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    all_results = []
    for model_spec in [tag]:
        model = load_model(args.lora_config, args.lora_weights, device)
        model_results = []

        for cls in classes:
            data_dir, only_term = data_root / BENCHMARK_DIRS[cls], None
            if not data_dir.exists() and (data_root / "_annotations.coco.json").exists():
                data_dir, only_term = data_root, BENCHMARK_DIR_TERM[cls]
            for mode in modes:
                ds = BenchmarkDataset(data_dir, prompt_mode=mode, only_term=only_term)
                if args.num_images:
                    ds.image_ids = ds.image_ids[: args.num_images]
                if len(ds.image_ids) == 0:
                    print(f"[Skip] no images for {cls} in {data_dir}")
                    continue

                # one inference pass -> raw (unfiltered) predictions, reused across all max_det values
                preds, img_ids, eval_units = run_inference(model, ds, device)

                if args.save_candidates and mode == "text":
                    save_candidates(ds, preds, eval_units,
                                    class_key=FINAL_TERM_TO_CLASS_KEY[BENCHMARK_DIR_TERM[cls]],
                                    out_path=args.save_candidates,
                                    prob_threshold=args.prob_threshold,
                                    nms_iou=args.nms_iou,
                                    max_detections=max(max_dets_list))

                for max_det in max_dets_list:
                    metrics = score_run(ds, preds, img_ids, eval_units, args.prob_threshold, args.nms_iou, max_detections=max_det)
                    record = {"model": model_spec, "class": cls, "mode": mode, **metrics}
                    print(f"[RESULT] maxDet={max_det} {record}")

                    all_results.append(record)
                    model_results.append(record)

                    # incremental save after every run
                    with open(os.path.join(args.output_dir, f"results_{model_spec}.json"), "w") as f:
                        json.dump(model_results, f, indent=2, ensure_ascii=False)
                    with open(os.path.join(args.output_dir, "all_results_partial.json"), "w") as f:
                        json.dump(all_results, f, indent=2, ensure_ascii=False)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    combined_path = os.path.join(args.output_dir, "all_results.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print_summary_table(all_results, out_path=os.path.join(args.output_dir, "summary.txt"))


if __name__ == "__main__":
    main()
