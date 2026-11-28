#!/usr/bin/env python3
"""Pixel and centreline evaluation of a prediction set.

The prediction for one image and one class is the union of the masks of the
candidates that survived, scored against the union of that image's ground-truth
polygons. Nothing is matched instance to instance: the annotation records the
extent of damage, and one crack may be drawn as one polygon or as three
depending on how it forks, so instance matching would score the annotator's pen.

Metrics are accumulated over pixels within a class, then averaged over classes:

    pixP, pixR, pixF1, pixIoU   pixel confusion on the union masks

    clDice                      thin classes only. Precision is the fraction of
                                the predicted centreline inside the true mask,
                                sensitivity the fraction of the true centreline
                                inside the predicted mask, combined
                                harmonically. A hairline crack traced a pixel
                                off centre scores near zero in IoU; this asks
                                whether the line was found.

    clIoU@2, clIoU@4            IoU of the two centrelines after dilating both
                                by a disk of that radius, i.e. the same
                                question with an explicit pixel tolerance.

Centreline metrics are for wood check and plaster crack. The skeleton of a
discoloration patch or a loss area does not mean anything.

    python code/eval_masks.py --coco sample_data/test/_annotations.coco.json \
        --candidates cands.jsonl --keep stage1.jsonl stage2.jsonl \
        --out metrics.json

With no --keep the raw detector output is scored, which is the baseline row of
the ablation; each --keep file added is one stage of the cascade.
"""

import argparse
import collections
import json
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pycocotools.mask as mask_utils

from render_verifier_views import CLASS_KEYS, COCO_NAME_TO_KEY

THIN_CLASSES = ("wood_check", "plaster_crack")
DILATIONS = (2, 4)


# --- masks ---


def decode_rle(rle: dict, height: int, width: int) -> np.ndarray:
    rle = dict(rle)
    if isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("ascii")
    rle.setdefault("size", [height, width])
    return mask_utils.decode(rle).astype(bool)


def decode_segmentation(seg, height: int, width: int) -> np.ndarray:
    """Polygons, uncompressed RLE or compressed RLE -- whichever the file holds."""
    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, height, width)
        return mask_utils.decode(mask_utils.merge(rles)).astype(bool)
    if isinstance(seg, dict) and isinstance(seg.get("counts"), list):
        return mask_utils.decode(mask_utils.frPyObjects(seg, height, width)).astype(bool)
    return decode_rle(seg, height, width)


def union(masks: List[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
    if not masks:
        return np.zeros(shape, bool)
    return np.logical_or.reduce(masks)


# --- inputs ---


def load_ground_truth(coco_path: str):
    """(images, gt, key_of_category) with gt[(class_key, image_id)] a list of segmentations."""
    with open(coco_path, encoding="utf-8") as fh:
        coco = json.load(fh)
    key_of = {c["id"]: COCO_NAME_TO_KEY[c["name"]] for c in coco["categories"]}
    images = {img["id"]: img for img in coco["images"]}
    gt: Dict[Tuple[str, int], list] = collections.defaultdict(list)
    for ann in coco["annotations"]:
        if ann.get("iscrowd"):
            continue
        gt[(key_of[ann["category_id"]], ann["image_id"])].append(ann["segmentation"])
    return images, gt, key_of


def load_candidates(path: str) -> List[dict]:
    """Candidates as JSON lines, or a COCO detection list -- both are accepted."""
    with open(path, encoding="utf-8") as fh:
        head = fh.read(1)
        fh.seek(0)
        if head == "[":                                  # COCO detections
            records = []
            for i, det in enumerate(json.load(fh)):
                records.append(dict(cand_id=det.get("cand_id", f"{det['image_id']:04d}_{i:02d}"),
                                    image_id=det["image_id"],
                                    category_id=det["category_id"],
                                    segmentation=det["segmentation"]))
            return records
        records = []
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                records.append(rec)
        return records


def load_keep(paths: List[str]) -> Optional[Dict[str, bool]]:
    """Combine the stages: a candidate survives if every file that answered it kept it.

    A candidate a file does not mention is left to the other files: Stage 2 is
    only asked about what Stage 1 kept, so its file is legitimately shorter.
    """
    if not paths:
        return None
    verdict: Dict[str, bool] = {}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cid = rec["cand_id"]
                verdict[cid] = verdict.get(cid, True) and bool(rec.get("keep"))
    return verdict


# --- metrics ---


def centreline_counters(pred: np.ndarray, gt: np.ndarray, acc: collections.Counter) -> None:
    """Accumulate clDice and clIoU numerators/denominators for one image."""
    from skimage.morphology import skeletonize, disk

    skel_p, skel_g = skeletonize(pred), skeletonize(gt)
    acc["cp_n"] += int((skel_p & gt).sum())
    acc["cp_d"] += int(skel_p.sum())
    acc["cs_n"] += int((skel_g & pred).sum())
    acc["cs_d"] += int(skel_g.sum())
    for theta in DILATIONS:
        kernel = disk(theta).astype(np.uint8)
        dp = cv2.dilate(skel_p.astype(np.uint8), kernel).astype(bool) if skel_p.any() else skel_p
        dg = cv2.dilate(skel_g.astype(np.uint8), kernel).astype(bool) if skel_g.any() else skel_g
        inter = int((dp & dg).sum())
        acc[f"cl_i{theta}"] += inter
        acc[f"cl_u{theta}"] += int(dp.sum()) + int(dg.sum()) - inter


def evaluate(coco_path: str, candidates_path: str, keep_paths: List[str]) -> dict:
    images, gt, key_of_category = load_ground_truth(coco_path)
    candidates = load_candidates(candidates_path)
    keep = load_keep(keep_paths)

    id_by_file = {info["file_name"]: image_id for image_id, info in images.items()}

    # candidate -> (class_key, image_id, segmentation), dropping the rejected
    by_class_image: Dict[Tuple[str, int], list] = collections.defaultdict(list)
    n_total = n_kept = 0
    for cand in candidates:
        cid = cand["cand_id"]
        class_key = cand.get("class_key") or key_of_category[cand["category_id"]]
        image_id = cand.get("image_id")
        if image_id is None:
            image_id = id_by_file[cand["file_name"]]
        n_total += 1
        if keep is not None and not keep.get(cid, True):
            continue
        n_kept += 1
        by_class_image[(class_key, image_id)].append(
            cand.get("rle") if "rle" in cand else cand["segmentation"])

    results = {}
    for class_key in CLASS_KEYS:
        counts = collections.Counter()
        for image_id, info in images.items():
            height, width = info["height"], info["width"]
            gt_segs = gt.get((class_key, image_id), [])
            pred_segs = by_class_image.get((class_key, image_id), [])
            if not gt_segs and not pred_segs:
                continue
            g = union([decode_segmentation(s, height, width) for s in gt_segs], (height, width))
            p = union([decode_segmentation(s, height, width) for s in pred_segs], (height, width))
            counts["tp"] += int((p & g).sum())
            counts["fp"] += int((p & ~g).sum())
            counts["fn"] += int((~p & g).sum())
            if class_key in THIN_CLASSES and (p.any() or g.any()):
                centreline_counters(p, g, counts)

        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        if tp + fp + fn == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        row = dict(pixP=precision, pixR=recall,
                   pixF1=2 * precision * recall / max(precision + recall, 1e-9),
                   pixIoU=tp / max(tp + fp + fn, 1),
                   tp=tp, fp=fp, fn=fn)
        if class_key in THIN_CLASSES:
            cp = counts["cp_n"] / max(1, counts["cp_d"])
            cs = counts["cs_n"] / max(1, counts["cs_d"])
            row["clPrecision"] = cp
            row["clSensitivity"] = cs
            row["clDice"] = 2 * cp * cs / (cp + cs) if cp + cs else 0.0
            for theta in DILATIONS:
                row[f"clIoU@{theta}"] = counts[f"cl_i{theta}"] / max(1, counts[f"cl_u{theta}"])
        results[class_key] = row

    if results:
        results["_macro"] = {k: float(np.mean([r[k] for r in results.values()]))
                             for k in ("pixP", "pixR", "pixF1", "pixIoU")}
    results["_candidates"] = dict(total=n_total, kept=n_kept, keep_files=keep_paths)
    return results


def print_table(results: dict) -> None:
    head = f"{'class':22s} {'pixP':>7s} {'pixR':>7s} {'pixF1':>7s} {'pixIoU':>7s}"
    print(head + f" {'clDice':>7s} {'clIoU@2':>8s} {'clIoU@4':>8s}")
    for class_key in CLASS_KEYS:
        row = results.get(class_key)
        if not row:
            continue
        line = (f"{class_key:22s} {row['pixP']:7.4f} {row['pixR']:7.4f} "
                f"{row['pixF1']:7.4f} {row['pixIoU']:7.4f}")
        if "clDice" in row:
            line += f" {row['clDice']:7.4f} {row['clIoU@2']:8.4f} {row['clIoU@4']:8.4f}"
        print(line)
    macro = results.get("_macro")
    if macro:
        print(f"{'macro mean':22s} {macro['pixP']:7.4f} {macro['pixR']:7.4f} "
              f"{macro['pixF1']:7.4f} {macro['pixIoU']:7.4f}")
    info = results["_candidates"]
    print(f"\ncandidates kept {info['kept']}/{info['total']}"
          + (f" after {', '.join(info['keep_files'])}" if info["keep_files"] else " (no filtering)"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--coco", required=True, help="ground-truth COCO annotations")
    ap.add_argument("--candidates", required=True,
                    help="candidate JSON lines, or a COCO detection list")
    ap.add_argument("--keep", nargs="*", default=[],
                    help="verifier answer files; a candidate must survive all of them")
    ap.add_argument("--out", help="write the metrics as JSON")
    args = ap.parse_args()

    results = evaluate(args.coco, args.candidates, args.keep)
    print_table(results)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=1)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
