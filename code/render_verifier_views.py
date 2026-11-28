#!/usr/bin/env python3
"""Renders the image pair the verifier is shown, for both stages.

    image 1  context view   the whole photograph, square-padded, candidate
                            location marked with a dot
    image 2  detail view    a square crop around the candidate, candidate
                            extent marked

Two rules shape the detail view. The marker never covers the candidate: a fill
or an on-target dot hides the surface the model is asked to judge, so Stage 1
outlines the mask and Stage 2 draws a box outside it. And the crop width
follows the question: Stage 1 asks what surface the candidate sits on and crops
wide enough to show the neighbouring members, Stage 2 asks what the candidate
looks like and crops tight, with a cap on magnification.

Routing is in STAGE1_DETAIL_BY_CLASS and STAGE2_VARIANT_BY_CLASS.

The functions take an RGB image as uint8 H x W x 3 and a mask as boolean
H x W; where the mask came from is the caller's business. The command line
below renders ground-truth polygons instead of predictions so that it runs
against the sample data shipped here.

    python code/render_verifier_views.py \
        --coco sample_data/test/_annotations.coco.json \
        --images sample_data/test \
        --out-dir renders

Requires numpy, opencv-python, Pillow; pycocotools only for the command line.
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# --- constants ---

OUT_PX = 1024                 # edge of every rendered view, unless capped by zoom
CYAN = (0, 235, 235)          # candidate outline / box
YELLOW = (255, 230, 0)        # context-view location dot
BLACK = (0, 0, 0)             # underlay drawn beneath every mark, for contrast
LETTERBOX = 18                # fill value of the square padding in the context view

CLASS_KEYS = (
    "wood_check",
    "component_separation",
    "plaster_crack",
    "plaster_loss",
    "wood_discoloration",
    "insect_exit_hole",
)

# --- geometry helpers ---


def mask_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Inclusive (x0, y0, x1, y1) of the mask's non-zero extent."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("empty mask")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def bbox_long_side(mask: np.ndarray) -> int:
    x0, y0, x1, y1 = mask_bbox(mask)
    return int(max(x1 - x0 + 1, y1 - y0 + 1))


def max_inscribed_point(mask: np.ndarray) -> Tuple[int, int]:
    """Point deepest inside the mask (argmax of the distance transform).

    Used for the context-view dot. Unlike the centroid it is guaranteed to lie
    on the mask, which matters for ring-shaped and L-shaped candidates.
    """
    dtm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    iy, ix = np.unravel_index(int(np.argmax(dtm)), dtm.shape)
    return int(ix), int(iy)


def square_window(w: int, h: int, cx: float, cy: float, side: int) -> Tuple[int, int]:
    """Top-left corner of a `side`-square window centred on (cx, cy), kept in frame."""
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    return x0, y0


def _resize(canvas: np.ndarray, out_px: int) -> np.ndarray:
    side = canvas.shape[0]
    interp = cv2.INTER_AREA if side > out_px else cv2.INTER_CUBIC
    return cv2.resize(canvas, (out_px, out_px), interpolation=interp)


# --- marks ---
# Every mark is drawn twice, black underneath, so it survives on both light
# plaster and dark timber.


def draw_dot(canvas: np.ndarray, x: int, y: int, r: int) -> None:
    cv2.circle(canvas, (x, y), r + max(2, r // 3), BLACK, -1)
    cv2.circle(canvas, (x, y), r, YELLOW, -1)


def draw_letter(canvas: np.ndarray, x: int, y: int, r: int, text: str) -> None:
    scale = max(0.5, r / 9)
    th = max(2, int(r / 6))
    org = (x + int(r * 2.2), y + int(-r * 1.4))
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, th + 3, cv2.LINE_AA)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, YELLOW, th, cv2.LINE_AA)


def draw_outline(canvas: np.ndarray, mask_crop: np.ndarray, thickness: int) -> None:
    contours, _ = cv2.findContours(
        np.ascontiguousarray(mask_crop).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(canvas, contours, -1, BLACK, thickness + max(1, thickness), cv2.LINE_AA)
    cv2.drawContours(canvas, contours, -1, CYAN, thickness, cv2.LINE_AA)


def draw_box(canvas: np.ndarray, a: Tuple[int, int], b: Tuple[int, int], thickness: int) -> None:
    cv2.rectangle(canvas, a, b, BLACK, thickness + max(1, thickness))
    cv2.rectangle(canvas, a, b, CYAN, thickness)


# --- image 1 -- context view, shared by both stages ---


def render_context_view(
    image: np.ndarray,
    points: Sequence[Tuple[int, int]],
    labels: Optional[Sequence[str]] = None,
    out_px: int = OUT_PX,
) -> np.ndarray:
    """Whole photograph, square-padded, candidate location dotted.

    Padded rather than resized, so the building's proportions survive. The dot
    radius scales with the padded edge, so it is the same size on screen at any
    input resolution. This is the one view with a dot on the candidate; it says
    only where to look, and at this scale covers next to nothing.
    """
    h, w = image.shape[:2]
    s = max(w, h)
    oy, ox = (s - h) // 2, (s - w) // 2
    canvas = np.full((s, s, 3), LETTERBOX, np.uint8)
    canvas[oy:oy + h, ox:ox + w] = image
    r = max(6, s // 150)
    for i, (px, py) in enumerate(points):
        draw_dot(canvas, px + ox, py + oy, r)
        if labels:
            draw_letter(canvas, px + ox, py + oy, r, labels[i])
    return _resize(canvas, out_px)


# --- image 2 -- Stage 1 detail views ---

STAGE1_CROP_SCALE = 4.0        # multiples of the bbox long side
STAGE1_CROP_FLOOR_FRAC = 0.35  # ... but never narrower than this fraction of min(W, H)
STAGE1_OUTLINE_WEIGHT = 3.0    # outline thickness = weight * side / out_px


def render_stage1_detail(
    image: np.ndarray, mask: np.ndarray, out_px: int = OUT_PX
) -> Tuple[np.ndarray, dict]:
    """Wide crop, candidate marked with a cyan outline only.

    The crop has to hold the neighbouring members and the stone base as well
    as the candidate, so it scales with the bbox but is floored against the
    photograph's short edge: scaling by the bbox alone leaves small candidates
    with no context around them.

    No dot and no fill. On thin damage the outline still covers part of the
    mask, and more of it as the crop widens, which is why Stage 2 uses a box.
    """
    h, w = image.shape[:2]
    x0, y0, x1, y1 = mask_bbox(mask)
    bl = max(x1 - x0 + 1, y1 - y0 + 1)
    side = int(np.clip(max(bl * STAGE1_CROP_SCALE, min(w, h) * STAGE1_CROP_FLOOR_FRAC), 8, min(w, h)))
    sx, sy = square_window(w, h, (x0 + x1) / 2, (y0 + y1) / 2, side)

    canvas = np.array(image[sy:sy + side, sx:sx + side])
    th = max(2, int(round(STAGE1_OUTLINE_WEIGHT * side / out_px)))
    draw_outline(canvas, mask[sy:sy + side, sx:sx + side], th)

    meta = dict(view="stage1_outline_wide", side=side, out=out_px, bbox_long=int(bl),
                zoom=round(out_px / side, 2), crop_xy=[sx, sy],
                candidate_screen_px=round(bl * out_px / side, 1))
    return _resize(canvas, out_px), meta


# -- component separation: two points instead of an outline ------------------ #

SEPARATION_TARGET_GAP_PX = 60.0   # target on-screen distance between A and B
SEPARATION_DOT_SCREEN_R = 8.5     # on-screen dot radius, held fixed across candidates


def ab_points(mask: np.ndarray) -> dict:
    """Two points straddling the candidate, one on each side of the gap.

    Walk out from the mask along its short PCA axis until clear of it, then
    continue by a margin set from the mask's own stroke width.

    The walk starts at the deepest interior point rather than the centroid: for
    a ring, an L-shape or scattered fragments the centroid lies off the mask,
    and the walk would end on its first step with both points in empty space.
    """
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    centroid = pts.mean(0)
    h, w = mask.shape

    dtm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    stroke = max(3.0, 2 * float(np.median(dtm[mask])))
    margin = max(stroke * 2.0, 12.0)

    cxi = int(np.clip(round(centroid[0]), 0, w - 1))
    cyi = int(np.clip(round(centroid[1]), 0, h - 1))
    centroid_on = bool(mask[cyi, cxi])
    start = centroid
    if not centroid_on:
        iy, ix = np.unravel_index(int(np.argmax(dtm)), dtm.shape)
        start = np.array([float(ix), float(iy)])

    _, _, vt = np.linalg.svd(pts - centroid, full_matrices=False)
    perp = vt[1] / (np.linalg.norm(vt[1]) + 1e-9)      # short axis == across the gap

    out = []
    for sign in (+1, -1):
        p = start.copy()
        for _ in range(4000):
            p = p + perp * sign
            xi, yi = int(round(p[0])), int(round(p[1]))
            if not (0 <= xi < w and 0 <= yi < h) or not mask[yi, xi]:
                break
        p = p + perp * sign * margin
        p[0] = float(np.clip(p[0], 2, w - 3))
        p[1] = float(np.clip(p[1], 2, h - 3))
        out.append((int(round(p[0])), int(round(p[1]))))

    outside = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    d = [float(outside[q[1], q[0]]) for q in out]
    return dict(A=out[0], B=out[1], stroke=round(stroke, 1), margin=round(margin, 1),
                centroid_on=centroid_on, dA=round(d[0], 1), dB=round(d[1], 1),
                ratio=round(max(d) / margin, 3))


def separation_base_side(image_shape: Tuple[int, int], bbox_long: int) -> int:
    """Default context window for a separation candidate, before the gap rescale."""
    h, w = image_shape[:2]
    return int(np.clip(max(min(w, h) * 0.60, bbox_long * 3), 1, min(w, h)))


def render_stage1_separation_detail(
    image: np.ndarray,
    mask: np.ndarray,
    a: Optional[Tuple[int, int]] = None,
    b: Optional[Tuple[int, int]] = None,
    base_side: Optional[int] = None,
    out_px: int = OUT_PX,
) -> Tuple[np.ndarray, dict]:
    """Crop scaled so the gap subtends a fixed on-screen size, A and B marked.

    Separation is judged by whether the surfaces either side of the gap belong
    to one member or two, so the region is not outlined at all -- the gap is
    already a dark line in the photograph -- and the marks name the two intact
    surfaces to compare.

    Fixing the on-screen A-B distance keeps apparent gap width from varying
    between candidates. A lower bound on the crop keeps some context for very
    close pairs; those are flagged `reached=False`.
    """
    h, w = image.shape[:2]
    x0, y0, x1, y1 = mask_bbox(mask)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if a is None or b is None:
        pts = ab_points(mask)
        a, b = pts["A"], pts["B"]
    if base_side is None:
        base_side = separation_base_side(image.shape, max(bw, bh))

    d = float(np.hypot(a[0] - b[0], a[1] - b[1]))
    floor = max(int(max(bw, bh) * 1.4), 80)
    side = int(np.clip(min(base_side, int(d * out_px / SEPARATION_TARGET_GAP_PX)), floor, min(w, h)))
    sx, sy = square_window(w, h, (x0 + x1) / 2, (y0 + y1) / 2, side)

    canvas = np.array(image[sy:sy + side, sx:sx + side])
    r = max(2, int(round(SEPARATION_DOT_SCREEN_R * side / out_px)))
    for (px, py), letter in ((a, "A"), (b, "B")):
        draw_dot(canvas, px - sx, py - sy, r)
        draw_letter(canvas, px - sx, py - sy, r, letter)

    gap_screen = d * out_px / side
    meta = dict(view="stage1_ab_gap", side=side, out=out_px, crop_xy=[sx, sy],
                A=list(a), B=list(b), gap_orig_px=round(d, 1),
                gap_screen_px=round(gap_screen, 1),
                reached=bool(gap_screen >= SEPARATION_TARGET_GAP_PX - 0.5))
    return _resize(canvas, out_px), meta


# --- image 2 -- Stage 2 detail views ---


@dataclass(frozen=True)
class BoxViewSpec:
    """One Stage 2 detail view. The three variants differ only in these numbers."""

    crop_scale: float          # crop side = crop_scale * bbox long side ...
    crop_floor: int            # ... floored at this many source pixels
    out_px: int                # output edge, unless zoom_cap binds
    zoom_cap: Optional[float]  # cap on out/side; None = always render at out_px
    pad_frac: float            # box padding outside the bbox, in bbox long sides
    pad_floor: int             # ... floored at this many source pixels
    keep_box_in_frame: bool    # shrink the padding rather than let the box leave the crop


STAGE2_VARIANTS: Dict[str, BoxViewSpec] = {
    # Loose box: the padding is wide enough that for a large candidate the box
    # reads as a frame around the whole crop rather than as a pointer, and can
    # be clipped by it. Still the better view for the two classes whose
    # question is about a small feature against its surroundings.
    "R2": BoxViewSpec(crop_scale=3.0, crop_floor=80, out_px=OUT_PX, zoom_cap=None,
                      pad_frac=0.8, pad_floor=4, keep_box_in_frame=False),
    # Tight box, magnification capped by widening the crop: the crop floor of
    # 256 source pixels keeps a small hole from being blown up 12x.
    "R5": BoxViewSpec(crop_scale=3.0, crop_floor=256, out_px=OUT_PX, zoom_cap=None,
                      pad_frac=0.12, pad_floor=6, keep_box_in_frame=True),
    # Tight box, magnification capped by shrinking the output instead, so small
    # candidates are rendered below out_px rather than upsampled.
    "R6": BoxViewSpec(crop_scale=3.0, crop_floor=80, out_px=OUT_PX, zoom_cap=4.0,
                      pad_frac=0.12, pad_floor=6, keep_box_in_frame=True),
}

STAGE2_BOX_WEIGHT = 2.5        # box thickness = weight * side / out


def render_stage2_detail(
    image: np.ndarray, mask: np.ndarray, variant: str = "R5"
) -> Tuple[np.ndarray, dict]:
    """Tight crop, candidate marked with a cyan box that does not touch the mask.

    Stage 2 asks what the marked thing is -- an opening into the timber, a
    deposit lying on it, a line running past it -- so nothing may be drawn over
    it. A box outside the mask is the only marker that covers none of it; an
    outline covers part of a thin candidate and a fill covers all of it.
    """
    spec = STAGE2_VARIANTS[variant]
    h, w = image.shape[:2]
    x0, y0, x1, y1 = mask_bbox(mask)
    bl = max(x1 - x0 + 1, y1 - y0 + 1)

    side = int(np.clip(max(bl * spec.crop_scale, spec.crop_floor), 8, min(w, h)))
    out_px = spec.out_px
    if spec.zoom_cap is not None:
        out_px = int(min(spec.out_px, max(64, side * spec.zoom_cap)))
    sx, sy = square_window(w, h, (x0 + x1) / 2, (y0 + y1) / 2, side)

    canvas = np.array(image[sy:sy + side, sx:sx + side])
    th = max(1, int(round(STAGE2_BOX_WEIGHT * side / out_px)))
    ax, ay, bx, by = x0 - sx, y0 - sy, x1 - sx, y1 - sy
    pad = max(spec.pad_floor, int(round(bl * spec.pad_frac)))

    if spec.keep_box_in_frame:
        # Keep the whole box visible, and keep it off the mask: shrink the
        # padding to whatever room is left, never below zero.
        inset = max(2, th * 2)
        room = min(ax - inset, ay - inset, (side - 1 - inset) - bx, (side - 1 - inset) - by)
        pad = int(max(0, min(pad, room)))
        a = (int(np.clip(ax - pad, inset, side - 1 - inset)),
             int(np.clip(ay - pad, inset, side - 1 - inset)))
        b = (int(np.clip(bx + pad, inset, side - 1 - inset)),
             int(np.clip(by + pad, inset, side - 1 - inset)))
    else:
        a, b = (ax - pad, ay - pad), (bx + pad, by + pad)

    draw_box(canvas, a, b, th)

    meta = dict(view=f"stage2_box_{variant}", side=side, out=out_px, bbox_long=int(bl),
                zoom=round(out_px / side, 2), crop_xy=[sx, sy], box_pad=int(pad),
                box_width_frac=round((b[0] - a[0] + 1) / side, 3),
                box_clipped=bool(a[0] < 0 or a[1] < 0 or b[0] > side - 1 or b[1] > side - 1))
    return _resize(canvas, out_px), meta


# --- class routing ---

# Stage 1: the surface question is asked of five classes; separation is asked a
# relational question and gets the two-point view instead.
STAGE1_DETAIL_BY_CLASS: Dict[str, str] = {
    "wood_check": "outline_wide",
    "plaster_crack": "outline_wide",
    "plaster_loss": "outline_wide",
    "wood_discoloration": "outline_wide",
    "insect_exit_hole": "outline_wide",
    "component_separation": "ab_gap",
}

# Stage 2: the box variant per class, and it is not cosmetic. The two classes
# on the loose R2 box are the ones whose question needs the surroundings in
# view -- does this line run on past the marked place, is this a hole or a knot
# -- while the classes judged on the candidate's own interior take a tight box.
STAGE2_VARIANT_BY_CLASS: Dict[str, str] = {
    "wood_check": "R5",
    "component_separation": "R6",
    "plaster_crack": "R2",
    "plaster_loss": "R5",
    "wood_discoloration": "R5",
    "insect_exit_hole": "R2",
}


def render_candidate(
    image: np.ndarray, mask: np.ndarray, class_key: str, stage: int
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Both views for one candidate: (context, detail, meta)."""
    if class_key not in CLASS_KEYS:
        raise ValueError(f"unknown class_key {class_key!r}")
    if stage not in (1, 2):
        raise ValueError("stage must be 1 or 2")

    if stage == 1 and STAGE1_DETAIL_BY_CLASS[class_key] == "ab_gap":
        pts = ab_points(mask)
        detail, meta = render_stage1_separation_detail(image, mask, pts["A"], pts["B"])
        meta.update(ab=pts)
        context = render_context_view(image, [pts["A"], pts["B"]], labels=["A", "B"])
    else:
        if stage == 1:
            detail, meta = render_stage1_detail(image, mask)
        else:
            detail, meta = render_stage2_detail(image, mask, STAGE2_VARIANT_BY_CLASS[class_key])
        context = render_context_view(image, [max_inscribed_point(mask)])

    meta.update(stage=stage, class_key=class_key)
    return context, detail, meta


# --- command line -- runnable demonstration on the sample data ---

# Short per-class tag that makes a cand_id unique on its own. Each benchmark
# folder is a separate COCO file whose image ids start at 0, so "0007_03" would
# otherwise mean a different candidate in every class.
CLASS_KEY_ABBR = {
    "wood_check": "wc",
    "component_separation": "cs",
    "plaster_crack": "pc",
    "plaster_loss": "pl",
    "wood_discoloration": "wd",
    "insect_exit_hole": "ieh",
}

COCO_NAME_TO_KEY = {
    "wood check": "wood_check",
    "component separation": "component_separation",
    "plaster crack": "plaster_crack",
    "plaster loss": "plaster_loss",
    "wood discoloration": "wood_discoloration",
    "insect exit hole": "insect_exit_hole",
}


def _load_coco_candidates(coco_path: str, images_dir: str, class_key: Optional[str], limit: int):
    """Ground-truth polygons standing in for model candidates, so this runs offline.

    In the pipeline the masks are SAM3+LoRA predictions kept above the score
    threshold; the renderer neither knows nor cares where a mask came from.
    """
    from pycocotools.coco import COCO

    coco = COCO(coco_path)
    key_of = {c["id"]: COCO_NAME_TO_KEY[c["name"]] for c in coco.loadCats(coco.getCatIds())}
    out = []
    for image_id in sorted(coco.getImgIds()):
        info = coco.loadImgs([image_id])[0]
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=[image_id], iscrowd=False)):
            ck = key_of[ann["category_id"]]
            if class_key and ck != class_key:
                continue
            out.append(dict(class_key=ck,
                            cand_id=f"{CLASS_KEY_ABBR[ck]}_{image_id:04d}_{ann['id']:02d}",
                            path=os.path.join(images_dir, info["file_name"]),
                            mask=coco.annToMask(ann).astype(bool)))
            if limit and len(out) >= limit:
                return out
    return out


def _load_jsonl_candidates(path: str, images_dir: str, class_key: Optional[str], limit: int):
    """Candidates as written by a detector: one JSON line each, mask as COCO RLE.

        {"cand_id": "pc_0007_03", "class_key": "plaster_crack",
         "file_name": "pc_test_img002.jpg", "rle": {"size": [h, w], "counts": "..."}}
    """
    import pycocotools.mask as mask_utils

    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if class_key and rec["class_key"] != class_key:
                continue
            rle = dict(rec["rle"])
            if isinstance(rle["counts"], str):
                rle["counts"] = rle["counts"].encode("ascii")
            out.append(dict(class_key=rec["class_key"], cand_id=rec["cand_id"],
                            path=os.path.join(images_dir, rec["file_name"]),
                            mask=mask_utils.decode(rle).astype(bool)))
            if limit and len(out) >= limit:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", help="detector output as JSON lines (see _load_jsonl_candidates)")
    ap.add_argument("--coco", help="COCO annotation file; its polygons stand in for candidates")
    ap.add_argument("--images", help="directory holding the images named by the COCO file")
    ap.add_argument("--image", help="single image, used with --mask")
    ap.add_argument("--mask", help="single binary mask PNG, non-zero = candidate")
    ap.add_argument("--class-key", choices=CLASS_KEYS, help="damage class; required with --image")
    ap.add_argument("--stage", default="both", choices=["1", "2", "both"])
    ap.add_argument("--out-dir", default="renders")
    ap.add_argument("--limit", type=int, default=0, help="stop after N candidates (0 = all)")
    args = ap.parse_args()

    if args.candidates:
        if not args.images:
            ap.error("--candidates needs --images")
        candidates = _load_jsonl_candidates(args.candidates, args.images, args.class_key, args.limit)
    elif args.coco:
        if not args.images:
            ap.error("--coco needs --images")
        candidates = _load_coco_candidates(args.coco, args.images, args.class_key, args.limit)
    elif args.image and args.mask:
        if not args.class_key:
            ap.error("--image needs --class-key")
        mask = np.asarray(Image.open(args.mask).convert("L")) > 0
        candidates = [dict(class_key=args.class_key,
                           cand_id=f"{CLASS_KEY_ABBR[args.class_key]}_0000_00",
                           path=args.image, mask=mask)]
    else:
        ap.error("give --candidates/--images, --coco/--images, or --image/--mask")

    stages = [1, 2] if args.stage == "both" else [int(args.stage)]
    cache: Dict[str, np.ndarray] = {}
    meta_all: List[dict] = []
    os.makedirs(args.out_dir, exist_ok=True)
    meta_path = os.path.join(args.out_dir, "render_meta.json")

    def write_meta():
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta_all, fh, ensure_ascii=False, indent=1)

    for cand in candidates:
        path = cand["path"]
        if path not in cache:
            cache.clear()                      # one image at a time; these are large
            cache[path] = np.asarray(Image.open(path).convert("RGB"))
        image = cache[path]
        if cand["mask"].shape != image.shape[:2]:
            raise ValueError(f"mask/image shape mismatch for {path}")
        if not cand["mask"].any():
            continue

        for stage in stages:
            context, detail, meta = render_candidate(image, cand["mask"], cand["class_key"], stage)
            dst = os.path.join(args.out_dir, f"stage{stage}")
            os.makedirs(dst, exist_ok=True)
            stem = cand["cand_id"]        # already carries the class tag
            context_path = os.path.join(dst, f"{stem}_context.png")
            detail_path = os.path.join(dst, f"{stem}_detail.png")
            Image.fromarray(context).save(context_path)
            Image.fromarray(detail).save(detail_path)
            meta.update(cand_id=cand["cand_id"], file_name=os.path.basename(path),
                        context_path=context_path, detail_path=detail_path)
            meta_all.append(meta)

            # flushed as it goes: an interrupted run still leaves the manifest
            # describing what was written, so the next stage can use it
            if len(meta_all) % 50 == 0:
                write_meta()
                print(f"  {len(meta_all)} view pairs", flush=True)

    write_meta()
    print(f"{len(meta_all)} view pairs -> {args.out_dir}")


if __name__ == "__main__":
    main()
