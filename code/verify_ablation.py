#!/usr/bin/env python3
"""Baseline verifiers, for the ablation against the two-stage one.

Three arms, all judging the same candidates from the same views:

    direct     "Is there {class} in the region shown?" -- Yes or No
    critic     the same question as a 1-5 correctness score
    rea2seg    all candidates of one photograph at once, each scored 0-100 for
               how well its mask matches the damage

They differ from the two-stage verifier in two ways that the ablation is about:
they name the damage class and hand the model its definition, and they ask for a
verdict rather than for a perceptual description that the code then judges.

    python code/verify_ablation.py --arm direct --candidates cands.jsonl \
        --views renders/render_meta.json --out direct.jsonl \
        --endpoint <url> --model <served-name>

--class-name-only drops the definition line, leaving the class name alone.
The output is the same shape as the two-stage answers, so eval_masks.py takes
it with --keep.
"""

import argparse
import collections
import json
import os
import re
import sys

import numpy as np

from render_verifier_views import max_inscribed_point, render_context_view
from verifier_common import (CLASS_KEYS, ChatClient, already_done, append_jsonl,
                             extract_json, fill, iter_candidates, load_jsonl,
                             load_views, read_definitions, read_prompt)

ARMS = ("direct", "critic", "rea2seg")
DEFAULT_MIN_SCORE = {"critic": 4, "rea2seg": 50}


def class_slots(class_key: str, with_definition: bool) -> dict:
    name, definition = read_definitions()[class_key]
    return dict(class_name=name,
                definition=f"Definition: {definition}" if with_definition else "")


def parse_direct(reply: str) -> dict:
    match = re.search(r"\b(yes|no)\b", reply or "", re.I)
    if not match:
        return dict(parse_ok=False, keep=False, reason="no yes/no in reply")
    answer = match.group(1).lower()
    return dict(parse_ok=True, answer=answer, keep=(answer == "yes"), reason=answer)


def parse_critic(reply: str, min_score: int) -> dict:
    match = re.search(r"score\s*[::]?\s*([1-5])", reply or "", re.I) or \
            re.search(r"\b([1-5])\b", reply or "")
    if not match:
        return dict(parse_ok=False, keep=False, reason="no score in reply")
    score = int(match.group(1))
    return dict(parse_ok=True, score=score, keep=(score >= min_score),
                reason=f"score {score}")


def parse_rea2seg(reply: str, labels, min_score: int) -> dict:
    """`label -> verdict` for one group. A label the reply omits is a rejection."""
    parsed = extract_json(reply)
    out = {}
    for label in labels:
        entry = (parsed or {}).get(label)
        score = None
        if isinstance(entry, dict):
            try:
                score = int(entry.get("score"))
            except (TypeError, ValueError):
                score = None
        elif isinstance(entry, (int, float)):
            score = int(entry)
        if score is None:
            out[label] = dict(parse_ok=False, keep=False, reason="no score for this label")
        else:
            out[label] = dict(parse_ok=True, score=score, keep=(score >= min_score),
                              evidence=str((entry or {}).get("reason", ""))[:200]
                              if isinstance(entry, dict) else "",
                              reason=f"score {score}")
    return out


def group_context_view(image_path: str, masks, images_dir: str):
    """Image 1 of the rea2seg arm: one photograph, every candidate dotted C1..CN."""
    from PIL import Image

    image = np.asarray(Image.open(os.path.join(images_dir, image_path)).convert("RGB"))
    points = [max_inscribed_point(m) for m in masks]
    labels = [f"C{i + 1}" for i in range(len(masks))]
    return render_context_view(image, points, labels=labels), labels


def decode(cand) -> np.ndarray:
    import pycocotools.mask as mask_utils

    rle = dict(cand["rle"])
    if isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("ascii")
    return mask_utils.decode(rle).astype(bool)


def run_single(args, candidates, views, client, prompt, tally):
    """The direct and critic arms: one call per candidate, two images."""
    done = already_done(args.out)
    todo = [c for c in candidates if c["cand_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{args.arm}: {len(candidates)} candidates, {len(done)} answered, {len(todo)} to do")

    for cand in todo:
        ck = cand["class_key"]
        view = views.get(cand["cand_id"])
        if view is None:
            print(f"  no view for {cand['cand_id']}, skipped", file=sys.stderr)
            continue
        text = fill(prompt, **class_slots(ck, not args.class_name_only))
        images = [view["context_path"], view["detail_path"]]

        if args.dry_run:
            print(f"\n=== {cand['cand_id']} [{ck}]\n    {images[0]}\n    {images[1]}\n")
            print(text)
            continue

        reply = client.ask(images, text)
        record = dict(cand_id=cand["cand_id"], class_key=ck, arm=args.arm, raw=reply)
        record.update(parse_direct(reply) if args.arm == "direct"
                      else parse_critic(reply, args.min_score))
        append_jsonl(args.out, record)
        tally[(ck, record["keep"])] += 1


def run_rea2seg(args, candidates, views, client, prompt, tally):
    """One call per (photograph, class), with the whole group in one prompt."""
    if not args.images:
        sys.exit("--arm rea2seg needs --images (the group view is rendered here)")
    groups = collections.defaultdict(list)
    for cand in candidates:
        groups[(cand["file_name"], cand["class_key"])].append(cand)

    done = already_done(args.out)
    chunks = []
    for (file_name, ck), members in sorted(groups.items()):
        members.sort(key=lambda c: c["cand_id"])
        for i in range(0, len(members), args.max_group):
            chunk = members[i:i + args.max_group]
            if any(c["cand_id"] not in done for c in chunk):
                chunks.append((file_name, ck, chunk))
    if args.limit:
        chunks = chunks[:args.limit]
    print(f"{args.arm}: {len(groups)} groups, {len(chunks)} to do "
          f"(max {args.max_group} candidates per call)")

    for file_name, ck, chunk in chunks:
        details = []
        for cand in chunk:
            view = views.get(cand["cand_id"])
            if view is None:
                print(f"  no view for {cand['cand_id']}, group skipped", file=sys.stderr)
                details = None
                break
            details.append(view["detail_path"])
        if details is None:
            continue

        context, labels = group_context_view(file_name, [decode(c) for c in chunk], args.images)
        text = fill(prompt, n=len(chunk), n_plus_1=len(chunk) + 1,
                    **class_slots(ck, not args.class_name_only))

        if args.dry_run:
            print(f"\n=== {file_name} [{ck}] {len(chunk)} candidates: "
                  f"{', '.join(c['cand_id'] for c in chunk)}\n")
            print(text)
            continue

        # the group view is built here, so it is written beside the answers
        context_path = os.path.join(os.path.dirname(os.path.abspath(args.out)) or ".",
                                    "rea2seg_context",
                                    f"{ck}_{os.path.splitext(file_name)[0]}_{labels[-1]}.png")
        os.makedirs(os.path.dirname(context_path), exist_ok=True)
        from PIL import Image
        Image.fromarray(context).save(context_path)

        reply = client.ask([context_path] + details, text)
        verdicts = parse_rea2seg(reply, labels, args.min_score)
        for label, cand in zip(labels, chunk):
            record = dict(cand_id=cand["cand_id"], class_key=ck, arm=args.arm,
                          label=label, group=file_name, raw=reply)
            record.update(verdicts[label])
            append_jsonl(args.out, record)
            tally[(ck, record["keep"])] += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--views", required=True,
                    help="render_meta.json; the stage-2 (boxed) views are used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", help="image directory, needed by --arm rea2seg")
    ap.add_argument("--class-name-only", action="store_true",
                    help="give the class name without its definition")
    ap.add_argument("--min-score", type=int,
                    help="keep at or above this score (critic 1-5, rea2seg 0-100)")
    ap.add_argument("--max-group", type=int, default=8,
                    help="rea2seg: most candidates per call, so the image count stays "
                         "within what the endpoint accepts")
    ap.add_argument("--endpoint", default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--model", default="qwen3-vl-32b-instruct")
    ap.add_argument("--class-key", choices=CLASS_KEYS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.min_score is None:
        args.min_score = DEFAULT_MIN_SCORE.get(args.arm, 0)

    candidates = list(iter_candidates(load_jsonl(args.candidates), args.class_key))
    views = load_views(args.views, stage=2)
    prompt = read_prompt("ablation", f"{args.arm}.txt")
    client = None if args.dry_run else ChatClient(
        args.endpoint, args.model, max_tokens=1200 if args.arm == "rea2seg" else 60)
    tally = collections.Counter()

    if args.arm == "rea2seg":
        run_rea2seg(args, candidates, views, client, prompt, tally)
    else:
        run_single(args, candidates, views, client, prompt, tally)

    if not args.dry_run:
        print(f"\n{'class':22s} {'kept':>6s} {'rejected':>9s}")
        for ck in CLASS_KEYS:
            kept, rejected = tally[(ck, True)], tally[(ck, False)]
            if kept or rejected:
                print(f"{ck:22s} {kept:6d} {rejected:9d}")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
