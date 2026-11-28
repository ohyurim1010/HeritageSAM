#!/usr/bin/env python3
"""Stage 1 -- context verification.

Asks what surface each candidate sits on, and drops it when that surface is not
one the damage can occur on. Wood checks, insect exit holes and discoloration
are in timber; plaster cracks and plaster loss are in a wall finish, since the
same fracture in timber is a check. The prompt never names a damage type -- the
mapping from answer to verdict is STAGE1_RULES below.

This stage only removes. It adds no candidate and edits no mask, so recall can
only fall, and its ceiling is the recall of the unfiltered detector.

    python code/verify_stage1.py --candidates cands.jsonl \
        --views renders/render_meta.json --out stage1.jsonl \
        --endpoint http://localhost:8000/v1/chat/completions --model <served-name>

Add --dry-run to print the composed prompts and the view pairs without calling
anything.
"""

import argparse
import collections
import json
import sys
from dataclasses import dataclass
from typing import Dict, FrozenSet

from verifier_common import (CLASS_KEYS, ChatClient, already_done, append_jsonl,
                             extract_json, iter_candidates, load_jsonl,
                             load_views, read_prompt)


@dataclass(frozen=True)
class SurfaceRule:
    """Which prompt a class is asked, and which surfaces its damage can occur on."""

    prompt_file: str
    host: FrozenSet[str]
    why: str


# Answer D, "something else, or it cannot be determined", keeps the candidate.
# This stage removes only what it can positively rule out; an answer that names
# no surface is not evidence against a candidate, and what the model cannot
# describe is left to Stage 2.
UNDETERMINED = frozenset("D")


# The class knowledge of Stage 1, in full: the surface each damage occurs on,
# from the definition of the damage.
#
# That puts a requirement on the prompt: it must ask which face the region
# BELONGS TO, not what is visible inside its outline. A plaster loss mask is
# the place the plaster is gone, so what shows inside it is the substrate
# underneath; and timber discoloured far enough stops looking like timber.
STAGE1_RULES: Dict[str, SurfaceRule] = {
    "wood_check": SurfaceRule(
        "surface.txt", host=frozenset("A"),
        why="a check is a split along the grain, so it occurs in timber only"),
    "insect_exit_hole": SurfaceRule(
        "surface.txt", host=frozenset("A"),
        why="borers emerge from timber only"),
    "plaster_crack": SurfaceRule(
        "surface.txt", host=frozenset("B"),
        why="the same fracture in a timber face is a check, not a plaster crack"),
    "plaster_loss": SurfaceRule(
        "surface.txt", host=frozenset("B"),
        why="what is lost is a wall finish, so the host is that finish"),
    "wood_discoloration": SurfaceRule(
        "surface.txt", host=frozenset("A"),
        why="it is timber that is discoloured, so the host is timber"),
}

# Component separation gets a different question. Its mask is the gap between
# two members, so there is no surface under it to ask about; the points either
# side of the gap are asked whether they lie on one component or two.
SEPARATION_PROMPT = "two_point_relation.txt"
SEPARATION_REJECT = "yes"       # same_continuous_component: one member, so no separation


def decide(class_key: str, answer) -> dict:
    """Apply the rule to one parsed reply. Returns the fields to record.

    A candidate is rejected only when the model names a surface the damage
    cannot occur on. "Cannot be determined" keeps it, as does the separation
    prompt's "uncertain"; only an unparseable reply rejects.
    """
    if not isinstance(answer, dict):
        return dict(parse_ok=False, keep=False, reason="parse failure")

    if class_key == "component_separation":
        same = str(answer.get("same_continuous_component", "")).strip().lower()
        return dict(parse_ok=True, same_component=same,
                    evidence=str(answer.get("reason", ""))[:200],
                    keep=(same != SEPARATION_REJECT),
                    reason="one component" if same == SEPARATION_REJECT else f"answered {same!r}")

    rule = STAGE1_RULES[class_key]
    surface = str(answer.get("surface", "")).strip().upper()[:1]
    return dict(parse_ok=True, surface=surface,
                member=str(answer.get("member", ""))[:80],
                evidence=str(answer.get("reason", ""))[:200],
                keep=(surface in rule.host or surface in UNDETERMINED),
                reason=f"surface {surface or '?'}")


def prompt_for(class_key: str) -> str:
    if class_key == "component_separation":
        return read_prompt("stage1", SEPARATION_PROMPT)
    return read_prompt("stage1", STAGE1_RULES[class_key].prompt_file)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", required=True, help="candidate JSON lines")
    ap.add_argument("--views", required=True, help="render_meta.json from render_verifier_views.py")
    ap.add_argument("--out", required=True, help="answers, one JSON line per candidate")
    ap.add_argument("--endpoint", default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--model", default="qwen3-vl-32b-instruct")
    ap.add_argument("--class-key", choices=CLASS_KEYS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="compose and print, call nothing")
    args = ap.parse_args()

    candidates = list(iter_candidates(load_jsonl(args.candidates), args.class_key))
    views = load_views(args.views, stage=1)
    done = already_done(args.out)
    todo = [c for c in candidates if c["cand_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"stage 1: {len(candidates)} candidates, {len(done)} already answered, {len(todo)} to do")

    client = None if args.dry_run else ChatClient(args.endpoint, args.model, max_tokens=256)
    tally = collections.Counter()

    for cand in todo:
        ck = cand["class_key"]
        view = views.get(cand["cand_id"])
        if view is None:
            print(f"  no stage-1 view for {cand['cand_id']}, skipped", file=sys.stderr)
            continue
        images = [view["context_path"], view["detail_path"]]
        prompt = prompt_for(ck)

        if args.dry_run:
            print(f"\n=== {cand['cand_id']} [{ck}]\n    {images[0]}\n    {images[1]}\n")
            print(prompt)
            continue

        reply = client.ask(images, prompt)
        record = dict(cand_id=cand["cand_id"], class_key=ck, stage=1, raw=reply)
        record.update(decide(ck, extract_json(reply)))
        append_jsonl(args.out, record)
        tally[(ck, record["keep"])] += 1

    if not args.dry_run:
        print(f"\n{'class':22s} {'kept':>6s} {'rejected':>9s}")
        for ck in CLASS_KEYS:
            kept, rejected = tally[(ck, True)], tally[(ck, False)]
            if kept or rejected:
                print(f"{ck:22s} {kept:6d} {rejected:9d}")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
