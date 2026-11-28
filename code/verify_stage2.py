#!/usr/bin/env python3
"""Stage 2 -- evidence verification.

Asks what is at the marked place. Option 1 describes the damage; every other
option names something the class gets confused with -- a board seam mistaken
for a check, a material boundary for a crack, a pale fleck for an exit hole.
The candidate is kept only if the model picks option 1. "Cannot be told" and an
unparseable reply both reject.

Stage 1 does the opposite and keeps what it cannot determine. It sees a wide
crop and a coarse question, and recall it removes cannot be recovered later;
here the candidate is shown close up, has already survived a pass, and being
unable to name it is itself an answer.

Rejection drops the whole candidate mask. It cannot repair one, so false
positives that share a candidate with true pixels are out of reach.

    python code/verify_stage2.py --candidates cands.jsonl \
        --views renders/render_meta.json --stage1 stage1.jsonl \
        --out stage2.jsonl --endpoint <url> --model <served-name>
"""

import argparse
import collections
import sys
from dataclasses import dataclass
from typing import Dict

from render_verifier_views import STAGE2_VARIANT_BY_CLASS
from verifier_common import (CLASS_KEYS, ChatClient, already_done, append_jsonl,
                             compose_stage2_prompt, extract_json, iter_candidates,
                             load_jsonl, load_views)

KEEP_CHOICE = 1        # by convention option 1 is always the damage itself


@dataclass(frozen=True)
class EvidenceRule:
    """The whole rule for one class: how many options its prompt offers.

    The decision is the same for all six -- option 1 keeps, every other answer
    rejects, including the last one ("cannot be told") and a reply that cannot
    be parsed. So the only thing the table has to carry is the option count,
    and it carries that only to be checked against the prompt file at load
    time: if an edit adds or removes an option, the count no longer matches and
    the run stops instead of quietly rejecting a different answer.
    """

    n_options: int

    @property
    def undetermined_choice(self) -> int:
        """The last option, always "none of these, or it cannot be told"."""
        return self.n_options


STAGE2_RULES: Dict[str, EvidenceRule] = {
    "wood_check": EvidenceRule(4),
    "component_separation": EvidenceRule(5),
    "plaster_crack": EvidenceRule(5),
    "plaster_loss": EvidenceRule(4),
    "wood_discoloration": EvidenceRule(5),
    "insect_exit_hole": EvidenceRule(4),
}


def build_prompt(class_key: str) -> str:
    """Compose this class's prompt: the shared frame plus its own options."""
    return compose_stage2_prompt(class_key, STAGE2_RULES[class_key].n_options)


def decide(class_key: str, answer) -> dict:
    """Apply the rule to one parsed reply."""
    rule = STAGE2_RULES[class_key]
    if not isinstance(answer, dict):
        return dict(parse_ok=False, keep=False, reason="parse failure")

    try:
        choice = int(answer.get("choice"))
    except (TypeError, ValueError):
        return dict(parse_ok=False, keep=False, reason="no usable choice")
    out = dict(parse_ok=True, choice=choice,
               evidence=str(answer.get("reason", ""))[:200])

    if choice == KEEP_CHOICE:
        return dict(out, keep=True, reason="named the damage")
    if choice == rule.undetermined_choice:
        return dict(out, keep=False, reason="cannot tell")
    if 1 < choice < rule.n_options:
        return dict(out, keep=False, reason=f"named option {choice} instead")
    return dict(out, keep=False, reason=f"choice {choice} is not an option in this prompt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--views", required=True, help="render_meta.json from render_verifier_views.py")
    ap.add_argument("--stage1", help="stage 1 answers; only candidates it kept are asked")
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--model", default="qwen3-vl-32b-instruct")
    ap.add_argument("--class-key", choices=CLASS_KEYS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    candidates = list(iter_candidates(load_jsonl(args.candidates), args.class_key))
    if args.stage1:
        kept = {r["cand_id"] for r in load_jsonl(args.stage1) if r.get("keep")}
        before = len(candidates)
        candidates = [c for c in candidates if c["cand_id"] in kept]
        print(f"stage 1 kept {len(candidates)} of {before}; the rest are not asked again")

    views = load_views(args.views, stage=2)
    done = already_done(args.out)
    todo = [c for c in candidates if c["cand_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"stage 2: {len(candidates)} candidates, {len(done)} already answered, {len(todo)} to do")

    prompts = {ck: build_prompt(ck) for ck in CLASS_KEYS}
    client = None if args.dry_run else ChatClient(args.endpoint, args.model, max_tokens=256)
    tally = collections.Counter()

    for cand in todo:
        ck = cand["class_key"]
        view = views.get(cand["cand_id"])
        if view is None:
            print(f"  no stage-2 view for {cand['cand_id']}, skipped", file=sys.stderr)
            continue
        images = [view["context_path"], view["detail_path"]]

        if args.dry_run:
            print(f"\n=== {cand['cand_id']} [{ck}] render {STAGE2_VARIANT_BY_CLASS[ck]}"
                  f"\n    {images[0]}\n    {images[1]}\n")
            print(prompts[ck])
            continue

        reply = client.ask(images, prompts[ck])
        record = dict(cand_id=cand["cand_id"], class_key=ck, stage=2,
                      render=STAGE2_VARIANT_BY_CLASS[ck], raw=reply)
        record.update(decide(ck, extract_json(reply)))
        append_jsonl(args.out, record)
        tally[(ck, record["keep"])] += 1

    if not args.dry_run:
        print(f"\n{'class':22s} {'kept':>6s} {'rejected':>9s}")
        for ck in CLASS_KEYS:
            kept, rejected = tally[(ck, True)], tally[(ck, False)]
            if kept or rejected:
                print(f"{ck:22s} {kept:6d} {rejected:9d}")
        print(f"-> {args.out}\n"
              f"The prediction is the union of the candidates kept by BOTH stages; "
              f"pass both answer files to eval_masks.py.")


if __name__ == "__main__":
    main()
