#!/usr/bin/env python3
"""Shared machinery for the two verifier stages.

Holds what both stages need and neither stage is about: reading candidates,
composing a prompt from the files in `prompts/`, talking to an
OpenAI-compatible chat endpoint, and getting a JSON object back out of a reply
that may not be pure JSON. The per-stage scripts hold the rule tables.

A *candidate* is one predicted instance, as JSON lines:

    {"cand_id": "pc_0007_03", "class_key": "plaster_crack",
     "file_name": "pc_test_img002.jpg", "score": 0.83,
     "rle": {"size": [1792, 3410], "counts": "..."}}

`cand_id` is `{class tag}_{image_id:04d}_{instance:02d}` and is the join key
across the whole pipeline: rendering writes views for it, each stage writes one
answer line for it, and evaluation looks up its mask by it.
"""

import base64
import json
import os
import re
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

CLASS_KEYS = (
    "wood_check",
    "component_separation",
    "plaster_crack",
    "plaster_loss",
    "wood_discoloration",
    "insect_exit_hole",
)

PROMPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")

# --- JSON lines ---


def load_jsonl(path: str) -> List[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_jsonl(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def already_done(path: str, key: str = "cand_id") -> set:
    """Keys already written, so an interrupted run resumes instead of restarting."""
    done = set()
    if os.path.exists(path):
        for rec in load_jsonl(path):
            if key in rec:
                done.add(rec[key])
    return done


# --- prompts ---


def read_prompt(*parts: str) -> str:
    """Read a prompt file, dropping comment lines and the trailing newline."""
    path = os.path.join(PROMPT_DIR, *parts)
    with open(path, encoding="utf-8") as fh:
        lines = [ln for ln in fh.read().split("\n") if not ln.startswith("#")]
    return "\n".join(lines).strip("\n")


def parse_sections(text: str) -> Dict[str, str]:
    """Split a `[section]`-delimited class file into its blocks."""
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for line in text.split("\n"):
        header = re.fullmatch(r"\[(\w+)\]\s*", line)
        if header:
            current = header.group(1)
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return {k: "\n".join(v).strip("\n") for k, v in sections.items()}


def option_numbers(options: str) -> List[int]:
    """Leading numbers of the option lines, in order."""
    return [int(m.group(1)) for m in re.finditer(r"^(\d+)\s{2}", options, re.M)]


def compose_stage2_prompt(class_key: str, n_options: int) -> str:
    """Fill the shared Stage 2 frame with one class's slots.

    The frame carries everything that does not vary: how the candidate is
    marked, when to abstain, the question, and the reply format. A class file
    supplies its numbered options, and optionally a `[criterion]` block saying
    what to judge on and what to ignore.

    Substitution is done with `str.replace` rather than `str.format` because
    the frame ends with a literal JSON object; `format` would demand that every
    brace in the prompt be escaped, which makes the prompt files unreadable for
    the sake of the loader.

    `n_options` is not written into the text -- the frame says "the final
    option" -- but it is checked against it. The rule table counts the options
    so that it knows which answer is "cannot tell"; if editing a prompt adds or
    removes one, that number starts pointing at a different answer. Checking
    here turns the drift into an error at load time.
    """
    frame = read_prompt("stage2", "_frame.txt")
    parts = parse_sections(read_prompt("stage2", f"{class_key}.txt"))

    numbers = option_numbers(parts["options"])
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError(f"{class_key}: options must be numbered 1..n, got {numbers}")
    if n_options != len(numbers):
        raise ValueError(
            f"{class_key}: the rule expects {n_options} options, the prompt offers "
            f"{len(numbers)} -- prompt and rule have drifted apart"
        )

    criterion = parts.get("criterion", "").strip()
    text = (frame
            .replace("{criterion}", criterion + "\n\n" if criterion else "")
            .replace("{options}", parts["options"].strip()))
    if "{" in text.split("Return JSON only")[0]:
        raise ValueError(f"{class_key}: unfilled slot in the composed prompt")
    return text


def read_definitions() -> Dict[str, Tuple[str, str]]:
    """`class_key -> (name used in the prompt, definition)` from prompts/ablation."""
    out = {}
    for line in read_prompt("ablation", "_definitions.txt").split("\n"):
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 3 and parts[0]:
            out[parts[0]] = (parts[1], parts[2])
    return out


def fill(template: str, **slots) -> str:
    """Substitute `{slot}` names and tidy the blank lines an empty slot leaves.

    `str.replace`, not `str.format`: these prompts end in a literal JSON object,
    and `format` would require escaping every brace in them.
    """
    for key, value in slots.items():
        template = template.replace("{" + key + "}", str(value))
    return re.sub(r"\n{3,}", "\n\n", template).strip("\n") + "\n"


# --- model ---


def image_data_url(path: str) -> str:
    ext = os.path.splitext(path)[1].lstrip(".").lower() or "png"
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    with open(path, "rb") as fh:
        return f"data:image/{mime};base64," + base64.b64encode(fh.read()).decode()


class ChatClient:
    """Minimal OpenAI-compatible chat client.

    The request is the standard `/v1/chat/completions` shape with two images and
    a text block, so any endpoint speaking it will do. `temperature=0`: the
    verifier is a decision procedure, and one that changes between runs cannot
    be evaluated.
    """

    def __init__(self, endpoint: str, model: str, max_tokens: int = 300,
                 timeout: int = 900, retries: int = 3, retry_wait: int = 60):
        self.endpoint = endpoint
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.retry_wait = retry_wait

    def ask(self, image_paths: Sequence[str], text: str) -> str:
        import requests   # imported here so --dry-run needs no HTTP stack

        content = [{"type": "image_url",
                    "image_url": {"url": image_data_url(p), "detail": "high"}}
                   for p in image_paths]
        content.append({"type": "text", "text": text})
        payload = dict(model=self.model, messages=[{"role": "user", "content": content}],
                       max_tokens=self.max_tokens, temperature=0)

        last = None
        for attempt in range(self.retries):
            try:
                r = requests.post(self.endpoint, json=payload, timeout=self.timeout)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception as exc:                     # noqa: BLE001 - reported, not swallowed
                last = exc
                if attempt < self.retries - 1:
                    time.sleep(self.retry_wait)
        raise RuntimeError(f"endpoint failed after {self.retries} attempts: {last}")


def extract_json(text: str) -> Optional[dict]:
    """Pull the JSON object out of a reply, tolerating what models put around it.

    Handles prose either side of the object and a trailing comma before a
    closing brace. Nothing else is repaired: an unparseable reply is a
    rejection, not a guess, since any default would silently keep candidates.
    """
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    for candidate in (match.group(0), re.sub(r",\s*([}\]])", r"\1", match.group(0))):
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def as_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# --- views ---


def load_views(meta_path: str, stage: int) -> Dict[str, dict]:
    """`cand_id -> view record` from a `render_meta.json` written by the renderer."""
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    return {rec["cand_id"]: rec for rec in meta if rec.get("stage") == stage}


def iter_candidates(candidates: Iterable[dict], class_key: Optional[str] = None):
    for cand in candidates:
        if class_key and cand["class_key"] != class_key:
            continue
        yield cand
