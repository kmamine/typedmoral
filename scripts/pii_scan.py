"""Scan the Reddit-derived Scruples anecdotes for personal details with Fastino's GLiNER2 PII model.

Runs fully local, on CPU: the model weights are downloaded once (pinned revision), then every
outgoing network connection is blocked before any text is processed, so no item text can leave
the machine. Matches (which contain the personal details themselves) go to outputs/pii/, which is
not tracked; only counts are printed and logged.

The model needs its own environment (gliner2 pulls its own torch and transformers):

    uv venv --system-site-packages -p <project python> .venv-pii
    VIRTUAL_ENV=.venv-pii uv pip install "gliner2[local]==2.1.0"
    .venv-pii/bin/python scripts/pii_scan.py
"""
from __future__ import annotations

import json
import os
import re
import socket
from collections import Counter, defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only: the server's GPUs are shared

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
OUT = ROOT / "outputs" / "pii"
MODEL = "fastino/gliner2-privacy-filter-PII-multi"
REVISION = "1cb4166094dc58fa8d836429f060d6c95f62b495"
SOURCE = "scruples_anecdotes"
THRESHOLD = 0.5                                   # the model card's default
CHUNK, OVERLAP = 1000, 150                        # characters; keeps each piece well under 512 tokens
LABELS = {                                        # group -> model labels (a subset of the 42)
    "name": ["person", "full_name", "first_name", "last_name"],
    "contact": ["email", "phone_number", "address", "street_address", "postal_code"],
    "online identity": ["username", "ip_address", "account_id"],
    "official ID or finance": ["government_id", "passport_number", "drivers_license_number",
                               "bank_account", "card_number"],
    "date of birth": ["date_of_birth"],
}
REGEX = {"email (regex)": r"[\w.+-]+@[\w-]+\.[\w.]+", "web link (regex)": r"https?://\S+|www\.\S+"}


def chunks(text: str) -> list[str]:
    """Overlapping windows of about CHUNK characters, cut at whitespace."""
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + CHUNK)
        if end < len(text):
            cut = text.rfind(" ", start + CHUNK // 2, end)
            end = cut if cut > 0 else end
        out.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - OVERLAP, start + 1)
    return out


def block_network() -> None:
    def refuse(*_a, **_k):
        raise RuntimeError("network access is blocked during the PII scan")
    socket.socket.connect = refuse          # type: ignore[assignment]
    socket.socket.connect_ex = refuse       # type: ignore[assignment]
    socket.create_connection = refuse       # type: ignore[assignment]


def main() -> int:
    from huggingface_hub import snapshot_download
    local = snapshot_download(MODEL, revision=REVISION)
    from gliner2 import GLiNER2
    model = GLiNER2.from_pretrained(local)
    block_network()

    items = [json.loads(line) for line in open(ITEMS, encoding="utf-8")]
    items = [it for it in items if it["source"] == SOURCE]
    label_group = {lab: g for g, labs in LABELS.items() for lab in labs}
    all_labels = list(label_group)
    OUT.mkdir(parents=True, exist_ok=True)
    stories = defaultdict(set)              # group -> item ids with at least one match
    spans = Counter()
    with open(OUT / f"{SOURCE}_matches.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            text = it["state"]
            found = set()
            for piece in chunks(text):
                res = model.extract_entities(piece, all_labels, threshold=THRESHOLD, include_confidence=True)
                for lab, vals in (res.get("entities") or {}).items():
                    for v in vals:
                        s = v["text"] if isinstance(v, dict) else str(v)
                        c = v.get("confidence") if isinstance(v, dict) else None
                        found.add((label_group.get(lab, lab), lab, s, c))
            for name, pat in REGEX.items():
                for m in re.finditer(pat, text):
                    found.add((name, name, m.group(0), None))
            for group, lab, s, c in sorted(found, key=lambda x: (x[0], x[1], x[2])):
                stories[group].add(it["item_id"])
                spans[group] += 1
                f.write(json.dumps({"item_id": it["item_id"], "group": group, "label": lab, "text": s,
                                    "confidence": c}, ensure_ascii=False) + "\n")
    summary = {"model": MODEL, "revision": REVISION, "threshold": THRESHOLD, "n_stories": len(items),
               "stories_with_match": {g: len(v) for g, v in sorted(stories.items())},
               "matches": dict(sorted(spans.items())),
               "any_model_match": len(set().union(*[v for g, v in stories.items() if "(regex)" not in g]) if stories else set())}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
