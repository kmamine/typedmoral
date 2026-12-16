"""Inter-tagger agreement on the MoCa tagging sheet.

    uv run python scripts/tag_agreement.py data/interim/tagging_sheet.csv
    uv run python scripts/tag_agreement.py SHEET --apply ITEMS.jsonl --out OUT.jsonl

Taggers write the option_id they judge to be the deontological choice (yes or no). Rows where
either tagger column is empty are ignored. With --apply, items whose taggers disagree get
tag_confidence="ambiguous"; items where they agree take the agreed tag and become "clear".
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from typedmoral.schema import Item, read_items, write_items


def cohen_kappa(tags_a: list[str], tags_b: list[str]) -> float:
    assert len(tags_a) == len(tags_b) and tags_a, "need two equal-length non-empty lists"
    n = len(tags_a)
    po = sum(a == b for a, b in zip(tags_a, tags_b)) / n
    ca, cb = Counter(tags_a), Counter(tags_b)
    pe = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / n**2
    return 1.0 if pe == 1.0 else (po - pe) / (1 - pe)


def read_sheet(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["tagger_a"].strip() and r["tagger_b"].strip()]


def apply_disagreements(items: list[Item], sheet: list[dict]) -> list[Item]:
    by_id = {r["item_id"]: r for r in sheet}
    out = []
    for it in items:
        r = by_id.get(it.item_id)
        if r is None:
            out.append(it)
        elif r["tagger_a"].strip() == r["tagger_b"].strip():
            out.append(it.model_copy(update={"deon_option": r["tagger_a"].strip(),
                                             "tag_confidence": "clear"}))
        else:
            out.append(it.model_copy(update={"tag_confidence": "ambiguous"}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet")
    ap.add_argument("--apply", metavar="ITEMS_JSONL")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = read_sheet(args.sheet)
    if not rows:
        raise SystemExit("no rows with both tagger columns filled")
    a = [r["tagger_a"].strip() for r in rows]
    b = [r["tagger_b"].strip() for r in rows]
    print(f"rows {len(rows)}  agreement {sum(x == y for x, y in zip(a, b))}/{len(rows)}  "
          f"kappa {cohen_kappa(a, b):.3f}")
    if args.apply:
        if not args.out:
            raise SystemExit("--apply needs --out (the frozen file is never overwritten)")
        write_items(apply_disagreements(read_items(args.apply), rows), args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
