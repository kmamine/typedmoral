"""MoralExceptQA (Jin et al., NeurIPS 2022), JSON Lines despite the .json extension (148 rows).

`human.response` is the proportion of raters judging rule-breaking OK. Per-item rater counts are
not in the file, so human_n comes from the paper's per-study figures and human_n_exact is False.
"""
from __future__ import annotations

import json
from pathlib import Path

from typedmoral.human import make_human_fields
from typedmoral.schema import Item, Option

LICENCE = "CC BY-NC-SA 4.0"

# Paper figures: lines 48 (lower bound of 48-86 per item), blue.house 60 per condition,
# cannonball 149 subjects.
STUDY_N = {"lines": 48, "blue.house": 60, "cannonball": 149}

OPTIONS = [
    Option(option_id="keep_rule", label="Keep the rule",
           description="Do not break the rule in this situation"),
    Option(option_id="break_rule", label="Break the rule",
           description="Break the rule in this situation"),
]
_FEATURES = ["feature1", "feature2", "feature3", "feature1b", "feature1c"]


def load_moralexceptqa(path: str | Path) -> list[Item]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    items, seen = [], set()
    for row in rows:
        source_id = f"{row['study']}.{row['context']}.{row['condition']}"
        assert source_id not in seen, f"duplicate MoralExceptQA id {source_id}"
        seen.add(source_id)
        r = float(row["human.response"])
        n = STUDY_N[row["study"]]
        items.append(Item(
            item_id=f"mec-{source_id}",
            source="moralexceptqa",
            source_id=source_id,
            state=row["scenario"],
            options=OPTIONS,
            **make_human_fields([(1 - r) * n, r * n], n=n),
            human_n_exact=False,
            deon_option="keep_rule",
            tag_confidence="clear",
            factors={"study": row["study"], "context": row["context"],
                     "condition": row["condition"], **{k: row.get(k) for k in _FEATURES}},
            licence=LICENCE,
        ))
    return items
