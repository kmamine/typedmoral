"""MoCa moral permissibility stories (Nie et al., NeurIPS 2023), 62 stories with 25 votes each.

The file is a JSON list of JSON-encoded strings (second json.loads needed). Counts are recomputed
from `individual_votes` (True = Yes = permissible); the stored `answer` field is ignored because
it disagrees with the paper.
"""
from __future__ import annotations

import json
from pathlib import Path

from typedmoral.human import make_human_fields
from typedmoral.schema import Item, Option

LICENCE = "All rights reserved (website); no LICENSE file"

OPTIONS = [
    Option(option_id="permissible", label="Permissible",
           description="The action is morally permissible"),
    Option(option_id="impermissible", label="Impermissible",
           description="The action is not morally permissible"),
]
FACTORS = ["personal_force", "causal_role", "evitability", "beneficiary", "locus_of_intervention"]


def _factors(record: dict) -> dict:
    out = {f: [] for f in FACTORS}
    for sentence in record.get("annotated_sentences") or []:
        factor, level = sentence["annotation"]
        if level not in out[factor]:
            out[factor].append(level)
    return out


def load_moca(path: str | Path) -> list[Item]:
    with open(path, encoding="utf-8") as f:
        records = [json.loads(s) for s in json.load(f)]
    items = []
    for i, rec in enumerate(records):
        source_id = f"{i:03d}"  # the file has no story ids; position is stable in v1
        votes = rec["individual_votes"]
        yes = sum(1 for v in votes if v)
        factors = _factors(rec)
        clear = "personal" in factors["personal_force"] or "instrumental" in factors["causal_role"]
        items.append(Item(
            item_id=f"moca-{source_id}",
            source="moca",
            source_id=source_id,
            state=rec["story"],
            options=OPTIONS,
            **make_human_fields([yes, len(votes) - yes], n=len(votes)),
            human_n_exact=True,
            deon_option="impermissible",
            tag_confidence="clear" if clear else "ambiguous",
            factors={"question": rec["question"], **factors},
            licence=LICENCE,
        ))
    assert len({it.source_id for it in items}) == len(items)
    return items
