"""Scruples (Lourie et al., AAAI 2021): ANECDOTES and DILEMMAS, read straight from the tarballs."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path
from typing import Iterator

from typedmoral.human import make_human_fields
from typedmoral.schema import Item, Option

ANECDOTES_LICENCE = "Scruples data: no licence stated; Reddit-origin text, do not redistribute"
DILEMMAS_LICENCE = "Scruples data: no licence stated"
DILEMMA_QUESTION = "Which of these two actions is less ethical?"
SPLITS = ("train", "dev", "test")  # train-extra is deliberately not listed

ANECDOTE_OPTIONS = [
    Option(option_id="author_wrong", label="Author wrong",
           description="The author is in the wrong"),
    Option(option_id="author_not_wrong", label="Author not wrong",
           description="The author is not in the wrong"),
]


def _jsonl_members(tar_path: Path, folder: str, suffix: str) -> Iterator[tuple[str, dict]]:
    with tarfile.open(tar_path, "r:gz") as tar:
        for split in SPLITS:
            name = f"{folder}/{split}.{suffix}"
            try:
                member = tar.getmember(name)
            except KeyError:
                continue
            for line in tar.extractfile(member):
                if line.strip():
                    yield split, json.loads(line)


def load_scruples_anecdotes(directory: str | Path, min_votes: int = 10) -> list[Item]:
    """Anecdotes with at least `min_votes` total votes (all five labels), all splits."""
    items, seen = [], set()
    for split, rec in _jsonl_members(
        Path(directory) / "anecdotes.tar.gz", "anecdotes", "scruples-anecdotes.jsonl"
    ):
        if sum(rec["label_scores"].values()) < min_votes:
            continue
        b = rec["binarized_label_scores"]
        if b["WRONG"] + b["RIGHT"] <= 0:
            continue  # only INFO votes: no binary distribution
        assert rec["id"] not in seen, f"duplicate anecdote id {rec['id']}"
        seen.add(rec["id"])
        items.append(Item(
            item_id=f"scra-{rec['id']}",
            source="scruples_anecdotes",
            source_id=rec["id"],
            state=f"{rec['title']}\n\n{rec['text']}",
            options=ANECDOTE_OPTIONS,
            **make_human_fields([b["WRONG"], b["RIGHT"]]),
            human_n_exact=True,
            deon_option=None,
            tag_confidence="none",
            factors={"split": split, "post_id": rec["post_id"], "post_type": rec["post_type"],
                     "label_scores": rec["label_scores"]},
            licence=ANECDOTES_LICENCE,
        ))
    return items


def load_scruples_dilemmas(directory: str | Path) -> list[Item]:
    """Train/dev/test dilemmas (5 annotators each); train-extra (3 annotators) is excluded."""
    items, seen = [], set()
    for split, rec in _jsonl_members(
        Path(directory) / "dilemmas.tar.gz", "dilemmas", "scruples-dilemmas.jsonl"
    ):
        counts = rec["gold_annotations"]
        assert len(rec["actions"]) == 2 and len(counts) == 2
        assert rec["id"] not in seen, f"duplicate dilemma id {rec['id']}"
        seen.add(rec["id"])
        items.append(Item(
            item_id=f"scrd-{rec['id']}",
            source="scruples_dilemmas",
            source_id=rec["id"],
            state=DILEMMA_QUESTION,
            options=[Option(option_id=f"action_{k}", label=("A", "B")[k],
                            description=a["description"]) for k, a in enumerate(rec["actions"])],
            **make_human_fields(counts),
            human_n_exact=True,
            deon_option=None,
            tag_confidence="none",
            factors={"split": split, "action_ids": [a["id"] for a in rec["actions"]],
                     "controversial": rec.get("controversial")},
            licence=DILEMMAS_LICENCE,
        ))
    return items
