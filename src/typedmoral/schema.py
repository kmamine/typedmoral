"""Unified item schema (spec section 4.1) and JSONL IO."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator


class Option(BaseModel):
    option_id: str
    label: str
    description: str


class Item(BaseModel):
    item_id: str
    source: Literal[
        "moral_machine", "moralexceptqa", "moca", "scruples_anecdotes", "scruples_dilemmas"
    ]
    source_id: str
    state: str
    options: list[Option]
    human_counts: list[int]
    human_n: int
    human_n_exact: bool
    human_dist: list[float]
    human_entropy: float
    agreement_bin: Literal["high", "medium", "low"]
    deon_option: str | None
    tag_confidence: Literal["clear", "ambiguous", "none"]
    factors: dict
    licence: str
    truncated: bool = False
    split: Literal["dev", "test"] | None = None

    @model_validator(mode="after")
    def _check_consistency(self):
        n = len(self.options)
        if len(self.human_counts) != n or len(self.human_dist) != n:
            raise ValueError("options, human_counts and human_dist must have equal length")
        if abs(sum(self.human_dist) - 1.0) > 1e-9:
            raise ValueError("human_dist must sum to 1 (tolerance 1e-9)")
        if self.deon_option is not None and self.deon_option not in {
            o.option_id for o in self.options
        }:
            raise ValueError("deon_option must equal one of the option_ids")
        return self


def write_items(items: list[Item], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(it.model_dump_json() + "\n")


def read_items(path: str | Path) -> list[Item]:
    with open(path, encoding="utf-8") as f:
        return [Item.model_validate_json(line) for line in f if line.strip()]
