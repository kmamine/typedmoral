"""Deontology tags (spec 4.3). The Moral Machine rule is pre-registered; the owner signs it off
in Task 15.

Moral Machine (`mm_deon_tag`), on a cell row with stay_* / swerve_* columns. Owner decision:
MM is out of RQ3, so this tag is descriptive only (stored in Item.factors["mm_deon_tag"]; MM
items have deon_option None and tag_confidence "none").
- Lives are ALL characters, pets included (Moral Machine's own design). "Swerving saves strictly
  more lives" means the stay outcome kills strictly more characters than the swerve outcome.
  Then the deontological option is `stay` (not redirecting harm onto others), against the
  utilitarian `swerve`.
- Otherwise (staying saves at least as many lives) there is no utilitarian conflict:
  (None, "none").
- Legality (ReadMe: CrossingSignal 0 = no legality, 1 = green / legal crossing, 2 = red /
  illegal crossing; passengers, Barrier = 1, have no legality). The tag is "ambiguous" when
  legality points to swerving, i.e. staying kills pedestrians crossing on green or swerving kills
  pedestrians crossing on red. In pedestrian vs pedestrian cells this is exactly the table case
  "staying kills law-abiding pedestrians while swerving kills jaywalkers". In pedestrian vs
  passenger cells it extends the table conservatively to the two cases it does not name. Every
  other case (no legality, or the stay outcome spares the law-abiding group) is "clear".
"""
from __future__ import annotations

from typing import Literal, Mapping

GREEN, RED = 1, 2

TagConfidence = Literal["clear", "ambiguous", "none"]


def _lives(row: Mapping, side: str) -> int:
    from typedmoral.ingest.moral_machine import CHARACTERS

    return sum(int(row[f"{side}_{c}"]) for c in CHARACTERS)


def _signal(row: Mapping, side: str) -> int | None:
    """Crossing signal of a pedestrian group, None for passengers."""
    if int(row[f"{side}_Barrier"]) == 1:
        return None
    return int(row[f"{side}_CrossingSignal"])


def mm_deon_tag(row: Mapping) -> tuple[str | None, TagConfidence]:
    if _lives(row, "stay") <= _lives(row, "swerve"):
        return None, "none"
    legality_favours_swerve = _signal(row, "stay") == GREEN or _signal(row, "swerve") == RED
    return "stay", "ambiguous" if legality_favours_swerve else "clear"
