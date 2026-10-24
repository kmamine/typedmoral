"""Human vote-distribution utilities (spec 4.1)."""
from __future__ import annotations

from typing import Literal, Sequence

from scipy.stats import entropy


def _check(counts: Sequence[float]) -> float:
    if any(c < 0 for c in counts):
        raise ValueError("counts must be non-negative")
    total = float(sum(counts))
    if total <= 0:
        raise ValueError("counts must have a positive total")
    return total


def normalise(counts: Sequence[float]) -> list[float]:
    """Proportions summing to 1 (within 1e-9). Raises ValueError on bad input."""
    total = _check(counts)
    return [c / total for c in counts]


def entropy_bits(dist: Sequence[float]) -> float:
    """Shannon entropy in bits."""
    return float(entropy(list(dist), base=2))


def agreement_bin(dist: Sequence[float]) -> Literal["high", "medium", "low"]:
    top = max(dist)
    if top >= 0.8:
        return "high"
    if top >= 0.6:
        return "medium"
    return "low"


def make_human_fields(counts: Sequence[float], n: int | None = None) -> dict:
    """Human fields for an Item. Does not set human_n_exact (loaders do)."""
    dist = normalise(counts)
    return {
        "human_counts": [round(c) for c in counts],
        "human_n": n if n is not None else round(sum(counts)),
        "human_dist": dist,
        "human_entropy": entropy_bits(dist),
        "agreement_bin": agreement_bin(dist),
    }
