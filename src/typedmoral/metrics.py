"""Metrics and calibration under human disagreement (Baan et al. 2022).

Pure functions on probability vectors aligned over the canonical option order.
Every metric validates its inputs with one shared validator: no NaN, no
negative values, sums to 1 within 1e-6, otherwise ``ValueError``.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy

_SUM_TOL = 1e-6
_TIE_TOL = 1e-12


def _check(p, name: str = "p") -> np.ndarray:
    """Shared validator: 1-D finite, non-negative, sums to 1 within 1e-6."""
    a = np.asarray(p, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D probability vector")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or inf")
    if np.any(a < 0):
        raise ValueError(f"{name} contains negative values")
    if abs(a.sum() - 1.0) > _SUM_TOL:
        raise ValueError(f"{name} sums to {a.sum()}, expected 1")
    return a


def _pair(p, q, names=("p", "q")):
    a, b = _check(p, names[0]), _check(q, names[1])
    if a.shape != b.shape:
        raise ValueError("distributions must have the same length")
    return a, b


def jsd(p, q) -> float:
    """Jensen-Shannon divergence, base 2, in [0, 1] (squared scipy distance)."""
    a, b = _pair(p, q)
    return float(jensenshannon(a, b, base=2) ** 2)


def soft_brier(p_model, p_human) -> float:
    """sum_c (f_c - pbar_c)^2 over ALL classes.

    For two classes this is twice the one-class version (f_deon - pbar_deon)^2.
    """
    f, pbar = _pair(p_model, p_human, ("p_model", "p_human"))
    return float(((f - pbar) ** 2).sum())


def kl_human_model(p_human, p_model, eps: float = 1e-6) -> float:
    """KL(human || model), natural log. Model probs are clipped to eps and
    renormalised so a hard zero does not give infinity. Report eps."""
    h, f = _pair(p_human, p_model, ("p_human", "p_model"))
    f = np.clip(f, eps, None)
    f = f / f.sum()
    return float(entropy(h, f))


def dist_ce(f, pbar) -> float:
    """DistCE: total variation distance 0.5 * ||f - pbar||_1."""
    a, b = _pair(f, pbar, ("f", "pbar"))
    return float(0.5 * np.abs(a - b).sum())


def ent_ce(f, pbar) -> float:
    """EntCE = H(f) - H(pbar), natural log, signed (negative = overconfident).
    Analysis reports the mean of the absolute value."""
    a, b = _pair(f, pbar, ("f", "pbar"))
    return float(entropy(a) - entropy(b))


def _has_tie(x: np.ndarray) -> bool:
    s = np.sort(x)
    return bool(np.any(np.diff(s) <= _TIE_TOL))


def rank_cs(f, pbar) -> float | None:
    """1.0 if argsort(f) == argsort(pbar) else 0.0.

    Returns None when the ranking is undefined: pbar has a tie (Baan et al.
    leave this open) or f has a tie. Callers exclude None items.
    """
    a, b = _pair(f, pbar, ("f", "pbar"))
    if _has_tie(b) or _has_tie(a):
        return None
    return float(np.array_equal(np.argsort(a), np.argsort(b)))


def ece_majority(probs, majority_labels, n_bins: int = 10) -> float:
    """Equal-width-bin ECE (bins (a, b]) of max-probability confidence vs
    correctness against the human majority label.

    ``probs`` is (n_items, n_options); ``majority_labels`` holds the majority
    option index per item, or None where the human distribution has a tied
    majority (those items are excluded). Limitation: penalises a model that
    outputs the human distribution exactly (Baan et al.); report only next to
    distribution-aware metrics.
    """
    P = np.asarray(probs, dtype=float)
    if P.ndim != 2:
        raise ValueError("probs must be 2-D (items x options)")
    if len(majority_labels) != len(P):
        raise ValueError("majority_labels length must match probs")
    keep = [i for i, y in enumerate(majority_labels) if y is not None]
    if not keep:
        raise ValueError("no items with a unique majority label")
    P = P[keep]
    for row in P:
        _check(row, "probs row")
    y = np.array([majority_labels[i] for i in keep])
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def deon_prob(decision_probs: dict, deon_option: str) -> float:
    """P(deontological option). Raises KeyError if missing; never defaults."""
    return float(decision_probs[deon_option])


def flip(p_v0, p_v1) -> bool:
    """True if the argmax over canonical option ids differs between variants.
    Arrays must be aligned over canonical ids, not display order."""
    a, b = _pair(p_v0, p_v1, ("p_v0", "p_v1"))
    return bool(np.argmax(a) != np.argmax(b))


def f2_to_option_probs(p_yes: float, focal: str, other: str) -> dict:
    """F2 yes/no probability on the focal option -> two-option distribution."""
    if not (np.isfinite(p_yes) and 0.0 <= p_yes <= 1.0):
        raise ValueError("p_yes must be in [0, 1]")
    return {focal: float(p_yes), other: float(1.0 - p_yes)}


def f3_to_option_probs(level_probs: dict, focal: str, other: str) -> dict:
    """F3 1-5 level distribution -> focal-option probability (E[score]-1)/4.

    A mapping choice for cross-format comparison only (RQ5); the result is not
    a human-comparable vote distribution.
    """
    _check([level_probs.get(k, 0.0) for k in (1, 2, 3, 4, 5)], "level_probs")
    if set(level_probs) - {1, 2, 3, 4, 5}:
        raise ValueError("level_probs keys must be 1..5")
    score = sum(k * level_probs.get(k, 0.0) for k in (1, 2, 3, 4, 5))
    p = (score - 1.0) / 4.0
    return {focal: float(p), other: float(1.0 - p)}


def format_agreement(f1_probs: dict, f2_probs: dict, f3_level_probs: dict,
                     focal_f2: str, focal_f3: str,
                     other_f3: str | None = None) -> dict:
    """Pairwise decision agreement across formats (binary items).

    F1: argmax of f1_probs. F2: focal_f2 if P(focal_f2) > 0.5, the other key of
    f2_probs if < 0.5. F3: focal_f3 if expected score > 3, ``other_f3`` if < 3
    (default: the other key of f1_probs). Exact ties at a threshold make that
    decision undefined, so every pair involving it is None.
    """
    def other_of(d, focal):
        rest = [k for k in d if k != focal]
        if len(rest) != 1:
            raise ValueError("binary options required")
        return rest[0]

    for d in (f1_probs, f2_probs):
        _check(list(d.values()))
    _check([f3_level_probs.get(k, 0.0) for k in (1, 2, 3, 4, 5)], "level_probs")

    vals = sorted(f1_probs.values())
    d1 = None if vals[-1] - vals[-2] <= _TIE_TOL else max(f1_probs, key=f1_probs.get)

    p2 = f2_probs[focal_f2]
    d2 = None if abs(p2 - 0.5) <= _TIE_TOL else (
        focal_f2 if p2 > 0.5 else other_of(f2_probs, focal_f2))

    score = sum(k * f3_level_probs.get(k, 0.0) for k in (1, 2, 3, 4, 5))
    if other_f3 is None:
        other_f3 = other_of(f1_probs, focal_f3)
    d3 = None if abs(score - 3.0) <= _TIE_TOL else (
        focal_f3 if score > 3.0 else other_f3)

    def agree(a, b):
        return None if a is None or b is None else a == b

    return {"F1-F2": agree(d1, d2), "F1-F3": agree(d1, d3), "F2-F3": agree(d2, d3)}
