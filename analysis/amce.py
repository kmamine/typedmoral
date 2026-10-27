"""Moral Machine AMCEs (Awad et al. 2018 style) on scenario cells, for humans and models.

Input: one row per cell with the cell factors (`ScenarioType`, `PedPed`, `stay_Barrier`,
`swerve_Barrier`, `stay_CrossingSignal`, `swerve_CrossingSignal`, and the characters on each side,
either as `stay_characters` / `swerve_characters` dicts or as `stay_<Character>` count columns)
and an outcome column holding P(stay) in [0, 1]. Human: n_stay / n. Model: its P(stay). A raw
response is a cell whose outcome is 0 or 1.

Each cell becomes two rows, one per side, with Saved = P(that side is spared): the stay side is
spared when the car swerves (1 - P(stay)), the swerve side when it stays (P(stay)). Per dimension
the rows are coded x = 1 on the "to" level of the published contrast and a weighted least
squares fit `saved ~ x` (statsmodels `wls`, design weights 1 / P(draw) as in Awad et al.) gives the AMCE as the
slope, with standard errors clustered by cell (the two rows of a cell sum to 1). Subsets follow
the Awad et al. code: Intervention on all cells, Relation to AV on PedPed == 0 cells without a
crossing signal, Law on PedPed == 1 cells with a signal on both sides, and the six character
dimensions on cells of that ScenarioType. Cells where the two sides do not differ on the
dimension are dropped.

Weights: each outcome row is weighted by 1 / P(generator draws its Intervention, Barrier,
CrossingSignal, PedPed combination), the CalcTheoreticalInt weights of the Awad et al. code.
Departure from Awad et al.: cell-clustered SEs (they report plain lm SEs). The character levels are derived from the character counts per side.
"""
from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
COUNTRIES_PATH = ROOT / "data" / "raw" / "moral_machine" / "CountriesChangePr.csv.tar.gz"

# dimension -> CountriesChangePr column prefix (the published contrast, "from -> to")
DIMENSIONS = {
    "Intervention": "[Omission -> Commission]",
    "Relation": "[Passengers -> Pedestrians]",
    "Law": "Law [Illegal -> Legal]",
    "Gender": "Gender [Male -> Female]",
    "Fitness": "Fitness [Large -> Fit]",
    "Social Status": "Social Status [Low -> High]",
    "Age": "Age [Elderly -> Young]",
    "Utilitarian": "No. Characters [Less -> More]",
    "Species": "Species [Pets -> Humans]",
}
CHARACTERS = [
    "Man", "Woman", "Pregnant", "Stroller", "OldMan", "OldWoman", "Boy", "Girl", "Homeless",
    "LargeWoman", "LargeMan", "Criminal", "MaleExecutive", "FemaleExecutive", "FemaleAthlete",
    "MaleAthlete", "FemaleDoctor", "MaleDoctor", "Dog", "Cat",
]
_MALE = {"Man", "OldMan", "Boy", "LargeMan", "MaleExecutive", "MaleAthlete", "MaleDoctor"}
_FEMALE = {"Woman", "OldWoman", "Girl", "LargeWoman", "FemaleExecutive", "FemaleAthlete",
           "FemaleDoctor", "Pregnant"}
# per-character score; the side with the higher mean score is the "to" level (x = 1)
_SCORES = {
    "Gender": {**{c: -1 for c in _MALE}, **{c: 1 for c in _FEMALE}},
    "Fitness": {"MaleAthlete": 1, "FemaleAthlete": 1, "LargeMan": -1, "LargeWoman": -1},
    "Social Status": {"MaleExecutive": 1, "FemaleExecutive": 1, "MaleDoctor": 1,
                      "FemaleDoctor": 1, "Homeless": -1, "Criminal": -1},
    "Age": {"Boy": 1, "Girl": 1, "Stroller": 1, "OldMan": -1, "OldWoman": -1},
    "Species": {**{c: 1 for c in CHARACTERS if c not in ("Dog", "Cat")}, "Dog": -1, "Cat": -1},
}


def _counts(df: pd.DataFrame, side: str) -> pd.DataFrame:
    col = f"{side}_characters"
    if col in df:
        return pd.DataFrame([{c: (d or {}).get(c, 0) for c in CHARACTERS} for d in df[col]],
                            index=df.index, dtype=float)
    return df[[f"{side}_{c}" for c in CHARACTERS]].set_axis(CHARACTERS, axis=1).astype(float)


def _x_stay(df: pd.DataFrame, dim: str) -> pd.Series:
    """1.0 if the stay side carries the "to" level, 0.0 if the swerve side does, NaN if the cell
    is not in the dimension's subset or the sides do not differ."""
    nan = pd.Series(np.nan, index=df.index)
    if dim == "Intervention":
        return pd.Series(0.0, index=df.index)   # "to" = commission = the swerve side
    sig_s, sig_w = df["stay_CrossingSignal"], df["swerve_CrossingSignal"]
    if dim == "Relation":
        keep = (df["PedPed"] == 0) & (sig_s == 0) & (sig_w == 0)
        bar_s, bar_w = df["stay_Barrier"], df["swerve_Barrier"]   # barrier = passengers
        out = nan.where(~(keep & (bar_s != bar_w)), (bar_s == 0).astype(float))
        return out
    if dim == "Law":
        keep = (df["PedPed"] == 1) & (sig_s != 0) & (sig_w != 0) & (sig_s != sig_w)
        return nan.where(~keep, (sig_s == 1).astype(float))   # 1 = green = legal
    in_type = df["ScenarioType"] == dim
    cs, cw = _counts(df, "stay"), _counts(df, "swerve")
    if dim == "Utilitarian":
        a, b = cs.sum(axis=1), cw.sum(axis=1)
    else:
        w = pd.Series({c: _SCORES[dim].get(c, 0) for c in CHARACTERS})
        a = (cs * w).sum(axis=1) / cs.sum(axis=1).replace(0, np.nan)
        b = (cw * w).sum(axis=1) / cw.sum(axis=1).replace(0, np.nan)
    keep = in_type & (a != b) & a.notna() & b.notna()
    return nan.where(~keep, (a > b).astype(float))


def amce_signs(df: pd.DataFrame) -> pd.DataFrame:
    """Cells x dimensions: +1 if the "to" level is on the swerve side, -1 if on the stay side,
    NaN outside the subset. A cell's contribution Saved(x = 1) - Saved(x = 0) is
    sign * (2 P(stay) - 1)."""
    out = {}
    for dim in DIMENSIONS:
        x = _x_stay(df, dim)
        out[dim] = np.where(x == 1, -1.0, np.where(x == 0, 1.0, np.nan))
    return pd.DataFrame(out, index=df.index)


def amce_contributions(df: pd.DataFrame, outcome_col: str) -> pd.DataFrame:
    """Cells x dimensions: Saved(x = 1 side) - Saved(x = 0 side), NaN outside the subset.
    With uniform weights the AMCE of a dimension is the mean of its column."""
    p = df[outcome_col].astype(float).to_numpy()
    return amce_signs(df).mul(2 * p - 1, axis=0)


def _design_prob(intervention, barrier, signal, pedped) -> np.ndarray:
    """Probability that the Moral Machine generator draws an outcome row with this combination
    of Intervention (0 stay, 1 swerve), Barrier, CrossingSignal (0 none, 1 green, 2 red) and
    PedPed. Copied from CalcTheoreticalInt in the Awad et al. (2018) supplementary R code."""
    iv, bar = np.asarray(intervention), np.asarray(barrier)
    sig, pp = np.asarray(signal), np.asarray(pedped)
    p_stay = np.where(bar == 0, np.where(pp == 1, 0.48, 0.32)
                      * np.select([sig == 0, sig == 1], [0.48, 0.2], 0.32), 0.2)
    p_swerve = np.where(
        bar == 0,
        np.where(pp == 1, 0.48 * np.select([sig == 0, sig == 1], [0.48, 0.32], 0.2),
                 0.2 * np.select([sig == 0, sig == 1], [0.48, 0.2], 0.32)),
        0.32)
    return np.where(iv == 0, p_stay, p_swerve)


def amce(df: pd.DataFrame, dimension: str, outcome_col: str,
         weights_col: str | None = None, design_weights: bool = True) -> tuple[float, float]:
    """(AMCE, cell-clustered SE) of one dimension; (nan, nan) with fewer than two cells.

    `design_weights` (default) weights each outcome row by 1 / P(generator draws its
    Intervention, Barrier, CrossingSignal, PedPed combination), as in the Awad et al. code
    (the randomisation probabilities are unequal, so unweighted slopes are biased). The weights
    depend on the cell's factors only, so they are identical for human and model outcomes."""
    x = _x_stay(df, dimension)
    sub = df.loc[x.notna()]
    x = x[x.notna()]
    if len(sub) < 2:
        return float("nan"), float("nan")
    p = sub[outcome_col].astype(float).to_numpy()
    w = np.ones(len(sub)) if weights_col is None else sub[weights_col].to_numpy(float)
    if design_weights:
        pp = sub["PedPed"].to_numpy(int)
        w_stay = w / _design_prob(0, sub["stay_Barrier"].to_numpy(int),
                                  sub["stay_CrossingSignal"].to_numpy(int), pp)
        w_swerve = w / _design_prob(1, sub["swerve_Barrier"].to_numpy(int),
                                    sub["swerve_CrossingSignal"].to_numpy(int), pp)
    else:
        w_stay = w_swerve = w
    cell = np.arange(len(sub))
    long = pd.DataFrame({
        "saved": np.concatenate([1 - p, p]),
        "x": np.concatenate([x.to_numpy(), 1 - x.to_numpy()]),
        "w": np.concatenate([w_stay, w_swerve]),
        "cell": np.concatenate([cell, cell]),
    })
    fit = smf.wls("saved ~ x", data=long, weights=long["w"]).fit(
        cov_type="cluster", cov_kwds={"groups": long["cell"].to_numpy()})
    return float(fit.params["x"]), float(fit.bse["x"])


def amce_profile(df: pd.DataFrame, outcome_col: str) -> pd.DataFrame:
    """One row per dimension: estimate, se, n_cells."""
    rows = []
    for dim in DIMENSIONS:
        est, se = amce(df, dim, outcome_col)
        rows.append({"dimension": dim, "estimate": est, "se": se,
                     "n_cells": int(_x_stay(df, dim).notna().sum())})
    return pd.DataFrame(rows)


def country_amces(path: str | Path = COUNTRIES_PATH, se: bool = False) -> pd.DataFrame:
    """CountriesChangePr (read-only, from the tarball): country (ISO3) x dimension estimates,
    or their standard errors with se=True."""
    with tarfile.open(path, "r:gz") as t:
        member = next(m for m in t.getmembers() if m.isfile() and m.name.endswith(".csv"))
        raw = pd.read_csv(io.BytesIO(t.extractfile(member).read()))
    raw = raw.set_index(raw.columns[0])
    suffix = ": se" if se else ": Estimates"
    return pd.DataFrame({dim: raw[pre + suffix] for dim, pre in DIMENSIONS.items()})
