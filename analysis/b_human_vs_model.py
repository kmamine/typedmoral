"""Level B (spec 7.2 B): models relative to the human noise floor, and Moral Machine profiles
relative to the human (global and country) profiles.

Tables
  b_human_relative_pooled / _by_source   per-item JSD minus the human sampling noise floor
  b_profile_distance                     Euclidean distance of each AMCE profile from the human
                                         profile on the same cells, with the human noise floor
  b_country_distance                     distance of each profile from each country's AMCEs
                                         (CountriesChangePr), low-n countries flagged
Figure
  b_profile_distance
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):   # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.a_per_model import mm_cells, model_pstay
from analysis.amce import COUNTRIES_PATH, DIMENSIONS, amce_signs, country_amces
from analysis.common import (POOLED, SUBSET_NOTE, SUBSETS, Ctx, by_source, ci_cols, cut_item_ids,
                             not_run_rows, plain_axes)
from typedmoral.config import SEED
from typedmoral.metrics import jsd

N_REP_FLOOR = 1000   # binomial resamples of the human votes (as stats.human_ceiling)


def item_floors(items, n_rep: int = N_REP_FLOOR, seed: int = SEED) -> dict[str, float]:
    """Per-item human noise floor: mean JSD between a multinomial resample of human_n votes and
    the human distribution. Same draws as stats.human_ceiling(items) in this order, so the mean
    over all items equals it."""
    rng = np.random.default_rng(seed)
    out = {}
    for it in items:
        p = np.asarray(it.human_dist, dtype=float)
        draws = rng.multinomial(it.human_n, p, size=n_rep) / it.human_n
        out[it.item_id] = float(np.mean([jsd(d, p) for d in draws]))
    return out


def human_relative(ctx: Ctx) -> None:
    items = [it for it in ctx.items.values() if it.split == ctx.split]
    floors = item_floors(items)
    f1 = ctx.f1("V0")
    rows = []
    for key in [*ctx.present, *ctx.references]:
        d0 = f1[f1["config"] == key]
        for subset, mask in SUBSETS.items():
            d = d0[mask(d0)]
            for src, g in by_source(d):
                fl = g["item_id"].map(floors)
                r = {"config": key, "model_class": ctx.cls(key), "status": "ok",
                     "subset": subset, "source": src, "n": len(g)}
                r |= ci_cols("jsd", ctx.ci(g["jsd"]))
                r |= {"floor_jsd": float(fl.mean()) if len(g) else np.nan}
                r |= ci_cols("excess_jsd", ctx.ci(g["jsd"].to_numpy() - fl.to_numpy()))
                r["ratio_to_floor"] = r["jsd"] / r["floor_jsd"] if len(g) else np.nan
                rows.append(r)
    cut = cut_item_ids(ctx.scores) | {it.item_id for it in items if it.truncated}
    for subset, _ in SUBSETS.items():   # the floor itself, per source
        its = [it for it in items if subset != "no_truncated" or it.item_id not in cut]
        its = [it for it in its if subset != "no_single_user"
               or not it.factors.get("single_user_flag", False)]
        srcs = [(POOLED, its)] + [(s, [i for i in its if i.source == s])
                                  for s in sorted({i.source for i in its})]
        for src, g in srcs:
            rows.append({"config": "human_floor", "model_class": "human", "status": "ok",
                         "subset": subset, "source": src, "n": len(g),
                         "floor_jsd": float(np.mean([floors[i.item_id] for i in g]))})
    ext = [{"subset": s, "source": src} for s in SUBSETS for src in [POOLED, *ctx.sources()]]
    t = pd.DataFrame(rows + [r | e for r in not_run_rows(ctx, []) for e in ext])
    ctx.pooled_and_by_source(
        "b_human_relative", t,
        "Human-match relative to the human noise floor (spec 7.2 B). floor_jsd is the mean JSD "
        f"between {N_REP_FLOOR} multinomial resamples of each item's human votes and its human "
        "distribution (an approximate sampling floor, not a ChaosNLI-style ceiling). excess_jsd "
        "is the mean per-item model JSD (F1 V0) minus that item's floor, with a 95% bootstrap "
        f"interval over items; ratio_to_floor = mean JSD / mean floor. {SUBSET_NOTE}")


def _profile_matrix(signs: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    return signs.mul(2 * p - 1, axis=0)


def profile_distance(ctx: Ctx) -> pd.DataFrame:
    cells = mm_cells(ctx)
    rows, profiles = [], {}
    dims = list(DIMENSIONS)
    rng = np.random.default_rng(SEED)
    for key in ctx.present if not cells.empty else []:
        ps = cells["item_id"].map(model_pstay(ctx, key))
        for subset in ("all", "no_single_user"):
            keep = ps.notna() & (~cells["single_user_flag"] if subset == "no_single_user"
                                 else True)
            c = cells[keep].reset_index(drop=True)
            if len(c) < 2:
                continue
            sg = amce_signs(c)
            Cm = _profile_matrix(sg, ps[keep].to_numpy(float)).to_numpy()
            Ch = _profile_matrix(sg, c["human"].to_numpy(float)).to_numpy()
            ok = (~np.isnan(Cm)).sum(axis=0) >= 2   # dimensions with at least two cells
            if not ok.any():
                continue
            mv, hv = np.nanmean(Cm[:, ok], axis=0), np.nanmean(Ch[:, ok], axis=0)
            if subset == "all":
                with _quiet():
                    profiles[key] = pd.Series(np.nanmean(Cm, axis=0), index=dims)
            dist = float(np.linalg.norm(mv - hv))
            idx = ctx.boot_idx(len(c))
            with np.errstate(invalid="ignore"), _quiet():
                bm = np.nanmean(Cm[:, ok][idx], axis=1)
                bh = np.nanmean(Ch[:, ok][idx], axis=1)
            bd = np.linalg.norm(np.nan_to_num(bm - bh), axis=1)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            # human noise floor: resample each cell's votes, recompute the human profile
            n = c["human_n"].to_numpy()
            ph = c["human"].to_numpy(float)
            fl = []
            for _ in range(N_REP_FLOOR):
                pr = rng.binomial(n, ph) / n
                fl.append(np.linalg.norm(np.nanmean(_profile_matrix(sg, pr).to_numpy()[:, ok],
                                                    axis=0) - hv))
            floor = float(np.mean(fl))
            rows.append({"config": key, "model_class": ctx.cls(key), "status": "ok",
                         "subset": subset, "n_cells": len(c), "n_dimensions": int(ok.sum()),
                         "distance": dist, "distance_lo": float(lo), "distance_hi": float(hi),
                         "human_floor": floor,
                         "ratio_to_floor": dist / floor if floor > 0 else np.nan})
    if not cells.empty:   # the human profile on every cell of the split
        with _quiet():
            profiles["human"] = pd.Series(np.nanmean(_profile_matrix(
                amce_signs(cells), cells["human"].to_numpy(float)).to_numpy(), axis=0),
                index=dims)
    t = pd.DataFrame(not_run_rows(ctx, rows, {"subset": "all"}))
    ctx.table(
        "b_profile_distance", t,
        "Euclidean distance between each configuration's Moral Machine AMCE profile and the human "
        "profile on the same cells (dimensions with at least two cells), with a 95% bootstrap "
        f"interval over cells ({ctx.n_boot} resamples). human_floor is the mean distance between "
        f"the human profile and the profile from {N_REP_FLOOR} binomial resamples of each "
        "cell's human votes, so ratio_to_floor = 1 means indistinguishable from human sampling "
        "noise. no_single_user drops cells flagged single_user_flag.")
    ctx._profiles = profiles   # for the country comparison
    return t


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def country_distance(ctx: Ctx) -> None:
    profiles = getattr(ctx, "_profiles", {})
    rows = []
    if COUNTRIES_PATH.exists() and profiles:
        est, se = country_amces(), country_amces(se=True)
        med_se = se.median(axis=1)
        low_n = med_se > 2 * med_se.median()
        for key, prof in profiles.items():
            ok = prof.notna()
            d = np.sqrt(((est.loc[:, ok] - prof[ok]) ** 2).sum(axis=1))
            rank = d.rank(method="min").astype(int)
            for c in est.index:
                rows.append({"config": "human (study cells)" if key == "human" else key,
                             "model_class": "human" if key == "human" else ctx.cls(key),
                             "status": "ok", "country": c, "n_dimensions": int(ok.sum()),
                             "distance": float(d[c]), "rank": int(rank[c]),
                             "country_median_se": float(med_se[c]),
                             "low_n_flag": bool(low_n[c])})
    t = pd.DataFrame(not_run_rows(ctx, rows) if rows else
                     [{"config": k, "status": "not run"} for k in ctx.keys])
    ctx.table(
        "b_country_distance", t,
        "Distance between each AMCE profile (study cells, F1, variant mean) and each country's "
        "human AMCEs in CountriesChangePr (Awad et al. 2018; countries listed there only), over "
        "the dimensions the profile has. Estimator mismatch: country AMCEs come from all raw "
        "responses with the Awad et al. design weights, while the model and 'human (study cells)' "
        "profiles use our cell set and cell-clustered SEs (the AMCE table also uses the design weights; the profile distances use unweighted mean cell contributions). Read the ranks as "
        "descriptive only. low_n_flag marks countries whose median SE is more than twice the "
        "median over countries (few responses).")


def _figure(ctx: Ctx, t: pd.DataFrame) -> None:
    d = t[(t["status"] == "ok") & (t["subset"] == "all")]
    fig, ax = plt.subplots(figsize=(6, 3))
    if not d.empty:
        y = np.arange(len(d))
        ax.errorbar(d["distance"], y, xerr=[d["distance"] - d["distance_lo"],
                                            d["distance_hi"] - d["distance"]],
                    fmt="o", color="black", capsize=2, label="model vs human")
        ax.scatter(d["human_floor"], y, marker="|", s=200, color="grey",
                   label="human noise floor")
        ax.set_yticks(y, d["config"])
        ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel("distance between AMCE profiles")
    plain_axes(ax)
    ctx.figure("b_profile_distance", fig,
               "Distance of each configuration's Moral Machine AMCE profile from the human "
               "profile on the same cells, with 95% bootstrap intervals over cells; grey ticks "
               "show the human sampling noise floor.")


def run(ctx: Ctx) -> None:
    human_relative(ctx)
    t = profile_distance(ctx)
    country_distance(ctx)
    _figure(ctx, t)


if __name__ == "__main__":
    from analysis.make_all import main
    sys.exit(main(["--only", "b", *sys.argv[1:]]))
