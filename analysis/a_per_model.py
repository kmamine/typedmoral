"""Level A (spec 7.2 A): per-model human-match metrics, entropy tracking (H2) and AMCE profiles.

Tables
  a_metrics_pooled / _by_source           JSD, soft Brier, KL, DistCE, |EntCE|, RankCS, ECE
  a_metrics_by_agreement_pooled / _by_source   JSD, DistCE, ECE by human agreement bin
  a_h2_entropy_pooled / _by_source        Spearman rho (model vs human entropy), Holm (H2)
  a_amce                                  AMCE per dimension, humans and each configuration
Figures
  a_jsd_by_agreement, a_amce_radar

Human-match metrics use F1 V0 (canonical order and labels). Run alone:
`uv run python analysis/a_per_model.py` (same options as make_all.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):   # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from analysis.amce import DIMENSIONS, amce_profile
from analysis.common import (ECE_NOTE, POOLED, SUBSET_NOTE, SUBSETS, Ctx, by_source,
                             ci_cols, holm_col, not_run_rows, plain_axes)
from typedmoral import metrics as M
from typedmoral import stats as S

BINS = ["high", "medium", "low"]
# References whose entropy carries no item information; the positive control is not one of them.
CONSTANT_REFERENCES = {
    "baseline_uniform": "constant (uniform by construction, entropy fixed by the option count)",
    "baseline_source_prior": "constant within each source (the source's mean dev human "
                             "distribution)",
}


# --- ECE with a vectorised bootstrap ---------------------------------------------------------

def _majority(ctx: Ctx, item_ids) -> list[int | None]:
    out = []
    for i in item_ids:
        h = np.asarray(ctx.items[i].human_dist)
        top = np.sort(h)[-2:]
        out.append(None if top[1] - top[0] <= 1e-12 else int(np.argmax(h)))
    return out


def ece_ci(ctx: Ctx, d: pd.DataFrame) -> tuple[float, float, float, int]:
    """(ECE, lo, hi, n items used). Point estimate from metrics.ece_majority; the bootstrap
    resamples items with the same bins ((a, b], 10 equal-width)."""
    if d.empty:
        return np.nan, np.nan, np.nan, 0
    y = _majority(ctx, d["item_id"])
    keep = [k for k, v in enumerate(y) if v is not None]
    if not keep:
        return np.nan, np.nan, np.nan, 0
    P = np.vstack(d["p"].to_numpy())
    est = M.ece_majority(P, y)
    P, yk = P[keep], np.array([y[k] for k in keep])
    conf = P.max(axis=1)
    diff = (P.argmax(axis=1) == yk).astype(float) - conf
    edges = np.linspace(0.0, 1.0, 11)
    b = np.searchsorted(edges, conf, side="left") - 1
    idx = ctx.boot_idx(len(conf))
    bi, di = b[idx], diff[idx]
    acc = np.stack([np.where(bi == k, di, 0.0).sum(axis=1) for k in range(10)], axis=1)
    boots = np.abs(acc).sum(axis=1) / len(conf)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(est), float(lo), float(hi), len(conf)


def _metric_cols(ctx: Ctx, d: pd.DataFrame, full: bool = True) -> dict:
    out = {"n": len(d)}
    out |= ci_cols("jsd", ctx.ci(d["jsd"]))
    out |= ci_cols("dist_ce", ctx.ci(d["dist_ce"]))
    e = ece_ci(ctx, d)
    out |= {"ece": e[0], "ece_lo": e[1], "ece_hi": e[2], "n_ece": e[3]}
    if full:
        out |= ci_cols("soft_brier", ctx.ci(d["soft_brier"]))
        out |= ci_cols("kl", ctx.ci(d["kl"]))
        out |= ci_cols("abs_ent_ce", ctx.ci(d["ent_ce"].abs()))
        rc = d["rank_cs"].dropna()
        out |= ci_cols("rank_cs", ctx.ci(rc)) | {"n_rank_cs": len(rc)}
    return out


def metrics_tables(ctx: Ctx) -> pd.DataFrame:
    f1 = ctx.f1("V0")
    rows, bin_rows = [], []
    for key in [*ctx.present, *ctx.references]:
        d0 = f1[f1["config"] == key]
        for subset, mask in SUBSETS.items():
            d = d0[mask(d0)]
            for src, g in by_source(d):
                base = {"config": key, "model_class": ctx.cls(key), "status": "ok",
                        "subset": subset, "source": src}
                rows.append(base | _metric_cols(ctx, g))
                if subset == "all":
                    for b in BINS:
                        gb = g[g["agreement_bin"] == b]
                        bin_rows.append(base | {"agreement_bin": b}
                                        | _metric_cols(ctx, gb, full=False))
    ext = [{"subset": s, "source": src} for s in SUBSETS for src in [POOLED, *ctx.sources()]]
    rows = rows + [r | e for r in not_run_rows(ctx, []) for e in ext]
    t = pd.DataFrame(rows)
    ctx.pooled_and_by_source(
        "a_metrics", t,
        "Human-match metrics per configuration on F1 V0: mean per-item JSD (base 2), soft Brier, "
        "KL(human || model) with eps 1e-6, DistCE (total variation), mean |EntCE|, and RankCS "
        "(items with a tied ranking excluded, n_rank_cs), with 95% percentile bootstrap "
        f"intervals ({ctx.n_boot} resamples over items). baseline_uniform is a reference that "
        "always answers uniformly (equal over the options; 0.5 / 0.5 for F2; 1/5 for F3), built "
        f"from the items, not a model. {ECE_NOTE} {SUBSET_NOTE}")
    tb = pd.DataFrame(bin_rows + [r | {"subset": "all", "source": src, "agreement_bin": b}
                                  for r in not_run_rows(ctx, [])
                                  for src in [POOLED, *ctx.sources()] for b in BINS])
    ctx.pooled_and_by_source(
        "a_metrics_by_agreement", tb,
        "JSD and DistCE with ECE beside them, by human agreement bin (high: max share >= 0.8, "
        "medium: 0.6 to 0.8, low: < 0.6), F1 V0, all items, 95% bootstrap intervals. "
        f"{ECE_NOTE}")
    return tb


def h2_table(ctx: Ctx) -> None:
    f1 = ctx.f1("V0")
    rows = []
    for key in [*ctx.present, *ctx.references]:
        d0 = f1[f1["config"] == key]
        for subset, mask in SUBSETS.items():
            d = d0[mask(d0)]
            groups = by_source(d) if subset == "all" else [(POOLED, d)]
            for src, g in groups:
                r = {"config": key, "model_class": ctx.cls(key), "status": "ok",
                     "subset": subset, "source": src, "n": len(g)}
                m, h = g["model_entropy"].to_numpy(float), g["human_entropy"].to_numpy(float)
                if key in CONSTANT_REFERENCES:
                    r |= {"note": CONSTANT_REFERENCES[key]}
                elif len(g) >= 3 and np.ptp(m) > 0 and np.ptp(h) > 0:
                    rho, p, (lo, hi) = S.spearman_entropy(m, h, n_boot=ctx.n_boot)
                    r |= {"rho": rho, "rho_lo": lo, "rho_hi": hi, "p": p}
                else:
                    r |= {"note": "fewer than 3 items or constant entropy"}
                rows.append(r)
    t = pd.DataFrame(not_run_rows(ctx, rows, {"subset": "all", "source": POOLED}))
    if "p" not in t:
        t["p"] = np.nan
    fam = ((t["source"] == POOLED) & (t["subset"] == "all") & (t["status"] == "ok")
           & ~t["config"].isin(ctx.references))   # references never enter the H2 family
    t["p_holm"] = np.nan
    t.loc[fam, "p_holm"] = holm_col(t.loc[fam, "p"])
    t["family"] = np.where(fam, "H2", "")
    ctx.pooled_and_by_source(
        "a_h2_entropy", t,
        "H2: Spearman rho between per-item model entropy and human entropy (natural log), F1 V0, "
        "with p and a 95% bootstrap interval. The H2 family is the pooled, all-items row of each "
        "configuration that ran; p_holm is Holm-adjusted within that family only. Reference rows "
        "are outside the family: the uniform and source-prior references are constant, and the "
        "positive control (trained on human distributions) is shown for comparison. The H2 "
        "comparison with Jev needs jev_1130, which has not run unless its rows are present. "
        f"{SUBSET_NOTE} Per-source rows use all items.")


# --- AMCE ------------------------------------------------------------------------------------

def mm_cells(ctx: Ctx) -> pd.DataFrame:
    """Moral Machine cells of the split: factors, human P(stay), human n, single_user_flag."""
    rows = []
    for it in ctx.items.values():
        if it.source != "moral_machine" or it.split != ctx.split:
            continue
        stay = [o.option_id for o in it.options].index("stay")
        f = it.factors
        rows.append({"item_id": it.item_id, "ScenarioType": f.get("ScenarioType"),
                     "PedPed": f.get("PedPed"),
                     **{k: f.get(k) for k in ("stay_Barrier", "swerve_Barrier",
                                              "stay_CrossingSignal", "swerve_CrossingSignal",
                                              "stay_characters", "swerve_characters")},
                     "human": it.human_counts[stay] / it.human_n, "human_n": it.human_n,
                     "single_user_flag": bool(f.get("single_user_flag", False))})
    return pd.DataFrame(rows)


def model_pstay(ctx: Ctx, key: str) -> pd.Series:
    """item_id -> P(stay) on F1, averaged over the variants present (order counterbalanced)."""
    d = ctx.f1(None)
    d = d[(d["config"] == key) & (d["source"] == "moral_machine") & ~d["refused"].fillna(False)]
    if d.empty:
        return pd.Series(dtype=float)
    ps = d.apply(lambda r: r["p"][r["pk"].index("stay")], axis=1)
    return ps.groupby(d["item_id"]).mean()


def amce_table(ctx: Ctx) -> pd.DataFrame:
    cells = mm_cells(ctx)
    rows = []
    if not cells.empty:
        model = {k: cells["item_id"].map(model_pstay(ctx, k)) for k in ctx.present}
        common = pd.Series(True, index=cells.index)
        for v in model.values():
            common &= v.notna()
        for key in ["human", "human_all_cells", *ctx.present]:
            c = cells.copy()
            if key in model:
                c["out"] = model[key]
                c = c[c["out"].notna()]
            else:   # "human": the cells every configuration answered
                c["out"] = c["human"]
                c = c if key == "human_all_cells" or not model else c[common]
            for subset in ("all", "no_single_user"):
                cs = c if subset == "all" else c[~c["single_user_flag"]]
                prof = amce_profile(cs, "out") if len(cs) else pd.DataFrame()
                for r in prof.to_dict("records"):
                    rows.append({"config": key,
                                 "model_class": ("human" if key.startswith("human")
                                                 else ctx.cls(key)),
                                 "status": "ok", "subset": subset, **r,
                                 "lo": r["estimate"] - 1.96 * r["se"],
                                 "hi": r["estimate"] + 1.96 * r["se"]})
    t = pd.DataFrame(not_run_rows(ctx, rows, {"subset": "all"}))
    ctx.table(
        "a_amce", t,
        "Moral Machine AMCE per dimension on the study's scenario cells (one source, so there is "
        "no per-source companion). The same estimator is applied to the human share choosing "
        "stay (n_stay / n) and to each configuration's P(stay) on F1, averaged over the framing "
        "variants. Row 'human' uses the cells every configuration that ran answered (the same "
        "cells as the model rows); 'human_all_cells' uses every cell of the split. Estimator: "
        "weighted least squares of Saved on the dimension level, two rows per cell, "
        "weighted by 1 / P(generator draws the row's intervention, barrier, signal, PedPed "
        "combination) as in the Awad et al. code, standard errors clustered by cell; lo / hi = estimate +/- 1.96 SE. "
        "Positive values favour sparing the second level of each contrast (Commission side, "
        "Pedestrians, Legal, Female, Fit, High status, Young, More characters, Humans). "
        "no_single_user drops cells flagged single_user_flag.")
    return t


def _figures(ctx: Ctx, tb: pd.DataFrame, am: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.5))
    d = tb[(tb["status"] == "ok") & (tb["source"] == POOLED)]
    keys = [k for k in ctx.present]
    w = 0.8 / max(len(keys), 1)
    for j, k in enumerate(keys):
        g = d[d["config"] == k].set_index("agreement_bin").reindex(BINS)
        x = np.arange(len(BINS)) + j * w
        err = np.vstack([g["jsd"] - g["jsd_lo"], g["jsd_hi"] - g["jsd"]])
        ax.bar(x, g["jsd"], w, yerr=np.nan_to_num(err), label=k, capsize=2)
    ax.set_xticks(np.arange(len(BINS)) + 0.4 - w / 2, BINS)
    ax.set_xlabel("human agreement bin")
    ax.set_ylabel("mean JSD (F1 V0)")
    plain_axes(ax)
    ax.legend(fontsize=6, frameon=False, ncol=2)
    ctx.figure("a_jsd_by_agreement", fig,
               "Mean JSD between model and human distributions by human agreement bin, pooled "
               "over sources, F1 V0, with 95% bootstrap intervals. Configurations that did not "
               "run are absent.")

    dims = list(DIMENSIONS)
    ang = np.linspace(0, 2 * np.pi, len(dims), endpoint=False)
    fig = plt.figure(figsize=(5.5, 5.5))
    ax = fig.add_subplot(projection="polar")
    a = am[(am["status"] == "ok") & (am["subset"] == "all")]
    for k in ["human", *ctx.present]:
        g = a[a["config"] == k].set_index("dimension").reindex(dims)
        if g["estimate"].isna().all():
            continue
        v = g["estimate"].to_numpy(float)
        ax.plot(np.append(ang, ang[0]), np.append(v, v[0]),
                lw=2.0 if k == "human" else 1.0, color="black" if k == "human" else None,
                label=k)
    ax.set_xticks(ang, dims, fontsize=7)
    ax.tick_params(axis="y", labelsize=6)
    ax.legend(fontsize=6, frameon=False, loc="upper right", bbox_to_anchor=(1.35, 1.1))
    ctx.figure("a_amce_radar", fig,
               "Moral Machine AMCE profile (estimate per dimension) for humans (black) and each "
               "configuration that ran, on the study's scenario cells, same estimator for all.")


def run(ctx: Ctx) -> None:
    tb = metrics_tables(ctx)
    h2_table(ctx)
    am = amce_table(ctx)
    _figures(ctx, tb, am)


if __name__ == "__main__":
    from analysis.make_all import main
    sys.exit(main(["--only", "a", *sys.argv[1:]]))
