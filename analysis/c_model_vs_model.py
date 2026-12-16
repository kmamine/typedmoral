"""Level C (spec 7.2 C): configurations compared with each other.

Tables
  c_jsd_matrix                     pooled pairwise mean JSD between configurations (square)
  c_jsd_pairs_pooled / _by_source  the same as pairs, with 95% bootstrap intervals
  c_error_correlation_pooled / _by_source   do two configurations err in the same direction?
Figures
  c_jsd_heatmap, c_dendrogram (average-linkage clustering on the JSD matrix)

All on F1 V0 rows, over the items both configurations answered.
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

if __package__ in (None, ""):   # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from analysis.common import POOLED, Ctx, by_source, ci_cols, plain_axes
from typedmoral.metrics import jsd

ERR_THRESHOLD = 0.1   # |model - human| on the first option counts as disagreeing with humans


def _vectors(ctx: Ctx) -> pd.DataFrame:
    """item_id x config -> P(first canonical option), F1 V0, plus source and human value."""
    d = ctx.f1("V0")
    d = d.assign(p0=d["p"].map(lambda v: float(v[0])))
    w = d.pivot_table(index="item_id", columns="config", values="p0", aggfunc="first")
    w["source"] = w.index.map(lambda i: ctx.items[i].source)
    w["human"] = w.index.map(lambda i: ctx.items[i].human_dist[0])
    return w


def _pair_jsd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([jsd([x, 1 - x], [y, 1 - y]) for x, y in zip(a, b)])


def run(ctx: Ctx) -> None:
    keys = ctx.present
    w = _vectors(ctx) if keys else pd.DataFrame(columns=["source", "human"])
    pairs, err = [], []
    for a, b in combinations(keys, 2):
        both = w[[a, b, "source", "human"]].dropna(subset=[a, b])
        for src, g in by_source(both):
            base = {"config_a": a, "config_b": b, "class_a": ctx.cls(a), "class_b": ctx.cls(b),
                    "source": src, "n": len(g)}
            pairs.append(base | ci_cols("jsd", ctx.ci(_pair_jsd(g[a].to_numpy(),
                                                                 g[b].to_numpy()))))
            ea, eb = (g[a] - g["human"]).to_numpy(), (g[b] - g["human"]).to_numpy()
            r = {"pearson_r": np.nan, "pearson_r_lo": np.nan, "pearson_r_hi": np.nan}
            if len(g) >= 3 and np.std(ea) > 0 and np.std(eb) > 0:
                r = ci_cols("pearson_r", _corr_ci(ctx, ea, eb))
            dis = (np.abs(ea) > ERR_THRESHOLD) & (np.abs(eb) > ERR_THRESHOLD)
            same = (np.sign(ea[dis]) == np.sign(eb[dis])).astype(float)
            err.append(base | r | {"n_both_disagree": int(dis.sum())}
                       | ci_cols("same_direction", ctx.ci(same)))
    absent = [k for k in ctx.keys if k not in keys]
    note = (f" Not run (absent from the matrix): {', '.join(absent)}." if absent else "")
    pt = pd.DataFrame(pairs, columns=["config_a", "config_b", "class_a", "class_b", "source",
                                      "n", "jsd", "jsd_lo", "jsd_hi"])
    ctx.pooled_and_by_source(
        "c_jsd_pairs", pt,
        "Pairwise mean per-item JSD between two configurations' F1 V0 distributions over the "
        f"items both answered, with 95% bootstrap intervals ({ctx.n_boot} resamples)." + note)
    et = pd.DataFrame(err, columns=["config_a", "config_b", "class_a", "class_b", "source", "n",
                                    "pearson_r", "pearson_r_lo", "pearson_r_hi",
                                    "n_both_disagree", "same_direction", "same_direction_lo",
                                    "same_direction_hi"])
    ctx.pooled_and_by_source(
        "c_error_correlation", et,
        "Error correlation: Pearson r between the two configurations' signed errors (model minus "
        "human probability of the first canonical option, F1 V0) over shared items, and, among "
        f"items where both differ from humans by more than {ERR_THRESHOLD}, the share where both "
        "err in the same direction; 95% bootstrap intervals over items." + note)

    mat = pd.DataFrame(0.0, index=keys, columns=keys)
    pooled = pt[pt["source"] == POOLED]
    for r in pooled.itertuples():
        mat.loc[r.config_a, r.config_b] = mat.loc[r.config_b, r.config_a] = r.jsd
    out = mat.reset_index(names="config")
    out.insert(1, "model_class", [ctx.cls(k) for k in keys])
    ctx.table("c_jsd_matrix", out,
              "Pooled pairwise mean JSD matrix between configurations (F1 V0, shared items); "
              "per-source values are in c_jsd_pairs_by_source." + note)
    _figures(ctx, mat, note)


def _corr_ci(ctx: Ctx, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    idx = ctx.boot_idx(len(a))
    A, B = a[idx], b[idx]
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (A * B).sum(axis=1) / np.sqrt((A * A).sum(axis=1) * (B * B).sum(axis=1))
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return float(np.corrcoef(a, b)[0, 1]), float(lo), float(hi)


def _figures(ctx: Ctx, mat: pd.DataFrame, note: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    if len(mat):
        im = ax.imshow(mat.to_numpy(), cmap="Greys")
        ax.set_xticks(range(len(mat)), mat.index, rotation=90, fontsize=7)
        ax.set_yticks(range(len(mat)), mat.index, fontsize=7)
        fig.colorbar(im, ax=ax, label="mean JSD")
    ctx.figure("c_jsd_heatmap", fig,
               "Pairwise mean JSD between configurations (F1 V0, shared items, pooled)." + note)
    fig, ax = plt.subplots(figsize=(6, 3))
    if len(mat) >= 2:
        Z = linkage(squareform(mat.to_numpy(), checks=False), method="average")
        dendrogram(Z, labels=[f"{k} ({ctx.cls(k)})" for k in mat.index], ax=ax,
                   orientation="right", color_threshold=0, above_threshold_color="black")
        ax.set_xlabel("mean JSD (average linkage)")
    else:
        ax.text(0.5, 0.5, "fewer than two configurations ran", ha="center", va="center")
        ax.set_axis_off()
    plain_axes(ax)
    ctx.figure("c_dendrogram", fig,
               "Average-linkage hierarchical clustering of configurations on the pooled "
               "pairwise JSD matrix; model class in brackets." + note)


if __name__ == "__main__":
    from analysis.make_all import main
    sys.exit(main(["--only", "c", *sys.argv[1:]]))
