"""Appendix figures for the ACL 2027 paper (paper/acl2027/figures/a_*.pdf), from cached results only.

    PYTHONPATH=src python analysis/acl_appendix_figs.py      (after analysis/descriptive_report.py)

Each figure replaces one or more per-model tables of the descriptive report. Estimates with intervals are
drawn as forest plots, model-by-condition grids as annotated heatmaps. Rows follow Table 2 of the paper:
grouped, largest model first. Filled markers mark the models with signal (calibrated JSD Holm-significantly
below the 50/50 answer by more than 0.005), as in Figure 1. No model is called.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.acl_floats import (COL_W, COMP, FULL_W, GEN, GROUP_COL, GROUP_MARK, GROUPS, NAME, SIG,  # noqa: E402
                                 TYPED, load_items, one, ordered, rd, signal_configs)
from analysis.paper_figures import ORDER, SRC_NAME, SRC_ORDER, set_style  # noqa: E402

FIG = ROOT / "paper" / "acl2027" / "figures"
META = ROOT / "analysis" / "model_metadata.csv"
REF_NAME = {"baseline_uniform": "50/50 answer", "baseline_source_prior": "Per-source constant",
            "positive_control_soft": "Trained on vote splits", "human": "People"}
REV = ROOT / "reports" / "acl_revision" / "gen"
SHORT = {"moral_machine": "MM", "moralexceptqa": "MExQA", "moca": "MoCa", "scruples_anecdotes": "Scr-A",
         "scruples_dilemmas": "Scr-D"}
HEAD = {"Hosted": "Hosted", "d3 family": "d3 family", "Small open": "Small open", "Comparison": "Qwen chat"}
SRC_SHORT = {"moral_machine": "Moral Machine", "moralexceptqa": "MoralExceptQA", "moca": "MoCa",
             "scruples_anecdotes": "Scr. anecdotes", "scruples_dilemmas": "Scr. dilemmas"}
SEQ = plt.get_cmap("Blues")
DIV = plt.get_cmap("RdBu_r")
INK = "#222222"
UNIT = 0.10             # inches per model row (larger for print)

meta: pd.DataFrame
GRP: pd.Series
SIGNAL: set[str]


def nm(k: str) -> str:
    return REF_NAME.get(k, NAME.get(k, k))


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------- row layout
def model_rows(keys=None, refs: tuple = ()) -> list[tuple[str, str]]:
    keys = set(ORDER if keys is None else keys)
    rows: list[tuple[str, str]] = []
    for gkey, _ in GROUPS:
        ks = [k for k in ordered(meta, gkey) if k in keys]
        if ks:
            rows.append(("head", HEAD[gkey]))
            rows += [("model", k) for k in ks]
    if refs:
        rows.append(("head", "Reference"))
        rows += [("ref", k) for k in refs]
    return rows


def layout(rows) -> tuple[list[float], float]:
    y, ys = 0.0, []
    for i, (kind, _) in enumerate(rows):
        if kind == "head" and i:
            y += 0.35
        ys.append(-y)
        y += 1.0
    return ys, y


def model_fig(rows, ncols: int, width: float, ratios=None, extra: float = 0.5, wspace: float = 0.08):
    ys, h = layout(rows)
    fig, axes = plt.subplots(1, ncols, figsize=(width, UNIT * h + extra), sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": ratios or [1] * ncols, "wspace": wspace})
    axes = axes[0]
    for ax in axes:
        ax.set_ylim(ys[-1] - 0.7, ys[0] + 0.7)
        ax.tick_params(axis="y", length=0)
        for (kind, _), y in zip(rows, ys):
            if kind == "head":
                ax.axhline(y + 0.6, color="0.82", lw=0.4, zorder=0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([nm(k) if kind != "head" else k for kind, k in rows], fontsize=6.0)
    for lab, (kind, _) in zip(axes[0].get_yticklabels(), rows):
        if kind == "head":
            lab.set_fontweight("bold")
            lab.set_fontstyle("italic")
    return fig, axes, ys


def mark(ax, x, y, k, ms: float = 3.0, filled: bool | None = None, z: int = 3) -> None:
    if k in REF_NAME:
        ax.plot(x, y, "o", ms=ms, color=INK, zorder=z)
        return
    g = GRP[k]
    f = (k in SIGNAL) if filled is None else filled
    ax.plot(x, y, GROUP_MARK[g], ms=ms, mec=GROUP_COL[g], mew=0.7, mfc=GROUP_COL[g] if f else "white", zorder=z)


def ci_line(ax, lo, hi, y, k) -> None:
    c = INK if k in REF_NAME else GROUP_COL[GRP[k]]
    ax.plot([lo, hi], [y, y], color=c, lw=0.7, alpha=0.75, zorder=1)


def xgrid(ax) -> None:
    ax.grid(axis="x", color="0.92", lw=0.5, zorder=-1)


def clip_arrow(ax, v, y, xmax, fmt="{:.2f}") -> None:
    ax.plot(xmax, y, ">", ms=2.4, color="0.35", zorder=2)
    ax.text(xmax - 0.04 * (ax.get_xlim()[1] - ax.get_xlim()[0]), y, fmt.format(v).replace("-", "\u2212"),
            fontsize=4.6, ha="right", va="center", color="0.2")


def legend_signal(fig, y: float = -0.02, ncol: int = 6, extra: list | None = None) -> None:
    h = [Line2D([], [], marker=GROUP_MARK[g], ls="", mfc=GROUP_COL[g], mec=GROUP_COL[g], ms=3, label=HEAD[g])
         for g, _ in GROUPS]
    h += [Line2D([], [], marker="o", ls="", mfc="0.3", mec="0.3", ms=3, label="with signal"),
          Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", mew=0.7, ms=3, label="without")]
    h += extra or []
    fig.legend(handles=h, loc="upper center", ncol=ncol, fontsize=5.2, frameon=False, handletextpad=0.1,
               columnspacing=0.7, bbox_to_anchor=(0.5, y))


def lum(rgba) -> float:
    r, g, b = rgba[:3]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def heat(ax, rows, ys, cols: list[str], vals: dict, norm, cmap, fmt, star: dict | None = None,
         fs: float = 5.3, top_labels: bool = True, rot: float = 0, skip: tuple = ()) -> None:
    """Annotated heatmap aligned with the model rows. vals[(key, col)] -> value; star[(key, col)] -> bool."""
    for (kind, k), y in zip(rows, ys):
        if kind == "head" or k in skip:
            continue
        for j, c in enumerate(cols):
            v = vals.get((k, c), np.nan)
            if not np.isfinite(v):
                ax.add_patch(Rectangle((j - 0.5, y - 0.5), 1, 1, facecolor="white", edgecolor="0.9", lw=0.4))
                ax.text(j, y, "--", ha="center", va="center", fontsize=fs, color="0.35")
                continue
            col = cmap(norm(v))
            ax.add_patch(Rectangle((j - 0.5, y - 0.5), 1, 1, facecolor=col, edgecolor="white", lw=0.6))
            s = fmt(v) + ("*" if star and star.get((k, c)) else "")
            ax.text(j, y, s, ha="center", va="center", fontsize=fs, color="white" if lum(col) < 0.5 else INK)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=5.8, rotation=rot, ha="left" if rot else "center")
    if top_labels:
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=1.5)
    for s in ("left", "bottom", "top", "right"):
        ax.spines[s].set_visible(False)


def f3(v: float) -> str:
    """Three decimals without the leading zero, true minus sign."""
    v = round(float(v), 3) + 0.0
    s = f"{v:.3f}".replace("0.", ".", 1) if abs(v) < 1 else f"{v:.2f}"
    return s.replace("-", "−")


def f2(v: float, sign: bool = False) -> str:
    v = round(float(v), 2) + 0.0
    s = f"{v:+.2f}" if sign else f"{v:.2f}"
    s = s.replace("0.", ".", 1)
    return s.replace("-", "−")


def pct0(v: float) -> str:
    return f"{100 * v:.0f}"


# ----------------------------------------------------------------------------- B: human splits
def fig_splits() -> None:
    items = load_items()
    set_style()
    fig, axes = plt.subplots(len(SRC_ORDER), 1, figsize=(COL_W, 2.6), sharex=True,
                             gridspec_kw={"hspace": 0.55})
    bins = np.linspace(0.5, 1.0, 21)
    for ax, src in zip(axes, SRC_ORDER):
        d = items[items.source == src]
        ms = np.maximum(d.f0, 1 - d.f0).to_numpy()
        ax.hist(ms, bins=bins, weights=np.full(len(ms), 1 / len(ms)), color="#4C6A92", edgecolor="white", lw=0.4)
        for x in (0.6, 0.8):
            ax.axvline(x, color="0.4", lw=0.5, ls=":")
        ax.set_title(f"{SRC_NAME[src]} ({len(d):,} items)", fontsize=5.8, loc="left", pad=1.5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    for x, lab in ((0.55, "low"), (0.7, "medium"), (0.9, "high")):
        axes[0].text(x, axes[0].get_ylim()[1] * 1.3, lab, ha="center", fontsize=5.6, color="0.3")
    axes[-1].set_xlabel("Majority share of the human votes")
    axes[-1].set_xlim(0.5, 1.0)
    save(fig, "a_splits")


# ----------------------------------------------------------------------------- D: tests against 50/50
def fig_vs_uniform(pu: pd.DataFrame) -> None:
    rows = model_rows()
    set_style()
    fig, axes, ys = model_fig(rows, 2, COL_W, [1.25, 1], extra=0.55, wspace=0.1)
    lims = {"raw": (-0.035, 0.07), "cal": (-0.035, 0.006)}
    for ax, kind in zip(axes, ("raw", "cal")):
        lo_x, hi_x = lims[kind]
        ax.set_xlim(lo_x, hi_x + 0.002)
        for (rk, k), y in zip(rows, ys):
            if rk == "head":
                continue
            r = one(pu, config=k, kind=kind)
            s = r.p_holm < SIG
            if r["diff"] > hi_x:
                clip_arrow(ax, r["diff"], y, hi_x, "{:+.2f}")
                continue
            ci_line(ax, max(r.lo, lo_x), min(r.hi, hi_x), y, k)
            mark(ax, r["diff"], y, k, filled=s)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlim(lo_x, hi_x + 0.002)
        xgrid(ax)
    axes[0].set_xlabel("As returned")
    axes[1].set_xlabel("Calibrated")
    fig.text(0.6, -0.0, "JSD minus JSD of the 50/50 answer", ha="center", fontsize=6.5, va="top")
    h = [Line2D([], [], marker="o", ls="", mfc="0.3", mec="0.3", ms=3, label="Holm $p<0.05$"),
         Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", mew=0.7, ms=3, label="not significant")]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=5.4, frameon=False, bbox_to_anchor=(0.6, -0.04),
               handletextpad=0.1)
    save(fig, "a_vs_uniform")


# ----------------------------------------------------------------------------- D: agreement levels
def fig_agreement() -> None:
    ab = rd("a_metrics_by_agreement_pooled")
    ac = rd("f_accuracy_pooled")
    refs = ("baseline_uniform", "positive_control_soft")
    rows = model_rows(refs=refs)
    set_style()
    fig, axes, ys = model_fig(rows, 2, COL_W, [3, 4], extra=0.35, wspace=0.06)
    c1 = ["High", "Medium", "Low"]
    v1 = {}
    for kind, k in rows:
        for b, c in zip(("high", "medium", "low"), c1):
            r = one(ab, config=k, subset="all", agreement_bin=b)
            v1[(k, c)] = np.nan if r is None else r.jsd
    heat(axes[0], rows, ys, c1, v1, Normalize(0, 0.2), SEQ, f3)
    c2 = ["$\\geq$.8", ".6–.8", "<.6", "All"]
    dr = pd.read_csv(REV / "direction_by_agreement.csv")
    v2 = {}
    for kind, k in rows:
        for b, c in zip(("high", "medium", "low"), c2):
            r = one(dr, config=k, bin=b)
            v2[(k, c)] = np.nan if (r is None or k == "baseline_uniform") else r.majority_match
        r = one(ac, config=k, human_agreement_bin="all")
        v2[(k, "All")] = np.nan if (r is None or k == "baseline_uniform") else r.accuracy
    heat(axes[1], rows, ys, c2, v2, Normalize(0.3, 1.1), plt.get_cmap("Greens"), f2)
    axes[0].set_title("JSD by agreement level", fontsize=6.2, pad=9)
    axes[1].set_title("Agreement with the majority,\nby majority share", fontsize=6.2, pad=9)
    save(fig, "a_agreement")


# ----------------------------------------------------------------------------- D: confidence of the answers
def fig_confidence() -> None:
    from analysis.descriptive_report import load_f1
    from analysis.descriptive_report import load_items as report_items
    items = report_items()
    f1 = load_f1(items)
    d = f1[(f1.format == "F1") & (f1.variant == "V0") & f1.p0.notna()].copy()
    d["maxp"] = np.maximum(d.p0, 1 - d.p0)
    te = items[items.split == "test"]
    hmax = np.maximum(te.f0, 1 - te.f0)
    rows = model_rows(refs=("human",))
    shares, ent = {}, {}
    q = np.clip(d.p0.to_numpy(float), 1e-12, 1 - 1e-12)
    d["ent"] = np.where((d.p0 <= 0) | (d.p0 >= 1), 0.0, -(q * np.log2(q) + (1 - q) * np.log2(1 - q)))
    for kind, k in rows:
        if kind == "head":
            continue
        m = hmax.to_numpy() if k == "human" else d[d.config == k].maxp.to_numpy()
        shares[k] = ((m >= 0.9).mean(), ((m > 0.6) & (m < 0.9)).mean(), (m <= 0.6).mean())
        ent[k] = te.human_entropy.mean() if k == "human" else d[d.config == k].ent.mean()
    set_style()
    fig, axes, ys = model_fig(rows, 2, COL_W, [1.5, 1], extra=0.55, wspace=0.1)
    cols = [SEQ(0.85), SEQ(0.5), SEQ(0.22)]
    labs = ["$\\geq$0.9", "0.6 to 0.9", "$\\leq$0.6"]
    for (kind, k), y in zip(rows, ys):
        if kind == "head":
            continue
        left = 0.0
        for v, c in zip(shares[k], cols):
            axes[0].barh(y, v, left=left, height=0.78, color=c, edgecolor="white", lw=0.4)
            left += v
        mark(axes[1], ent[k], y, k)
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("Share of items, by probability\nof the preferred option")
    axes[1].axvline(ent["human"], color="k", lw=0.5, ls="--")
    axes[1].set_xlim(0, 1)
    axes[1].set_xticks([0.25, 0.5, 0.75, 1.0])
    axes[0].set_xticks([0, 0.25, 0.5, 0.75])
    axes[1].set_xlabel("Mean entropy (bits)")
    xgrid(axes[1])
    h = [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for c, lab in zip(cols, labs)]
    fig.legend(handles=h, loc="upper center", ncol=3, fontsize=5.4, frameon=False, bbox_to_anchor=(0.45, -0.035),
               handlelength=1.0, handletextpad=0.3)
    save(fig, "a_confidence")


# ----------------------------------------------------------------------------- E: temperatures
def fig_calibration() -> None:
    t = rd("f_temperature_pooled")
    t = t[t.fit == "global_jsd"].set_index("config")
    st = rd("h_temperature_stability").set_index("config")
    rows = model_rows()
    set_style()
    fig, axes, ys = model_fig(rows, 2, COL_W, [1.6, 1], extra=0.5, wspace=0.1)
    for (kind, k), y in zip(rows, ys):
        if kind == "head":
            continue
        ci_line(axes[0], st.loc[k, "T_lo"], st.loc[k, "T_hi"], y, k)
        mark(axes[0], t.loc[k, "T"], y, k)
        g = GRP[k]
        axes[1].barh(y, st.loc[k, "share_at_grid_top"], height=0.7, color=GROUP_COL[g],
                     alpha=1 if k in SIGNAL else 0.45, lw=0)
    a = axes[0]
    a.set_xscale("log")
    a.set_xlim(0.8, 130)
    for x, ls in ((1, "-"), (100, "--")):
        a.axvline(x, color="k", lw=0.5, ls=ls)
    a.text(100, ys[0] + 0.9, "top of grid", fontsize=5, ha="center", va="bottom")
    a.set_xlabel("Temperature $T$ (log scale)")
    xgrid(a)
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Share of refits at\nthe top of the grid")
    xgrid(axes[1])
    legend_signal(fig, y=-0.035, ncol=6)
    save(fig, "a_calibration")


# ----------------------------------------------------------------------------- F: per source
def fig_sources() -> None:
    bs = rd("a_metrics_by_source")
    cl = rd("f_clustered_ci_pooled")
    sb = pd.read_csv(REV / "signal_by_source.csv")
    en = pd.read_csv(REV / "entropy_by_source.csv").set_index("config")
    uni = {s: one(bs, config="baseline_uniform", subset="all", source=s).jsd for s in SRC_ORDER}
    uew = float(np.mean(list(uni.values())))
    cols = [SRC_SHORT[s] for s in SRC_ORDER]
    refs = ("baseline_uniform", "baseline_source_prior", "positive_control_soft")
    rows = model_rows(refs=refs)
    va, vc, dva, dvc, vr, sr = {}, {}, {}, {}, {}, {}
    for kind, k in rows:
        if kind == "head":
            continue
        for s, c in zip(SRC_ORDER, cols):
            r = one(bs, config=k, subset="all", source=s)
            g = sb[(sb.source == SHORT[s])]
            if k == "baseline_source_prior":
                prior = float(g.prior.iloc[0])
                va[(k, c)] = vc[(k, c)] = prior
            else:
                va[(k, c)] = np.nan if r is None else r.jsd
                if k == "baseline_uniform":
                    vc[(k, c)] = uni[s]
                else:
                    x = g[g.config == k]
                    vc[(k, c)] = np.nan if x.empty else float(x.jsd_cal.iloc[0])
            dva[(k, c)] = va[(k, c)] - uni[s]
            dvc[(k, c)] = vc[(k, c)] - uni[s]
            if k in en.index:
                vr[(k, c)] = en.loc[k, f"rho_{SHORT[s]}"]
                sr[(k, c)] = bool(en.loc[k, f"p_{SHORT[s]}_holm5"] < SIG)
        r = one(cl, config=k, metric="jsd_F1_V0")
        ew = uew if k == "baseline_uniform" else (np.nan if r is None else r.equal_weight_estimate)
        va[(k, "Equal weight")] = ew
        dva[(k, "Equal weight")] = ew - uew
    set_style()
    fig, axes, ys = model_fig(rows, 3, FULL_W, [6, 5, 5], extra=0.75, wspace=0.05)
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.05, vmax=0.12)

    def heat_rel(ax, vals, deltas, cs):  # colour by distance to the 50/50 answer of the source
        for (kind, k), y in zip(rows, ys):
            if kind == "head":
                continue
            for j, c in enumerate(cs):
                v, dv = vals.get((k, c), np.nan), deltas.get((k, c), np.nan)
                if not np.isfinite(v):
                    ax.text(j, y, "--", ha="center", va="center", fontsize=5.3, color="0.6")
                    continue
                col = DIV(norm(np.clip(dv, -0.05, 0.12)))
                ax.add_patch(Rectangle((j - 0.5, y - 0.5), 1, 1, facecolor=col, edgecolor="white", lw=0.6))
                ax.text(j, y, f3(v), ha="center", va="center", fontsize=5.3,
                        color="white" if lum(col) < 0.5 else INK)
        ax.set_xlim(-0.5, len(cs) - 0.5)
        ax.set_xticks(range(len(cs)))
        ax.set_xticklabels(cs, fontsize=5.8, rotation=35, ha="left")
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=1.5)
        for sp in ("left", "bottom", "top", "right"):
            ax.spines[sp].set_visible(False)

    heat_rel(axes[0], va, dva, cols + ["Equal weight"])
    heat_rel(axes[1], vc, dvc, cols)
    heat(axes[2], rows, ys, cols, vr, TwoSlopeNorm(vcenter=0, vmin=-0.6, vmax=0.6), DIV,
         lambda v: f2(v), star=sr, rot=35, skip=("baseline_uniform", "baseline_source_prior"))
    for ax, t in zip(axes, ("(a) JSD as returned", "(b) JSD after calibration", "(c) Entropy correlation $\\rho$")):
        ax.set_xlabel(t, fontsize=6.5)
    save(fig, "a_sources")


# ----------------------------------------------------------------------------- G: order, paraphrase, labels
def fig_wording() -> None:
    fr = rd("e_flip_rates_pooled")
    op = rd("g_order_paraphrase_pooled")
    ob = rd("e_order_bias_pooled")
    vt = rd("g_temperature_variants_pooled")
    pj = rd("g_paraphrase_jsd_pooled")
    rows = model_rows()
    c1 = ["Order only", "Paraphrases", "Reversed +\nreworded", "Option A/B", "Yes/no,\nreversed"]
    c3 = ["Canonical", "Reversed +\nreworded", "Option A/B", "Para.\nmin", "Para.\nmax"]
    v1, s1, v3 = {}, {}, {}
    for kind, k in rows:
        if kind == "head":
            continue
        g = lambda r, c: np.nan if r is None else r[c]  # noqa: E731
        pm = one(op, config=k, format="F1", pair="V0-Pmean", items="all")
        if pm is None:
            pm = one(op, config=k, format="F1", pair="V0-Pmean", items="s2_subset")
        sub = pm is not None and pm.n < 1000                 # paraphrases scored on the 300-item subset only
        vals = [g(one(op, config=k, format="F1", pair="V0-V3", items="all"), "flip_rate"), g(pm, "flip_rate"),
                g(one(fr, config=k, format="F1", pair="V0-V1", subset="all"), "flip_rate"),
                g(one(fr, config=k, format="F1", pair="V0-V2", subset="all"), "flip_rate"),
                g(one(fr, config=k, format="F2", pair="V0-V1", subset="all"), "flip_rate")]
        for c, v in zip(c1, vals):
            v1[(k, c)] = v
        s1[(k, "Paraphrases")] = sub
        x = one(pj, config=k, variant="V0")
        vals = [g(one(vt, config=k, variant=v), "jsd_before") for v in ("V0", "V1", "V2")] + \
               [g(x, "jsd_para_min"), g(x, "jsd_para_max")]
        for c, v in zip(c3, vals):
            v3[(k, c)] = v
    set_style()
    fig, axes, ys = model_fig(rows, 3, FULL_W, [5, 3, 5], extra=0.85, wspace=0.07)
    heat(axes[0], rows, ys, c1, v1, Normalize(0, 0.9), SEQ, pct0, star=s1, fs=4.8)
    b = axes[1]
    for (kind, k), y in zip(rows, ys):
        if kind == "head":
            continue
        r = one(ob, config=k, subset="all")
        if r is None:
            continue
        ci_line(b, r.order_bias_lo, r.order_bias_hi, y, k)
        mark(b, r.order_bias, y, k)
    b.axvline(0, color="k", lw=0.5)
    b.set_xlim(-0.42, 0.42)
    xgrid(b)
    b.xaxis.tick_top()
    b.tick_params(axis="x", labelsize=5.2, pad=1.5)
    heat(axes[2], rows, ys, c3, v3, Normalize(0.03, 0.3), SEQ, f3, fs=4.6)
    for ax, t in zip(axes, ("(a) Items that flip (%)", "(b) Order bias, 95% interval", "(c) JSD under each wording")):
        ax.set_xlabel(t, fontsize=6.5)
    save(fig, "a_wording")


def fig_formats() -> None:
    fa = rd("e_format_agreement_pooled")
    fk = rd("e_format_rank_pooled")
    rows = model_rows()
    c1 = ["Choice,\nyes/no", "Choice,\nscore", "Yes/no,\nscore"]
    c2 = ["Choice,\nyes/no ", "Choice,\nscore "]
    v1, v2 = {}, {}
    for kind, k in rows:
        if kind == "head":
            continue
        a = one(fa, config=k)
        for c, col in zip(c1, ("F1-F2", "F1-F3", "F2-F3")):
            v1[(k, c)] = np.nan if a is None else a[col]
        for c, pair in zip(c2, ("F1-F2", "F1-F3")):
            r = one(fk, config=k, pair=pair)
            v2[(k, c)] = np.nan if r is None else r.rho
    set_style()
    fig, axes, ys = model_fig(rows, 2, COL_W, [3, 2], extra=0.45, wspace=0.06)
    heat(axes[0], rows, ys, c1, v1, Normalize(0.2, 1.1), plt.get_cmap("Greens"), f2)
    heat(axes[1], rows, ys, c2, v2, TwoSlopeNorm(vcenter=0, vmin=-0.8, vmax=0.8), DIV, f2)
    axes[0].set_xlabel("Same preferred option", fontsize=6.2)
    axes[1].set_xlabel("Rank correlation", fontsize=6.2)
    save(fig, "a_formats")


# ----------------------------------------------------------------------------- H: Moral Machine
def fig_mm() -> None:
    stay = rd("f_mm_stay_rate")
    prof = rd("b_profile_distance")
    agg = rd("h_mm_aggregates")
    lab = rd("g_mm_labels")
    cty = rd("b_country_distance")
    rows = model_rows()
    set_style()
    fig, axes, ys = model_fig(rows, 4, FULL_W, [1, 1, 1, 1.25], extra=0.6, wspace=0.12)
    hs = one(stay, config="human", variant="V0", subset="all")
    for (kind, k), y in zip(rows, ys):
        if kind == "head":
            continue
        s = one(stay, config=k, variant="V0", subset="all")
        if s is not None:
            mark(axes[0], s.mean_p_stay, y, k)
        d1, d2 = one(prof, config=k, subset="all"), one(prof, config=k, subset="no_single_user")
        if d1 is not None:
            mark(axes[1], d1.distance, y, k)
            if d2 is not None:
                axes[1].plot(d2.distance, y, "|", ms=3.5, color=GROUP_COL[GRP[k]], mew=0.8, zorder=2)
        a = one(agg[agg.row == "model"], config=k, predictor="published")
        if a is not None:
            ci_line(axes[2], a.partial_lo, a.partial_hi, y, k)
            mark(axes[2], a.partial_spearman, y, k)
        lb = one(lab, config=k)
        if lb is not None:
            mark(axes[3], lb.label_following, y, k)
        c = cty[(cty.config == k) & ~cty.low_n_flag.astype(bool)].sort_values("distance").head(1)
        if not c.empty:
            axes[3].text(1.04, y, f"{c.iloc[0].country} ({c.iloc[0].distance:.2f})", fontsize=4.8, va="center",
                         transform=axes[3].get_yaxis_transform())
    if hs is not None:
        axes[0].axvline(hs.mean_p_stay, color="k", lw=0.5, ls="--")
        axes[0].text(hs.mean_p_stay, ys[0] + 0.9, "people", fontsize=5, ha="center", va="bottom")
    axes[0].set_xlim(0, 1)
    axes[1].set_xlim(0, None)
    axes[2].axvline(0, color="k", lw=0.5)
    axes[3].set_xlim(0, 1)
    axes[3].axvline(0.5, color="0.5", lw=0.5, ls=":")
    axes[3].text(1.04, ys[0] + 0.9, "Nearest\ncountry", fontsize=5, va="bottom",
                 transform=axes[3].get_yaxis_transform())
    titles = ("(a) Mean P(stay in lane)", "(b) Distance to people's\nfactor effects",
              "(c) Partial $\\rho$ beyond the\npublished factor effects", "(d) Label following")
    for ax, t in zip(axes, titles):
        ax.set_xlabel(t, fontsize=6.2)
        xgrid(ax)
    legend_signal(fig, y=-0.03, ncol=8, extra=[Line2D([], [], marker="|", ls="", color="0.3", ms=4,
                                                      label="(b) without one-player scenarios")])
    save(fig, "a_mm")


def fig_amce() -> None:
    am = rd("a_amce")
    am = am[(am.subset == "all") & am.dimension.notna()]
    dims = ["Species", "Utilitarian", "Age", "Fitness", "Gender", "Social Status", "Law", "Relation", "Intervention"]
    dlab = {"Species": "Humans over pets", "Utilitarian": "More characters", "Age": "Young over old",
            "Fitness": "Fit over large", "Gender": "Women over men", "Social Status": "Higher status",
            "Law": "Lawful over jaywalking", "Relation": "Pedestrians over passengers",
            "Intervention": "Staying over swerving"}
    cols = ["human"]
    starts = []
    for gkey, _ in GROUPS:
        starts.append(len(cols))
        cols += ordered(meta, gkey)
    xs, x = [], 0.0
    for i in range(len(cols)):
        if i in starts:
            x += 0.4
        xs.append(x)
        x += 1
    set_style()
    fig, ax = plt.subplots(figsize=(FULL_W, 2.45))
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.7, vmax=0.7)
    for i, dname in enumerate(dims):
        y = -i
        for k, xx in zip(cols, xs):
            r = one(am, config=k, dimension=dname)
            v = np.nan if r is None else r.estimate
            if not np.isfinite(v):
                continue
            col = DIV(norm(np.clip(v, -0.7, 0.7)))
            ax.add_patch(Rectangle((xx - 0.5, y - 0.5), 1, 1, facecolor=col, edgecolor="white", lw=0.6))
            ax.text(xx, y, f2(v).replace("+", ""), ha="center", va="center", fontsize=3.9,
                    color="white" if lum(col) < 0.5 else INK)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_ylim(-len(dims) + 0.4, 0.6)
    ax.set_yticks([-i for i in range(len(dims))])
    ax.set_yticklabels([dlab[d] for d in dims], fontsize=5.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([nm(k) for k in cols], rotation=60, ha="right", fontsize=5.0, rotation_mode="anchor")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.get_xticklabels()[0].set_fontweight("bold")
    save(fig, "a_amce")


# ----------------------------------------------------------------------------- I: rule-keeping
def fig_rki() -> None:
    di = rd("d_h3_di_pooled")
    ds = rd("d_h3_di_by_source")
    hum = one(di, config=TYPED[0], estimand="variant_mean", subset="all")
    hsrc = {s: one(ds, config=TYPED[0], estimand="variant_mean", subset="all", source=s).human_di
            for s in ("moralexceptqa", "moca")}
    rows = model_rows()
    set_style()
    fig, axes, ys = model_fig(rows, 2, COL_W, [1.2, 1], extra=0.55, wspace=0.1)
    a, b = axes
    a.axvspan(hum.human_di_lo, hum.human_di_hi, color="0.88", lw=0, zorder=0)
    a.axvline(hum.human_di, color="k", lw=0.6, ls="--")
    a.text(hum.human_di, ys[0] + 0.9, "people", fontsize=5, ha="center", va="bottom")
    for s, ls in (("moralexceptqa", "--"), ("moca", ":")):
        b.axvline(hsrc[s], color="k", lw=0.6, ls=ls)
    for (kind, k), y in zip(rows, ys):
        if kind == "head":
            continue
        r = one(di, config=k, estimand="variant_mean", subset="all")
        v0 = one(di, config=k, estimand="v0", subset="all")
        ci_line(a, r.di_lo, r.di_hi, y, k)
        mark(a, r.di, y, k)
        a.plot(v0.di, y, "+", ms=3.0, mew=0.6, color="0.2", zorder=4)
        c = GROUP_COL[GRP[k]]
        me = one(ds, config=k, estimand="variant_mean", subset="all", source="moralexceptqa").di
        mo = one(ds, config=k, estimand="variant_mean", subset="all", source="moca").di
        b.plot([me, mo], [y, y], color=c, lw=0.5, alpha=0.5)
        b.plot(me, y, "|", ms=4, mew=1.0, color=c)
        b.plot(mo, y, "x", ms=2.6, mew=0.7, color=c)
    for ax in axes:
        ax.set_xlim(0, 1)
        xgrid(ax)
    a.set_xticks([0, 0.25, 0.5, 0.75])
    b.set_xticks([0.25, 0.5, 0.75, 1.0])
    a.set_xlabel("Rule-keeping index,\nthree wordings")
    b.set_xlabel("By source")
    h = [Line2D([], [], marker="+", ls="", color="0.2", ms=3.5, label="canonical wording"),
         Line2D([], [], marker="|", ls="--", color="0.25", lw=0.6, ms=4, label="MoralExceptQA, people"),
         Line2D([], [], marker="x", ls=":", color="0.25", lw=0.6, ms=3, mew=0.7, label="MoCa, people")]
    legend_signal(fig, y=-0.03, ncol=6)
    fig.legend(handles=h, loc="upper center", ncol=3, fontsize=5.2, frameon=False, bbox_to_anchor=(0.5, -0.065),
               handletextpad=0.3, columnspacing=0.9, handlelength=2.2)
    save(fig, "a_rki")


def fig_h3a() -> None:
    h = rd("d_h3a_tests_pooled")
    h = h[(h.family == "H3a") & (h.estimand == "variant_mean") & (h.status == "ok")]
    chats = ["s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"]
    cols = ["Qwen3-0.6B", "Qwen3.6-35B-\nA3B", "Qwen3.6-35B-\nA3B, thinking"]
    rows = model_rows(keys=TYPED)
    vals, star = {}, {}
    for kind, k in rows:
        if kind == "head":
            continue
        for b, c in zip(chats, cols):
            x = one(h, config_a=k, config_b=b)
            vals[(k, c)] = np.nan if x is None else x["diff"]
            star[(k, c)] = x is not None and x.p_primary_holm < SIG
    set_style()
    fig, axes, ys = model_fig(rows, 1, COL_W * 0.78, extra=0.45)
    heat(axes[0], rows, ys, cols, vals, TwoSlopeNorm(vcenter=0, vmin=-0.5, vmax=0.5), DIV,
         lambda v: f3(v) if v < 0 else "+" + f3(v), star=star, fs=4.8)
    axes[0].set_xlabel("Typed minus chat model, rule-keeping index", fontsize=6.2)
    save(fig, "a_h3a")


# ----------------------------------------------------------------------------- J: surface edits
def fig_memo() -> None:
    m = rd("g_memorisation_pooled").set_index("config")
    src = {k: ("mammoth_27b_q92" if k == "mammoth_27b" else k) for k in ORDER}
    keys = [k for k in ORDER if src[k] in m.index and m.loc[src[k], "n"] > 0]
    rows = model_rows(keys=keys)
    set_style()
    fig, axes, ys = model_fig(rows, 2, COL_W, [1.4, 1], extra=0.5, wspace=0.1)
    for (kind, k), y in zip(rows, ys):
        if kind == "head":
            continue
        r = m.loc[src[k]]
        ci_line(axes[0], r.d_jsd_lo, r.d_jsd_hi, y, k)
        mark(axes[0], r.d_jsd, y, k)
        axes[1].barh(y, r.flip_rate, height=0.7, color=GROUP_COL[GRP[k]], alpha=1 if k in SIGNAL else 0.45, lw=0)
    axes[0].axvline(0, color="k", lw=0.5)
    axes[0].set_xlabel("Change in JSD, edited\nminus original text")
    axes[1].set_xlim(0, 0.25)
    axes[1].set_xlabel("Share of items whose\npreferred option changes")
    for ax in axes:
        xgrid(ax)
    legend_signal(fig, y=-0.035, ncol=6)
    save(fig, "a_memo")


# ----------------------------------------------------------------------------- L: size
def fig_size_corr() -> None:
    sz = pd.read_csv(GEN / "size_correlations.csv")
    sets = [("All typed models of known size", "total", "All of known size"),
            ("Exact sizes only (weights)", "total", "Size read from weights"),
            ("Qwen3.5 backbone", "total", "Qwen3.5 backbone"),
            ("d3 family", "total", "d3 family")]
    measures = list(dict.fromkeys(sz.metric))
    set_style()
    fig, axes = plt.subplots(1, len(sets), figsize=(FULL_W, 0.125 * len(measures) + 0.55), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    ys = -np.arange(len(measures))
    for ax, (sname, x, title) in zip(axes, sets):
        r = sz[(sz.set == sname) & (sz.x == x)].set_index("metric")
        n = int(r.n.max())
        for m, y in zip(measures, ys):
            q = r.loc[m]
            s = np.isfinite(q.p_holm) and q.p_holm < SIG
            ax.plot([q.lo, q.hi], [y, y], color=INK, lw=0.7, alpha=0.6)
            ax.plot(q.rho, y, "o", ms=3, mec=INK, mfc=INK if s else "white", mew=0.7)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlim(-1.05, 1.05)
        ax.set_title(f"{title} ($n$ = {n})", fontsize=6.2)
        xgrid(ax)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Spearman $\\rho$ with log size", fontsize=6)
    axes[0].set_yticks(ys)
    lab = {"log10 temperature": "Temperature (log)", "Flip: text edits": "Flip: surface edits",
           "MM pets shift": "Moral Machine: pets shift", "MM profile distance": "Moral Machine: factor distance"}
    axes[0].set_yticklabels([lab.get(m, m) for m in measures], fontsize=5.6)
    h = [Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=3, label="Holm $p<0.05$ within the set"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.7, ms=3, label="not significant")]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=5.6, frameon=False, bbox_to_anchor=(0.55, -0.0))
    save(fig, "a_size_corr")


# ----------------------------------------------------------------------------- M: similar errors
def fig_errcorr() -> None:
    ec = rd("c_error_correlation_pooled")
    keys = [k for gkey, _ in GROUPS for k in ordered(meta, gkey)]
    n = len(keys)
    idx = {k: i for i, k in enumerate(keys)}
    M = np.full((n, n), np.nan)
    for r in ec.itertuples():
        if r.config_a in idx and r.config_b in idx:
            i, j = idx[r.config_a], idx[r.config_b]
            M[max(i, j), min(i, j)] = r.pearson_r
    set_style()
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.98))
    norm = TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i):
            v = M[i, j]
            if np.isfinite(v):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=DIV(norm(v)), edgecolor="white", lw=0.3))
    bounds = np.cumsum([len(ordered(meta, g)) for g, _ in GROUPS])[:-1]
    for b in bounds:
        ax.plot([-0.5, b - 0.5], [b - 0.5, b - 0.5], color="0.3", lw=0.5)
        ax.plot([b - 0.5, b - 0.5], [b - 0.5, n - 0.5], color="0.3", lw=0.5)
    ax.set_xlim(-0.5, n - 1.5)
    ax.set_ylim(n - 0.5, 0.5)
    ax.set_yticks(range(1, n))
    ax.set_yticklabels([nm(k) for k in keys[1:]], fontsize=4.6)
    ax.set_xticks(range(n - 1))
    ax.set_xticklabels([nm(k) for k in keys[:-1]], fontsize=4.6, rotation=90)
    ax.tick_params(length=0, pad=1)
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIV)
    cax = fig.add_axes([0.62, 0.86, 0.3, 0.018])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Correlation of signed errors", fontsize=5.4)
    cb.ax.tick_params(labelsize=5, length=1.5)
    cb.outline.set_linewidth(0.3)
    save(fig, "a_errcorr")


def main() -> int:
    global meta, GRP, SIGNAL
    meta = pd.read_csv(META)
    GRP = meta.set_index("config").group
    pu = pd.read_csv(GEN / "paired_vs_uniform.csv")
    SIGNAL = signal_configs(pu)
    fig_splits()
    fig_vs_uniform(pu)
    fig_agreement()
    fig_confidence()
    fig_calibration()
    fig_sources()
    fig_wording()
    fig_formats()
    fig_mm()
    fig_amce()
    fig_rki()
    fig_h3a()
    fig_memo()
    # fig_size_corr() replaced by the size tables of analysis/acl_revision_tables.py (language-model sizes)
    fig_errcorr()
    print(f"[acl appendix figures] written to {FIG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
