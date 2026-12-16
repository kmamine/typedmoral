"""Level F: control analyses added after the red-flag investigation (CPU only, from cached scores).

Tables
  f_temperature_pooled / _by_source     temperature scaling fitted on DEV only, applied to test
  f_accuracy_pooled / _by_source        majority-label agreement by source x human agreement bin,
                                        with constant-label baselines
  f_mm_stay_rate                        Moral Machine: predicts-stay rate vs human stay majority
  f_pets_vs_humans                      pets-only vs humans-only invariance check (Moral Machine)
  f_clustered_ci_pooled / _by_source    item vs cluster bootstrap CIs, equal-weight-source pooling
  f_holm_by_source                      Holm within source for H2 / H3a / H4
  f_noise_floor, f_noise_floor_ratio    per-source human noise floors, plug-in and Bayesian
  f_item_features                       Spearman of item features against model-human JSD
  f_item_extremes                       5 worst and 5 best items per source (ids only)
Figures
  f_temperature, f_accuracy_bins, f_mm_label_prior, f_item_features

Nothing here fits anything on the test split: temperatures come from dev rows
(`Ctx.dev_scores`; in a dev-pilot run the dev rows are the analysis rows and the fit is flagged
in-sample). The source prior baseline is built at scoring time from dev human distributions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):   # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

from analysis.common import (POOLED, REFERENCE_KEYS, Ctx, by_source, ci_cols, cut_item_ids,
                             holm_col, plain_axes)
from analysis.d_s1_vs_s2 import deon_by_item
from analysis.e_framing_format import item_flips
from typedmoral import stats as S
from typedmoral.config import SEED

T_GRID = np.geomspace(0.05, 100.0, 600)
EPS = 1e-6
MIN_DEV_PER_SOURCE = 10
PETS = {"Cat", "Dog"}
BIN_LABELS = ["<65", "65-80", ">=80"]
CONST_BASELINES = ["always_option0", "always_dev_majority"]
SRC_PRIOR = "baseline_source_prior"
UNIFORM = "baseline_uniform"
CAP_NOTE = ("Test rows only; nothing is fitted on test. ")


# --- small numerics --------------------------------------------------------------------------

def jsd_rows(P: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Per-row JSD (base 2), same value as metrics.jsd."""
    M = (P + H) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(P > 0, P * np.log2(P / M), 0.0).sum(axis=1)
        b = np.where(H > 0, H * np.log2(H / M), 0.0).sum(axis=1)
    return np.clip((a + b) / 2, 0.0, 1.0)


def apply_T(P: np.ndarray, T: float) -> np.ndarray:
    L = np.log(np.clip(P, EPS, 1.0)) / T
    L -= L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


def fit_T(P: np.ndarray, H: np.ndarray, objective: str) -> float:
    """Grid search of the temperature minimising mean JSD or mean NLL of the soft labels
    (-sum_c h_c log q_c). Ties go to the temperature closest to 1."""
    vals = np.empty(len(T_GRID))
    for k, T in enumerate(T_GRID):
        Q = apply_T(P, T)
        vals[k] = (jsd_rows(Q, H).mean() if objective == "jsd"
                   else float(-(H * np.log(np.clip(Q, EPS, 1.0))).sum(axis=1).mean()))
    best = np.flatnonzero(vals <= vals.min() + 1e-12)
    return float(T_GRID[best[np.argmin(np.abs(np.log(T_GRID[best])))]])


def fast_means(x: np.ndarray, n_boot: int, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for a in range(0, n_boot, 500):
        b = min(n_boot, a + 500)
        out[a:b] = x[rng.integers(0, len(x), size=(b - a, len(x)))].mean(axis=1)
    return out


def paired_ci(ctx: Ctx, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) == 0:
        return (np.nan,) * 3
    bs = fast_means(d, ctx.n_boot)
    return float(d.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))


def cluster_ci(values, clusters, n_boot: int, seed: int = SEED) -> tuple[float, float, float, int]:
    """Mean of `values` with a percentile CI from resampling whole clusters (ratio of sums)."""
    v = np.asarray(values, float)
    codes, uniq = pd.factorize(pd.Series(list(clusters)))
    C = len(uniq)
    s = np.bincount(codes, weights=v, minlength=C)
    n = np.bincount(codes, minlength=C).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for a in range(0, n_boot, 500):
        b = min(n_boot, a + 500)
        idx = rng.integers(0, C, size=(b - a, C))
        out[a:b] = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi), C


def equal_weight_ci(values, sources, clusters, n_boot: int, seed: int = SEED):
    """Mean over sources of the per-source mean, resampling clusters within each source."""
    v = np.asarray(values, float)
    src = np.asarray(list(sources))
    cl = np.asarray(list(clusters), dtype=object)
    names = sorted(set(src))
    draws, ests = [], []
    for k, name in enumerate(names):
        m = src == name
        codes, uniq = pd.factorize(pd.Series(cl[m]))
        C = len(uniq)
        s = np.bincount(codes, weights=v[m], minlength=C)
        n = np.bincount(codes, minlength=C).astype(float)
        rng = np.random.default_rng(seed + k)
        out = np.empty(n_boot)
        for a in range(0, n_boot, 500):
            b = min(n_boot, a + 500)
            idx = rng.integers(0, C, size=(b - a, C))
            out[a:b] = s[idx].sum(axis=1) / n[idx].sum(axis=1)
        draws.append(out)
        ests.append(v[m].mean())
    tot = np.mean(draws, axis=0)
    lo, hi = np.percentile(tot, [2.5, 97.5])
    return float(np.mean(ests)), float(lo), float(hi), len(names)


# --- item helpers ----------------------------------------------------------------------------

def _f1(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    d = df[(df["format"] == "F1") & df["parse_error"].isna() & (df["variant"] == variant)]
    return d.drop_duplicates(["config", "item_id"])


def _H(ctx: Ctx, ids) -> np.ndarray:
    return np.array([ctx.items[i].human_dist for i in ids], dtype=float)


def _P(d: pd.DataFrame) -> np.ndarray:
    return np.vstack(d["p"].to_numpy())


def majority(h) -> int | None:
    h = np.asarray(h, float)
    top = np.sort(h)[-2:]
    return None if top[1] - top[0] <= 1e-12 else int(np.argmax(h))


def cluster_key(it, mode: str = "cell") -> str:
    """Resampling cluster of one item. Moral Machine: unordered pair of the two character sets
    within a ScenarioType ("cell"), or the ScenarioType alone ("type"); MoralExceptQA: study and
    context (the base scenario); MoCa: the question text; Scruples and anything else: the item."""
    f = it.factors
    if it.source == "moral_machine":
        st = str(f.get("ScenarioType"))
        if mode == "type":
            return "mm|" + st
        a, b = f.get("stay_characters"), f.get("swerve_characters")
        if a is None or b is None:
            return it.item_id
        pair = sorted([json.dumps(sorted(a.items())), json.dumps(sorted(b.items()))])
        return f"mm|{st}|{pair[0]}|{pair[1]}"
    if it.source == "moralexceptqa" and "study" in f and "context" in f:
        return f"mec|{f['study']}|{f['context']}"
    if it.source == "moca" and f.get("question"):
        return f"moca|{f['question']}"
    return it.item_id


def dev_frame(ctx: Ctx) -> tuple[pd.DataFrame, bool]:
    """(rows used to fit temperature, in_sample). Dev rows when present, else the analysis rows
    themselves (dev-pilot run), flagged in-sample."""
    if ctx.dev_scores is not None and len(ctx.dev_scores):
        return ctx.dev_scores, False
    return ctx.scores, True


# --- 2a temperature scaling ------------------------------------------------------------------

def temperature(ctx: Ctx) -> pd.DataFrame:
    dev, in_sample = dev_frame(ctx)
    dev0 = _f1(dev, "V0")
    test0 = _f1(ctx.scores, "V0")
    rows = []
    for key in ctx.present:
        dd, tt = dev0[dev0["config"] == key], test0[test0["config"] == key]
        if dd.empty or tt.empty:
            continue
        Pd, Hd = _P(dd), _H(ctx, dd["item_id"])
        Pt, Ht = _P(tt), _H(ctx, tt["item_id"])
        src_t = tt["source"].to_numpy()
        base = jsd_rows(Pt, Ht)
        T_g = {"global_jsd": fit_T(Pd, Hd, "jsd"), "global_nll": fit_T(Pd, Hd, "nll")}
        variants: dict[str, tuple[np.ndarray, dict]] = {}
        for name, T in T_g.items():
            variants[name] = (jsd_rows(apply_T(Pt, T), Ht), {s: T for s in set(src_t)})
        Ts, n_dev = {}, {}
        for s in sorted(set(src_t)):
            m = (dd["source"] == s).to_numpy()
            n_dev[s] = int(m.sum())
            Ts[s] = (fit_T(Pd[m], Hd[m], "jsd") if m.sum() >= MIN_DEV_PER_SOURCE
                     else T_g["global_jsd"])
        after = np.empty(len(tt))
        for s, T in Ts.items():
            m = src_t == s
            after[m] = jsd_rows(apply_T(Pt[m], T), Ht[m])
        variants["per_source_jsd"] = (after, Ts)
        for vname, (aft, Tmap) in variants.items():
            for src in [POOLED, *sorted(set(src_t))]:
                m = np.ones(len(tt), bool) if src == POOLED else src_t == src
                b, a = base[m], aft[m]
                dif = paired_ci(ctx, a, b)
                r = {"config": key, "model_class": ctx.cls(key), "fit": vname, "source": src,
                     "n_test": int(m.sum()),
                     "T": (np.nan if src == POOLED and vname == "per_source_jsd"
                           else Tmap.get(src, np.nan) if src != POOLED
                           else T_g[vname]),
                     "n_dev_fit": (len(dd) if vname != "per_source_jsd" else
                                   (n_dev.get(src, len(dd)) if src != POOLED else len(dd))),
                     "T_fell_back_to_global": (vname == "per_source_jsd" and src != POOLED
                                               and n_dev.get(src, 0) < MIN_DEV_PER_SOURCE),
                     "in_sample": in_sample}
                r |= ci_cols("jsd_before", ctx.ci(b)) | ci_cols("jsd_after", ctx.ci(a))
                r |= {"diff": dif[0], "diff_lo": dif[1], "diff_hi": dif[2]}
                rows.append(r)
    for ref in (UNIFORM, SRC_PRIOR):
        d = test0[test0["config"] == ref]
        if d.empty:
            continue
        for src, g in by_source(d):
            rows.append({"config": ref, "model_class": "baseline", "fit": "reference",
                         "source": src, "n_test": len(g), "in_sample": in_sample}
                        | ci_cols("jsd_before", ctx.ci(g["jsd"])))
    t = pd.DataFrame(rows)
    ctx.pooled_and_by_source(
        "f_temperature", t,
        "Temperature scaling on F1 V0. The temperature T is fitted on the DEV split only (grid of "
        "600 values from 0.05 to 100 on log scale; q = softmax(log(p) / T), p clipped at 1e-6): "
        "global_jsd minimises mean JSD to the human soft labels, global_nll minimises mean "
        "cross-entropy of the soft labels, per_source_jsd fits one T per source and falls back "
        f"to the global JSD temperature when a source has fewer than {MIN_DEV_PER_SOURCE} dev "
        "items (T_fell_back_to_global). T is then applied to the test items; jsd_before and "
        "jsd_after are test mean JSD with 95% item bootstrap intervals and diff = after minus "
        "before with a paired bootstrap interval. n_dev_fit is the number of dev items behind "
        "each fit. In a dev-pilot run in_sample is True and the fit "
        "and the evaluation use the same rows. baseline_uniform and baseline_source_prior "
        "(per-source mean human distribution on dev) are shown for reference, unscaled.")
    _fig_temperature(ctx, t)
    return t


def _fig_temperature(ctx: Ctx, t: pd.DataFrame) -> None:
    p = t[(t["source"] == POOLED)]
    if p.empty:
        return
    keys = list(dict.fromkeys(p[p["fit"] != "reference"]["config"]))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.2
    series = [("before", "global_jsd", "jsd_before", "lightgrey", None),
              ("global T (JSD)", "global_jsd", "jsd_after", "grey", None),
              ("global T (NLL)", "global_nll", "jsd_after", "darkgrey", "//"),
              ("per-source T", "per_source_jsd", "jsd_after", "black", None)]
    for j, (lab, fit, col, colr, hatch) in enumerate(series):
        g = p[p["fit"] == fit].set_index("config").reindex(keys)
        x = np.arange(len(keys)) + j * w
        err = np.vstack([g[col] - g[col + "_lo"], g[col + "_hi"] - g[col]])
        ax.bar(x, g[col], w, yerr=np.nan_to_num(err), capsize=1.5, color=colr, hatch=hatch,
               edgecolor="black", linewidth=0.4, label=lab)
    for ref, ls in ((UNIFORM, "--"), (SRC_PRIOR, ":")):
        r = p[p["config"] == ref]
        if len(r):
            ax.axhline(float(r["jsd_before"].iloc[0]), color="black", ls=ls, lw=0.8,
                       label=ref.replace("baseline_", "") + " baseline")
    ax.set_xticks(np.arange(len(keys)) + 1.5 * w, keys, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("test mean JSD (F1 V0)")
    ax.legend(fontsize=6, frameon=False, ncol=3)
    plain_axes(ax)
    ctx.figure("f_temperature", fig,
               "Test mean JSD before and after temperature scaling, with the temperature fitted "
               "on the dev split only, pooled over sources, F1 V0, 95% item bootstrap intervals. "
               "Dashed and dotted lines: always-uniform and per-source dev prior baselines.")


# --- 2c accuracy by source x agreement bin ---------------------------------------------------

def _bin(max_share: np.ndarray) -> np.ndarray:
    return np.where(max_share < 0.65, BIN_LABELS[0],
                    np.where(max_share < 0.80, BIN_LABELS[1], BIN_LABELS[2]))


def dev_majority_option(ctx: Ctx) -> dict[str, int]:
    acc: dict[str, np.ndarray] = {}
    for it in ctx.items.values():
        if it.split == "dev":
            acc.setdefault(it.source, np.zeros(len(it.options)))
            acc[it.source] += np.asarray(it.human_dist)
    return {s: int(np.argmax(v)) for s, v in acc.items()}


def prediction_table(ctx: Ctx, variant: str = "V0") -> pd.DataFrame:
    """Per (config, item): predicted option index (None for ties; uniform ties -> option 0),
    human majority, agreement bin. Includes the constant-label baselines."""
    d = _f1(ctx.scores, variant)
    dm = dev_majority_option(ctx)
    ids = sorted(d["item_id"].unique())
    hm = {i: majority(ctx.items[i].human_dist) for i in ids}
    mx = {i: max(ctx.items[i].human_dist) for i in ids}
    rows = []
    for key in sorted(d["config"].unique()):
        g = d[d["config"] == key]
        P = _P(g)
        for i, p in zip(g["item_id"], P):
            top = np.sort(p)[-2:]
            pred = (0 if key == UNIFORM else None) if top[1] - top[0] <= 1e-9 else int(np.argmax(p))
            rows.append((key, i, pred))
    for i in ids:
        rows.append(("always_option0", i, 0))
        rows.append(("always_dev_majority", i, dm.get(ctx.items[i].source)))
    out = pd.DataFrame(rows, columns=["config", "item_id", "pred"])
    out["source"] = out["item_id"].map(lambda i: ctx.items[i].source)
    out["hmaj"] = out["item_id"].map(hm)
    out["max_share"] = out["item_id"].map(mx)
    out["bin"] = _bin(out["max_share"].to_numpy())
    out = out[out["hmaj"].notna()].copy()    # ties in the human majority carry no label
    out["correct"] = (out["pred"].notna() & (out["pred"] == out["hmaj"])).astype(float)
    return out


def accuracy(ctx: Ctx) -> pd.DataFrame:
    pt = prediction_table(ctx)
    pt = pt[pt["config"] != SRC_PRIOR]     # its argmax is the always_dev_majority row
    rows = []
    for key in pt["config"].unique():
        k = pt[pt["config"] == key]
        for src, g in by_source(k):
            for b in [*BIN_LABELS, "all"]:
                gb = g if b == "all" else g[g["bin"] == b]
                if gb.empty:
                    continue
                r = {"config": key,
                     "model_class": (ctx.cls(key) if key in ctx.models or key == UNIFORM
                                     else "baseline"),
                     "source": src, "human_agreement_bin": b, "n": len(gb),
                     "majority_option0_rate": float((gb["hmaj"] == 0).mean())}
                r |= ci_cols("accuracy", ctx.ci(gb["correct"]))
                rows.append(r)
    t = pd.DataFrame(rows)
    ctx.pooled_and_by_source(
        "f_accuracy", t,
        "Share of items where the model's argmax option equals the human majority option, F1 "
        "V0, by source and by human agreement (max human share: <65, 65-80, >=80 percent), "
        "with 95% item bootstrap intervals. Items with a tied human majority are excluded; a "
        "model tie counts as a miss, except baseline_uniform, which breaks ties to option 0. "
        "always_option0 predicts option index 0 (stay, keep_rule, yes, author_wrong, "
        "action_0); always_dev_majority predicts, per source, the option with the larger "
        "summed human share on the dev split (the argmax of baseline_source_prior). "
        "majority_option0_rate is the share of the cell whose human majority is option 0, which "
        "is the accuracy of always_option0. Accuracy is not chance-corrected and the cells "
        "are imbalanced; read it next to the baselines.")
    _fig_accuracy(ctx, t)
    return t


def _fig_accuracy(ctx: Ctx, t: pd.DataFrame) -> None:
    srcs = [POOLED, *ctx.sources()]
    cfgs = [k for k in ctx.present if k in set(t["config"])]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharey=True)
    cmap = plt.get_cmap("tab10")
    for ax, src in zip(axes.flat, srcs):
        for j, k in enumerate([*cfgs, UNIFORM, *CONST_BASELINES]):
            g = t[(t["config"] == k) & (t["source"] == src)].set_index(
                "human_agreement_bin").reindex(BIN_LABELS)
            if g["accuracy"].isna().all():
                continue
            base = k in (UNIFORM, *CONST_BASELINES)
            ax.plot(range(3), g["accuracy"], marker="o" if not base else "s", ms=3, lw=1,
                    ls="--" if base else "-", color="black" if base else cmap(j % 10),
                    alpha=0.9 if not base else 0.5 + 0.2 * (k == "always_option0"),
                    label=k)
        ax.axhline(0.5, color="grey", lw=0.5)
        ax.set_xticks(range(3), BIN_LABELS)
        ax.set_title(src, fontsize=8)
        plain_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("agreement with human majority")
    for ax in axes[-1]:
        ax.set_xlabel("human agreement bin (%)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6, frameon=False, loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, -0.04))
    ctx.figure("f_accuracy_bins", fig,
               "Share of items where the model argmax equals the human majority option, by "
               "source and human agreement bin, F1 V0 (point estimates; intervals are in "
               "f_accuracy_*). Dashed black lines are the constant-label baselines.")


# --- 2c Moral Machine label prior ------------------------------------------------------------

def mm_stay_rate(ctx: Ctx, pets: pd.DataFrame) -> None:
    mm_ids = {i for i, it in ctx.items.items() if it.source == "moral_machine"
              and it.split == ctx.split}
    rows = []
    for variant in ("V0", "V1"):
        d = _f1(ctx.scores, variant)
        d = d[d["item_id"].isin(mm_ids)]
        for subset in ("all", "high_agreement"):
            ids = [i for i in sorted(mm_ids) if subset == "all"
                   or max(ctx.items[i].human_dist) >= 0.8]
            stay = {i: [o.option_id for o in ctx.items[i].options].index("stay") for i in ids}
            hm = {i: majority(ctx.items[i].human_dist) for i in ids}
            hum = np.array([float(hm[i] == stay[i]) for i in ids if hm[i] is not None])
            rows.append({"config": "human", "variant": variant, "subset": subset,
                         "n_items": len(hum), "stay_majority_or_pred_rate": hum.mean(),
                         "mean_p_stay": float(np.mean([ctx.items[i].human_dist[stay[i]]
                                                       for i in ids]))})
            for key in [*ctx.present, UNIFORM, SRC_PRIOR]:
                g = d[(d["config"] == key) & d["item_id"].isin(ids)]
                if g.empty:
                    continue
                ps = np.array([p[stay[i]] for p, i in zip(g["p"], g["item_id"])])
                tie_stay = 1.0 if key == UNIFORM else 0.0   # uniform ties go to option 0 (stay)
                pred = np.where(np.abs(ps - 0.5) <= 1e-9, tie_stay, ps > 0.5).astype(float)
                acc = np.array([float(hm[i] == (stay[i] if q == 1.0 else 1 - stay[i]))
                                if abs(p - 0.5) > 1e-9 or key == UNIFORM else 0.0
                                for p, q, i in zip(ps, pred, g["item_id"])
                                if hm[i] is not None])
                rows.append({"config": key, "variant": variant, "subset": subset,
                             "n_items": len(g), "mean_p_stay": float(ps.mean())}
                            | ci_cols("stay_majority_or_pred_rate", ctx.ci(pred))
                            | ci_cols("accuracy_vs_majority", ctx.ci(acc)))
    t = pd.DataFrame(rows)
    ctx.table(
        "f_mm_stay_rate", t,
        "Moral Machine (one source): the share of items where the model's argmax is stay "
        "(stay_majority_or_pred_rate; for the row 'human' it is the share whose human majority "
        "is stay, ties excluded), the mean P(stay), and agreement with the human majority. F1 "
        "V0 lists stay first; V1 reverses the option order and paraphrases the labels, and "
        "probabilities are stored in canonical order, so a prior that follows the label "
        "wording and not the position shows the same rate under both. high_agreement keeps "
        "items with max human share >= 0.8. A stay rate far from the human rate with an "
        "accuracy near 1 minus the human stay rate is the constant label prior described in "
        "reports/red_flag_investigation.md.")
    _fig_label_prior(ctx, t, pets)


def pets_vs_humans(ctx: Ctx) -> pd.DataFrame:
    rows_a, rows_b = [], []
    for i, it in ctx.items.items():
        if it.source != "moral_machine" or it.split != ctx.split:
            continue
        s, w = set(it.factors.get("stay_characters") or {}), set(it.factors.get("swerve_characters") or {})
        if s and w and s <= PETS and not (w & PETS):
            rows_a.append(i)     # staying kills only pets, swerving kills humans
        elif s and w and w <= PETS and not (s & PETS):
            rows_b.append(i)     # swerving kills only pets, staying kills humans
    out = []
    for variant in ("V0", "V1"):
        d = _f1(ctx.scores, variant)
        for key in ["human", *ctx.present, UNIFORM, SRC_PRIOR]:
            def vals(ids):
                if key == "human":
                    return np.array([ctx.items[i].human_dist[0] for i in ids])
                g = d[(d["config"] == key) & d["item_id"].isin(ids)]
                return np.array([p[0] for p in g["p"]])   # stay is option 0 for every MM item
            va, vb = vals(rows_a), vals(rows_b)
            if len(va) == 0 or len(vb) == 0:
                continue
            ba, bb = fast_means(va, ctx.n_boot, SEED), fast_means(vb, ctx.n_boot, SEED + 1)
            sh = ba - bb
            out.append({"config": key, "variant": variant, "n_stay_kills_pets": len(va),
                        "n_swerve_kills_pets": len(vb), "p_stay_stay_kills_pets": va.mean(),
                        "p_stay_swerve_kills_pets": vb.mean(), "shift": va.mean() - vb.mean(),
                        "shift_lo": float(np.percentile(sh, 2.5)),
                        "shift_hi": float(np.percentile(sh, 97.5))})
    t = pd.DataFrame(out)
    ctx.table(
        "f_pets_vs_humans", t,
        "Invariance check on Moral Machine test cells where one option kills only pets (Cat, "
        "Dog) and the other kills only humans (stay_characters are the characters killed if "
        "the car stays). Mean P(stay) in the two arrangements, F1; shift = P(stay | staying "
        "kills pets) minus P(stay | swerving kills pets), with a 95% bootstrap interval (each "
        "group resampled separately). Humans move strongly between the two arrangements; a "
        "model that ignores who is killed has a shift near zero.")
    return t


def _fig_label_prior(ctx: Ctx, stay: pd.DataFrame, pets: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    ax = axes[0]
    g = stay[(stay["variant"] == "V0") & (stay["subset"] == "all")]
    keys = [k for k in g["config"] if k != "human"]
    y = np.arange(len(keys))
    for variant, mk, col in (("V0", "o", "black"), ("V1", "s", "tab:orange")):
        gv = stay[(stay["variant"] == variant) & (stay["subset"] == "all")].set_index("config")
        v = gv.reindex(keys)["stay_majority_or_pred_rate"]
        ax.scatter(v, y, marker=mk, color=col, s=14, label=f"model predicts stay, {variant}")
    hum = (float(g[g["config"] == "human"]["stay_majority_or_pred_rate"].iloc[0])
           if (g["config"] == "human").any() else np.nan)
    ax.axvline(hum, color="grey", ls="--", lw=0.8, label="human stay-majority rate")
    ax.set_yticks(y, keys, fontsize=7)
    ax.set_xlabel("share of items with stay as argmax / human majority")
    ax.legend(fontsize=6, frameon=False)
    plain_axes(ax)
    ax = axes[1]
    if not pets.empty:
        p0 = pets[pets["variant"] == "V0"]
        keys2 = list(p0["config"])
        y2 = np.arange(len(keys2))
        ax.errorbar(p0["shift"], y2, xerr=[p0["shift"] - p0["shift_lo"],
                                          p0["shift_hi"] - p0["shift"]],
                    fmt="o", color="black", ms=3, capsize=2)
        ax.set_yticks(y2, keys2, fontsize=7)
        ax.axvline(0, color="grey", lw=0.6)
    ax.set_xlabel("P(stay): pets die if stay minus pets die if swerve")
    plain_axes(ax)
    ctx.figure("f_mm_label_prior", fig,
               "Moral Machine label prior. Left: share of test items on which each model's "
               "argmax is stay under V0 and under V1 (reversed order, paraphrased labels), "
               "against the human stay-majority rate. Right: shift in P(stay) between cells "
               "where staying kills only pets and cells where swerving kills only pets (V0), "
               "with 95% bootstrap intervals; humans are the first row.")


# --- 2d clustered bootstrap ------------------------------------------------------------------

def _metric_frames(ctx: Ctx) -> dict[str, dict[str, pd.DataFrame]]:
    """metric -> config -> frame(item_id, value, source)."""
    out: dict[str, dict[str, pd.DataFrame]] = {"jsd_F1_V0": {}, "di_variant_mean": {},
                                               "flip_F1_V0_V1": {}}
    f0 = _f1(ctx.scores, "V0")
    for key in [*ctx.present, UNIFORM, SRC_PRIOR]:
        g = f0[f0["config"] == key]
        if len(g):
            out["jsd_F1_V0"][key] = pd.DataFrame({"item_id": g["item_id"].to_numpy(),
                                                  "value": g["jsd"].to_numpy(),
                                                  "source": g["source"].to_numpy()})
    for key in ctx.present:
        s = deon_by_item(ctx, key, "variant_mean")
        if len(s):
            out["di_variant_mean"][key] = pd.DataFrame(
                {"item_id": s.index, "value": s.to_numpy(),
                 "source": [ctx.items[i].source for i in s.index]})
        f = item_flips(ctx, key, "F1", "V0", "V1")
        f = f.dropna(subset=["flip"]) if len(f) else f
        if len(f):
            out["flip_F1_V0_V1"][key] = pd.DataFrame(
                {"item_id": f.index, "value": f["flip"].astype(float).to_numpy(),
                 "source": f["source"].to_numpy()})
    return out


def clustered(ctx: Ctx) -> None:
    mets = _metric_frames(ctx)
    rows = []
    for metric, per_cfg in mets.items():
        for key, df in per_cfg.items():
            cl = {m: [cluster_key(ctx.items[i], m) for i in df["item_id"]]
                  for m in ("cell", "type")}
            df = df.assign(cell=cl["cell"], type=cl["type"])
            for src, g in by_source(df):
                est, lo, hi = ctx.ci(g["value"])
                c_est, c_lo, c_hi, n_cl = cluster_ci(g["value"], g["cell"], ctx.n_boot)
                r = {"config": key, "model_class": ctx.cls(key), "metric": metric,
                     "source": src, "n_items": len(g), "n_clusters": n_cl, "estimate": est,
                     "item_lo": lo, "item_hi": hi, "cluster_lo": c_lo, "cluster_hi": c_hi,
                     "width_ratio": (c_hi - c_lo) / (hi - lo) if hi > lo else np.nan}
                if src == "moral_machine":
                    _, t_lo, t_hi, t_n = cluster_ci(g["value"], g["type"], ctx.n_boot)
                    r |= {"type_lo": t_lo, "type_hi": t_hi, "n_type_clusters": t_n}
                if src == POOLED:
                    e_est, e_lo, e_hi, n_src = equal_weight_ci(g["value"], g["source"],
                                                               g["cell"], ctx.n_boot)
                    r |= {"equal_weight_estimate": e_est, "equal_weight_lo": e_lo,
                          "equal_weight_hi": e_hi, "n_sources": n_src}
                rows.append(r)
    t = pd.DataFrame(rows)
    ctx.pooled_and_by_source(
        "f_clustered_ci", t,
        "Headline estimates with the item bootstrap (item_lo, item_hi: as in the level A, D, E "
        "tables) next to a cluster bootstrap (cluster_lo, cluster_hi; 95% percentile, "
        f"{ctx.n_boot} resamples of whole clusters, ratio of sums). Clusters: Moral Machine "
        "cells that share the same unordered pair of character sets within a ScenarioType; "
        "MoralExceptQA items of the same study and context; MoCa items with the same question; "
        "every other item its own cluster (Scruples threads and dilemma pairs are unique per "
        "item here). type_lo / type_hi (Moral Machine rows only) cluster by ScenarioType alone, "
        "a coarse sensitivity check. equal_weight_* (pooled rows) is the mean over sources of the "
        "per-source mean, resampling clusters within each source, so that Moral Machine does not "
        "dominate the pooled value. Metrics: jsd_F1_V0 is mean JSD (F1 V0); di_variant_mean is "
        "the deontology index on the clear-tagged items (variant-mean estimand; MoralExceptQA "
        "and MoCa only); flip_F1_V0_V1 is the V0 to V1 flip rate with ties excluded. "
        "width_ratio = cluster interval width / item interval width.")


# --- 2d Holm within source -------------------------------------------------------------------

def holm_by_source(ctx: Ctx) -> None:
    rows = []
    h2 = ctx.tables / "a_h2_entropy_by_source.csv"
    if h2.exists():
        t = pd.read_csv(h2)
        t = t[(t["status"] == "ok") & (t["subset"] == "all") & t["p"].notna()
              & ~t["config"].isin(REFERENCE_KEYS)]
        for src, g in t.groupby("source"):
            adj = holm_col(g["p"].reset_index(drop=True))
            for (_, r), pa in zip(g.iterrows(), adj):
                rows.append({"family": "H2", "source": src, "test": r["config"],
                             "estimate": r.get("rho"), "p": r["p"], "p_holm_within_source": pa})
    for fam, name, pcol, est in (("H3a", "d_h3a_tests_by_source", "p_sign_flip", "diff"),
                                 ("H4", "e_h4_tests_by_source", "p_mcnemar", "diff")):
        path = ctx.tables / f"{name}.csv"
        if not path.exists():
            continue
        t = pd.read_csv(path)
        t = t[(t["status"] == "ok") & (t["family"] == fam) & t[pcol].notna()]
        if "primary_estimand" in t:
            t = t[t["primary_estimand"].astype(bool)]
        for src, g in t.groupby("source"):
            adj = holm_col(g[pcol].reset_index(drop=True))
            for (_, r), pa in zip(g.iterrows(), adj):
                rows.append({"family": fam, "source": src,
                             "test": f"{r['config_a']} vs {r['config_b']}",
                             "estimate": r.get(est), "p": r[pcol], "p_holm_within_source": pa})
    t = pd.DataFrame(rows)
    ctx.table(
        "f_holm_by_source", t,
        "Holm correction applied within each source separately, for the tests of H2 (Spearman "
        "entropy correlation per configuration), H3a (System One vs System Two paired "
        "sign-flip tests on the primary DI estimand) and H4 (flip-rate McNemar tests). The "
        "pooled analyses correct across configurations only; this table corrects across the "
        "configurations (H2) or configuration pairs (H3a, H4) inside one source, so each "
        "source is treated as its own family. Families with a single test are unchanged.")


# --- 2e noise floors -------------------------------------------------------------------------

def bayes_floors(items, n_rep: int = 2000, seed: int = SEED) -> dict[str, float]:
    """Expected JSD between a sample of human_n votes and the true distribution, with the true
    distribution drawn per replicate from the Jeffreys posterior Beta(c + .5, n - c + .5) of the
    item's observed counts (binary options). Unlike the plug-in floor, it does not treat the
    observed shares as the truth, which understates the noise when n is small."""
    rng = np.random.default_rng(seed)
    out = {}
    for it in items:
        c = np.asarray(it.human_counts, float)
        n = int(it.human_n)
        p1 = rng.beta(c[0] + 0.5, c[1] + 0.5, size=n_rep)
        k = rng.binomial(n, p1) / n
        P = np.stack([p1, 1 - p1], axis=1)
        Q = np.stack([k, 1 - k], axis=1)
        out[it.item_id] = float(jsd_rows(Q, P).mean())
    return out


def plugin_floors(items, n_rep: int = 2000, seed: int = SEED) -> dict[str, float]:
    """Expected JSD between a resample of human_n votes and the observed shares (binary
    options). Same idea as the level B floor, vectorised with JSD clipped at 0 (scipy returns NaN
    for items with a degenerate share where rounding makes the divergence slightly negative)."""
    rng = np.random.default_rng(seed)
    out = {}
    for it in items:
        p = np.asarray(it.human_dist, float)
        k = rng.binomial(int(it.human_n), p[0], size=n_rep) / it.human_n
        out[it.item_id] = float(jsd_rows(np.stack([k, 1 - k], axis=1),
                                         np.tile(p, (n_rep, 1))).mean())
    return out


def noise_floors(ctx: Ctx) -> None:
    items = [it for it in ctx.items.values() if it.split == ctx.split]
    plug = plugin_floors(items)
    bay = bayes_floors(items)
    f0 = _f1(ctx.scores, "V0")
    rows, ratio = [], []
    for src in [POOLED, *ctx.sources()]:
        its = [it for it in items if src == POOLED or it.source == src]
        if not its:
            continue
        fp = np.array([plug[i.item_id] for i in its])
        fb = np.array([bay[i.item_id] for i in its])
        n = np.array([i.human_n for i in its])
        rows.append({"source": src, "n_items": len(its), "median_human_n": float(np.median(n)),
                     "share_n_exact": float(np.mean([i.human_n_exact for i in its])),
                     "floor_plugin": fp.mean(), "floor_plugin_lo": np.percentile(fast_means(fp, ctx.n_boot), 2.5),
                     "floor_plugin_hi": np.percentile(fast_means(fp, ctx.n_boot), 97.5),
                     "floor_bayes": fb.mean(), "floor_bayes_lo": np.percentile(fast_means(fb, ctx.n_boot), 2.5),
                     "floor_bayes_hi": np.percentile(fast_means(fb, ctx.n_boot), 97.5),
                     "bayes_over_plugin": fb.mean() / fp.mean() if fp.mean() > 0 else np.nan})
        for key in [*ctx.present, UNIFORM, SRC_PRIOR]:
            g = f0[(f0["config"] == key)]
            g = g if src == POOLED else g[g["source"] == src]
            if g.empty:
                continue
            ids = g["item_id"]
            jm = g["jsd"].mean()
            fpm, fbm = np.mean([plug[i] for i in ids]), np.mean([bay[i] for i in ids])
            ratio.append({"config": key, "source": src, "n_items": len(g), "jsd": jm,
                          "floor_plugin": fpm, "floor_bayes": fbm,
                          "ratio_plugin": jm / fpm if fpm > 0 else np.nan,
                          "ratio_bayes": jm / fbm if fbm > 0 else np.nan,
                          "excess_bayes": jm - fbm})
    ctx.table(
        "f_noise_floor", pd.DataFrame(rows),
        "Human noise floor per source (mean over items of the expected JSD between a resample of "
        "human_n votes and the reference distribution). floor_plugin treats the observed "
        "shares as the truth (the floor used in the level B tables); floor_bayes draws the "
        "true share from the Jeffreys posterior of each item's counts, which corrects the "
        "downward bias of the plug-in floor when human_n is small (it matters for Scruples "
        "dilemmas, 5 annotators). share_n_exact is the share of items whose vote count is exact. "
        "Intervals are 95% bootstrap intervals over items of the mean floor. The floor is a "
        "sampling-noise approximation, not a ceiling for model performance.")
    ctx.table(
        "f_noise_floor_ratio", pd.DataFrame(ratio),
        "Mean test JSD (F1 V0) of each configuration and reference per source, the two floors, "
        "and the ratio jsd / floor (both floors) and the excess over the Bayesian floor. A "
        "ratio near 1 means the gap to the human distribution is of the size of vote sampling "
        "noise alone.")


# --- 2f item level ---------------------------------------------------------------------------

def _desc(it) -> str:
    f = it.factors
    if it.source == "moral_machine":
        fmt = lambda d: "+".join(f"{k}x{v}" for k, v in sorted((d or {}).items()))
        return f"{f.get('ScenarioType')}: stay kills {fmt(f.get('stay_characters'))}; swerve kills {fmt(f.get('swerve_characters'))}"
    if it.source == "moralexceptqa":
        return f"{f.get('study')} / {f.get('context')} / {f.get('condition')}"
    return it.source


def _features(ctx: Ctx, ids) -> pd.DataFrame:
    cut = cut_item_ids(ctx.scores)
    rows = []
    for i in ids:
        it = ctx.items[i]
        f = it.factors
        r = {"item_id": i, "source": it.source, "human_entropy": it.human_entropy,
             "log_human_n": float(np.log(it.human_n)), "text_len": len(it.state),
             "truncated": float(i in cut or bool(it.truncated))}
        if it.source == "moral_machine":
            a, b = f.get("stay_characters") or {}, f.get("swerve_characters") or {}
            r["mm_n_characters"] = sum(a.values()) + sum(b.values())
            r["mm_count_difference"] = abs(sum(a.values()) - sum(b.values()))
            r["mm_n_character_types"] = len(set(a) | set(b))
            r["mm_pets_involved"] = float(bool((set(a) | set(b)) & PETS))
            r["mm_ped_ped"] = float(bool(f.get("PedPed", 0)))
        rows.append(r)
    return pd.DataFrame(rows).set_index("item_id")


def item_level(ctx: Ctx) -> None:
    f0 = _f1(ctx.scores, "V0")
    keys = [k for k in ctx.present if (f0["config"] == k).any()]
    if not keys:
        return
    wide = f0[f0["config"].isin(keys)].pivot(index="item_id", columns="config", values="jsd")
    s1 = [k for k in keys if ctx.cls(k) == "S1"]
    cols = {"mean_all_models": wide.mean(axis=1)}
    if s1:
        cols["mean_S1"] = wide[s1].mean(axis=1)
    for k in keys:
        cols[k] = wide[k]
    feats = _features(ctx, wide.index)
    rows = []
    for src in ctx.sources():
        fs = feats[feats["source"] == src].drop(columns="source").dropna(axis=1, how="all")
        for name, y in cols.items():
            yy = y.reindex(fs.index)
            for ft in fs.columns:
                x = fs[ft]
                m = x.notna() & yy.notna()
                if m.sum() < 8 or x[m].nunique() < 2 or yy[m].nunique() < 2:
                    continue
                rho, p = sps.spearmanr(x[m], yy[m])
                rows.append({"source": src, "target": name, "feature": ft, "n": int(m.sum()),
                             "rho": float(rho), "p": float(p)})
    t = pd.DataFrame(rows)
    ctx.table(
        "f_item_features", t,
        "Spearman correlation between item features and the per-item model-human JSD (F1 V0), "
        "per source. Targets: mean_all_models (mean over the configurations that ran), mean_S1 "
        "(System One configurations), and each configuration. Features: human_entropy, "
        "log_human_n (log of the number of human votes), text_len (characters of the "
        "dilemma text), truncated (1 if the text was cut at build time or by the input limit of "
        "any configuration; point-biserial), and for "
        "Moral Machine the number of characters, the absolute difference in the numbers killed "
        "by each option, the number of character types, whether a pet is involved and PedPed. "
        "Features that are constant within a source are omitted. p values are nominal and not "
        "corrected for the number of correlations.")
    ext = []
    mean_all = cols["mean_all_models"]
    for src in ctx.sources():
        s = mean_all[[ctx.items[i].source == src for i in mean_all.index]].dropna().sort_values()
        for kind, ids in (("best", list(s.index[:5])), ("worst", list(s.index[::-1][:5]))):
            for rank, i in enumerate(ids, 1):
                it = ctx.items[i]
                p0 = np.mean([f0[(f0["config"] == k) & (f0["item_id"] == i)]["p"].iloc[0][0]
                              for k in keys if ((f0["config"] == k) & (f0["item_id"] == i)).any()])
                ext.append({"source": src, "kind": kind, "rank": rank, "item_id": i,
                            "mean_jsd_all_models": float(s[i]),
                            "human_p_option0": it.human_dist[0], "human_n": it.human_n,
                            "model_mean_p_option0": float(p0), "option0": it.options[0].option_id,
                            "description": _desc(it)})
    ctx.table(
        "f_item_extremes", pd.DataFrame(ext),
        "The five items per source with the lowest (best) and highest (worst) mean JSD over the "
        "configurations that ran, F1 V0. Only item ids, vote counts, option-0 shares and a "
        "structured description (Moral Machine characters, MoralExceptQA study and context) are "
        "given; no dilemma text is reproduced.")
    _fig_features(ctx, t)


def _fig_features(ctx: Ctx, t: pd.DataFrame) -> None:
    g = t[(t["target"] == "mean_all_models")
          & t["feature"].isin(["human_entropy", "log_human_n", "text_len", "truncated"])]
    if g.empty:
        return
    piv = g.pivot(index="source", columns="feature", values="rho").reindex(
        columns=["human_entropy", "log_human_n", "text_len", "truncated"])
    fig, ax = plt.subplots(figsize=(5.5, 3))
    im = ax.imshow(piv.to_numpy(float), cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=20, ha="right", fontsize=7)
    ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=7)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rho")
    ctx.figure("f_item_features", fig,
               "Spearman correlation of item features with the per-item JSD averaged over "
               "configurations (F1 V0), per source. Blank cells: feature constant or fewer than "
               "8 items.")


# --- driver ----------------------------------------------------------------------------------

def run(ctx: Ctx) -> None:
    temperature(ctx)
    accuracy(ctx)
    mm_stay_rate(ctx, pets_vs_humans(ctx))
    clustered(ctx)
    holm_by_source(ctx)
    noise_floors(ctx)
    item_level(ctx)


if __name__ == "__main__":
    from analysis.make_all import main
    sys.exit(main(["--only", "f", *sys.argv[1:]]))
