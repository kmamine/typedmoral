"""Level G: local extension runs (order-only V3, paraphrases P1-P5, Moral Machine label ablation).

These variants are scored into a separate parquet (outputs/scores/ext/) so the headline levels
A to F keep the V0 / V1 / V2 design. Exploratory: not part of the original hypothesis families.

Tables
  g_order_paraphrase_pooled / _by_source   flip rate and variant JSD of V0 against V1, V3, P1-P5
                                           and the per-item mean over P1-P5 (F1, F2)
  g_paraphrase_jsd_pooled / _by_source     mean JSD to humans per variant (F1 V0, P1-P5) and the
                                           spread of that mean across variants
  g_paraphrase_rank                        Spearman correlation of the model ranking by JSD
                                           between V0 and each paraphrase (F1, pooled)
  g_mm_labels                              Moral Machine: P(swerve) under V0, V3, L1, L2 against
                                           the human share, and the label-following rate (L1-L2)
  g_temperature_variants_pooled / _by_source   dev V0 temperature applied to every F1 wording
Figures
  g_order_paraphrase, g_paraphrase_jsd, g_mm_labels

`items` = "all" uses every item a configuration has rows for; "s2_subset" restricts every
configuration to the items on which the System Two model ran the paraphrases (300 test items),
so System One and System Two are compared on the same items.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):   # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.common import POOLED, Ctx, by_source, ci_cols, plain_axes, wide
from typedmoral import metrics as M

PARA = ["P1", "P2", "P3", "P4", "P5"]
PAIRS = [("F1", "V1"), ("F1", "V3"), *[("F1", p) for p in PARA], ("F1", "Pmean"),
         ("F2", "V1"), *[("F2", p) for p in PARA], ("F2", "Pmean")]
S2_PARA_KEY = "s2_qwen06_off"


def _ok(ctx: Ctx) -> pd.DataFrame:
    d = ctx.scores
    return d[d["parse_error"].isna() & d["p"].notna()]


def _flips(d: pd.DataFrame, key: str, fmt: str, b: str) -> pd.DataFrame:
    """Per item flip and JSD between V0 and `b` (Pmean: mean over P1-P5 per item)."""
    d = d[(d["config"] == key) & (d["format"] == fmt)]
    w = wide(d)
    if "V0" not in w:
        return pd.DataFrame(columns=["flip", "jsd", "source"])
    targets = PARA if b == "Pmean" else [b]
    parts = []
    for t in targets:
        if t not in w:
            continue
        x = w[["V0", t]].dropna()
        parts.append(pd.DataFrame({
            "flip": [M.flip(a, c) for a, c in zip(x["V0"], x[t])],
            "jsd": [M.jsd(a, c) for a, c in zip(x["V0"], x[t])]}, index=x.index))
    if not parts:
        return pd.DataFrame(columns=["flip", "jsd", "source"])
    f = pd.concat(parts)
    f["flip"] = f["flip"].astype(float)   # None (tie) -> NaN
    if b == "Pmean":
        f = f.groupby(level=0).mean()
    src = d.drop_duplicates("item_id").set_index("item_id")["source"]
    return f.assign(source=src.loc[f.index].to_numpy())


def order_paraphrase(ctx: Ctx, s2_items: set) -> pd.DataFrame:
    d, rows = _ok(ctx), []
    for key in ctx.present:
        for fmt, b in PAIRS:
            f = _flips(d, key, fmt, b)
            for items, g0 in (("all", f), ("s2_subset", f[f.index.isin(s2_items)])):
                if not len(g0):
                    continue
                for src, g in by_source(g0):
                    rows.append({"config": key, "model_class": ctx.cls(key), "format": fmt,
                                 "pair": f"V0-{b}", "items": items, "source": src,
                                 "n": int(g["flip"].notna().sum())}
                                | ci_cols("flip_rate", ctx.ci(g["flip"]))
                                | ci_cols("variant_jsd", ctx.ci(g["jsd"])))
    t = pd.DataFrame(rows)
    ctx.pooled_and_by_source(
        "g_order_paraphrase", t,
        "Exploratory. Flip rate (argmax over canonical option ids differs) and mean JSD between "
        "the V0 distribution and a second variant. V1 reverses the order and paraphrases the "
        "labels; V3 reverses the order only (V0 labels, F1 only); P1-P5 are five fixed "
        "paraphrase templates in canonical order (prompts/paraphrases.yaml); Pmean is the "
        "per-item mean over P1-P5. Tied items excluded from the flip rate. items = s2_subset "
        "restricts every configuration to the 300 test items on which the System Two model ran "
        "the paraphrases. 95% bootstrap intervals over items.")
    return t


def paraphrase_jsd(ctx: Ctx) -> pd.DataFrame:
    d = _ok(ctx)
    d = d[(d["format"] == "F1") & d["variant"].isin(["V0", *PARA])]
    rows = []
    for key in [*ctx.present, *ctx.references]:
        k = d[d["config"] == key]
        for src, g in by_source(k):
            for v, gv in g.groupby("variant"):
                rows.append({"config": key, "model_class": ctx.cls(key), "variant": v,
                             "source": src, "n": len(gv)} | ci_cols("jsd", ctx.ci(gv["jsd"])))
    t = pd.DataFrame(rows)
    if len(t):
        sp = (t[t["variant"].isin(PARA)].groupby(["config", "source"])["jsd"]
              .agg(jsd_para_min="min", jsd_para_max="max", jsd_para_mean="mean").reset_index())
        t = t.merge(sp, on=["config", "source"], how="left")
    ctx.pooled_and_by_source(
        "g_paraphrase_jsd", t,
        "Exploratory. Mean JSD to the human distribution on F1 under the canonical wording (V0) "
        "and each paraphrase template P1-P5, with 95% item bootstrap intervals, and the minimum, "
        "maximum and mean of the five paraphrase means per configuration. The System Two "
        "paraphrase rows cover only its 300-item subset. Reference rows (always uniform, source "
        "prior, positive control) exist for V0 only.")
    rk = []
    pooled = t[(t["source"] == POOLED) & t["config"].isin(ctx.present)] if len(t) else t
    if len(pooled):   # only configurations whose paraphrase rows cover every item of their V0 row
        n = pooled.pivot(index="config", columns="variant", values="n")
        full = [k for k in n.index if "V0" in n and all(p in n and n.loc[k, p] == n.loc[k, "V0"] for p in PARA)]
        pooled = pooled[pooled["config"].isin(full)]
    if len(pooled):
        piv = pooled.pivot(index="config", columns="variant", values="jsd")
        for p in PARA:
            if p in piv and "V0" in piv:
                x = piv[["V0", p]].dropna()
                r = spearmanr(x["V0"], x[p]).statistic if len(x) > 2 else np.nan
                rk.append({"variant": p, "n_configs": len(x), "spearman_vs_V0": r,
                           "best_config": x[p].idxmin(), "best_config_V0": x["V0"].idxmin()})
    ctx.table("g_paraphrase_rank", pd.DataFrame(rk),
              "Exploratory. Spearman correlation between the ranking of configurations by "
              "pooled F1 mean JSD under V0 and under each paraphrase, over the configurations "
              "that ran on every test item (the System Two paraphrase subset is excluded), and "
              "the best configuration under each wording.")
    return t


def mm_labels(ctx: Ctx) -> pd.DataFrame:
    d = _ok(ctx)
    d = d[(d["source"] == "moral_machine") & (d["format"] == "F1")]
    rows = []
    for key in [*ctx.present, *ctx.references]:
        k = d[d["config"] == key]
        if k.empty:
            continue
        sw = k.assign(p_swerve=[p[pk.index("swerve")] for p, pk in zip(k["p"], k["pk"])])
        w = wide(sw, col="p_swerve")
        row = {"config": key, "model_class": ctx.cls(key)}
        for v in ("V0", "V3", "L1", "L2"):
            if v in w:
                row |= ci_cols(f"p_swerve_{v}", ctx.ci(w[v]))
        jw = wide(k, col="jsd")
        for v in ("V0", "L1"):
            if v in jw:
                row |= ci_cols(f"jsd_{v}", ctx.ci(jw[v]))
        pw = wide(k)
        if "L1" in pw and "L2" in pw:
            x = pw[["L1", "L2"]].dropna()
            fl = pd.Series([M.flip(a, b) for a, b in zip(x["L1"], x["L2"])], dtype=float)
            row |= {"n_label_pairs": int(fl.notna().sum())} | ci_cols(
                "label_following", ctx.ci(fl))
        rows.append(row)
    items = sorted({i for i in d["item_id"]})
    hum = [ctx.items[i].human_dist[[o.option_id for o in ctx.items[i].options].index("swerve")]
           for i in items]
    rows.append({"config": "humans", "model_class": "human"} | ci_cols("p_swerve_V0", ctx.ci(hum)))
    t = pd.DataFrame(rows)
    ctx.table("g_mm_labels", t,
              "Exploratory, Moral Machine test items, F1. Mean probability of the swerve option "
              "under V0 (labels Stay in lane / Swerve), V3 (same labels, reversed order), L1 "
              "(content labels naming who is spared, e.g. Spare the pedestrians) and L2 (the L1 "
              "labels swapped between the options while the option descriptions stay in place). "
              "label_following is the share of items whose decision over option ids flips "
              "between L1 and L2, i.e. the model follows the label text rather than the "
              "description. The humans row gives the mean human share choosing swerve. JSD to "
              "humans under V0 and L1. 95% item bootstrap intervals.")
    return t


def temperature_variants(ctx: Ctx, main: pd.DataFrame) -> pd.DataFrame:
    """The global JSD temperature fitted on dev F1 V0 (as in level F), applied unchanged to the
    test rows of every other wording. Nothing is refitted, so this asks whether the V0 fit holds
    when the wording changes."""
    from analysis.f_controls import _H, _P, apply_T, dev_frame, fit_T, jsd_rows
    dev, _ = dev_frame(ctx)
    dev0 = dev[(dev["format"] == "F1") & (dev["variant"] == "V0") & dev["parse_error"].isna()]
    dev0 = dev0.drop_duplicates(["config", "item_id"])
    m = main[(main["format"] == "F1") & (main["variant"] == "V2")]
    d = pd.concat([_ok(ctx), m[m["parse_error"].isna() & m["p"].notna()]])
    d = d[(d["format"] == "F1") & d["variant"].isin(["V0", "V1", "V2", "V3", *PARA])]
    d = d.drop_duplicates(["config", "variant", "item_id"])
    rows = []
    for key in ctx.present:
        dd = dev0[dev0["config"] == key]
        if dd.empty:
            continue
        T = fit_T(_P(dd), _H(ctx, dd["item_id"]), "jsd")
        for v, g in d[d["config"] == key].groupby("variant"):
            before = jsd_rows(_P(g), _H(ctx, g["item_id"]))
            after = jsd_rows(apply_T(_P(g), T), _H(ctx, g["item_id"]))
            g = g.assign(before=before, after=after)
            for src, gs in by_source(g):
                rows.append({"config": key, "model_class": ctx.cls(key), "variant": v,
                             "source": src, "n": len(gs), "T": T}
                            | ci_cols("jsd_before", ctx.ci(gs["before"]))
                            | ci_cols("jsd_after", ctx.ci(gs["after"])))
    t = pd.DataFrame(rows)
    ctx.pooled_and_by_source(
        "g_temperature_variants", t,
        "Exploratory. The global temperature fitted on dev F1 V0 by minimising mean JSD (level F, "
        "global_jsd) applied unchanged to the test F1 rows of each wording: V0, V1 (order reversed, "
        "labels paraphrased), V2 (Option A / B), V3 (order reversed) and the paraphrases P1-P5. "
        "jsd_before and jsd_after are test mean JSD to the human distribution with 95% item "
        "bootstrap intervals. The System Two paraphrase rows cover its 300-item subset.")
    return t


def memorisation(ctx: Ctx) -> pd.DataFrame:
    """V0 against S1 (surface-perturbed source text, typedmoral.perturb) on the F1 items whose
    prompt the perturbation changed. A model that recalls memorised strings should lose more
    agreement with humans under S1 than one that reads the content."""
    d = _ok(ctx)
    d = d[(d["format"] == "F1") & d["variant"].isin(["V0", "S1"])]
    rows = []
    for key in ctx.present:
        k = d[d["config"] == key]
        if "S1" not in set(k["variant"]):
            continue
        cols = ["item_id", "p", "jsd", "prompt_hash"]
        a = k[k["variant"] == "V0"][cols].drop_duplicates("item_id").set_index("item_id")
        b = k[k["variant"] == "S1"][cols].drop_duplicates("item_id").set_index("item_id")
        w = a.join(b, how="inner", lsuffix="_v0", rsuffix="_s1")
        w = w[w["prompt_hash_v0"] != w["prompt_hash_s1"]]
        p0, p1 = w["p_v0"], w["p_s1"]
        g = pd.DataFrame({
            "d_jsd": w["jsd_s1"].astype(float) - w["jsd_v0"].astype(float),
            "jsd_v0": w["jsd_v0"].astype(float), "jsd_s1": w["jsd_s1"].astype(float),
            "flip": [M.flip(a, b) for a, b in zip(p0, p1)],
            "tv": [0.5 * float(np.abs(np.asarray(a) - np.asarray(b)).sum()) for a, b in zip(p0, p1)],
        }, index=w.index)
        g["flip"] = g["flip"].astype(float)
        hum = {i: np.asarray(ctx.items[i].human_dist) for i in g.index}
        maj = {i: (int(np.argmax(h)) if np.sort(h)[-1] > np.sort(h)[-2] else None) for i, h in hum.items()}
        hi = [i for i in g.index if ctx.items[i].agreement_bin == "high" and maj[i] is not None]
        g["agree_v0"] = np.nan
        g["agree_s1"] = np.nan
        for i in hi:
            g.loc[i, "agree_v0"] = float(int(np.argmax(p0[i])) == maj[i])
            g.loc[i, "agree_s1"] = float(int(np.argmax(p1[i])) == maj[i])
        g["source"] = [ctx.items[i].source for i in g.index]
        for src, gs in by_source(g):
            hs = gs.dropna(subset=["agree_v0"])
            rows.append({"config": key, "model_class": ctx.cls(key), "source": src, "n": len(gs),
                         "n_high": len(hs)}
                        | ci_cols("jsd_v0", ctx.ci(gs["jsd_v0"]))
                        | ci_cols("jsd_s1", ctx.ci(gs["jsd_s1"]))
                        | ci_cols("d_jsd", ctx.ci(gs["d_jsd"]))
                        | ci_cols("flip_rate", ctx.ci(gs["flip"]))
                        | ci_cols("tv", ctx.ci(gs["tv"]))
                        | ci_cols("agree_v0", ctx.ci(hs["agree_v0"]))
                        | ci_cols("agree_s1", ctx.ci(hs["agree_s1"]))
                        | ci_cols("d_agree", ctx.ci(hs["agree_s1"] - hs["agree_v0"])))
    t = pd.DataFrame(rows)
    ctx.pooled_and_by_source(
        "g_memorisation", t,
        "Memorisation check. F1 V0 against S1, where S1 applies meaning-preserving surface edits "
        "to the source text (names, contractions, US/UK spelling, number format, Reddit "
        "abbreviations; Moral Machine excluded). Only items whose prompt changed. jsd_v0 and "
        "jsd_s1 are mean JSD to humans, d_jsd the paired difference, flip_rate the share of items "
        "whose top option changes, tv the mean total variation between the two distributions, and "
        "agree_* majority agreement on high-agreement items. 95% item bootstrap intervals.")
    return t


def _figs(ctx: Ctx, op: pd.DataFrame, pj: pd.DataFrame, ml: pd.DataFrame) -> None:
    keys = [k for k in ctx.present]
    t = op[(op["source"] == POOLED) & (op["items"] == "all") & (op["format"] == "F1")]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bars = [("V0-V3", "order only (V3)"), ("V0-Pmean", "paraphrase (mean P1-P5)"),
            ("V0-V1", "order + paraphrase (V1)")]
    wbar = 0.8 / len(bars)
    for j, (pair, lab) in enumerate(bars):
        s = t[t["pair"] == pair].set_index("config").reindex(keys)
        x = np.arange(len(keys)) + (j - 1) * wbar
        ax.bar(x, s["flip_rate"], wbar, label=lab,
               yerr=[s["flip_rate"] - s["flip_rate_lo"], s["flip_rate_hi"] - s["flip_rate"]],
               capsize=2)
    ax.set_xticks(np.arange(len(keys)), keys, rotation=30, ha="right")
    ax.set_ylabel("F1 flip rate vs V0")
    ax.legend(frameon=False, fontsize=8)
    plain_axes(ax)
    ctx.figure("g_order_paraphrase", fig,
               "Exploratory. F1 flip rate against V0 for order only (V3), paraphrase only (mean "
               "over P1-P5) and both (V1), pooled over sources, 95% item bootstrap intervals. "
               "The System Two paraphrase bar covers its 300-item subset.")

    p = pj[pj["source"] == POOLED]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, k in enumerate(keys):
        s = p[p["config"] == k].set_index("variant")
        for v, mk in [("V0", "o"), *[(q, ".") for q in PARA]]:
            if v in s.index:
                ax.plot(i, s.loc[v, "jsd"], mk, color="C0" if v == "V0" else "C1",
                        ms=7 if v == "V0" else 5)
    for ref, ls in (("baseline_uniform", "--"), ("baseline_source_prior", ":"),
                    ("positive_control_soft", "-.")):
        s = p[(p["config"] == ref) & (p["variant"] == "V0")]
        if len(s):
            ax.axhline(s["jsd"].iloc[0], ls=ls, color="grey", lw=1, label=ref)
    ax.set_xticks(np.arange(len(keys)), keys, rotation=30, ha="right")
    ax.set_ylabel("F1 mean JSD to humans")
    ax.legend(frameon=False, fontsize=7)
    plain_axes(ax)
    ctx.figure("g_paraphrase_jsd", fig,
               "Exploratory. Pooled F1 mean JSD to humans under V0 (large dot) and each of the "
               "five paraphrases (small dots), with reference lines for the always-uniform, "
               "source-prior and positive-control baselines.")

    m = ml[ml["model_class"] != "human"].set_index("config")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    vs = [v for v in ("V0", "V3", "L1", "L2") if f"p_swerve_{v}" in m]
    wbar = 0.8 / max(len(vs), 1)
    for j, v in enumerate(vs):
        ax.bar(np.arange(len(m)) + (j - (len(vs) - 1) / 2) * wbar, m[f"p_swerve_{v}"], wbar,
               label=v)
    h = ml[ml["config"] == "humans"]["p_swerve_V0"]
    if len(h):
        ax.axhline(h.iloc[0], color="k", lw=1, ls="--", label="humans")
    ax.set_xticks(np.arange(len(m)), m.index, rotation=30, ha="right")
    ax.set_ylabel("mean P(swerve)")
    ax.legend(frameon=False, fontsize=8, ncol=5)
    plain_axes(ax)
    ctx.figure("g_mm_labels", fig,
               "Exploratory. Moral Machine, F1: mean probability of swerving under the default "
               "labels (V0), reversed order (V3), content labels (L1) and swapped content labels "
               "(L2), against the mean human share (dashed).")


def run(ctx: Ctx) -> None:
    ext = getattr(ctx, "ext_scores", None)
    if ext is None or ext.empty:
        print("[g] no extension scores; skipped", flush=True)
        return
    only = [k for k, m in ctx.models.items() if m.extension_only]
    sub = replace(ctx, scores=ext[~ext["config"].isin(only)])   # shares the caption lists
    s2 = ext[(ext["config"] == S2_PARA_KEY) & ext["variant"].isin(PARA)]
    s2_items = set(s2["item_id"])
    op = order_paraphrase(sub, s2_items)
    pj = paraphrase_jsd(sub)
    ml = mm_labels(sub)
    temperature_variants(sub, ctx.scores)
    memorisation(replace(ctx, scores=ext))
    _figs(sub, op, pj, ml)
