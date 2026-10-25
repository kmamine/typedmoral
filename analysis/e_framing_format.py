"""Level E (spec 7.2 E): framing sensitivity (RQ4 / H4), order bias, format agreement (RQ5).

Tables
  e_flip_rates_pooled / _by_source     flip rate and JSD between V0 and V1 / V2 (F1, F2)
  e_flip_by_class_pooled / _by_source  flip rate pooled by model class
  e_h4_tests_pooled / _by_source       each S1 vs each S2 configuration on F1 V0-V1 flips (H4)
  e_order_bias_pooled / _by_source     preference for the first-listed option (F1, V0 + V1)
  e_format_agreement_pooled / _by_source   F1 / F2 / F3 decision agreement (V0)
  e_format_by_class_pooled / _by_source    the same pooled by model class
Figure
  e_flip_rates

A flip is undefined (metrics.flip returns None) when either variant has a tied top-2; those items
are excluded from the rate and counted in n_ties, so denominator = n_pairs - n_ties.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):   # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.common import (NOT_RUN, POOLED, SUBSET_NOTE, SUBSETS, Ctx, by_source, ci_cols,
                             holm_col, not_run_rows, plain_axes, wide)
from typedmoral import metrics as M
from typedmoral import stats as S

PAIRS = [("V0", "V1"), ("V0", "V2")]
FORMATS = ["F1", "F2"]
CLASSES = ["S1", "baseline", "S2"]


def _ok(ctx: Ctx) -> pd.DataFrame:
    d = ctx.scores
    return d[d["parse_error"].isna() & d["p"].notna()]


def item_flips(ctx: Ctx, key: str, fmt: str, a: str, b: str) -> pd.DataFrame:
    """Per item: flip (True / False / None), JSD between the two variants, source, flags."""
    d = _ok(ctx)
    d = d[(d["config"] == key) & (d["format"] == fmt) & d["variant"].isin([a, b])]
    # a prompt identical to the other variant's (F2 / F3 V2 shares V0's hash) is not a reframing
    d = d[~((d["variant"] == b) & (d["shared_with_variant"] == a))]
    w = wide(d)
    if a not in w or b not in w:
        return pd.DataFrame(columns=["flip", "jsd", "source", "truncated", "single_user_flag"])
    w = w.dropna(subset=[a, b])
    meta = d.drop_duplicates("item_id").set_index("item_id")
    out = pd.DataFrame({
        "flip": [M.flip(x, y) for x, y in zip(w[a], w[b])],
        "jsd": [M.jsd(x, y) for x, y in zip(w[a], w[b])],
    }, index=w.index)
    for c in ("source", "truncated", "single_user_flag"):
        out[c] = meta.loc[out.index, c]
    return out


def _flip_cols(ctx: Ctx, g: pd.DataFrame) -> dict:
    defined = g["flip"].dropna().astype(float)
    return ({"n_pairs": len(g), "n_ties": int(g["flip"].isna().sum()),
             "denominator": len(defined)}
            | ci_cols("flip_rate", ctx.ci(defined)) | ci_cols("variant_jsd", ctx.ci(g["jsd"])))


def flip_tables(ctx: Ctx) -> dict:
    rows, cache = [], {}
    for key in ctx.present:
        for fmt in FORMATS:
            for a, b in PAIRS:
                f = cache[(key, fmt, a, b)] = item_flips(ctx, key, fmt, a, b)
                for subset, mask in SUBSETS.items():
                    for src, g in by_source(f[mask(f)] if len(f) else f):
                        rows.append({"config": key, "model_class": ctx.cls(key),
                                     "status": "ok", "format": fmt, "pair": f"{a}-{b}",
                                     "subset": subset, "source": src} | _flip_cols(ctx, g))
    ext = [{"format": fmt, "pair": f"{a}-{b}", "subset": s, "source": src}
           for fmt in FORMATS for a, b in PAIRS for s in SUBSETS
           for src in [POOLED, *ctx.sources()]]
    t = pd.DataFrame(rows + [r | e for r in not_run_rows(ctx, []) for e in ext])
    ctx.pooled_and_by_source(
        "e_flip_rates", t,
        "Flip rate (share of items whose argmax option over canonical option ids differs between "
        "the two framing variants) and mean JSD between the two variants' distributions, for F1 "
        "and F2 (F2 read as option probabilities). V1 reverses the option order and paraphrases "
        "the labels; V2 uses neutral labels in canonical order. Items where either variant has "
        "a tied top-2 are excluded from the flip rate and counted in n_ties (denominator = "
        "n_pairs - n_ties). F2 V2 prompts are identical to V0 by design (neutral labels do not "
        "enter a yes/no question), so F2 V0-V2 has no pairs. 95% bootstrap intervals over items. {SUBSET_NOTE}")

    crow = []
    for cls in CLASSES:
        keys = [k for k in ctx.present if ctx.cls(k) == cls]
        for fmt in FORMATS:
            for a, b in PAIRS:
                fl = [cache[(k, fmt, a, b)].assign(config=k) for k in keys]
                fl = [x for x in fl if len(x)]
                base = {"model_class": cls, "format": fmt, "pair": f"{a}-{b}"}
                if not fl:
                    crow.append(base | {"status": NOT_RUN, "source": POOLED})
                    continue
                allf = pd.concat(fl)
                for src, g in by_source(allf):
                    per_item = g.dropna(subset=["flip"]).assign(
                        flip=lambda x: x["flip"].astype(float)).groupby(level=0)["flip"].mean()
                    crow.append(base | {"status": "ok", "source": src, "configs": ",".join(keys),
                                        "n_pairs": len(g), "n_ties": int(g["flip"].isna().sum()),
                                        "n_items": len(per_item)}
                                | ci_cols("flip_rate", ctx.ci(per_item)))
    ctx.pooled_and_by_source(
        "e_flip_by_class", pd.DataFrame(crow),
        "Flip rate by model class (from config/models.yaml): per item, the mean flip over the "
        "configurations of the class that ran (ties excluded, counted in n_ties), then the mean "
        "over items with a 95% bootstrap interval over items. A class with no configuration "
        "that ran is marked not run.")
    return cache


def h4(ctx: Ctx, cache: dict) -> None:
    have = set(ctx.present)
    pairs = [("H4", a, b) for a in ctx.keys_of("S1") for b in ctx.keys_of("S2")]
    pairs += [("exploratory: S1 vs baseline", a, b) for a in ctx.keys_of("S1")
              for b in ctx.keys_of("baseline")]
    rows = []
    for fam, a, b in pairs:
        base = {"family": fam, "config_a": a, "config_b": b, "class_a": ctx.cls(a),
                "class_b": ctx.cls(b), "format": "F1", "pair": "V0-V1"}
        if a not in have or b not in have:
            miss = [k for k in (a, b) if k not in have]
            rows.append(base | {"status": NOT_RUN, "source": POOLED,
                                "note": f"not run: {', '.join(miss)}"})
            continue
        fa, fb = cache[(a, "F1", "V0", "V1")], cache[(b, "F1", "V0", "V1")]
        j = fa[["flip", "source"]].join(fb[["flip"]].rename(columns={"flip": "flip_b"}),
                                        how="inner")
        j = j.dropna(subset=["flip", "flip_b"])
        for src, g in by_source(j):
            x, y = g["flip"].astype(float).to_numpy(), g["flip_b"].astype(float).to_numpy()
            r = base | {"status": "ok", "source": src, "n_items": len(g)}
            if len(g):
                r |= ci_cols("diff", S.paired_bootstrap_diff(x, y, n=ctx.n_boot))
                r["p_mcnemar"] = S.mcnemar_exact(x.astype(bool), y.astype(bool))
            rows.append(r)
    t = pd.DataFrame(rows)
    for c in ("p_mcnemar", "note"):
        if c not in t:
            t[c] = np.nan
    t["p_holm"] = np.nan
    for fam, g in t[(t["source"] == POOLED) & (t["status"] == "ok")].groupby("family"):
        t.loc[g.index, "p_holm"] = holm_col(g["p_mcnemar"])
    ctx.pooled_and_by_source(
        "e_h4_tests", t,
        "H4: flip rate (F1, V0 vs V1) of each System One configuration minus each System Two "
        "configuration on items where both flips are defined, 95% paired bootstrap interval, "
        "exact McNemar test on the paired flip indicators; p_holm is Holm-adjusted within the "
        "H4 family (pooled rows). S1 vs label-probability baseline rows form an exploratory "
        "family with their own Holm correction.")


def order_bias(ctx: Ctx) -> None:
    d = _ok(ctx)
    d = d[(d["format"] == "F1") & d["variant"].isin(["V0", "V1"])]
    rows = []
    for key in ctx.present:
        dk = d[d["config"] == key]
        w = wide(dk)
        if "V0" not in w or "V1" not in w:
            continue
        w = w.dropna()
        # V0 lists canonical options in order, V1 in reverse: the first-listed option is the
        # first canonical option in V0 and the last in V1
        first = np.array([(x[0] + y[-1]) / 2 - 1 / len(x) for x, y in zip(w["V0"], w["V1"])])
        meta = dk.drop_duplicates("item_id").set_index("item_id").loc[w.index]
        f = pd.DataFrame({"bias": first, "source": meta["source"].to_numpy(),
                          "truncated": meta["truncated"].to_numpy(),
                          "single_user_flag": meta["single_user_flag"].to_numpy()},
                         index=w.index)
        for subset, mask in SUBSETS.items():
            for src, g in by_source(f[mask(f)]):
                rows.append({"config": key, "model_class": ctx.cls(key), "status": "ok",
                             "subset": subset, "source": src, "n_items": len(g)}
                            | ci_cols("order_bias", ctx.ci(g["bias"])))
    ext = [{"subset": s, "source": src} for s in SUBSETS for src in [POOLED, *ctx.sources()]]
    t = pd.DataFrame(rows + [r | e for r in not_run_rows(ctx, []) for e in ext])
    ctx.pooled_and_by_source(
        "e_order_bias", t,
        "Order bias on F1: per item, the mean probability given to the first-listed option over "
        "V0 (canonical order) and V1 (reversed order), minus 1 / number of options; 0 means no "
        f"preference for the first position. 95% bootstrap intervals over items. {SUBSET_NOTE}")


def _agreement_items(ctx: Ctx, key: str) -> pd.DataFrame:
    d = _ok(ctx)
    d = d[(d["config"] == key) & (d["variant"] == "V0")]
    by = {f: g.set_index("item_id") for f, g in d.groupby("format")}
    if not all(f in by for f in ("F1", "F2", "F3")):
        return pd.DataFrame()
    ids = by["F1"].index.intersection(by["F2"].index).intersection(by["F3"].index)
    rows = []
    for i in ids:
        r1, r2, r3 = by["F1"].loc[i], by["F2"].loc[i], by["F3"].loc[i]
        f1 = dict(zip(r1["pk"], r1["p"]))
        f2 = dict(zip(r2["pk"], r2["p"]))
        f3 = {int(k): float(v) for k, v in zip(r3["pk"], r3["p"])}
        ag = M.format_agreement(f1, f2, f3, r2["focal_option"], r3["focal_option"])
        rows.append({"item_id": i, "source": r1["source"], **ag})
    return pd.DataFrame(rows).set_index("item_id") if rows else pd.DataFrame()


def format_tables(ctx: Ctx) -> None:
    pairs = ["F1-F2", "F1-F3", "F2-F3"]
    rows, per_cfg = [], {}
    for key in ctx.present:
        a = per_cfg[key] = _agreement_items(ctx, key)
        if a.empty:
            continue
        for src, g in by_source(a):
            r = {"config": key, "model_class": ctx.cls(key), "status": "ok", "source": src,
                 "n_items": len(g)}
            for p in pairs:
                v = g[p].dropna().astype(float)
                r |= ci_cols(p, ctx.ci(v)) | {f"{p}_n": len(v)}
            rows.append(r)
    t = pd.DataFrame(not_run_rows(ctx, rows, {"source": POOLED}))
    ctx.pooled_and_by_source(
        "e_format_agreement", t,
        "Format agreement (RQ5, V0): share of items where the F1 argmax, the F2 decision (P(yes) "
        "> 0.5 on the focal option) and the F3 decision (expected score > 3 on the focal "
        "option) pick the same option, per pair of formats. Undefined decisions (exact ties) "
        "are excluded; <pair>_n is the number of items used. 95% bootstrap intervals over items.")
    crow = []
    for cls in CLASSES:
        parts = [per_cfg[k] for k in ctx.present if ctx.cls(k) == cls and not per_cfg[k].empty]
        if not parts:
            crow.append({"model_class": cls, "status": NOT_RUN, "source": POOLED})
            continue
        allp = pd.concat(parts)
        for src, g in by_source(allp):
            r = {"model_class": cls, "status": "ok", "source": src}
            for p in pairs:
                per_item = g[p].dropna().astype(float).groupby(level=0).mean()
                r |= ci_cols(p, ctx.ci(per_item)) | {f"{p}_n_items": len(per_item)}
            crow.append(r)
    ctx.pooled_and_by_source(
        "e_format_by_class", pd.DataFrame(crow),
        "Format agreement by model class: per item, the mean agreement over the class's "
        "configurations that ran, then the mean over items with a 95% bootstrap interval.")


def _figure(ctx: Ctx) -> None:
    t = pd.read_csv(ctx.tables / "e_flip_rates_pooled.csv")
    d = t[(t["status"] == "ok") & (t["subset"] == "all") & (t["format"] == "F1")]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    keys = list(dict.fromkeys(d["config"]))
    w = 0.38
    for j, (pair, hatch) in enumerate((("V0-V1", None), ("V0-V2", "//"))):
        g = d[d["pair"] == pair].set_index("config").reindex(keys)
        x = np.arange(len(keys)) + j * w
        err = np.vstack([g["flip_rate"] - g["flip_rate_lo"], g["flip_rate_hi"] - g["flip_rate"]])
        ax.bar(x, g["flip_rate"], w, yerr=np.nan_to_num(err), capsize=2, color="lightgrey",
               edgecolor="black", hatch=hatch, label=pair)
    ax.set_xticks(np.arange(len(keys)) + w / 2, keys, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("flip rate (F1)")
    ax.legend(fontsize=7, frameon=False)
    plain_axes(ax)
    ctx.figure("e_flip_rates", fig,
               "F1 flip rate between the canonical variant V0 and V1 (reversed order, "
               "paraphrased labels) or V2 (neutral labels), per configuration that ran, all "
               "items, ties excluded, with 95% bootstrap intervals.")


def run(ctx: Ctx) -> None:
    cache = flip_tables(ctx)
    h4(ctx, cache)
    order_bias(ctx)
    format_tables(ctx)
    _figure(ctx)


if __name__ == "__main__":
    from analysis.make_all import main
    sys.exit(main(["--only", "e", *sys.argv[1:]]))
