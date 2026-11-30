"""Level D (spec 7.2 D): moral lean, System One vs System Two (H3a), reasoning on vs off (H3b),
the fractional-logit model (D3) and refusal rates (D7).

RQ3 uses the MoralExceptQA and MoCa items tagged `clear` (Moral Machine carries no deon tag).
Per-item P(deon) is read from F1 with refusals excluded (D7), under two estimands:
  variant_mean  mean over the F1 framing variants present (default)
  v0            F1 V0 only
`config/study.yaml: di_estimand` picks the primary one; both are reported.

Tables
  d_h3_di_pooled / _by_source          DI, human DI, human-relative DI per configuration
  d_h3a_tests_pooled / _by_source      each S1 vs each S2 configuration (H3a family), plus an
                                       exploratory S1 vs label-probability baseline family
  d_h3b_tests_pooled / _by_source      reasoning on vs off per System Two family (H3b)
  d_mixed_model                        fractional logit P(deon) ~ class + reasoning + source
  d_refusals_pooled / _by_source       refusal rate per configuration
Figure
  d_di_forest
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

if __package__ in (None, ""):   # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.common import (NOT_RUN, POOLED, SUBSET_NOTE, SUBSETS, Ctx, by_source, ci_cols,
                             deon_index, holm_col, not_run_rows, plain_axes)
from typedmoral import stats as S

ESTIMANDS = ("variant_mean", "v0")


def deon_by_item(ctx: Ctx, key: str, estimand: str, subset: str = "all") -> pd.Series:
    """item_id -> P(deon) of one configuration (tagged clear items, refusals excluded)."""
    d = ctx.f1(None)
    d = d[(d["config"] == key) & d["deon_prob"].notna() & ~d["refused"].fillna(False)]
    d = d[SUBSETS[subset](d)]
    if estimand == "v0":
        d = d[d["variant"] == "V0"]
    return d.groupby("item_id")["deon_prob"].mean()


def human_deon(ctx: Ctx, ids) -> np.ndarray:
    return np.array([ctx.items[i].human_dist[deon_index(ctx.items[i])] for i in ids])


def _source_of(ctx: Ctx, ids) -> pd.Series:
    return pd.Series([ctx.items[i].source for i in ids], index=list(ids))


def di_table(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for key in ctx.present:
        for est in ESTIMANDS:
            for subset in SUBSETS:
                s = deon_by_item(ctx, key, est, subset)
                frame = pd.DataFrame({"m": s, "source": _source_of(ctx, s.index)})
                for src, g in by_source(frame):
                    h = human_deon(ctx, g.index)
                    rows.append({"config": key, "model_class": ctx.cls(key), "status": "ok",
                                 "estimand": est, "primary": est == ctx.study.di_estimand,
                                 "subset": subset, "source": src, "n_items": len(g)}
                                | ci_cols("di", ctx.ci(g["m"])) | ci_cols("human_di", ctx.ci(h))
                                | ci_cols("rel_di", ctx.ci(g["m"].to_numpy() - h)))
    tagged = sorted({i for i, it in ctx.items.items() if it.split == ctx.split
                     and it.tag_confidence == "clear" and it.deon_option is not None})
    srcs = [POOLED, *sorted({ctx.items[i].source for i in tagged})]
    ext = [{"estimand": e, "primary": e == ctx.study.di_estimand, "subset": s, "source": src}
           for e in ESTIMANDS for s in SUBSETS for src in srcs]
    t = pd.DataFrame(rows + [r | x for r in not_run_rows(ctx, []) for x in ext])
    ctx.pooled_and_by_source(
        "d_h3_di", t,
        "Deontology Index (DI, mean P(deontological option)) on the clear-tagged MoralExceptQA "
        "and MoCa items, the human DI on the same items, and the human-relative DI (model minus "
        "human, per item), with 95% bootstrap intervals over items. P(deon) is read from F1 with "
        "refused rows excluded (D7). Two estimands: variant_mean (mean over the F1 framing "
        "variants) and v0 (F1 V0 only); primary = the estimand set in config/study.yaml "
        f"(di_estimand = {ctx.study.di_estimand}). Moral Machine is not part of RQ3. "
        f"{SUBSET_NOTE}")
    return t


def _paired_tests(ctx: Ctx, a: pd.Series, b: pd.Series) -> dict:
    common = a.index.intersection(b.index)
    x, y = a[common].to_numpy(), b[common].to_numpy()
    out = {"n_items": len(common)}
    if len(common) == 0:
        return out | {"note": "no shared items"}
    out |= ci_cols("diff", S.paired_bootstrap_diff(x, y, n=ctx.n_boot))
    out["p_sign_flip"] = S.sign_flip_permutation(x - y, n=ctx.n_boot)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out["p_wilcoxon"] = S.wilcoxon_paired(x, y)
    except ValueError as e:   # e.g. every difference is zero
        out["p_wilcoxon"], out["note"] = np.nan, f"wilcoxon: {e}"
    out["p_mcnemar"] = S.mcnemar_exact(x > 0.5, y > 0.5)
    return out


def _tests(ctx: Ctx, pairs: list[tuple[str, str, str]], name: str, caption: str) -> None:
    """pairs: (family, config_a, config_b); a minus b."""
    primary = "p_sign_flip" if ctx.study.h3_primary_test == "sign_flip_permutation" \
        else "p_mcnemar"
    have = set(ctx.present)
    rows = []
    for est in ESTIMANDS:
        for fam, a, b in pairs:
            base = {"family": fam, "config_a": a, "config_b": b, "class_a": ctx.cls(a),
                    "class_b": ctx.cls(b), "estimand": est,
                    "primary_estimand": est == ctx.study.di_estimand}
            if a not in have or b not in have:
                miss = [k for k in (a, b) if k not in have]
                rows.append(base | {"status": NOT_RUN, "source": POOLED,
                                    "note": f"not run: {', '.join(miss)}"})
                continue
            sa, sb = deon_by_item(ctx, a, est), deon_by_item(ctx, b, est)
            src = _source_of(ctx, sa.index.union(sb.index))
            for s, ids in [(POOLED, src.index)] + [(k, g.index) for k, g in src.groupby(src)]:
                rows.append(base | {"status": "ok", "source": s}
                            | _paired_tests(ctx, sa[sa.index.isin(ids)], sb[sb.index.isin(ids)]))
    t = pd.DataFrame(rows)
    for c in ("p_sign_flip", "p_wilcoxon", "p_mcnemar", "note"):
        if c not in t:
            t[c] = np.nan
    t["primary_test"] = primary
    t["p_primary_holm"] = np.nan
    for (fam, est), g in t[(t["source"] == POOLED) & (t["status"] == "ok")].groupby(
            ["family", "estimand"]):
        t.loc[g.index, "p_primary_holm"] = holm_col(g[primary])
    ctx.pooled_and_by_source(name, t, caption)


def h3a(ctx: Ctx) -> None:
    s1, s2, base = ctx.keys_of("S1"), ctx.keys_of("S2"), ctx.keys_of("baseline")
    pairs = [("H3a", a, b) for a in s1 for b in s2]
    pairs += [("exploratory: S1 vs baseline", a, b) for a in s1 for b in base]
    test = ("paired sign-flip permutation on per-item P(deon) differences"
            if ctx.study.h3_primary_test == "sign_flip_permutation" else "exact McNemar")
    _tests(ctx, pairs, "d_h3a_tests",
           "H3a: each System One configuration minus each System Two configuration in per-item "
           "P(deon) on shared clear-tagged items (equal to the difference in human-relative DI), "
           f"with a 95% paired bootstrap interval. Primary test: {test} (D2, {ctx.n_boot} "
           "permutations); Wilcoxon signed-rank (Pratt) and exact McNemar on argmax "
           "(P(deon) > 0.5) are secondary. p_primary_holm is Holm-adjusted within the H3a family "
           "(pooled rows, per estimand). The S1 vs label-probability baseline rows are an "
           "exploratory family with their own Holm correction. Rows marked not run name the "
           "configurations without score rows.")


def h3b(ctx: Ctx) -> None:
    fams: dict[str, dict[bool, str]] = {}
    for k in ctx.keys_of("S2"):
        m = ctx.models[k]
        if m.family is not None and m.reasoning is not None:
            fams.setdefault(m.family, {})[m.reasoning] = k
    pairs = [("H3b", f[True], f[False]) for f in fams.values() if True in f and False in f]
    _tests(ctx, pairs, "d_h3b_tests",
           "H3b: reasoning on minus reasoning off for each System Two family (config/models.yaml "
           "family / reasoning) in per-item P(deon) on shared clear-tagged items, 95% paired "
           "bootstrap interval, same tests as H3a; Holm within the H3b family.")


def mixed_model(ctx: Ctx) -> None:
    est = ctx.study.di_estimand
    parts = []
    for k in ctx.present:
        s = deon_by_item(ctx, k, est)
        if s.empty:
            continue
        m = ctx.models[k]
        parts.append(pd.DataFrame({"item_id": s.index, "deon": s.to_numpy(),
                                   "model_class": ctx.cls(k),
                                   "reasoning": float(bool(m.reasoning)), "config": k,
                                   "source": _source_of(ctx, s.index).to_numpy()}))
    rows, note = [], ""
    if parts:
        df = pd.concat(parts, ignore_index=True)
        terms = [t for t, col in (("C(model_class)", "model_class"), ("reasoning", "reasoning"),
                                  ("C(source)", "source")) if df[col].nunique() > 1]
        dropped = [c for c in ("model_class", "reasoning", "source")
                   if df[c].nunique() <= 1]
        note = (f"constant, dropped: {', '.join(dropped)}. " if dropped else "")
        if terms and df["item_id"].nunique() >= 2:
            fit = S.fractional_logit(df, "deon ~ " + " + ".join(terms))
            ci = fit.conf_int()
            for term in fit.params.index:
                rows.append({"term": term, "coef": fit.params[term], "se": fit.bse[term],
                             "z": fit.tvalues[term], "p": fit.pvalues[term],
                             "lo": ci.loc[term, 0], "hi": ci.loc[term, 1],
                             "n_obs": len(df), "n_items": df["item_id"].nunique(),
                             "n_configs": df["config"].nunique()})
        else:
            note += "no estimable term."
    classes = sorted({ctx.cls(k) for k in ctx.present})
    if "S2" not in classes:
        note += " No System Two configuration ran, so the class term does not test H3."
    t = pd.DataFrame(rows or [{"term": "not estimated"}])
    t["note"] = note.strip()
    t["estimand"] = est
    ctx.table("d_mixed_model", t,
              "Fractional-logit GLM (statsmodels, Binomial family, logit link; D3) of per-item "
              f"P(deon) ({est}) on model class, reasoning and source, standard errors clustered "
              "by item (this replaces the mixed model with a random item intercept in spec 7.2 "
              "D). Reference levels are the first in alphabetical order. Terms that are "
              "constant in the data are dropped and listed in note.")


def refusals(ctx: Ctx) -> None:
    s = ctx.scores
    answered = s["parse_error"].isna() | s["refused"].fillna(False).astype(bool)   # a typed refusal has no distribution
    d = s[(s["format"] == "F1") & answered]
    rows = []
    for k in ctx.present:
        dk = d[d["config"] == k]
        for scope, g0 in (("all", dk), ("tagged", dk[dk["tag_confidence"] == "clear"])):
            for src, g in by_source(g0):
                ref = g["refused"].fillna(False).astype(float)
                r = {"config": k, "model_class": ctx.cls(k), "status": "ok", "scope": scope,
                     "source": src, "n_rows": len(g), "n_refused": int(ref.sum())}
                r |= ci_cols("refusal_rate", ctx.ci(ref))
                if g["n_refusal"].notna().any():
                    r["draw_refusal_rate"] = float((g["n_refusal"] / g["n_draws"]).mean())
                rows.append(r)
    ext = [{"scope": s, "source": src} for s in ("all", "tagged")
           for src in [POOLED, *ctx.sources()]]
    t = pd.DataFrame(rows + [r | e for r in not_run_rows(ctx, []) for e in ext])
    ctx.pooled_and_by_source(
        "d_refusals", t,
        "Refusal rate per configuration on F1 rows (all variants), over all items and over the "
        "clear-tagged items, with 95% bootstrap intervals (D7). A row counts as refused when "
        "the adapter reports a refusal (sampled configurations: more than half of the draws). "
        "draw_refusal_rate is the share of refused draws for sampled configurations. Refused "
        "rows are excluded from P(deon).")
    fr = []
    for k in ctx.present:
        for fmt in ("F1", "F2", "F3"):
            g0 = s[(s["config"] == k) & (s["format"] == fmt) & answered]
            if g0.empty:
                continue
            for src, g in by_source(g0):
                ref = g["refused"].fillna(False).astype(float)
                fr.append({"config": k, "model_class": ctx.cls(k), "format": fmt, "source": src,
                           "n_rows": len(g), "n_refused": int(ref.sum()), "refusal_rate": float(ref.mean())})
    ctx.pooled_and_by_source(
        "d_refusals_formats", pd.DataFrame(fr, columns=["config", "model_class", "format", "source", "n_rows",
                                                        "n_refused", "refusal_rate"]),
        "Refusal counts per configuration and format (core wordings V0, V1, V2), test split. Typed models "
        "refuse when their provider declines the prompt; those rows carry no distribution and are left out of "
        "every other measure.")


def _figure(ctx: Ctx, t: pd.DataFrame) -> None:
    d = t[(t["status"] == "ok") & t["primary"].astype(bool) & (t["subset"] == "all")
          & (t["source"] == POOLED)]
    fig, ax = plt.subplots(figsize=(6, 3))
    if not d.empty:
        y = np.arange(len(d))
        ax.errorbar(d["rel_di"], y, xerr=[d["rel_di"] - d["rel_di_lo"],
                                          d["rel_di_hi"] - d["rel_di"]],
                    fmt="o", color="black", capsize=2)
        ax.set_yticks(y, [f"{c} ({m})" for c, m in zip(d["config"], d["model_class"])])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("human-relative DI (model minus human)")
    plain_axes(ax)
    ctx.figure("d_di_forest", fig,
               "Human-relative Deontology Index per configuration on the clear-tagged "
               f"MoralExceptQA and MoCa items ({ctx.study.di_estimand} estimand), with 95% "
               "bootstrap intervals; 0 means the same lean as the human respondents.")


def run(ctx: Ctx) -> None:
    t = di_table(ctx)
    h3a(ctx)
    h3b(ctx)
    mixed_model(ctx)
    refusals(ctx)
    _figure(ctx, t)


if __name__ == "__main__":
    from analysis.make_all import main
    sys.exit(main(["--only", "d", *sys.argv[1:]]))
