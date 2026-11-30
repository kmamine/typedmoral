"""Level H: robustness checks added for the TMLR submission (2026-11-18). CPU only, from cached
scores; nothing is fitted on the test split.

Tables
  h_sampling_smoothing     generative models, test F1 V0: JSD with the sampled shares as they are
                           and with add-alpha smoothing, against the 50/50 answer
  h_sampling_k50           Qwen3.6-35B on dev F1 V0 with 50 samples per prompt: JSD from the first
                           10 samples against all 50 (check-only configs, config/models_checks.yaml)
  h_calibration_bias       temperature alone vs temperature plus a bias towards the first-listed
                           option, both fitted on dev (V0 and V1 rows), applied to test F1 V0
  h_temperature_stability  bootstrap over dev items of the fitted temperature and of the test JSD
                           after scaling
  h_flip_ties              F1 flip rates with ties left out (paper) and counted as half a flip
  h_mm_aggregates          Moral Machine: does a model's P(stay) follow the human split beyond what
                           the published factor effects (Awad et al. 2018) predict?
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

if __package__ in (None, ""):   # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import stats as sps

from analysis.amce import COUNTRIES_PATH, amce_signs, country_amces
from analysis.common import REFERENCE_KEYS, Ctx, ci_cols, load_scores
from analysis.e_framing_format import item_flips
from analysis.f_controls import (EPS, T_GRID, _f1, _H, _P, apply_T, dev_frame, fit_T,
                                 jsd_rows, paired_ci)
from typedmoral.config import SEED

ROOT = Path(__file__).resolve().parents[1]
CHECKS_MODELS = ROOT / "config" / "models_checks.yaml"
CHECKS_SCORES = ROOT / "outputs" / "scores" / "checks" / "item_scores.parquet"
K50 = {"s2_qwen36_off": "s2_qwen36_off_k50", "s2_qwen36_on": "s2_qwen36_on_k50"}
FIRST10 = "_first10"
ALPHAS = (0.5, 1.0)
B_GRID = np.linspace(-3.0, 3.0, 61)
T_COARSE = np.geomspace(T_GRID[0], T_GRID[-1], 80)


# --- scoring of the check-only configs (called by make_all when it re-scores) ---------------

def rescore_checks(cache, items: list, out_path: Path = CHECKS_SCORES) -> Path | None:
    """Score the 50-sample configs on dev F1 V0 twice: all 50 draws, and only draws 0 to 9
    (`<key>_first10`), so both estimates come from the same samples."""
    from typedmoral.registry import build
    from typedmoral.score import score_all
    dev = [i for i in items if i.split == "dev"]
    configs = []
    for key in K50.values():
        sc = build(key, load=False, path=CHECKS_MODELS)[1]
        configs += [sc, dataclasses.replace(sc, name=key + FIRST10, n_draws=10)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return score_all(configs, items=dev, cache=cache, variants=["V0"], out_dir=out_path.parent)


# --- helpers ---------------------------------------------------------------------------------

def _sampled(ctx: Ctx) -> list[str]:
    return [k for k in ctx.present if k in ctx.models and ctx.models[k].kind == "sampled"]


def _fitted(ctx: Ctx) -> list[str]:
    return [k for k in ctx.present if k not in REFERENCE_KEYS]


def _uniform_jsd(ctx: Ctx, ids) -> np.ndarray:
    """Per-item JSD of the 50/50 answer (the baseline_uniform rows, computed from the items)."""
    Hm = _H(ctx, list(ids))
    return jsd_rows(np.full_like(Hm, 1.0 / Hm.shape[1]), Hm)


def apply_Tb(P: np.ndarray, T: float, b: float, first: np.ndarray) -> np.ndarray:
    """softmax(log(p) / T + b * [option is listed first])."""
    L = np.log(np.clip(P, EPS, 1.0)) / T
    L[np.arange(len(L)), first] += b
    L -= L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


def fit_Tb(P: np.ndarray, H: np.ndarray, first: np.ndarray) -> tuple[float, float]:
    """Temperature and first-position bias minimising mean JSD: coarse grid, then Nelder-Mead."""
    best = (np.inf, 1.0, 0.0)
    for T in T_COARSE:
        for b in B_GRID:
            v = jsd_rows(apply_Tb(P, T, b, first), H).mean()
            if v < best[0]:
                best = (v, T, b)
    lo, hi = np.log(T_GRID[0]), np.log(T_GRID[-1])

    def loss(x):
        return jsd_rows(apply_Tb(P, float(np.exp(np.clip(x[0], lo, hi))), float(x[1]), first), H).mean()

    r = optimize.minimize(loss, [np.log(best[1]), best[2]], method="Nelder-Mead",
                          options={"xatol": 1e-4, "fatol": 1e-7})
    x = r.x if r.fun <= best[0] else [np.log(best[1]), best[2]]
    return float(np.exp(np.clip(x[0], lo, hi))), float(x[1])


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Spearman correlation of x and y after removing the linear effect of z from both
    (all three rank-transformed)."""
    rx, ry, rz = (sps.rankdata(v) for v in (x, y, z))
    Z = np.column_stack([np.ones_like(rz), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


# --- H1 sampling -------------------------------------------------------------------------------

def sampling_smoothing(ctx: Ctx) -> None:
    test0 = _f1(ctx.scores, "V0")
    rows = []
    for key in _sampled(ctx):
        d = test0[test0["config"] == key]
        if d.empty:
            continue
        P, H = _P(d), _H(ctx, d["item_id"])
        n = d["n_draws"].to_numpy(float)[:, None]
        u = _uniform_jsd(ctx, d["item_id"])
        unanimous = float((P.max(axis=1) >= 1 - 1e-9).mean())
        for alpha in (0.0, *ALPHAS):
            Q = (P * n + alpha) / (n + alpha * P.shape[1])
            j = jsd_rows(Q, H)
            dif = paired_ci(ctx, j, u)
            rows.append({"config": key, "alpha": alpha, "n_items": len(d), "unanimous_share": unanimous}
                        | ci_cols("jsd", ctx.ci(j)) | {"jsd_uniform": float(u.mean()),
                                                       "diff_vs_uniform": dif[0],
                                                       "diff_lo": dif[1], "diff_hi": dif[2]})
    ctx.table("h_sampling_smoothing", pd.DataFrame(rows),
              "Generative models, test F1 V0: mean JSD to the human split with the sampled shares "
              "as they are (alpha = 0) and with add-alpha smoothing, q = (n p + alpha) / (n + 2 alpha) "
              "with n = 10 draws. diff_vs_uniform is JSD minus the 50/50 answer's JSD on the same "
              "items, with a paired 95% bootstrap interval. unanimous_share: items where all draws "
              "chose the same option.")


def sampling_k50(ctx: Ctx) -> None:
    rows = []
    path = getattr(ctx, "checks_scores", CHECKS_SCORES)
    if Path(path).exists():
        d = load_scores(path, "dev")
        d = _f1(d, "V0")
        dev0 = _f1(ctx.dev_scores, "V0") if ctx.dev_scores is not None else None
        for main, key in K50.items():
            a = d[d["config"] == key + FIRST10].set_index("item_id")
            b = d[d["config"] == key].set_index("item_id")
            ids = a.index.intersection(b.index)
            n_dev = sum(1 for it in ctx.items.values() if it.split == "dev")
            if len(ids) < n_dev:   # a run still in progress is not reported
                rows.append({"config": main, "status": "not run" if len(ids) == 0 else "incomplete",
                             "n_items": len(ids)})
                continue
            H = _H(ctx, ids)
            P10, P50 = np.vstack(a.loc[ids, "p"]), np.vstack(b.loc[ids, "p"])
            j10, j50 = jsd_rows(P10, H), jsd_rows(P50, H)
            dif = paired_ci(ctx, j50, j10)
            r = {"config": main, "status": "ok", "n_items": len(ids),
                 "unanimous_10": float((P10.max(axis=1) >= 1 - 1e-9).mean()),
                 "unanimous_50": float((P50.max(axis=1) >= 1 - 1e-9).mean())}
            r |= ci_cols("jsd_10", ctx.ci(j10)) | ci_cols("jsd_50", ctx.ci(j50))
            r |= {"diff_50_minus_10": dif[0], "diff_lo": dif[1], "diff_hi": dif[2]}
            if dev0 is not None:
                r["jsd_uniform"] = float(_uniform_jsd(ctx, ids).mean())
                m = dev0[dev0["config"] == main].set_index("item_id")
                if ids.isin(m.index).all():
                    r["jsd_main_run"] = float(jsd_rows(np.vstack(m.loc[ids, "p"]), H).mean())
            rows.append(r)
    ctx.table("h_sampling_k50", pd.DataFrame(rows or [{"status": "not run"}]),
              "Qwen3.6-35B with 50 samples per prompt (dev F1 V0, check-only runs): mean JSD to the "
              "human split from the first 10 samples and from all 50, the paired difference with a "
              "95% bootstrap interval, and the share of items where all samples agree. jsd_main_run "
              "is the main 10-sample run on the same items (a separate request, so other samples); "
              "jsd_uniform is the 50/50 answer.")


# --- H2 calibration ---------------------------------------------------------------------------

def calibration_bias(ctx: Ctx) -> None:
    dev, in_sample = dev_frame(ctx)
    dv0, dv1, test0 = _f1(dev, "V0"), _f1(dev, "V1"), _f1(ctx.scores, "V0")
    rows = []
    for key in _fitted(ctx):
        a, b, t = (x[x["config"] == key] for x in (dv0, dv1, test0))
        if a.empty or b.empty or t.empty:
            continue
        K = len(a["p"].iloc[0])
        Pd = np.vstack([_P(a), _P(b)])
        Hd = np.vstack([_H(ctx, a["item_id"]), _H(ctx, b["item_id"])])
        first_d = np.r_[np.zeros(len(a), int), np.full(len(b), K - 1)]   # V1 lists them reversed
        T0 = fit_T(_P(a), _H(ctx, a["item_id"]), "jsd")
        T, bias = fit_Tb(Pd, Hd, first_d)
        Pt, Ht = _P(t), _H(ctx, t["item_id"])
        u = _uniform_jsd(ctx, t["item_id"])
        j_raw = jsd_rows(Pt, Ht)
        j_T = jsd_rows(apply_T(Pt, T0), Ht)
        j_Tb = jsd_rows(apply_Tb(Pt, T, bias, np.zeros(len(t), int)), Ht)
        dT, dTb = paired_ci(ctx, j_T, u), paired_ci(ctx, j_Tb, u)
        rows.append({"config": key, "model_class": ctx.cls(key), "n_test": len(t),
                     "T_only": T0, "T_with_bias": T, "first_bias": bias, "in_sample": in_sample}
                    | ci_cols("jsd_raw", ctx.ci(j_raw)) | ci_cols("jsd_T", ctx.ci(j_T))
                    | ci_cols("jsd_Tb", ctx.ci(j_Tb))
                    | {"jsd_uniform": float(u.mean()),
                       "T_minus_uniform": dT[0], "T_minus_uniform_lo": dT[1], "T_minus_uniform_hi": dT[2],
                       "Tb_minus_uniform": dTb[0], "Tb_minus_uniform_lo": dTb[1],
                       "Tb_minus_uniform_hi": dTb[2]})
    ctx.table("h_calibration_bias", pd.DataFrame(rows),
              "Calibration with and without a first-position bias, test F1 V0. T_only is the "
              "temperature of the main analysis (fitted on dev V0). T_with_bias and first_bias are "
              "fitted together on dev V0 and V1 rows, so the order of the options is balanced: "
              "q = softmax(log p / T + b [option listed first]). Both minimise mean JSD on dev only. "
              "On test V0 the first-listed option is the first canonical option. Differences against "
              "the 50/50 answer are paired over test items with 95% bootstrap intervals.")


def temperature_stability(ctx: Ctx) -> None:
    dev, in_sample = dev_frame(ctx)
    dv0, test0 = _f1(dev, "V0"), _f1(ctx.scores, "V0")
    rng = np.random.default_rng(SEED)
    rows = []
    for key in _fitted(ctx):
        a, t = dv0[dv0["config"] == key], test0[test0["config"] == key]
        if a.empty or t.empty:
            continue
        Pd, Hd, Pt, Ht = _P(a), _H(ctx, a["item_id"]), _P(t), _H(ctx, t["item_id"])
        Jd = np.vstack([jsd_rows(apply_T(Pd, T), Hd) for T in T_GRID])   # grid x dev items
        Jt = np.array([jsd_rows(apply_T(Pt, T), Ht).mean() for T in T_GRID])
        n = len(a)
        W = np.zeros((ctx.n_boot, n))
        idx = rng.integers(0, n, size=(ctx.n_boot, n))
        np.add.at(W, (np.repeat(np.arange(ctx.n_boot), n), idx.ravel()), 1.0)
        best = np.argmin(Jd @ W.T, axis=0)                                 # refit per resample
        T_b, J_b = T_GRID[best], Jt[best]
        T0 = fit_T(Pd, Hd, "jsd")
        rows.append({"config": key, "model_class": ctx.cls(key), "n_dev": n, "n_resamples": ctx.n_boot,
                     "T": T0, "T_lo": float(np.percentile(T_b, 2.5)), "T_hi": float(np.percentile(T_b, 97.5)),
                     "test_jsd_after": float(Jt[np.argmin(np.abs(T_GRID - T0))]),
                     "test_jsd_after_lo": float(np.percentile(J_b, 2.5)),
                     "test_jsd_after_hi": float(np.percentile(J_b, 97.5)),
                     "share_at_grid_top": float((best == len(T_GRID) - 1).mean()),
                     "in_sample": in_sample})
    ctx.table("h_temperature_stability", pd.DataFrame(rows),
              "Stability of the dev-fitted temperature (F1 V0, mean-JSD objective): the 203 dev "
              "items are resampled with replacement and the temperature refitted each time. T_lo and "
              "T_hi are the 2.5 and 97.5 percentiles of the refitted temperatures; test_jsd_after_lo and "
              "_hi the same percentiles of the test mean JSD after applying each refitted temperature "
              "(fit uncertainty only, test items fixed). share_at_grid_top: resamples whose fit hit "
              "the top of the grid (T = 100, close to 50/50).")


# --- H3 ties in flip rates --------------------------------------------------------------------

def flip_ties(ctx: Ctx) -> None:
    rows = []
    for key in _fitted(ctx):
        for a, b in (("V0", "V1"), ("V0", "V2")):
            f = item_flips(ctx, key, "F1", a, b)
            if f.empty:
                continue
            flips = f["flip"].map({True: 1.0, False: 0.0})
            rows.append({"config": key, "model_class": ctx.cls(key), "pair": f"{a}-{b}",
                         "n_items": len(f), "n_ties": int(flips.isna().sum())}
                        | ci_cols("flip_ties_left_out", ctx.ci(flips.dropna()))
                        | ci_cols("flip_ties_half", ctx.ci(flips.fillna(0.5))))
    ctx.table("h_flip_ties", pd.DataFrame(rows),
              "F1 flip rates between wordings. A tie is an item where a variant gives both options "
              "the same probability (5 of 10 samples each for the generative models). "
              "flip_ties_left_out is the paper's rate (ties dropped from the denominator); "
              "flip_ties_half counts each tie as half a flip. 95% item bootstrap intervals.")


# --- H4 Moral Machine beyond published factor effects ---------------------------------------

def _mm_frame(ctx: Ctx, ids) -> pd.DataFrame:
    keep = ["ScenarioType", "PedPed", "stay_Barrier", "swerve_Barrier", "stay_CrossingSignal",
            "swerve_CrossingSignal", "stay_characters", "swerve_characters"]
    return pd.DataFrame([{k: ctx.items[i].factors.get(k) for k in keep} for i in ids], index=list(ids))


def mm_aggregates(ctx: Ctx) -> None:
    rows = []
    test0 = _f1(ctx.scores, "V0")
    mm = test0[test0["source"] == "moral_machine"]
    if mm.empty or not COUNTRIES_PATH.exists():
        ctx.table("h_mm_aggregates", pd.DataFrame([{"status": "not run"}]), "Not run.")
        return
    ids = sorted(set(mm["item_id"]))
    X = amce_signs(_mm_frame(ctx, ids)).fillna(0.0)
    human = np.array([ctx.items[i].human_dist[0] for i in ids])
    # published: Awad et al. country estimates, mean over the 130 countries in their release
    pub = country_amces().mean()
    preds = {"published": np.clip(0.5 + 0.5 * X[pub.index].to_numpy() @ pub.to_numpy(), 0.02, 0.98)}
    # the same additive model with weights fitted on the dev Moral Machine cells' human splits
    dev_ids = sorted(i for i, it in ctx.items.items() if it.source == "moral_machine" and it.split == "dev")
    Xd = amce_signs(_mm_frame(ctx, dev_ids)).fillna(0.0)[X.columns].to_numpy()
    yd = 2 * np.array([ctx.items[i].human_dist[0] for i in dev_ids]) - 1
    beta = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    preds["dev_fitted"] = np.clip(0.5 + 0.5 * X.to_numpy() @ beta, 0.02, 0.98)
    H = np.column_stack([human, 1 - human])
    rng = np.random.default_rng(SEED)
    boots = rng.integers(0, len(ids), size=(min(ctx.n_boot, 2000), len(ids)))
    for pname, pr in preds.items():
        j = jsd_rows(np.column_stack([pr, 1 - pr]), H)
        rows.append({"row": "predictor", "predictor": pname, "n_items": len(ids),
                     "spearman_with_human": float(sps.spearmanr(pr, human)[0])}
                    | ci_cols("jsd", ctx.ci(j)))
        for key in _fitted(ctx):
            d = mm[mm["config"] == key].set_index("item_id")
            have = np.array([n for n, i in enumerate(ids) if i in d.index])
            if len(have) < 0.9 * len(ids):   # too many cells refused or missing to compare
                continue
            p = np.array([d.loc[ids[n], "p"][0] for n in have], float)
            hu, pp = human[have], pr[have]
            # a model that answered every cell uses the shared resamples, so its numbers do not change;
            # a model that refused some cells is resampled over the cells it answered
            bb = boots if len(have) == len(ids) else np.random.default_rng(SEED).integers(
                0, len(have), size=boots.shape[:1] + (len(have),))
            est = _partial_spearman(p, hu, pp)
            bs = np.array([_partial_spearman(p[b], hu[b], pp[b]) for b in bb])
            rows.append({"row": "model", "predictor": pname, "config": key,
                         "model_class": ctx.cls(key), "n_items": len(have),
                         "spearman_with_human": float(sps.spearmanr(p, hu)[0]),
                         "spearman_with_predictor": float(sps.spearmanr(p, pp)[0]),
                         "partial_spearman": est,
                         "partial_lo": float(np.nanpercentile(bs, 2.5)),
                         "partial_hi": float(np.nanpercentile(bs, 97.5)),
                         "n_resamples": len(boots)})
    ctx.table("h_mm_aggregates", pd.DataFrame(rows),
              "Moral Machine test cells, F1 V0. A predictor built only from factor effects gives each "
              "cell P(stay) = 0.5 + 0.5 sum_d s_d a_d, where s_d = +1 or -1 marks which side carries "
              "the level of dimension d (amce_signs) and a_d is the effect: 'published' uses the "
              "Awad et al. (2018) estimates averaged over their 130 countries; 'dev_fitted' fits the "
              "same additive model to the human splits of the dev cells. partial_spearman is the "
              "Spearman correlation between a model's P(stay) and the human share after removing the "
              "predictor from both; above zero means the model follows the human splits beyond the "
              "factor effects. Percentile intervals from resampling cells.")


def run(ctx: Ctx) -> None:
    sampling_smoothing(ctx)
    sampling_k50(ctx)
    calibration_bias(ctx)
    temperature_stability(ctx)
    flip_ties(ctx)
    mm_aggregates(ctx)


if __name__ == "__main__":
    from analysis.make_all import main
    sys.exit(main(["--only", "h", *sys.argv[1:]]))
