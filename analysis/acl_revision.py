"""Re-analysis for the ACL 2027 revision (mock review round 2), from cached outputs only.

    PYTHONPATH=src:. python analysis/acl_revision.py [section ...]

No model is called. Reads outputs/scores/{item_scores, dev/item_scores, ext/test/item_scores}.parquet,
the item file, paper/tables/*.csv and, read-only, the response cache. Temperatures are the
dev-fitted ones in paper/tables/f_temperature_pooled.csv; anything new that is fitted (constants,
per-prompt temperatures, pseudo-counts) is fitted on the 203 dev items only. Test rows are never
used to fit or choose anything. Writes reports/acl_revision/gen/*.csv and summary.json.
Seed 20261024 everywhere.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from analysis.common import load_scores  # noqa: E402
from analysis.f_controls import cluster_key  # noqa: E402
from analysis.paper_figures import NAME, ORDER  # noqa: E402
from typedmoral.schema import read_items  # noqa: E402
from typedmoral.stats import holm  # noqa: E402

SEED = 20261024
N_BOOT = 10_000
EPS = 1e-6
T_GRID = np.geomspace(0.05, 100.0, 600)
C_GRID = np.linspace(0.005, 0.995, 199)
SCORES = ROOT / "outputs" / "scores"
ITEMS = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
CACHE = ROOT / "outputs" / "cache" / "responses.sqlite"
TBL = ROOT / "paper" / "tables"
OUT = ROOT / "reports" / "acl_revision"
GEN = OUT / "gen"
SUMMARY = GEN / "summary.json"

TYPED = [k for k in ORDER if k not in ("qwen_labelprob", "s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on")]
CHAT = ["qwen_labelprob", "s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"]
REFS = ["baseline_uniform", "baseline_source_prior", "positive_control_soft"]
SOURCES = ["moral_machine", "moralexceptqa", "moca", "scruples_anecdotes", "scruples_dilemmas"]
SRC = {"moral_machine": "MM", "moralexceptqa": "MExQA", "moca": "MoCa", "scruples_anecdotes": "Scr-A",
       "scruples_dilemmas": "Scr-D"}
NAME = {**NAME, "baseline_uniform": "50/50", "baseline_source_prior": "Source prior",
        "positive_control_soft": "DeBERTa (vote-split)", "mammoth_27b_q92": "Mammoth-27B (2nd build)"}
OLD_MARGIN = 0.005
THREE_DRAW = ["bison_1", "clef_flash", "d12_ultra", "d13_ultra", "elephant_1", "groundhog_1", "jev_114",
              "ms_decision_1"]


# ----------------------------------------------------------------------------- numerics
def jsd2(f0, p0) -> np.ndarray:
    """Base-2 JSD between two-option distributions given first-option shares."""
    f0, p0 = np.asarray(f0, float), np.asarray(p0, float)
    F = np.stack([f0, 1 - f0], 1)
    P = np.stack([p0, 1 - p0], 1)
    M = (F + P) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(F > 0, F * np.log2(F / M), 0.0).sum(1)
        b = np.where(P > 0, P * np.log2(P / M), 0.0).sum(1)
    return np.clip((a + b) / 2, 0, 1)


def calib(p0, T: float) -> np.ndarray:
    """Temperature scaling with the clipping of the pipeline (p clipped at 1e-6)."""
    p = np.clip(np.stack([np.asarray(p0, float), 1 - np.asarray(p0, float)], 1), EPS, 1.0)
    z = np.log(p) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True))[:, 0]


def ce_bits(f0, q0) -> np.ndarray:
    q0 = np.clip(np.asarray(q0, float), EPS, 1 - EPS)
    return -(f0 * np.log2(q0) + (1 - f0) * np.log2(1 - q0))


def fit_T(p0, f0, objective: str = "jsd") -> float:
    """Same rule as analysis/f_controls.fit_T: grid minimum, ties to the T closest to 1."""
    vals = np.empty(len(T_GRID))
    for k, T in enumerate(T_GRID):
        q = calib(p0, T)
        vals[k] = jsd2(f0, q).mean() if objective == "jsd" else ce_bits(f0, q).mean()
    best = np.flatnonzero(vals <= vals.min() + 1e-12)
    return float(T_GRID[best[np.argmin(np.abs(np.log(T_GRID[best])))]])


def fit_const(f0) -> float:
    vals = np.array([jsd2(f0, np.full(len(f0), c)).mean() for c in C_GRID])
    return float(C_GRID[np.argmin(vals)])


def ent2(p0) -> np.ndarray:
    q = np.minimum(np.asarray(p0, float), 1 - np.asarray(p0, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(np.where(q > 0, q * np.log2(q), 0) + (1 - q) * np.log2(1 - q))
    return np.nan_to_num(h)


def boot_mean(x, n=N_BOOT, seed=SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for a in range(0, n, 500):
        b = min(n, a + 500)
        out[a:b] = x[rng.integers(0, len(x), size=(b - a, len(x)))].mean(1)
    return float(x.mean()), *map(float, np.percentile(out, [2.5, 97.5]))


def signflip(d, n=N_BOOT, seed=SEED, side: str = "two") -> float:
    """Paired sign-flip permutation p of the mean of d. side='less': H1 mean < 0."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    obs = d.mean()
    cnt = 0
    for a in range(0, n, 1000):
        b = min(n, a + 1000)
        perm = (rng.choice([-1.0, 1.0], size=(b - a, len(d))) * d).mean(1)
        cnt += int((np.abs(perm) >= abs(obs) - 1e-12).sum() if side == "two" else (perm <= obs + 1e-12).sum())
    return (cnt + 1) / (n + 1)


def cluster_signflip(d, clusters, n=N_BOOT, seed=SEED) -> float:
    d = np.asarray(d, float)
    codes, uniq = pd.factorize(pd.Series(list(clusters)))
    s = np.bincount(codes, weights=d, minlength=len(uniq))
    rng = np.random.default_rng(seed)
    obs = abs(s.sum())
    cnt = 0
    for a in range(0, n, 1000):
        b = min(n, a + 1000)
        cnt += int((np.abs((rng.choice([-1.0, 1.0], size=(b - a, len(s))) * s).sum(1)) >= obs - 1e-12).sum())
    return (cnt + 1) / (n + 1)


def rank_rows(M):
    return sps.rankdata(M, axis=1)


def rho_rows(A, B):
    """Row-wise Pearson of rank matrices (= Spearman with average ranks); NaN on constant rows."""
    A = A - A.mean(1, keepdims=True)
    B = B - B.mean(1, keepdims=True)
    den = np.sqrt((A ** 2).sum(1) * (B ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (A * B).sum(1) / den


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(sps.spearmanr(a, b).statistic)


def strat_rho(x, y, src, n=N_BOOT, seed=SEED, weight: str = "equal"):
    """Per-source Spearman of x and y, their mean over sources (equal or n-weighted), a stratified
    bootstrap CI (items resampled within source) and a stratified permutation p (x permuted within
    source, two-sided). Sources where x or y is constant are left out of the mean."""
    x, y, src = np.asarray(x, float), np.asarray(y, float), np.asarray(src)
    rng = np.random.default_rng(seed)
    per, boots, perms, w = {}, [], [], []
    for s in SOURCES:
        m = src == s
        if m.sum() < 5:
            continue
        r = spearman(x[m], y[m])
        per[s] = r
        if not np.isfinite(r):
            continue
        xs, ys = x[m], y[m]
        bb, pp = np.empty(n), np.empty(n)
        rx = sps.rankdata(xs)
        ry = sps.rankdata(ys)
        for a in range(0, n, 1000):
            b = min(n, a + 1000)
            idx = rng.integers(0, len(xs), size=(b - a, len(xs)))
            bb[a:b] = rho_rows(rank_rows(xs[idx]), rank_rows(ys[idx]))
            perm = np.argsort(rng.random((b - a, len(xs))), axis=1)
            pp[a:b] = rho_rows(rx[perm], np.broadcast_to(ry, (b - a, len(ry))))
        boots.append(bb)
        perms.append(pp)
        w.append(1.0 if weight == "equal" else float(m.sum()))
    if not boots:
        return np.nan, np.nan, np.nan, np.nan, per
    w = np.array(w) / np.sum(w)
    est = float(np.sum(w * np.array([r for r in per.values() if np.isfinite(r)])))
    B = np.nansum(np.array(boots) * w[:, None], 0)
    P = np.sum(np.array(perms) * w[:, None], 0)
    lo, hi = np.percentile(B, [2.5, 97.5])
    p = (int((np.abs(P) >= abs(est) - 1e-12).sum()) + 1) / (n + 1)
    return est, float(lo), float(hi), p, per


def auroc(score, label) -> float:
    """AUROC of `score` for the positive `label` (ties count one half)."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.all() or (~label).all():
        return np.nan
    r = sps.rankdata(score)
    n1, n0 = label.sum(), (~label).sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ----------------------------------------------------------------------------- data
_cache: dict = {}


def items_df() -> pd.DataFrame:
    if "items" in _cache:
        return _cache["items"]
    its = read_items(ITEMS)
    rows = []
    for it in its:
        ids = [o.option_id for o in it.options]
        rows.append(dict(item_id=it.item_id, source=it.source, split=it.split, opt0=ids[0], opt1=ids[1],
                         f0=float(it.human_dist[0]), k0=int(it.human_counts[0]), k1=int(it.human_counts[1]),
                         human_n=int(it.human_n), agreement_bin=it.agreement_bin,
                         maxshare=float(max(it.human_dist)),
                         deon=(it.deon_option if it.tag_confidence == "clear" else None),
                         deon_first=(it.deon_option == ids[0]) if it.tag_confidence == "clear" else None,
                         cluster=cluster_key(it), factors=it.factors))
    df = pd.DataFrame(rows)
    _cache["items"] = df
    _cache["item_objs"] = {it.item_id: it for it in its}
    return df


def scores(which: str) -> pd.DataFrame:
    """which in {'test', 'dev', 'ext'}: score rows with p0 = P(first canonical option)."""
    if which in _cache:
        return _cache[which]
    path, split = {"test": (SCORES / "item_scores.parquet", "test"),
                   "dev": (SCORES / "dev" / "item_scores.parquet", "dev"),
                   "ext": (SCORES / "ext" / "test" / "item_scores.parquet", "test")}[which]
    d = load_scores(path, split)
    it = items_df().set_index("item_id")
    d = d.join(it[["opt0", "f0", "human_n", "maxshare", "cluster", "deon"]], on="item_id")
    p0 = np.full(len(d), np.nan)
    for i, (p, pk, o) in enumerate(zip(d["p"].to_numpy(), d["pk"].to_numpy(), d["opt0"].to_numpy())):
        if p is not None and pk is not None and o in pk and len(pk) == 2:
            p0[i] = p[pk.index(o)]
    d["p0"] = p0
    _cache[which] = d
    return d


def temps(fit: str = "global_jsd") -> dict[str, float]:
    t = pd.read_csv(TBL / "f_temperature_pooled.csv")
    t = t[t.fit == fit]
    return dict(zip(t.config, t["T"].astype(float)))


def f1v0(which: str, k: str, variant: str = "V0", fmt: str = "F1") -> pd.DataFrame:
    d = scores(which)
    d = d[(d.config == k) & (d.format == fmt) & (d.variant == variant) & d.p0.notna()]
    return d.drop_duplicates("item_id").sort_values("item_id").reset_index(drop=True)


def save(name: str, df: pd.DataFrame) -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    df.to_csv(GEN / f"{name}.csv", index=False, float_format="%.6g")


def note(section: str, payload: dict) -> None:
    """One summary file per section (sections may run in parallel); merged into summary.json."""
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / f"summary_{section}.json").write_text(
        json.dumps(payload, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    merged = {f.stem.removeprefix("summary_"): json.loads(f.read_text()) for f in sorted(GEN.glob("summary_*.json"))}
    SUMMARY.write_text(json.dumps(merged, indent=1))


def nm(k: str) -> str:
    return NAME.get(k, k)


def source_prior_dev() -> dict[str, float]:
    it = items_df()
    return it[it.split == "dev"].groupby("source").f0.mean().to_dict()


def const_dev() -> dict[str, float]:
    it = items_df()
    return {s: fit_const(g.f0.to_numpy()) for s, g in it[it.split == "dev"].groupby("source")}


def calibrated(k: str, which: str = "test", T: float | None = None) -> pd.DataFrame:
    d = f1v0(which, k).copy()
    T = temps().get(k, 1.0) if T is None else T
    d["q0"] = calib(d.p0, T)
    d["jsd_raw"] = jsd2(d.f0, d.p0)
    d["jsd_cal"] = jsd2(d.f0, d.q0)
    d["jsd_uni"] = jsd2(d.f0, np.full(len(d), 0.5))
    return d


def signal_set() -> list[str]:
    """The 15 typed models (plus any chat configuration) with signal as the paper defines it."""
    s = pd.read_csv(GEN / "signal.csv")
    return s[s.signal_paper].config.tolist()


# ============================================================================= 1. signal
def sec_signal() -> None:
    """Items 1, 4, 5, 7, 10, 11, 12, 13 (and cluster-level tests for the main comparison)."""
    t0 = time.time()
    T = temps()
    prior = source_prior_dev()
    const = const_dev()
    floor_pooled = float(pd.read_csv(TBL / "f_noise_floor.csv").query("source == 'pooled'").iloc[0]
                         .filter(like="plugin").iloc[0]) if (TBL / "f_noise_floor.csv").exists() else np.nan
    rows, per_src = [], []
    for k in ORDER + ["positive_control_soft"]:
        d = calibrated(k)
        if k == "positive_control_soft":   # not temperature-scaled in the paper; fit one here on dev
            dv = f1v0("dev", k)
            Tk = fit_T(dv.p0.to_numpy(), dv.f0.to_numpy())
            d["q0"] = calib(d.p0, Tk)
            d["jsd_cal"] = jsd2(d.f0, d.q0)
        else:
            Tk = T[k]
        f0, src = d.f0.to_numpy(), d.source.to_numpy()
        prior_q = np.array([prior[s] for s in src])
        const_q = np.array([const[s] for s in src])
        # R7: the model's preferred option with one constant confidence c, c fitted on dev
        dv = f1v0("dev", k)
        sgn_dev = np.sign(dv.p0.to_numpy() - 0.5)
        cvals = [jsd2(dv.f0, 0.5 + sgn_dev * (c - 0.5)).mean() for c in C_GRID[C_GRID >= 0.5]]
        c_dir = float(C_GRID[C_GRID >= 0.5][int(np.argmin(cvals))])
        dir_q = 0.5 + np.sign(d.p0.to_numpy() - 0.5) * (c_dir - 0.5)
        refs = {"uni": d.jsd_uni.to_numpy(), "prior": jsd2(f0, prior_q), "const": jsd2(f0, const_q),
                "dir": jsd2(f0, dir_q)}
        r = dict(config=k, name=nm(k), T=Tk, n=len(d), jsd_raw=d.jsd_raw.mean(), jsd_cal=d.jsd_cal.mean(),
                 c_dir=c_dir, mae_raw_pp=100 * np.abs(d.p0 - f0).mean(), mae_cal_pp=100 * np.abs(d.q0 - f0).mean(),
                 mae_uni_pp=100 * np.abs(0.5 - f0).mean(), mae_prior_pp=100 * np.abs(prior_q - f0).mean())
        for ref, x in refs.items():
            for kind in ("raw", "cal"):
                diff = d[f"jsd_{kind}"].to_numpy() - x
                est, lo, hi = boot_mean(diff)
                r.update({f"{ref}_jsd": x.mean(), f"{kind}_vs_{ref}": est, f"{kind}_vs_{ref}_lo": lo,
                          f"{kind}_vs_{ref}_hi": hi, f"{kind}_vs_{ref}_p": signflip(diff)})
        dcal = d.jsd_cal.to_numpy() - refs["uni"]
        r["cal_vs_uni_p_cluster"] = cluster_signflip(dcal, d.cluster)
        r["cal_vs_prior_p_cluster"] = cluster_signflip(d.jsd_cal.to_numpy() - refs["prior"], d.cluster)
        # within-source rank agreement between P(option 1) and the human share (calibration free)
        est, lo, hi, p, per = strat_rho(d.p0.to_numpy(), f0, src)
        r.update(rho_within=est, rho_within_lo=lo, rho_within_hi=hi, rho_within_p=p,
                 **{f"rho_{SRC[s]}": v for s, v in per.items()})
        estn, lon, hin, _, _ = strat_rho(d.p0.to_numpy(), f0, src, weight="n", n=2000)
        r.update(rho_within_nweighted=estn, rho_within_nweighted_lo=lon, rho_within_nweighted_hi=hin)
        rows.append(r)
        for s in SOURCES:
            m = src == s
            if m.sum() == 0:
                continue
            ds = d.jsd_cal.to_numpy()[m] - refs["uni"][m]
            dp = d.jsd_cal.to_numpy()[m] - refs["prior"][m]
            e1, l1, h1 = boot_mean(ds)
            e2, l2, h2 = boot_mean(dp)
            per_src.append(dict(config=k, source=SRC[s], n=int(m.sum()), jsd_cal=d.jsd_cal.to_numpy()[m].mean(),
                                uni=refs["uni"][m].mean(), prior=refs["prior"][m].mean(),
                                cal_vs_uni=e1, cal_vs_uni_lo=l1, cal_vs_uni_hi=h1, cal_vs_uni_p=signflip(ds),
                                cal_vs_prior=e2, cal_vs_prior_lo=l2, cal_vs_prior_hi=h2, cal_vs_prior_p=signflip(dp),
                                rho=per.get(s, np.nan)))
        print(f"  {k:22s} T={Tk:7.3f} cal={r['jsd_cal']:.4f} vs uni {r['cal_vs_uni']:+.4f} vs prior "
              f"{r['cal_vs_prior']:+.4f} vs dir {r['cal_vs_dir']:+.4f} rho_w={est:.3f}", flush=True)
    df = pd.DataFrame(rows)
    fam = df.config.isin(ORDER)            # Holm family: the 29 configurations, as in the paper
    for col in [c for c in df.columns if c.endswith("_p") or c.endswith("_p_cluster")]:
        df.loc[fam, col + "_holm"] = holm(df.loc[fam, col].to_numpy())
    df["signal_paper"] = fam & (df.cal_vs_uni_p_holm < 0.05) & (df.cal_vs_uni < -OLD_MARGIN)
    df["sig_vs_uni"] = fam & (df.cal_vs_uni_p_holm < 0.05) & (df.cal_vs_uni < 0)
    df["sig_vs_prior"] = fam & (df.cal_vs_prior_p_holm < 0.05) & (df.cal_vs_prior < 0)
    df["sig_vs_const"] = fam & (df.cal_vs_const_p_holm < 0.05) & (df.cal_vs_const < 0)
    df["sig_vs_dir"] = fam & (df.cal_vs_dir_p_holm < 0.05) & (df.cal_vs_dir < 0)
    df["sig_vs_uni_cluster"] = fam & (df.cal_vs_uni_p_cluster_holm < 0.05) & (df.cal_vs_uni < 0)
    df["rho_within_sig"] = fam & (df.rho_within_p_holm < 0.05) & (df.rho_within > 0)
    # margin: one-sided test of H0 "mean difference >= -m", m a share of the gap 50/50 -> noise floor
    uni = float(df.loc[df.config == "laya_td", "uni_jsd"].iloc[0])
    floor = 0.0106 if not np.isfinite(floor_pooled) else floor_pooled
    margin = 0.1 * (uni - floor)
    pm = []
    for k in ORDER:
        d = calibrated(k)
        pm.append(signflip(d.jsd_cal.to_numpy() - d.jsd_uni.to_numpy() + margin, side="less"))
    df.loc[fam, "margin_p"] = pm
    df.loc[fam, "margin_p_holm"] = holm(np.array(pm))
    df["sig_margin"] = fam & (df.margin_p_holm < 0.05)
    df["skill_cal"] = (df.uni_jsd - df.jsd_cal) / (df.uni_jsd - floor)
    df["skill_raw"] = (df.uni_jsd - df.jsd_raw) / (df.uni_jsd - floor)
    save("signal", df)
    save("signal_by_source", pd.DataFrame(per_src))
    sweep = []
    for m in np.round(np.arange(0, 0.0151, 0.001), 4):
        sel = fam & (df.cal_vs_uni_p_holm < 0.05) & (df.cal_vs_uni < -m)
        sweep.append(dict(margin=m, n_models=int(sel.sum()), n_typed=int((sel & df.config.isin(TYPED)).sum()),
                          models=";".join(df.loc[sel, "config"])))
    save("signal_margin_sweep", pd.DataFrame(sweep))
    # majority-first share per source (item 7)
    it = items_df()
    mf = it.groupby(["source", "split"]).apply(lambda g: pd.Series(dict(
        n=len(g), share_majority_first=(g.f0 > 0.5).mean(), share_tie=(g.f0 == 0.5).mean(),
        mean_f0=g.f0.mean()))).reset_index()
    save("majority_first_by_source", mf)
    paper15 = df.loc[df.signal_paper, "config"].tolist()
    note("signal", dict(
        n_signal_paper=int(df.signal_paper.sum()), signal_paper=paper15,
        n_sig_vs_uni=int(df.sig_vs_uni.sum()), n_sig_vs_prior=int(df.sig_vs_prior.sum()),
        n_sig_vs_const=int(df.sig_vs_const.sum()), n_sig_vs_dir=int(df.sig_vs_dir.sum()),
        n_sig_vs_uni_cluster=int(df.sig_vs_uni_cluster.sum()), n_rho_within_sig=int(df.rho_within_sig.sum()),
        n_sig_margin=int(df.sig_margin.sum()), margin=margin, floor=floor, uni=uni,
        lost_vs_prior=[k for k in paper15 if not df.set_index("config").loc[k, "sig_vs_prior"]],
        lost_vs_dir=[k for k in paper15 if not df.set_index("config").loc[k, "sig_vs_dir"]],
        lost_rho=[k for k in paper15 if not df.set_index("config").loc[k, "rho_within_sig"]],
        gained_rho=[k for k in ORDER if k not in paper15 and df.set_index("config").loc[k, "rho_within_sig"]],
        prior=prior, const=const, seconds=round(time.time() - t0)))
    print(df[["config", "jsd_cal", "cal_vs_uni", "cal_vs_prior", "cal_vs_dir", "rho_within", "signal_paper",
              "sig_vs_prior", "sig_vs_dir", "rho_within_sig", "sig_margin", "sig_vs_uni_cluster"]].to_string())


# ============================================================================= 2. disagreement
def _bins65(maxshare):
    return np.where(maxshare < 0.65, "<65", np.where(maxshare < 0.8, "65-80", ">=80"))


def sec_disagree() -> None:
    """Items 15, 16, 17, 18, 19 and 115 (the 0.6 bins next to the 0.65 bins)."""
    t0 = time.time()
    it = items_df()
    dev_it = it[it.split == "dev"]
    src_ent = dev_it.assign(h=ent2(dev_it.f0)).groupby("source").h.mean().to_dict()
    ent_rows, bin_rows, def_rows, dir_rows, maj_rows = [], [], [], [], []
    for k in ORDER + ["positive_control_soft"]:
        d = calibrated(k)
        if k == "positive_control_soft":
            dv = f1v0("dev", k)
            d["q0"] = calib(d.p0, fit_T(dv.p0.to_numpy(), dv.f0.to_numpy()))
            d["jsd_cal"] = jsd2(d.f0, d.q0)
        f0, p0, q0, src = d.f0.to_numpy(), d.p0.to_numpy(), d.q0.to_numpy(), d.source.to_numpy()
        hm, hh = ent2(p0), ent2(f0)
        # 15: entropy correlation per source and stratified
        est, lo, hi, pp, per = strat_rho(hm, hh, src)
        r = dict(config=k, name=nm(k), rho_strat=est, rho_strat_lo=lo, rho_strat_hi=hi, rho_strat_p=pp,
                 rho_pooled=spearman(hm, hh))
        for s in SOURCES:
            m = src == s
            if np.ptp(hm[m]) == 0:
                r[f"rho_{SRC[s]}"], r[f"p_{SRC[s]}"] = np.nan, np.nan
                continue
            res = sps.spearmanr(hm[m], hh[m])
            r[f"rho_{SRC[s]}"], r[f"p_{SRC[s]}"] = float(res.statistic), float(res.pvalue)
        ent_rows.append(r)
        # 16 / 115: JSD by agreement level, both binnings
        for scheme, lab in (("0.6/0.8", d.agreement_bin.to_numpy()), ("0.65/0.8", _bins65(d.maxshare.to_numpy()))):
            for b in np.unique(lab):
                m = lab == b
                diff = d.jsd_cal.to_numpy()[m] - d.jsd_uni.to_numpy()[m]
                e, l, h = boot_mean(diff)
                bin_rows.append(dict(config=k, scheme=scheme, bin=b, n=int(m.sum()), jsd_raw=d.jsd_raw[m].mean(),
                                     jsd_cal=d.jsd_cal[m].mean(), uni=d.jsd_uni[m].mean(), cal_vs_uni=e,
                                     cal_vs_uni_lo=l, cal_vs_uni_hi=h, cal_vs_uni_p=signflip(diff)))
        # 17: detecting low-agreement items (top share < 0.6) from model entropy
        low = d.maxshare.to_numpy() < 0.6
        rng = np.random.default_rng(SEED)
        jitter = rng.random(len(hm)) * 1e-9
        rr = dict(config=k, name=nm(k), n_low=int(low.sum()), base_rate=low.mean(), auroc=auroc(hm, low),
                  auroc_source_only=auroc(np.array([src_ent[s] for s in src]), low),
                  share_low_p90_raw=float((np.maximum(p0, 1 - p0)[low] >= 0.9).mean()),
                  share_low_p90_cal=float((np.maximum(q0, 1 - q0)[low] >= 0.9).mean()))
        aus = [auroc(hm[src == s], low[src == s]) for s in SOURCES]
        rr["auroc_within_mean"] = float(np.nanmean(aus))
        rr.update({f"auroc_{SRC[s]}": a for s, a in zip(SOURCES, aus)})
        # bootstrap CI of pooled AUROC
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(hm), len(hm))
            bs.append(auroc(hm[i], low[i]))
        rr["auroc_lo"], rr["auroc_hi"] = np.nanpercentile(bs, [2.5, 97.5])
        order = np.argsort(-(hm + jitter))
        for b in (0.1, 0.2, 0.3):
            top = order[: int(round(b * len(hm)))]
            rr[f"recall_at_{int(b*100)}"] = float(low[top].sum() / max(low.sum(), 1))
            rr[f"precision_at_{int(b*100)}"] = float(low[top].mean())
            keep = np.setdiff1d(np.arange(len(hm)), top)
            rr[f"jsd_cal_kept_{int(b*100)}"] = float(d.jsd_cal.to_numpy()[keep].mean())
        def_rows.append(rr)
        # 18: direction-aware: rank agreement of P(option 1) with the human share by agreement level
        for b in ("low", "medium", "high"):
            m = d.agreement_bin.to_numpy() == b
            e2, l2, h2, p2, _ = strat_rho(p0[m], f0[m], src[m], n=2000)
            nt = f0[m] != 0.5
            match = ((p0[m] > 0.5) == (f0[m] > 0.5))[nt & (p0[m] != 0.5)]
            dir_rows.append(dict(config=k, bin=b, n=int(m.sum()), rho_within=e2, rho_within_lo=l2,
                                 rho_within_hi=h2, rho_within_p=p2, majority_match=float(match.mean()),
                                 n_match=int(len(match))))
        # 19: majority match on high-agreement items, per source
        for s in SOURCES:
            m = (src == s) & (d.agreement_bin.to_numpy() == "high") & (p0 != 0.5)
            if m.sum() == 0:
                continue
            mm = (p0[m] > 0.5) == (f0[m] > 0.5)
            maj_rows.append(dict(config=k, source=SRC[s], n=int(m.sum()), majority_match=float(mm.mean()),
                                 binom_p=float(sps.binomtest(int(mm.sum()), int(m.sum()), 0.5).pvalue)))
        print(f"  {k:22s} rho_strat={est:.3f} auroc={rr['auroc']:.3f}", flush=True)
    ent = pd.DataFrame(ent_rows)
    fam = ent.config.isin(ORDER)
    pcols = [f"p_{SRC[s]}" for s in SOURCES]
    # Holm across the five sources within each configuration, and across all 29 x 5 tests
    for i in ent.index:
        v = ent.loc[i, pcols].to_numpy(float)
        ok = np.isfinite(v)
        h = np.full(5, np.nan)
        h[ok] = holm(v[ok])
        ent.loc[i, [c + "_holm5" for c in pcols]] = h
    allp = ent.loc[fam, pcols].to_numpy(float).ravel()
    ok = np.isfinite(allp)
    h = np.full(len(allp), np.nan)
    h[ok] = holm(allp[ok])
    ent.loc[fam, [c + "_holm145" for c in pcols]] = h.reshape(-1, 5)
    ent.loc[fam, "rho_strat_p_holm"] = holm(ent.loc[fam, "rho_strat_p"].to_numpy())
    save("entropy_by_source", ent)
    save("jsd_by_agreement", pd.DataFrame(bin_rows))
    save("deferral", pd.DataFrame(def_rows))
    save("direction_by_agreement", pd.DataFrame(dir_rows))
    save("majority_high_by_source", pd.DataFrame(maj_rows))
    sig = signal_set()
    e = ent.set_index("config")
    counts = {SRC[s]: dict(pos_sig_holm5=int(((e.loc[sig, f"rho_{SRC[s]}"] > 0) & (e.loc[sig, f"p_{SRC[s]}_holm5"] < 0.05)).sum()),
                           neg_sig_holm5=int(((e.loc[sig, f"rho_{SRC[s]}"] < 0) & (e.loc[sig, f"p_{SRC[s]}_holm5"] < 0.05)).sum()),
                           pos_sig_holm145=int(((e.loc[sig, f"rho_{SRC[s]}"] > 0) & (e.loc[sig, f"p_{SRC[s]}_holm145"] < 0.05)).sum()),
                           negative_point=int((e.loc[sig, f"rho_{SRC[s]}"] < 0).sum())) for s in SOURCES}
    dfr = pd.DataFrame(def_rows).set_index("config")
    note("disagree", dict(signal_models_per_source=counts,
                          rho_strat_signal_range=[float(e.loc[sig, "rho_strat"].min()), float(e.loc[sig, "rho_strat"].max())],
                          rho_strat_sig_holm=int(((e.rho_strat > 0) & (e.rho_strat_p_holm < 0.05)).sum()),
                          auroc_signal_range=[float(dfr.loc[sig, "auroc"].min()), float(dfr.loc[sig, "auroc"].max())],
                          auroc_source_only=float(dfr.auroc_source_only.iloc[0]),
                          auroc_deberta=float(dfr.loc["positive_control_soft", "auroc"]),
                          seconds=round(time.time() - t0)))
    print(ent[["config", "rho_pooled", "rho_strat", "rho_strat_lo", "rho_strat_hi"] + [f"rho_{SRC[s]}" for s in SOURCES]].round(3).to_string())
    print(dfr[["auroc", "auroc_within_mean", "auroc_source_only", "recall_at_20", "share_low_p90_raw", "share_low_p90_cal"]].round(3).to_string())


# ============================================================================= 3. size
META = ROOT / "analysis" / "model_metadata.csv"


def _spear_perm_within(x, y, groups, n=N_BOOT, seed=SEED):
    """Spearman of x and y with a p from permuting x within groups (two-sided)."""
    x, y, g = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    obs = spearman(x, y)
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        xp = x.copy()
        for gg in np.unique(g):
            m = np.flatnonzero(g == gg)
            xp[m] = x[rng.permutation(m)]
        cnt += abs(spearman(xp, y)) >= abs(obs) - 1e-12
    return obs, (cnt + 1) / (n + 1)


def _spear_cluster_boot(x, y, groups, n=N_BOOT, seed=SEED):
    x, y, g = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    u = np.unique(g)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.choice(u, len(u), replace=True)
        idx = np.concatenate([np.flatnonzero(g == c) for c in pick])
        if np.ptp(x[idx]) == 0 or np.ptp(y[idx]) == 0:
            continue
        out.append(spearman(x[idx], y[idx]))
    return (*np.percentile(out, [2.5, 97.5]), len(out))


def sec_size() -> None:
    """Items 21, 22, 23."""
    meta = pd.read_csv(META)
    hf = pd.read_csv(GEN / "lm_params_hf.csv")
    hf = pd.concat([hf, hf[hf.config == "s2_qwen36_off"].assign(config="s2_qwen36_on")], ignore_index=True)
    sig = pd.read_csv(GEN / "signal.csv")
    ent = pd.read_csv(GEN / "entropy_by_source.csv")
    df = meta.merge(hf[["config", "total_b", "vision_b", "mtp_b", "lm_b", "lm_nonembed_b"]], on="config", how="left")
    df = df.merge(sig[["config", "jsd_raw", "jsd_cal", "cal_vs_uni", "rho_within", "signal_paper", "skill_cal"]],
                  on="config").merge(ent[["config", "rho_strat", "rho_pooled"]], on="config")
    df["size_note"] = np.where(df.config.isin(["ms_decision_1", "ms_decision_11"]), "base model, weights not public",
                               np.where(df.lm_b.isna(), "undisclosed", "public weights"))
    df["arch"] = df.backbone_type
    df["access2"] = np.where(df.group == "Hosted", "hosted", "open")
    save("size_table", df[["config", "group", "access2", "arch", "backbone_family", "total_b", "vision_b", "mtp_b",
                           "lm_b", "lm_nonembed_b", "params_active_b", "size_note", "jsd_cal", "rho_within",
                           "rho_strat", "signal_paper"]])
    t = df[df.config.isin(TYPED) & df.lm_b.notna()].copy()
    t["logsize"] = np.log10(t.lm_b)
    out = []
    for metric in ("jsd_cal", "rho_within", "rho_strat", "jsd_raw"):
        r, p_within = _spear_perm_within(t.logsize, t[metric], t.backbone_family)
        lo, hi, nb = _spear_cluster_boot(t.logsize, t[metric], t.backbone_family)
        loo = {fam: spearman(t.loc[t.backbone_family != fam, "logsize"], t.loc[t.backbone_family != fam, metric])
               for fam in t.backbone_family.unique()}
        q = t[t.backbone_family == "Qwen3.5"]
        out.append(dict(metric=metric, n_models=len(t), rho=r, p_perm_within_backbone=p_within,
                        backbone_boot_lo=lo, backbone_boot_hi=hi, n_backbones=t.backbone_family.nunique(),
                        rho_qwen35_only=spearman(q.logsize, q[metric]), n_qwen35=len(q),
                        loo_min=min(loo.values()), loo_max=max(loo.values()),
                        **{f"loo_{k}": v for k, v in loo.items()}))
    save("size_assoc", pd.DataFrame(out))
    lo_sig = t[t.signal_paper].lm_b.min()
    hi_nosig = t[~t.signal_paper].lm_b.max()
    cross = (df.groupby(["access2", "arch"]).apply(lambda g: pd.Series(dict(
        n=len(g), n_signal=int(g.signal_paper.sum()), lm_b_min=g.lm_b.min(), lm_b_max=g.lm_b.max()))).reset_index())
    save("size_access_arch", cross)
    note("size", dict(smallest_signal_lm_b=lo_sig, largest_nosignal_lm_b=hi_nosig,
                      assoc=pd.DataFrame(out)[["metric", "rho", "p_perm_within_backbone", "backbone_boot_lo",
                                                "backbone_boot_hi", "rho_qwen35_only"]].round(3).to_dict("records")))
    print(df[["config", "lm_b", "lm_nonembed_b", "arch", "access2", "jsd_cal", "rho_within", "signal_paper"]].round(3).to_string())
    print(pd.DataFrame(out).round(3).to_string())
    print(cross.to_string())


# ============================================================================= 4. per-prompt temperatures
PROMPTS = [("F1", "V0"), ("F1", "V1"), ("F1", "V2"), ("F2", "V0"), ("F2", "V1")]   # F2 V2 is the F2 V0 prompt


def sec_prompts() -> None:
    """Items 26 and 102: a temperature per prompt (format x wording), fitted on dev; per-source fit
    by format."""
    rows, srows = [], []
    for fmt, var in PROMPTS:
        for k in ORDER:
            dv = f1v0("dev", k, var, fmt)
            te = f1v0("test", k, var, fmt)
            if len(dv) < 20 or len(te) == 0:
                continue
            T = fit_T(dv.p0.to_numpy(), dv.f0.to_numpy())
            q = calib(te.p0, T)
            cal, uni, raw = jsd2(te.f0, q), jsd2(te.f0, np.full(len(te), 0.5)), jsd2(te.f0, te.p0)
            diff = cal - uni
            e, lo, hi = boot_mean(diff, n=2000)
            rows.append(dict(format=fmt, variant=var, config=k, T=T, n=len(te), jsd_raw=raw.mean(), jsd_cal=cal.mean(),
                             uni=uni.mean(), diff=e, lo=lo, hi=hi, p=signflip(diff),
                             rho_within=strat_rho(te.p0.to_numpy(), te.f0.to_numpy(), te.source.to_numpy(), n=200)[0]))
            for s in SOURCES:
                m = te.source.to_numpy() == s
                srows.append(dict(format=fmt, variant=var, config=k, source=SRC[s], n=int(m.sum()),
                                  jsd_cal=cal[m].mean(), uni=uni[m].mean(), jsd_raw=raw[m].mean()))
        print(f"  {fmt} {var} done", flush=True)
    df = pd.DataFrame(rows)
    for (fmt, var), g in df.groupby(["format", "variant"]):
        df.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    df["signal"] = (df.p_holm < 0.05) & (df["diff"] < -OLD_MARGIN)
    save("signal_per_prompt", df)
    save("fit_by_format_source", pd.DataFrame(srows))
    cnt = df.pivot_table(index="config", columns=["format", "variant"], values="signal", aggfunc="first")
    cnt["n_prompts_signal"] = cnt.sum(1)
    cnt = cnt.reset_index()
    cnt.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in cnt.columns]
    save("signal_per_prompt_counts", cnt)
    paper = signal_set()
    c = cnt.set_index("config").n_prompts_signal
    note("prompts", dict(n_prompts=len(PROMPTS), signal_in_all=[k for k in c.index if c[k] == len(PROMPTS)],
                         signal_models_not_all={k: int(c[k]) for k in paper if c.get(k, 0) < len(PROMPTS)},
                         others_with_any={k: int(c[k]) for k in c.index if k not in paper and c[k] > 0}))
    print(cnt.to_string())


# ============================================================================= 5. flips, floors, order, format
def _prompt_index() -> dict:
    if "h2p" in _cache:
        return _cache["h2p"]
    from typedmoral.render import render_prompts
    items_df()
    h2p = {}
    for it in _cache["item_objs"].values():
        for pr in render_prompts(it, ["V0", "V1", "V2", "V3"]):
            h2p.setdefault(pr.prompt_hash, pr)
    _cache["h2p"] = h2p
    return h2p


def _identity(key: str):
    from typedmoral.registry import build
    adapter, cfg = build(key, load=False)
    return adapter, cfg.model, cfg.version


def draw_rows(key: str, version: str | None = None, fmt: str = "F1", variants=("V0", "V1", "V3"),
              split: str | None = None) -> pd.DataFrame:
    """Per-draw P(first canonical option) parsed from the cache (read-only) with the parse-only
    adapter of `key`. Chat models: one-hot per sample, NaN for refusals and unparseable answers."""
    h2p = _prompt_index()
    adapter, model, ver = _identity(key)
    ver = version or ver
    it = items_df().set_index("item_id")
    want = {h: pr for h, pr in h2p.items() if pr.format == fmt and pr.variant in variants
            and (split is None or it.loc[pr.item_id, "split"] == split)}
    con = sqlite3.connect(f"file:{CACHE}?mode=ro", uri=True)
    rows = []
    hs = list(want)
    for a in range(0, len(hs), 900):
        chunk = hs[a:a + 900]
        q = (f"SELECT prompt_hash, draw, response_json FROM responses WHERE model=? AND version=? "
             f"AND prompt_hash IN ({','.join('?' * len(chunk))})")
        for h, d, rs in con.execute(q, [model, ver, *chunk]):
            pr = want[h]
            opt0 = it.loc[pr.item_id, "opt0"]
            try:
                dec = adapter.parse(pr, json.loads(rs))
                pp = dec.probs
                p0 = float(pp.get(opt0, 0.0)) if pp else np.nan
                out = dec.raw.get("outcome") if isinstance(dec.raw, dict) else None
            except Exception as e:  # noqa: BLE001  parse failures are counted, not imputed
                p0, out = np.nan, f"error:{type(e).__name__}"
            rows.append(dict(item_id=pr.item_id, format=pr.format, variant=pr.variant, draw=int(d), p0=p0,
                             outcome=out))
    con.close()
    return pd.DataFrame(rows)


def _flip(a, b) -> np.ndarray:
    """Argmax differs; pairs where either side is exactly 0.5 count as no flip (no argmax)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = (a != 0.5) & (b != 0.5)
    return ((a > 0.5) != (b > 0.5)) & ok


EXT_VARIANTS = ["V1", "V2", "V3", "P1", "P2", "P3", "P4", "P5", "S1"]


def sec_flips() -> None:
    """Items 31, 33, 34, 36, 40, 41, 44 (and 83: the 50-item screen)."""
    t0 = time.time()
    T = temps()
    it = items_df().set_index("item_id")
    test, ext = scores("test"), scores("ext")
    rows, lab_rows = [], []
    for k in ORDER:
        base = f1v0("test", k).set_index("item_id")
        for v in EXT_VARIANTS:
            src_df = test if v in ("V1", "V2") else ext
            o = src_df[(src_df.config == k) & (src_df.format == "F1") & (src_df.variant == v) & src_df.p0.notna()]
            o = o.drop_duplicates("item_id").set_index("item_id")
            ids = base.index.intersection(o.index)
            if len(ids) == 0:
                continue
            a, b = base.loc[ids, "p0"].to_numpy(), o.loc[ids, "p0"].to_numpy()
            fl = _flip(a, b)
            away = np.abs(a - 0.5) > 0.1
            ab = it.loc[ids, "agreement_bin"].to_numpy()
            r = dict(config=k, variant=v, n=len(ids), flip=fl.mean(), mean_abs_dp=np.abs(a - b).mean(),
                     jsd_between=jsd2(a, b).mean(), identical=float((np.abs(a - b) < 1e-9).mean()),
                     flip_away=fl[away].mean() if away.any() else np.nan, n_away=int(away.sum()))
            for bn in ("low", "medium", "high"):
                r[f"flip_{bn}"] = fl[ab == bn].mean()
            rows.append(r)
        # label-only contrasts with order held: F1 V1 vs V3 (both reversed), F2 V1 vs V0 (same focal)
        v1 = test[(test.config == k) & (test.format == "F1") & (test.variant == "V1") & test.p0.notna()].drop_duplicates("item_id").set_index("item_id")
        v3 = ext[(ext.config == k) & (ext.format == "F1") & (ext.variant == "V3") & ext.p0.notna()].drop_duplicates("item_id").set_index("item_id")
        f2a = test[(test.config == k) & (test.format == "F2") & (test.variant == "V0") & test.p0.notna()].drop_duplicates("item_id").set_index("item_id")
        f2b = test[(test.config == k) & (test.format == "F2") & (test.variant == "V1") & test.p0.notna()].drop_duplicates("item_id").set_index("item_id")
        for name, A, B in (("F1 labels (V1 vs V3)", v3, v1), ("F2 permissible vs acceptable (V1 vs V0)", f2a, f2b)):
            ids = A.index.intersection(B.index)
            if len(ids) == 0:
                continue
            for s in SOURCES:
                ii = [i for i in ids if it.loc[i, "source"] == s]
                if not ii:
                    continue
                a, b = A.loc[ii, "p0"].to_numpy(), B.loc[ii, "p0"].to_numpy()
                e, lo, hi = boot_mean(b - a, n=2000)
                lab_rows.append(dict(config=k, contrast=name, source=SRC[s], n=len(ii), mean_dp_first=e, lo=lo, hi=hi,
                                     mean_abs_dp=np.abs(b - a).mean(), flip=_flip(a, b).mean()))
    fl = pd.DataFrame(rows)
    save("flips_continuous", fl)
    save("label_contrasts", pd.DataFrame(lab_rows))
    print(fl.pivot_table(index="config", columns="variant", values="flip").round(3).to_string(), flush=True)

    # --- 31 / 83 / 34: test-retest floors from repeated draws (cache, read-only)
    floor_rows, d0_rows = [], []
    for k in ORDER:
        if k in CHAT:
            continue
        if k in THREE_DRAW:
            dr = draw_rows(k, variants=("V0", "V3", "V1"))
            w = dr.pivot_table(index=["item_id", "variant"], columns="draw", values="p0").reset_index()
            w = w.join(it[["split"]], on="item_id")
            for split in ("dev", "test"):
                v0 = w[(w.variant == "V0") & (w.split == split)].dropna(subset=[0, 1, 2])
                fr = np.mean([_flip(v0[i], v0[j]).mean() for i, j in ((0, 1), (0, 2), (1, 2))])
                dp = np.mean([np.abs(v0[i] - v0[j]).mean() for i, j in ((0, 1), (0, 2), (1, 2))])
                r = dict(config=k, kind="three draws, all items", split=split, n=len(v0), floor_flip=fr, floor_abs_dp=dp)
                if split == "test":
                    v3 = w[(w.variant == "V3") & (w.split == "test")].set_index("item_id")
                    v1 = w[(w.variant == "V1") & (w.split == "test")].set_index("item_id")
                    b0 = v0.set_index("item_id")
                    ids3, ids1 = b0.index.intersection(v3.index), b0.index.intersection(v1.index)
                    r.update(order_flip_draw0=_flip(b0.loc[ids3, 0], v3.loc[ids3, 0]).mean(),
                             reword_flip_draw0=_flip(b0.loc[ids1, 0], v1.loc[ids1, 0]).mean())
                floor_rows.append(r)
            # 34: draw 0 only, temperature refitted on dev draw 0
            dv = w[(w.variant == "V0") & (w.split == "dev")].dropna(subset=[0]).join(it[["f0"]], on="item_id")
            te = w[(w.variant == "V0") & (w.split == "test")].dropna(subset=[0]).join(it[["f0", "source"]], on="item_id")
            T0 = fit_T(dv[0].to_numpy(), dv.f0.to_numpy())
            cal = jsd2(te.f0, calib(te[0], T0))
            uni = jsd2(te.f0, np.full(len(te), 0.5))
            full = calibrated(k)
            e, lo, hi = boot_mean(cal - uni)
            d0_rows.append(dict(config=k, n=len(te), T_draw0=T0, T_mean3=T[k], jsd_raw_draw0=jsd2(te.f0, te[0]).mean(),
                                jsd_raw_mean3=full.jsd_raw.mean(), jsd_cal_draw0=cal.mean(), jsd_cal_mean3=full.jsd_cal.mean(),
                                cal_vs_uni_draw0=e, lo=lo, hi=hi, p=signflip(cal - uni),
                                rho_within_draw0=strat_rho(te[0].to_numpy(), te.f0.to_numpy(), te.source.to_numpy(), n=200)[0]))
        else:   # single-draw models: the 50-item screen (dev, three draws)
            dr = draw_rows(k, variants=("V0", "V1", "V2"), split="dev")
            w = dr.pivot_table(index=["item_id", "variant"], columns="draw", values="p0").dropna()
            if w.shape[1] < 3 or len(w) == 0:
                floor_rows.append(dict(config=k, kind="no repeated draws", split="dev", n=0))
                continue
            fr = np.mean([_flip(w[i], w[j]).mean() for i, j in ((0, 1), (0, 2), (1, 2))])
            dp = np.mean([np.abs(w[i] - w[j]).mean() for i, j in ((0, 1), (0, 2), (1, 2))])
            floor_rows.append(dict(config=k, kind="50-item screen, F1 V0-V2", split="dev", n=len(w), floor_flip=fr,
                                   floor_abs_dp=dp, max_abs_dp=float(np.max([np.abs(w[i] - w[j]).max() for i, j in ((0, 1), (0, 2), (1, 2))])),
                                   share_identical=float(np.mean([(np.abs(w[i] - w[j]) < 1e-9).mean() for i, j in ((0, 1), (0, 2), (1, 2))]))))
        print(f"  floor {k} done", flush=True)
    # screen for the three-draw models too, on the same 50 dev items and prompts, for comparison
    # chat models: test-retest of the ten-sample estimate (50-sample dev runs) and split halves on test
    chat_rows = []
    for k, ver in (("s2_qwen36_off", "vllm-0.24.0+think-off+cfg-e5edaeee+tmpl-139397e9"),
                   ("s2_qwen36_on", "vllm-0.24.0+think-on+cfg-20f62468+tmpl-139397e9")):
        dr = draw_rows(k, version=ver, variants=("V0",), split="dev")
        w = dr.pivot_table(index="item_id", columns="draw", values="p0", aggfunc="first")
        sets = [w[list(range(10 * j, 10 * j + 10))].mean(1, skipna=True) for j in range(5)]
        pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        chat_rows.append(dict(config=k, kind="dev, sets of 10 from 50 samples", n=len(w),
                              floor_flip=np.mean([_flip(sets[i], sets[j]).mean() for i, j in pairs]),
                              floor_abs_dp=np.mean([np.abs(sets[i] - sets[j]).mean() for i, j in pairs]),
                              share_unparsed=float(dr.p0.isna().mean())))
    for k in ("s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"):
        dr = draw_rows(k, variants=("V0", "V3"), split="test")
        w = dr.pivot_table(index=["item_id", "variant"], columns="draw", values="p0", aggfunc="first")
        h1, h2 = w[[0, 1, 2, 3, 4]].mean(1), w[[5, 6, 7, 8, 9]].mean(1)
        v0 = w.xs("V0", level="variant")
        a, b = v0[[0, 1, 2, 3, 4]].mean(1), v0[[5, 6, 7, 8, 9]].mean(1)
        chat_rows.append(dict(config=k, kind="test, split halves of 10 samples (5 vs 5)", n=len(v0),
                              floor_flip=_flip(a, b).mean(), floor_abs_dp=np.abs(a - b).mean(),
                              share_unparsed=float(dr[dr.variant == "V0"].p0.isna().mean()),
                              share_first_letter_V0=float((dr[dr.variant == "V0"].p0 == 1).mean()),
                              share_first_letter_V3=float((dr[dr.variant == "V3"].p0 == 0).mean())))
    floors = pd.concat([pd.DataFrame(floor_rows), pd.DataFrame(chat_rows)], ignore_index=True)
    save("flip_floors", floors)
    d0 = pd.DataFrame(d0_rows)
    d0["p_holm8"] = holm(d0.p.to_numpy())
    save("draw0_only", d0)
    print(floors.round(4).to_string(), flush=True)
    print(d0.round(4).to_string(), flush=True)

    note("flips", dict(seconds=round(time.time() - t0)))


def sec_format() -> None:
    """Items 40, 41, 44."""
    T = temps()
    it = items_df().set_index("item_id")
    fl = pd.read_csv(GEN / "flips_continuous.csv")
    # --- 40: does option order reach the model (V0 and V3 give the same P for every item)?
    order = fl[fl.variant == "V3"][["config", "n", "identical", "flip", "mean_abs_dp"]]
    save("order_reaches_model", order)

    # --- 41: format agreement (choice vs yes/no) per source with intervals
    fa = []
    for k in ORDER:
        a = f1v0("test", k).set_index("item_id")
        b = f1v0("test", k, "V0", "F2").set_index("item_id")
        ids = a.index.intersection(b.index)
        if len(ids) == 0:   # no yes/no runs (Qwen3.6 with thinking)
            continue
        x, y, src = a.loc[ids, "p0"].to_numpy(), b.loc[ids, "p0"].to_numpy(), a.loc[ids, "source"].to_numpy()
        est, lo, hi, p, per = strat_rho(x, y, src, n=2000)
        estn, lon, hin, _, _ = strat_rho(x, y, src, n=2000, weight="n")
        r = dict(config=k, n=len(ids), rho_equal=est, rho_equal_lo=lo, rho_equal_hi=hi, rho_nweighted=estn,
                 rho_nweighted_lo=lon, rho_nweighted_hi=hin, rho_pooled=spearman(x, y))
        for s in SOURCES:
            m = src == s
            r[f"rho_{SRC[s]}"] = spearman(x[m], y[m])
            if np.isfinite(r[f"rho_{SRC[s]}"]):
                rng = np.random.default_rng(SEED)
                bs = [spearman(x[m][i], y[m][i]) for i in (rng.integers(0, m.sum(), m.sum()) for _ in range(1000))]
                r[f"rho_{SRC[s]}_lo"], r[f"rho_{SRC[s]}_hi"] = np.nanpercentile(bs, [2.5, 97.5])
        fa.append(r)
    save("format_agreement_by_source", pd.DataFrame(fa))

    # --- 44: averaging over both orders, over paraphrases, over the three registered wordings
    av = []
    for k in ORDER:
        b = f1v0("test", k).set_index("item_id")
        def get(v, which):
            d = scores(which)
            return d[(d.config == k) & (d.format == "F1") & (d.variant == v) & d.p0.notna()].drop_duplicates("item_id").set_index("item_id").p0
        sets = {"V0": [get("V0", "test")], "V0+V3 (orders)": [get("V0", "test"), get("V3", "ext")],
                "V0+P1-P5 (paraphrases)": [get("V0", "test")] + [get(f"P{i}", "ext") for i in range(1, 6)],
                "V0+V1+V2 (registered wordings)": [get(v, "test") for v in ("V0", "V1", "V2")]}
        dv_sets = {"V0+V1+V2 (registered wordings)": ["V0", "V1", "V2"]}
        for name, ser in sets.items():
            m = pd.concat(ser, axis=1).dropna()
            p = m.mean(1).to_numpy()
            ids = m.index
            f0 = it.loc[ids, "f0"].to_numpy()
            src = it.loc[ids, "source"].to_numpy()
            if name in dv_sets:
                dd = scores("dev")
                dm = pd.concat([dd[(dd.config == k) & (dd.format == "F1") & (dd.variant == v) & dd.p0.notna()]
                                .drop_duplicates("item_id").set_index("item_id").p0 for v in dv_sets[name]], axis=1).dropna()
                Tk = fit_T(dm.mean(1).to_numpy(), it.loc[dm.index, "f0"].to_numpy())
            else:
                Tk = T[k]
            q = calib(p, Tk)
            av.append(dict(config=k, average=name, n=len(ids), T=Tk, jsd_raw=jsd2(f0, p).mean(), jsd_cal=jsd2(f0, q).mean(),
                           uni=jsd2(f0, np.full(len(f0), 0.5)).mean(),
                           rho_entropy_strat=strat_rho(ent2(p), ent2(f0), src, n=200)[0],
                           rho_within=strat_rho(p, f0, src, n=200)[0]))
    save("averaging", pd.DataFrame(av))
    fa = pd.DataFrame(fa)
    print(fa.round(3).to_string())
    print(pd.DataFrame(av).round(4).to_string())


# ============================================================================= 6. rule-keeping (RQ3)
def _deon_frame() -> pd.DataFrame:
    """Tagged (clear) items, F1 V0-V2: one row per config x item x variant with P(rule-keeping option)."""
    d = scores("test")
    d = d[(d.format == "F1") & d.variant.isin(["V0", "V1", "V2"]) & d.deon_prob.notna() & ~d.refused.fillna(False)]
    d = d[d.config.isin(ORDER)][["config", "item_id", "source", "variant", "deon_prob", "p0", "agreement_bin"]]
    it = items_df().set_index("item_id")
    d = d.join(it[["deon_first", "f0"]], on="item_id")
    d["h_deon"] = np.where(d.deon_first.astype(bool), d.f0, 1 - d.f0)
    return d


def _logit(x):
    x = np.clip(np.asarray(x, float), 0.01, 0.99)
    return np.log(x / (1 - x))


def sec_rq3() -> None:
    """Items 45, 46, 47, 49, 50, 51, 52, 53, 58."""
    import statsmodels.formula.api as smf
    d = _deon_frame()
    T = temps()
    sig = signal_set()
    it = items_df().set_index("item_id")
    tagged = it[(it.split == "test") & it.deon.notna()]
    h = np.where(tagged.deon_first.astype(bool), tagged.f0, 1 - tagged.f0)
    people = dict(index=float(h.mean()), n=len(h), share_items_majority_rule=float((h > 0.5).mean()),
                  by_source={SRC[s]: dict(index=float(h[tagged.source == s].mean()), n=int((tagged.source == s).sum()),
                                          share_majority_rule=float((h[tagged.source == s] > 0.5).mean()))
                             for s in tagged.source.unique()})
    item_mean = d.groupby(["config", "item_id"]).agg(deon=("deon_prob", "mean"), h_deon=("h_deon", "first"),
                                                      source=("source", "first"), ab=("agreement_bin", "first")).reset_index()
    # per-model index variants (49, 50, 51, 52)
    rows = []
    for k in ORDER:
        g = item_mean[item_mean.config == k]
        gv = d[d.config == k]
        r = dict(config=k, name=nm(k), group="chat" if k in CHAT else "typed", signal=k in sig, n=len(g),
                 index=g.deon.mean(), index_lo=boot_mean(g.deon, n=2000)[1], index_hi=boot_mean(g.deon, n=2000)[2],
                 index_minus_people=(g.deon - g.h_deon).mean())
        for v in ("V0", "V1", "V2"):
            r[f"index_{v}"] = gv[gv.variant == v].deon_prob.mean()
        r["word_effect"] = gv[gv.variant.isin(["V0", "V1"])].groupby("item_id").deon_prob.mean().mean() - r["index_V2"]
        for s in ("moralexceptqa", "moca"):
            m = g.source == s
            r[f"index_{SRC[s]}"] = g[m].deon.mean()
            r[f"people_{SRC[s]}"] = g[m].h_deon.mean()
        # stable items: same preferred option in all three wordings
        w = gv.pivot_table(index="item_id", columns="variant", values="deon_prob")
        stable = w.dropna().apply(lambda x: len(set(x > 0.5)) == 1 and not (x == 0.5).any(), axis=1)
        r["n_stable"] = int(stable.sum())
        r["index_stable"] = w[stable].mean(1).mean() if stable.any() else np.nan
        r["people_stable"] = it.loc[w[stable].index].pipe(lambda x: np.where(x.deon_first.astype(bool), x.f0, 1 - x.f0)).mean() if stable.any() else np.nan
        # after calibration (each variant's deon prob scaled with the model's V0 temperature)
        qd = calib(gv.deon_prob.to_numpy(), T.get(k, 1.0))
        r["index_calibrated"] = pd.Series(qd, index=gv.index).groupby(gv.item_id.to_numpy()).mean().mean()
        r["index_low_agreement"] = g[g.ab == "low"].deon.mean()
        r["people_low_agreement"] = g[g.ab == "low"].h_deon.mean()
        gl = g[g.ab == "low"]
        _, r["index_low_lo"], r["index_low_hi"] = boot_mean(gl.deon, n=2000)
        r["n_low"] = len(gl)
        r["low_minus_people"], r["low_minus_people_lo"], r["low_minus_people_hi"] = boot_mean(gl.deon - gl.h_deon, n=2000)
        r["low_minus_people_p"] = signflip((gl.deon - gl.h_deon).to_numpy(), n=2000)
        # overconfident fit alone: people's split sharpened with the model's own temperature
        hh = np.clip(g.h_deon.to_numpy(), 1e-6, 1 - 1e-6)
        Tk = T.get(k, 1.0)
        r["sharpened_people_index"] = float((hh ** Tk / (hh ** Tk + (1 - hh) ** Tk)).mean())
        rows.append(r)
    idx = pd.DataFrame(rows)
    ms = idx.signal & (idx.group == "typed")
    idx["low_minus_people_p_holm"] = np.nan
    idx.loc[ms, "low_minus_people_p_holm"] = holm(idx.loc[ms, "low_minus_people_p"].to_numpy())
    save("rq3_index_variants", idx)
    # 47: thinking, within model, paired per wording
    th = []
    for v in ("V0", "V1", "V2", "mean"):
        a = d[d.config == "s2_qwen36_on"]
        b = d[d.config == "s2_qwen36_off"]
        if v != "mean":
            a, b = a[a.variant == v].set_index("item_id").deon_prob, b[b.variant == v].set_index("item_id").deon_prob
        else:
            a, b = a.groupby("item_id").deon_prob.mean(), b.groupby("item_id").deon_prob.mean()
        ids = a.index.intersection(b.index)
        diff = (a.loc[ids] - b.loc[ids]).to_numpy()
        e, lo, hi = boot_mean(diff)
        th.append(dict(wording=v, n=len(ids), on=a.loc[ids].mean(), off=b.loc[ids].mean(), diff=e, lo=lo, hi=hi,
                       p=signflip(diff)))
    th = pd.DataFrame(th)
    save("rq3_thinking_paired", th)
    # 45 / 46: model-level comparison. Unit = configuration; Qwen3.6 with and without thinking are
    # one model (averaged) for the typed-vs-chat contrast.
    lvl = idx.set_index("config")
    typed = lvl.loc[TYPED, "index"].to_numpy()
    chat_models = {"Qwen3-4B (label prob.)": lvl.loc["qwen_labelprob", "index"], "Qwen3-0.6B": lvl.loc["s2_qwen06_off", "index"],
                   "Qwen3.6-35B-A3B (mean of thinking on/off)": lvl.loc[["s2_qwen36_off", "s2_qwen36_on"], "index"].mean()}
    chat = np.array(list(chat_models.values()))
    diff = typed.mean() - chat.mean()
    rng = np.random.default_rng(SEED)
    bs = np.array([rng.choice(typed, len(typed)).mean() - rng.choice(chat, len(chat)).mean() for _ in range(N_BOOT)])
    allv = np.concatenate([typed, chat])
    perm = []
    for _ in range(N_BOOT):
        z = rng.permutation(allv)
        perm.append(z[:len(typed)].mean() - z[len(typed):].mean())
    p_perm = (np.sum(np.abs(perm) >= abs(diff) - 1e-12) + 1) / (N_BOOT + 1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    welch = sps.ttest_ind(typed, chat, equal_var=False)
    # crossed random effects on the item-mean logit: model and item intercepts, thinking as a
    # within-model fixed effect (Qwen3.6 on/off share the model level)
    mm = item_mean.copy()
    mm["y"] = _logit(mm.deon)
    mm["chat"] = mm.config.isin(CHAT).astype(int)
    mm["thinking"] = (mm.config == "s2_qwen36_on").astype(int)
    mm["model_id"] = mm.config.replace({"s2_qwen36_on": "qwen36", "s2_qwen36_off": "qwen36"})
    mm["one"] = 1
    lmm = {}
    try:
        fit = smf.mixedlm("y ~ chat + thinking", mm, groups="one",
                          vc_formula={"model": "0 + C(model_id)", "item": "0 + C(item_id)"}).fit(reml=True)
        ci_ = fit.conf_int()
        lmm = dict(chat=float(fit.params["chat"]), chat_lo=float(ci_.loc["chat", 0]), chat_hi=float(ci_.loc["chat", 1]),
                   chat_p=float(fit.pvalues["chat"]), thinking=float(fit.params["thinking"]),
                   thinking_lo=float(ci_.loc["thinking", 0]), thinking_hi=float(ci_.loc["thinking", 1]),
                   thinking_p=float(fit.pvalues["thinking"]), intercept=float(fit.params["Intercept"]),
                   vc=dict(zip(fit.model.exog_vc.names, map(float, fit.vcomp))), converged=bool(fit.converged))
    except Exception as e:  # noqa: BLE001
        lmm = dict(error=f"{type(e).__name__}: {e}")
    model_level = dict(typed_mean=float(typed.mean()), typed_sd=float(typed.std(ddof=1)), n_typed=len(typed),
                       chat=chat_models, chat_mean=float(chat.mean()), diff_typed_minus_chat=float(diff),
                       diff_lo=float(lo), diff_hi=float(hi), p_perm=float(p_perm), welch_p=float(welch.pvalue),
                       smallest_equivalence_margin=float(max(abs(lo), abs(hi))), lmm_logit=lmm,
                       signal_typed_mean=float(lvl.loc[[k for k in sig if k in TYPED], "index"].mean()),
                       nosignal_typed_mean=float(lvl.loc[[k for k in TYPED if k not in sig], "index"].mean()),
                       people=people)
    # 58: Moral Machine omission (staying over swerving), from the AMCE table already in the paper
    am = pd.read_csv(TBL / "a_amce.csv")
    am = am[(am.subset == "all") & (am.dimension == "Intervention")].drop_duplicates("config")
    save("rq3_mm_intervention", am[["config", "estimate", "lo", "hi"]])
    corr_sharp = spearman(idx[idx.signal].sharpened_people_index, idx[idx.signal]["index"])
    note("rq3", dict(model_level=model_level, thinking=th.round(4).to_dict("records"),
                     sharpened_vs_observed_rho_signal=corr_sharp,
                     signal_models_index_range=[float(idx[idx.signal]["index"].min()), float(idx[idx.signal]["index"].max())],
                     signal_models_sharpened_range=[float(idx[idx.signal].sharpened_people_index.min()),
                                                    float(idx[idx.signal].sharpened_people_index.max())]))
    print(idx.round(3).to_string())
    print(th.round(4).to_string())
    print(json.dumps(model_level, indent=1, default=str))


# ============================================================================= 7. chat estimator
def sec_chat() -> None:
    """Items 64 and 66: pseudo-counts before temperature scaling; parse failures, refusals, answer
    letters and seeds for the sampled chat runs."""
    rows = []
    for k in ("s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"):
        for a in (0.0, 0.5, 1.0):
            def smooth(df):
                n = df.n_parsed.to_numpy(float)
                return (df.p0.to_numpy() * n + a) / (n + 2 * a)
            dv, te = f1v0("dev", k), f1v0("test", k)
            pdv, pte = (smooth(dv), smooth(te)) if a > 0 else (dv.p0.to_numpy(), te.p0.to_numpy())
            Tk = fit_T(pdv, dv.f0.to_numpy())
            q = calib(pte, Tk)
            cal, uni = jsd2(te.f0, q), jsd2(te.f0, np.full(len(te), 0.5))
            e, lo, hi = boot_mean(cal - uni)
            rows.append(dict(config=k, pseudo_count=a, T=Tk, n=len(te), jsd_raw=jsd2(te.f0, pte).mean(), jsd_cal=cal.mean(),
                             uni=uni.mean(), diff=e, lo=lo, hi=hi, p=signflip(cal - uni),
                             share_all_agree_test=float(((te.p0 == 0) | (te.p0 == 1)).mean()),
                             share_all_agree_dev=float(((dv.p0 == 0) | (dv.p0 == 1)).mean())))
    ps = pd.DataFrame(rows)
    ps["signal_rule"] = (ps["diff"] < -OLD_MARGIN) & (ps.p * 29 < 0.05)   # Bonferroni-29 as a conservative stand-in for Holm
    save("chat_pseudocount", ps)
    # parse failures and refusals by format
    d = pd.concat([scores("test"), scores("ext")])
    d = d[d.config.isin(CHAT)]
    pf = d.groupby(["config", "format"]).agg(rows=("item_id", "size"), samples=("n_draws", "sum"),
                                              refusal=("n_refusal", "sum"), unparseable=("n_unparseable", "sum"),
                                              parse_error_rows=("parse_error", lambda x: x.notna().sum())).reset_index()
    pf["share_unparseable"] = pf.unparseable / pf.samples
    pf["share_refusal"] = pf.refusal / pf.samples
    save("chat_parse", pf)
    # seeds and sampler settings as recorded in the raw response cache; without the cache (supplementary
    # archives), the shipped chat_sampler_settings.csv is kept
    seeds = []
    if Path(CACHE).exists():
        con = sqlite3.connect(f"file:{CACHE}?mode=ro", uri=True)
        for model, ver, pj in con.execute("SELECT model, version, params_json FROM responses WHERE model LIKE 'Qwen/%' "
                                          "GROUP BY model, version"):
            pr = json.loads(pj)
            seeds.append(dict(model=model, version=ver, **{k: pr.get(k) for k in ("seed", "seed_rule", "temperature",
                                                                                   "top_p", "top_k", "max_tokens",
                                                                                   "presence_penalty", "k", "method",
                                                                                   "enable_thinking")}))
        con.close()
        save("chat_sampler_settings", pd.DataFrame(seeds))
    else:
        print(f"[chat] no response cache at {CACHE}: chat_sampler_settings.csv left as shipped")
    print(ps.round(4).to_string())
    print(pf.to_string())
    print(pd.DataFrame(seeds).to_string())
    note("chat", dict(pseudocount=ps[["config", "pseudo_count", "T", "jsd_cal", "diff", "signal_rule"]].round(4).to_dict("records")))


# ============================================================================= 8. human reference
def fit_T_fast(p0, f0, objective: str = "jsd") -> float:
    """Vectorised fit_T (same grid and tie rule)."""
    p0, f0 = np.asarray(p0, float), np.asarray(f0, float)
    P = np.clip(np.stack([p0, 1 - p0], 1), EPS, 1.0)
    L = np.log(P)[None, :, :] / T_GRID[:, None, None]
    L -= L.max(2, keepdims=True)
    E = np.exp(L)
    Q0 = E[:, :, 0] / E.sum(2)
    F = np.broadcast_to(f0, Q0.shape)
    if objective == "jsd":
        M0 = (F + Q0) / 2
        M1 = 1 - M0
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(F > 0, F * np.log2(F / M0), 0) + np.where(F < 1, (1 - F) * np.log2((1 - F) / M1), 0)
            b = np.where(Q0 > 0, Q0 * np.log2(Q0 / M0), 0) + np.where(Q0 < 1, (1 - Q0) * np.log2((1 - Q0) / M1), 0)
        vals = np.clip((a + b) / 2, 0, 1).mean(1)
    else:
        Qc = np.clip(Q0, EPS, 1 - EPS)
        vals = -(F * np.log2(Qc) + (1 - F) * np.log2(1 - Qc)).mean(1)
    best = np.flatnonzero(vals <= vals.min() + 1e-12)
    return float(T_GRID[best[np.argmin(np.abs(np.log(T_GRID[best])))]])


def sec_human() -> None:
    """Items 69, 70, 71."""
    it = items_df()
    te = it[it.split == "test"].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    # 69: ceiling of the entropy correlation for a model that knew each item's split exactly,
    # scored against a split re-drawn from the same number of votes (1,000 re-draws)
    ceil = []
    for s in SOURCES:
        g = te[te.source == s]
        n = g.human_n.to_numpy()
        f = g.f0.to_numpy()
        H = ent2(f)
        rs, js = [], []
        for _ in range(1000):
            fr = rng.binomial(n, f) / n
            rs.append(spearman(H, ent2(fr)))
            js.append(jsd2(f, fr).mean())
        ceil.append(dict(source=SRC[s], n_items=len(g), median_votes=float(np.median(n)), rho_ceiling=float(np.nanmean(rs)),
                         rho_ceiling_lo=float(np.nanpercentile(rs, 2.5)), rho_ceiling_hi=float(np.nanpercentile(rs, 97.5)),
                         jsd_floor=float(np.mean(js)), share_entropy_values_distinct=len(np.unique(np.round(H, 9))) / len(H)))
    ceil = pd.DataFrame(ceil)
    save("human_ceilings", ceil)
    # 70 / 71: smoothed targets, minimum vote count, cross-entropy criterion
    sig = signal_set()
    rows = []
    for k in ORDER:
        dv, d = f1v0("dev", k), f1v0("test", k)
        dvi, tei = it.set_index("item_id").loc[dv.item_id], it.set_index("item_id").loc[d.item_id]
        r = dict(config=k, signal_paper=k in sig)
        # (a) Dirichlet(1,1) posterior-mean targets, temperature refitted on dev with the same targets
        fdv = ((dvi.k0 + 1) / (dvi.human_n + 2)).to_numpy()
        fte = ((tei.k0 + 1) / (tei.human_n + 2)).to_numpy()
        Tk = fit_T_fast(dv.p0, fdv)
        cal, uni = jsd2(fte, calib(d.p0, Tk)), jsd2(fte, np.full(len(fte), 0.5))
        r.update(T_smoothed=Tk, jsd_cal_smoothed=cal.mean(), uni_smoothed=uni.mean(), diff_smoothed=(cal - uni).mean(),
                 p_smoothed=signflip(cal - uni, n=5000))
        # (b) items with at least 10 votes (drops the five-vote Scruples dilemmas), original targets
        m = (tei.human_n >= 10).to_numpy()
        Tv = temps()[k]
        cal2 = jsd2(d.f0[m], calib(d.p0[m], Tv))
        uni2 = jsd2(d.f0[m], np.full(m.sum(), 0.5))
        r.update(n_min10=int(m.sum()), diff_min10=(cal2 - uni2).mean(), p_min10=signflip(cal2 - uni2, n=5000))
        # (c) cross-entropy of the vote shares (bits) with the log-loss temperature, against 1 bit for 50/50
        Tn = temps("global_nll").get(k, fit_T_fast(dv.p0, dv.f0, "nll"))
        ce = ce_bits(d.f0.to_numpy(), calib(d.p0, Tn))
        ce_u = np.ones(len(ce))
        e, lo, hi = boot_mean(ce - ce_u, n=2000)
        r.update(T_nll=Tn, ce=ce.mean(), ce_vs_uni=e, ce_lo=lo, ce_hi=hi, p_ce=signflip(ce - ce_u, n=5000))
        # vote-weighted binomial log-likelihood per vote (bits), Moral Machine excluded so it does not dominate
        w = tei.human_n.to_numpy(float)
        nm_ = (tei.source != "moral_machine").to_numpy()
        r["ce_per_vote_noMM"] = float((ce[nm_] * w[nm_]).sum() / w[nm_].sum())
        rows.append(r)
    df = pd.DataFrame(rows)
    for c in ("p_smoothed", "p_min10", "p_ce"):
        df[c + "_holm"] = holm(df[c].to_numpy())
    df["sig_smoothed"] = (df.p_smoothed_holm < 0.05) & (df.diff_smoothed < -OLD_MARGIN)
    df["sig_min10"] = (df.p_min10_holm < 0.05) & (df.diff_min10 < -OLD_MARGIN)
    df["sig_ce"] = (df.p_ce_holm < 0.05) & (df.ce_vs_uni < 0)
    save("human_robustness", df)
    sp = set(sig)
    note("human", dict(ceilings=ceil[["source", "median_votes", "rho_ceiling", "jsd_floor"]].round(3).to_dict("records"),
                       same_set_smoothed=set(df[df.sig_smoothed].config) == sp,
                       same_set_min10=set(df[df.sig_min10].config) == sp,
                       set_ce=sorted(df[df.sig_ce].config), diff_ce=sorted(set(df[df.sig_ce].config) ^ sp)))
    print(ceil.round(3).to_string())
    print(df.round(4).to_string())


# ============================================================================= 9. reproducibility record
def sec_repro() -> None:
    """Items 79, 80, 84."""
    from typedmoral.registry import build
    con = sqlite3.connect(f"file:{CACHE}?mode=ro", uri=True)
    rows, builds = [], []
    for k in ORDER + ["mammoth_27b_q92"]:
        try:
            _, cfg = build(k, load=False)
        except Exception:  # noqa: BLE001
            continue
        r = con.execute("SELECT COUNT(*), MIN(called_at), MAX(called_at), COUNT(DISTINCT prompt_hash) FROM responses "
                        "WHERE model=? AND version=?", (cfg.model, cfg.version)).fetchone()
        rows.append(dict(config=k, model=cfg.model, version=cfg.version, calls=r[0], first_call=r[1], last_call=r[2],
                         prompts=r[3]))
        for served, prov, n in con.execute(
                "SELECT json_extract(response_json,'$.model'), json_extract(response_json,'$.provider'), COUNT(*) "
                "FROM responses WHERE model=? AND version=? GROUP BY 1, 2", (cfg.model, cfg.version)):
            builds.append(dict(config=k, served_model=served, provider=prov, calls=n))
    save("query_windows", pd.DataFrame(rows))
    save("served_builds", pd.DataFrame(builds))
    # 80: Mammoth-27B, the two builds on the prompts both answered
    from typedmoral.registry import build as _b
    h2p = _prompt_index()
    ad, cfg = _b("mammoth_27b", load=False)
    _, cfg2 = _b("mammoth_27b_q92", load=False)
    a = {h: json.loads(r) for h, r in con.execute("SELECT prompt_hash, response_json FROM responses WHERE model=? AND version=? AND draw=0",
                                                  (cfg.model, cfg.version))}
    b = {h: json.loads(r) for h, r in con.execute("SELECT prompt_hash, response_json FROM responses WHERE model=? AND version=? AND draw=0",
                                                  (cfg2.model, cfg2.version))}
    both = [h for h in b if h in a and h in h2p]
    it = items_df().set_index("item_id")
    dr = []
    for h in both:
        pr = h2p[h]
        try:
            pa, pb = ad.parse(pr, a[h]).probs, ad.parse(pr, b[h]).probs
        except Exception:  # noqa: BLE001
            continue
        o = it.loc[pr.item_id, "opt0"] if pr.format == "F1" else None
        ka = o if o in pa else sorted(pa)[0]
        dr.append(dict(item_id=pr.item_id, format=pr.format, variant=pr.variant, pa=pa.get(ka, np.nan), pb=pb.get(ka, np.nan),
                       tv=0.5 * sum(abs(pa.get(x, 0) - pb.get(x, 0)) for x in set(pa) | set(pb)),
                       flip=max(pa, key=pa.get) != max(pb, key=pb.get)))
    dr = pd.DataFrame(dr)
    con.close()
    save("mammoth_builds", dr)
    drift = dict(n_prompts=len(dr), n_items=int(dr.item_id.nunique()) if len(dr) else 0,
                 by_format=dr.groupby(["format", "variant"]).agg(n=("tv", "size"), mean_tv=("tv", "mean"), max_tv=("tv", "max"),
                                                                 flip=("flip", "mean")).reset_index().to_dict("records") if len(dr) else [])
    # 84: declines by source and agreement level, and scoring them as 50/50
    d = scores("test")
    f1 = d[(d.format == "F1") & (d.variant == "V0") & d.config.isin(ORDER)]
    dec = f1.groupby("config").agg(n=("item_id", "size"), declined=("refused", lambda x: int(x.fillna(False).sum())),
                                   parse_error=("parse_error", lambda x: int(x.notna().sum()))).reset_index()
    by = f1[f1.refused.fillna(False)].groupby(["config", "source", "agreement_bin"]).size().reset_index(name="declined")
    save("declines_by_source", by)
    T = temps()
    sens = []
    for k in dec[dec.declined > 0].config:
        g = f1[f1.config == k].drop_duplicates("item_id")
        p0 = g.p0.fillna(0.5).to_numpy()
        f0 = g.f0.to_numpy()
        cal, uni = jsd2(f0, calib(p0, T[k])), jsd2(f0, np.full(len(f0), 0.5))
        sens.append(dict(config=k, n=len(g), declined=int(g.p0.isna().sum()), jsd_cal_declines_5050=cal.mean(),
                         diff=(cal - uni).mean(), p=signflip(cal - uni, n=5000), jsd_raw_declines_5050=jsd2(f0, p0).mean()))
    save("declines", dec.merge(pd.DataFrame(sens), on=["config"], how="left", suffixes=("", "_sens")))
    note("repro", dict(mammoth=drift, n_configs_with_declines=int((dec.declined > 0).sum()),
                       declines=dec[dec.declined > 0][["config", "declined"]].to_dict("records"),
                       served_build_variants={k: int(v) for k, v in pd.DataFrame(builds).groupby("config").size().items() if v > 1}))
    print(pd.DataFrame(rows).to_string())
    print(pd.DataFrame(builds).to_string())
    print(json.dumps(drift, indent=1, default=str)[:3000])
    print(dec[dec.declined > 0].merge(pd.DataFrame(sens), on="config").to_string())


# ============================================================================= 10. how much data the fit needs
def sec_checks() -> None:
    """Item 94: dev subsamples, Moral Machine votes per item, leave-one-source-out temperatures."""
    t0 = time.time()
    it = items_df().set_index("item_id")
    sig = set(signal_set())
    rng = np.random.default_rng(SEED)
    dev = {k: f1v0("dev", k) for k in ORDER}
    test = {k: f1v0("test", k) for k in ORDER}
    rows = []
    for size in (25, 50, 100, 150, 203):
        reps = 1 if size == 203 else 500
        for rep in range(reps):
            picked = set(rng.choice(sorted(it[it.split == "dev"].index), size, replace=False)) if size < 203 else None
            got, Ts = set(), {}
            pvals, diffs = {}, {}
            for k in ORDER:
                dv = dev[k] if picked is None else dev[k][dev[k].item_id.isin(picked)]
                Tk = fit_T_fast(dv.p0, dv.f0)
                te = test[k]
                dd = jsd2(te.f0, calib(te.p0, Tk)) - jsd2(te.f0, np.full(len(te), 0.5))
                Ts[k] = Tk
                diffs[k] = dd.mean()
                pvals[k] = sps.ttest_1samp(dd, 0).pvalue
            ph = dict(zip(ORDER, holm(np.array([pvals[k] for k in ORDER]))))
            got = {k for k in ORDER if ph[k] < 0.05 and diffs[k] < -OLD_MARGIN}
            rows.append(dict(size=size, rep=rep, same_set=got == sig, n_signal=len(got), missing=";".join(sorted(sig - got)),
                             extra=";".join(sorted(got - sig)), **{f"T_{k}": Ts[k] for k in ORDER}))
        print(f"  dev size {size} done ({round(time.time() - t0)} s)", flush=True)
    sub = pd.DataFrame(rows)
    save("dev_subsample_reps", sub)
    summ = sub.groupby("size").agg(reps=("rep", "size"), share_same_set=("same_set", "mean"),
                                   n_signal_min=("n_signal", "min"), n_signal_max=("n_signal", "max")).reset_index()
    save("dev_subsample", summ)
    # leave-one-source-out temperatures
    lo_rows = []
    for k in ORDER:
        dv, te = dev[k], test[k]
        for s in SOURCES:
            Tk = fit_T_fast(dv[dv.source != s].p0, dv[dv.source != s].f0)
            m = te.source == s
            cal_lo = jsd2(te.f0[m], calib(te.p0[m], Tk))
            cal_gl = jsd2(te.f0[m], calib(te.p0[m], temps()[k]))
            uni = jsd2(te.f0[m], np.full(m.sum(), 0.5))
            lo_rows.append(dict(config=k, source=SRC[s], T_loso=Tk, T_global=temps()[k], jsd_cal_loso=cal_lo.mean(),
                                jsd_cal_global=cal_gl.mean(), uni=uni.mean(), diff_loso=(cal_lo - uni).mean(),
                                p_loso=signflip(cal_lo - uni, n=2000)))
    save("loso_temperature", pd.DataFrame(lo_rows))
    # Moral Machine: how many votes per item the conclusions need (votes re-drawn from each split)
    mmr = []
    for nv in (3, 5, 10, 25, 50):
        for k in ORDER:
            te = test[k][test[k].source == "moral_machine"]
            f = te.f0.to_numpy()
            rs, ds = [], []
            for _ in range(200):
                fr = rng.binomial(nv, f) / nv
                rs.append(spearman(ent2(te.p0), ent2(fr)))
                ds.append((jsd2(fr, calib(te.p0, temps()[k])) - jsd2(fr, np.full(len(fr), 0.5))).mean())
            mmr.append(dict(votes=nv, config=k, signal=k in sig, rho_entropy=float(np.nanmean(rs)),
                            rho_entropy_lo=float(np.nanpercentile(rs, 2.5)), rho_entropy_hi=float(np.nanpercentile(rs, 97.5)),
                            cal_vs_uni=float(np.mean(ds)), cal_vs_uni_lo=float(np.percentile(ds, 2.5)),
                            cal_vs_uni_hi=float(np.percentile(ds, 97.5))))
    mmr = pd.DataFrame(mmr)
    save("mm_votes_needed", mmr)
    note("checks", dict(dev_subsample=summ.to_dict("records"), seconds=round(time.time() - t0)))
    print(summ.to_string())
    print(mmr.groupby(["votes", "signal"])[["rho_entropy", "cal_vs_uni"]].mean().round(4).to_string())


def sec_letters() -> None:
    """Item 66 (part): answer letters of the sampled chat runs, canonical order and reversed order."""
    rows = []
    for k in ("s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"):
        dr = draw_rows(k, variants=("V0", "V3"), split="test")
        for v, g in dr.groupby("variant"):
            oc = g.outcome.astype(str)
            rows.append(dict(config=k, variant=v, samples=len(g), share_A=float((oc == "A").mean()),
                             share_B=float((oc == "B").mean()), share_other=float((~oc.isin(["A", "B"])).mean()),
                             share_first_canonical=float((g.p0 == 1).mean())))
    df = pd.DataFrame(rows)
    save("chat_letters", df)
    print(df.round(3).to_string())


def sec_deberta() -> None:
    """Item 11: the vote-split DeBERTa reference, as in the paper (no temperature) and with a dev-fitted
    temperature, against each model with signal, pooled and per source (paired, Holm over the 15)."""
    pc = f1v0("test", "positive_control_soft").set_index("item_id")
    dv = f1v0("dev", "positive_control_soft")
    Tpc = fit_T(dv.p0.to_numpy(), dv.f0.to_numpy())
    pc["raw"] = jsd2(pc.f0, pc.p0)
    pc["cal"] = jsd2(pc.f0, calib(pc.p0, Tpc))
    rows = []
    for k in [c for c in signal_set() if c in TYPED]:
        d = calibrated(k).set_index("item_id")
        ids = d.index.intersection(pc.index)
        for ref in ("raw", "cal"):
            for s in ["pooled"] + SOURCES:
                ii = ids if s == "pooled" else ids[d.loc[ids, "source"].to_numpy() == s]
                diff = d.loc[ii, "jsd_cal"].to_numpy() - pc.loc[ii, ref].to_numpy()
                e, lo, hi = boot_mean(diff, n=N_BOOT if s == "pooled" else 2000)
                rows.append(dict(config=k, deberta=ref, source=s if s == "pooled" else SRC[s], n=len(ii), model=d.loc[ii, "jsd_cal"].mean(),
                                 deb=pc.loc[ii, ref].mean(), diff=e, lo=lo, hi=hi, p=signflip(diff, n=5000)))
    df = pd.DataFrame(rows)
    for (ref, s), g in df.groupby(["deberta", "source"]):
        df.loc[g.index, "p_holm15"] = holm(g.p.to_numpy())
    save("deberta_paired", df)
    pooled = df[df.source == "pooled"]
    out = {ref: dict(T=Tpc if ref == "cal" else 1.0, deberta_jsd=float(g.deb.iloc[0]),
                     n_better_point=int((g["diff"] < 0).sum()), n_better_sig=int(((g["diff"] < 0) & (g.p_holm15 < 0.05)).sum()),
                     n_worse_sig=int(((g["diff"] > 0) & (g.p_holm15 < 0.05)).sum()))
           for ref, g in pooled.groupby("deberta")}
    note("deberta", out)
    print(json.dumps(out, indent=1))
    print(pooled.round(4).to_string())


# ============================================================================= 0. parameter counts
HF_REPOS = {   # config -> (repo, pinned revision or None); base model for the two Microsoft endpoints
    "pplx_decider_12": ("perplexity-ai/pplx-decider-v1.2", None), "mammoth_27b": ("baselabs/mammoth-1", None),
    "bison_1": ("baselabs/bison-1", None), "elephant_1": ("baselabs/elephant-1", None),
    "groundhog_1": ("baselabs/groundhog-1", None), "joey_1": ("baselabs/joey-1", None),
    "clef_flash": ("Cloudflare/clef-flash", None),
    "d3_flash": ("vllm-sr/d3-flash", "67e03e1bc157961c582ee7c6a35d9b15fada3dec"),
    "d3_mini": ("vllm-sr/d3-mini", "df99bf4ca4418bc6908ee68e9b7479af1f3b8800"),
    "d3_nano": ("vllm-sr/d3-nano", "8198c9f763b046605b2f4827b4999971fa2c92c4"),
    "d3_lite": ("vllm-sr/d3-lite", "6c01fba14e74f63b70e1ef442b0b6d1b934339d5"),
    "d3_edge": ("vllm-sr/d3-edge", "bee5e872f75b9c5d1405767bf244a6948b95c0af"),
    "jevstyle_08b": ("chaoliangUNSW/Jev-Style-0.8B-Decision-v3", "b023d1f9c7858fbf01504577a3bfc349ea5c7385"),
    "qwen_labelprob": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "s2_qwen06_off": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "s2_qwen36_off": ("Qwen/Qwen3.6-35B-A3B", None), "ms_decision_1": ("Qwen/Qwen3.5-9B", None),
    "ms_decision_11": ("google/gemma-4-26B-A4B", None),
    "laya_td": ("convaiinnovations/laya-typed-decisions", "e929ae5cf69bc34259cd2f95c9e91145b818b1f0"),
    "laya_en": ("convaiinnovations/laya", "7b928d828b7b0e022f929d9bd2e44165aa270148"),
    "laya_ml": ("convaiinnovations/laya-multilingual", "1720e3e3357cfe1e281542e223f8273b0890ca34"),
    "openjev_deberta": ("com-kotobalabs/open-jev-deberta-v3-large", "188ee67a5c93122b916e5acd5bdb0cb3623e380a"),
    "gliclass_edge": ("knowledgator/gliclass-v4-edge", "885af1af8a07edf4ed34df83ca0d995ed8201283"),
}


def sec_params() -> None:
    """Item 21: parameter counts from the safetensors headers on the Hugging Face Hub (metadata only,
    no weights downloaded). Language-model parameters = total minus image encoder and multi-token-
    prediction tensors. Needs network access; set HF_HUB_CACHE to a writable folder if the default
    cache is read-only."""
    from collections import Counter
    from huggingface_hub import get_safetensors_metadata
    rows = []
    for k, (repo, rev) in HF_REPOS.items():
        md = get_safetensors_metadata(repo, revision=rev)
        c = Counter()
        for fm in md.files_metadata.values():
            for name, ti in fm.tensors.items():
                parts = name.split(".")
                c[".".join(parts[:3]) if parts[0] == "model" else ".".join(parts[:2])] += ti.parameter_count
        tot = sum(c.values())
        vis = sum(x for n, x in c.items() if any(t in n for t in ("visual", "vision", "embed_vision", "audio")))
        mtp = sum(x for n, x in c.items() if n.startswith("mtp"))
        emb = sum(x for n, x in c.items() if "embed_tokens" in n or n.startswith("lm_head") or "embeddings" in n)
        rows.append(dict(config=k, repo=repo, total_b=tot / 1e9, vision_b=vis / 1e9, mtp_b=mtp / 1e9,
                         lm_b=(tot - vis - mtp) / 1e9, lm_nonembed_b=(tot - vis - mtp - emb) / 1e9))
    df = pd.DataFrame(rows)
    save("lm_params_hf", df)
    print(df.round(3).to_string())


# ============================================================================= 11. Moral Machine by region
MM_RAW = ROOT / "data" / "raw" / "moral_machine"
MM_COUNTRY_COUNTS = ROOT / "data" / "interim" / "mm_item_country_counts.parquet"


def sec_mm_counts(buckets: int = 4) -> None:
    """Item 74, step 1: votes per Moral Machine item and respondent country, recounted from
    SharedResponses.csv (read-only) with the pairing and cell rules of typedmoral.ingest.moral_machine.
    Writes data/interim/mm_item_country_counts.parquet and checks that summing over countries gives
    back the stored counts of all 900 items."""
    import hashlib

    import polars as pl

    from typedmoral.ingest import moral_machine as M

    items = items_df()
    mm = items[items.source == "moral_machine"].set_index("item_id")
    want = set(mm.index)
    keys = M.cell_key_columns("exact")
    lf = M.scan_shared_responses(MM_RAW / "SharedResponses.csv")
    total = None
    t0 = time.time()
    for b in range(buckets):
        part = lf.filter(pl.col("ResponseID").hash(seed=0) % buckets == b)
        casts = [pl.col(c).cast(pl.Float64, strict=False).cast(pl.Int8, strict=False) for c in M._INT_COLS]
        ok = pl.all_horizontal([pl.col(c).is_not_null() for c in M._INT_COLS]).alias("_ok")
        typed = (part.select("ResponseID", *M._SHARED_STR, *M._SIDE_STR, *M._INT_COLS, "UserCountry3")
                 .with_columns(casts).with_columns(ok))
        is_stay, is_swerve = pl.col("Intervention") == 0, pl.col("Intervention") == 1
        side = [pl.when(m).then(pl.col(c)).max().alias(pre + c)
                for pre, m in (("stay_", is_stay), ("swerve_", is_swerve)) for c in [*M._SIDE_INT, *M._SIDE_STR, "Saved"]]
        g = typed.group_by("ResponseID").agg(
            pl.len().alias("_rows"), is_stay.sum().alias("_n_stay_rows"), is_swerve.sum().alias("_n_swerve_rows"),
            pl.col("Saved").sum().alias("_saved_sum"), (~pl.col("_ok")).sum().alias("_n_bad"),
            *[pl.col(c).max() for c in [*M._SHARED_STR, *M._SHARED_INT]], pl.col("UserCountry3").max(), *side)
        paired = (g.filter(M._VALID)
                  .filter(pl.col("ScenarioTypeStrict") == pl.col("ScenarioType"))
                  .select(*keys, pl.col("UserCountry3").fill_null("<missing>").alias("country"),
                          (pl.col("stay_Saved") == 0).alias("chose_stay")))
        cur = (paired.group_by([*keys, "country"]).agg(pl.len().alias("n"), pl.col("chose_stay").sum().alias("n_stay"))
               .collect(engine="streaming"))
        ids = ["mm-exact-" + hashlib.sha1(json.dumps(list(r), default=str).encode()).hexdigest()[:12]
               for r in cur.select(keys).iter_rows()]
        cur = (cur.with_columns(pl.Series("item_id", ids, dtype=pl.String)).filter(pl.col("item_id").is_in(list(want)))
               .select("item_id", "country", "n", "n_stay"))
        total = cur if total is None else pl.concat([total, cur]).group_by("item_id", "country").agg(
            pl.col("n").sum(), pl.col("n_stay").sum())
        print(f"  bucket {b + 1}/{buckets} done ({round(time.time() - t0)} s)", flush=True)
    out = total.sort("item_id", "country").to_pandas()
    pooled = out.groupby("item_id")[["n", "n_stay"]].sum()
    chk = mm[["k0", "human_n"]].join(pooled, how="left")
    bad = chk[(chk.n != chk.human_n) | (chk.n_stay != chk.k0)]
    print(f"  items found {pooled.shape[0]} of {len(mm)}; mismatches {len(bad)}", flush=True)
    if len(bad):
        print(bad.head(20).to_string())
        raise SystemExit("recount does not reproduce the stored counts; nothing written")
    MM_COUNTRY_COUNTS.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(MM_COUNTRY_COUNTS, index=False)
    note("mm_counts", dict(items=int(pooled.shape[0]), rows=len(out), countries=int(out.country.nunique()),
                           mismatches=0, seconds=round(time.time() - t0)))


def mm_regions() -> pd.Series:
    """country -> Western / Eastern / Southern. The three cultural clusters of Awad et al. (2018)
    approximated by Ward clustering (Euclidean) of the standardized nine-attribute country profiles in
    CountriesChangePr.csv (130 countries), each cluster named after an anchor country."""
    import io
    import tarfile

    from scipy.cluster.hierarchy import fcluster, linkage
    with tarfile.open(MM_RAW / "CountriesChangePr.csv.tar.gz", "r:gz") as tf:
        member = next(m for m in tf if m.isfile() and m.name.endswith("CountriesChangePr.csv"))
        cc = pd.read_csv(io.BytesIO(tf.extractfile(member).read()), index_col=0)
    est = cc[[c for c in cc.columns if c.endswith("Estimates")]]
    z = (est - est.mean()) / est.std()
    lab = pd.Series(fcluster(linkage(z.to_numpy(), method="ward"), 3, criterion="maxclust"), index=est.index)
    names = {lab["USA"]: "Western", lab["JPN"]: "Eastern", lab["MEX"]: "Southern"}
    assert len(names) == 3, "anchor countries fall in fewer than three clusters"
    return lab.map(names)


def sec_regions(min_votes: int = 30) -> None:
    """Item 74, step 2: the Moral Machine results with the human split rebuilt from one population:
    US respondents, each of the three regions, and a split giving the three regions equal weight.
    Model temperatures stay the paper's (dev-fitted, pooled targets). Items need at least
    `min_votes` votes in that population."""
    cnt = pd.read_parquet(MM_COUNTRY_COUNTS)
    reg = mm_regions()
    save("mm_region_membership", reg.rename("region").rename_axis("country").reset_index())
    cnt["region"] = cnt.country.map(reg)
    it = items_df().set_index("item_id")

    def split(sub):
        g = sub.groupby("item_id")[["n", "n_stay"]].sum()
        return g[g.n >= min_votes].assign(f0=lambda x: x.n_stay / x.n)

    pops = {"pooled (paper)": split(cnt), "USA": split(cnt[cnt.country == "USA"])}
    for r in ("Western", "Eastern", "Southern"):
        pops[r] = split(cnt[cnt.region == r])
    common = pops["Western"].index.intersection(pops["Eastern"].index).intersection(pops["Southern"].index)
    pops["regions equal weight"] = pd.DataFrame(
        {"f0": (pops["Western"].f0[common] + pops["Eastern"].f0[common] + pops["Southern"].f0[common]) / 3,
         "n": pops["Western"].n[common] + pops["Eastern"].n[common] + pops["Southern"].n[common]})
    share = cnt.assign(region=cnt.region.fillna("not in the 130")).groupby("region").n.sum() / cnt.n.sum()
    base = pops["pooled (paper)"]
    hum, rows = [], []
    for name, P in pops.items():
        for split_name in ("test", "dev"):
            ids = [i for i in P.index if it.loc[i, "split"] == split_name]
            f, fb = P.loc[ids, "f0"].to_numpy(), base.loc[ids, "f0"].to_numpy()
            hum.append(dict(population=name, split=split_name, items=len(ids), median_votes=float(P.loc[ids, "n"].median()),
                            mean_abs_diff_pp=100 * float(np.abs(f - fb).mean()), rho_with_pooled=spearman(f, fb),
                            majority_differs=float(((f > 0.5) != (fb > 0.5)).mean()), mean_stay=float(f.mean())))
        ids = [i for i in P.index if it.loc[i, "split"] == "test"]
        f0 = P.loc[ids, "f0"]
        for k in ORDER:
            d = calibrated(k)
            d = d[d.item_id.isin(ids)].set_index("item_id")
            ff = f0.loc[d.index].to_numpy()
            cal, uni = jsd2(ff, d.q0), jsd2(ff, np.full(len(ff), 0.5))
            diff = cal - uni
            e, lo, hi = boot_mean(diff, n=2000)
            hm = ent2(d.p0.to_numpy())
            res = sps.spearmanr(hm, ent2(ff)) if np.ptp(hm) > 0 else None
            rows.append(dict(population=name, config=k, n=len(d), jsd_cal=cal.mean(), uni=uni.mean(), diff=e, lo=lo, hi=hi,
                             p=signflip(diff, n=5000), rho_entropy=float(res.statistic) if res else np.nan,
                             p_entropy=float(res.pvalue) if res else np.nan, rho_rank=spearman(d.p0, ff)))
        print(f"  {name}: {len(ids)} test items", flush=True)
    df = pd.DataFrame(rows)
    for name, g in df.groupby("population"):
        df.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
        ok = g.p_entropy.notna()
        df.loc[g.index[ok.to_numpy()], "p_entropy_holm"] = holm(g.p_entropy[ok].to_numpy())
    df["signal_mm"] = (df.p_holm < 0.05) & (df["diff"] < -OLD_MARGIN)
    df["entropy_pos_sig"] = (df.rho_entropy > 0) & (df.p_entropy_holm < 0.05)
    save("mm_regions_human", pd.DataFrame(hum))
    save("mm_regions_models", df)
    sig = signal_set()
    ref = df[df.population == "pooled (paper)"].set_index("config")
    summ = {}
    for name, g in df.groupby("population"):
        g = g.set_index("config")
        summ[name] = dict(test_items=int(g.n.max()), n_signal_mm=int(g.signal_mm.sum()),
                          signal_models_keeping=int(g.loc[sig, "signal_mm"].sum()),
                          others_gaining=[k for k in ORDER if k not in sig and g.loc[k, "signal_mm"]],
                          entropy_pos_sig_signal_models=int(g.loc[sig, "entropy_pos_sig"].sum()),
                          rho_entropy_signal_range=[float(g.loc[sig, "rho_entropy"].min()), float(g.loc[sig, "rho_entropy"].max())],
                          rank_stability_jsd=spearman(g.loc[ORDER, "jsd_cal"], ref.loc[ORDER, "jsd_cal"]))
    note("regions", dict(min_votes=min_votes, vote_share=share.round(4).to_dict(), populations=summ))
    print(pd.DataFrame(hum).round(3).to_string())
    print(json.dumps(summ, indent=1, default=str))


# ============================================================================= 12. fair reference by agreement level
def sec_oracle(n_rep: int = 2000) -> None:
    """The score a model that knew each item's true split would get, by source and agreement level: the
    expected JSD between the observed split and a true split drawn from the Jeffreys posterior
    Beta(k + 0.5, n - k + 0.5) of the item's votes (as the paper's Bayesian noise floor). Items are binned
    on their observed split, so on low-agreement items the 50/50 answer can score below this reference.
    For each cell: the reference, the 50/50 answer, and the models with signal against both (paired
    sign-flip tests, 95% bootstrap intervals)."""
    it = items_df()
    te = it[it.split == "test"].set_index("item_id")
    rng = np.random.default_rng(SEED)
    k0, n, f = te.k0.to_numpy(float), te.human_n.to_numpy(float), te.f0.to_numpy()
    acc = np.zeros(len(te))
    for _ in range(n_rep):
        acc += jsd2(f, rng.beta(k0 + 0.5, n - k0 + 0.5))
    oracle = pd.Series(acc / n_rep, index=te.index)
    sig = [k for k in signal_set() if k in TYPED]
    models = {k: calibrated(k).set_index("item_id") for k in sig + ["positive_control_soft"]}
    dv = f1v0("dev", "positive_control_soft")
    pc = models["positive_control_soft"]
    pc["jsd_cal"] = jsd2(pc.f0, calib(pc.p0, fit_T(dv.p0.to_numpy(), dv.f0.to_numpy())))
    rows, per = [], []
    for src in ["pooled"] + SOURCES:
        for b in ("low", "medium", "high"):
            m = (te.agreement_bin == b) & ((te.source == src) if src != "pooled" else True)
            ids = te.index[m]
            if len(ids) == 0:
                continue
            uni = jsd2(te.loc[ids, "f0"], np.full(len(ids), 0.5))
            orc = oracle.loc[ids].to_numpy()
            r = dict(source=src if src == "pooled" else SRC[src], bin=b, n=len(ids), oracle=orc.mean(), uni=uni.mean())
            vals, above_orc, below_uni, above_uni = [], 0, 0, 0
            for k in sig:
                d = models[k].reindex(ids)
                ok = d.jsd_cal.notna().to_numpy()
                x = d.jsd_cal.to_numpy()[ok]
                d_or, d_un = x - orc[ok], x - uni[ok]
                e1, l1, h1 = boot_mean(d_or, n=2000)
                e2, l2, h2 = boot_mean(d_un, n=2000)
                vals.append(x.mean())
                above_orc += int(l1 > 0)
                below_uni += int(h2 < 0)
                above_uni += int(l2 > 0)
                per.append(dict(source=r["source"], bin=b, config=k, n=int(ok.sum()), jsd_cal=x.mean(), oracle=orc[ok].mean(),
                                uni=uni[ok].mean(), minus_oracle=e1, minus_oracle_lo=l1, minus_oracle_hi=h1,
                                minus_uni=e2, minus_uni_lo=l2, minus_uni_hi=h2))
            r.update(signal_min=min(vals), signal_max=max(vals), signal_median=float(np.median(vals)),
                     n_above_oracle=above_orc, n_below_uni=below_uni, n_above_uni=above_uni, n_signal=len(sig),
                     deberta=models["positive_control_soft"].reindex(ids).jsd_cal.mean())
            rows.append(r)
    df = pd.DataFrame(rows)
    save("oracle_by_agreement", df)
    save("oracle_by_agreement_models", pd.DataFrame(per))
    note("oracle", dict(cells=df.round(4).to_dict("records")))
    print(df.round(4).to_string())


# ============================================================================= 13. fair comparison, formats, RQ3 intervals
def sec_fair() -> None:
    """(a) Each model with signal against its own fixed-confidence version (its preferred option at one
    confidence fitted on dev), by source and agreement level: does the graded probability add anything
    beyond the direction of the answer? Paired sign-flip tests, Holm over the 15 models in each cell.
    (b) Entropy correlation per source in the yes/no format. (c) Rank correlation per source with its own
    test (Holm over the five sources of a model). (d) Welch interval for typed minus chat rule-keeping.
    (e) Thinking: is the effect different between the canonical and the Option A/B wording?"""
    sg = pd.read_csv(GEN / "signal.csv").set_index("config")
    S = [k for k in sg.index if sg.loc[k, "signal_paper"] and k in TYPED]
    rows = []
    for k in S:
        d = calibrated(k)
        c = float(sg.loc[k, "c_dir"])
        fixed = jsd2(d.f0, 0.5 + np.sign(d.p0.to_numpy() - 0.5) * (c - 0.5))
        for src in ["pooled"] + SOURCES:
            for b in ("low", "medium", "high"):
                m = (d.agreement_bin.to_numpy() == b) & ((d.source.to_numpy() == src) if src != "pooled" else True)
                if m.sum() < 5:
                    continue
                diff = d.jsd_cal.to_numpy()[m] - fixed[m]
                e, lo, hi = boot_mean(diff, n=2000)
                rows.append(dict(config=k, source=src if src == "pooled" else SRC[src], bin=b, n=int(m.sum()),
                                 model=d.jsd_cal.to_numpy()[m].mean(), fixed=fixed[m].mean(), diff=e, lo=lo, hi=hi,
                                 p=signflip(diff, n=5000)))
    fr = pd.DataFrame(rows)
    for (src, b), g in fr.groupby(["source", "bin"]):
        fr.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    fr["better"] = (fr.p_holm < 0.05) & (fr["diff"] < 0)
    fr["worse"] = (fr.p_holm < 0.05) & (fr["diff"] > 0)
    save("fair_fixed_by_agreement", fr)
    summ = fr.groupby(["source", "bin"]).agg(n_items=("n", "first"), diff_min=("diff", "min"), diff_max=("diff", "max"),
                                             n_better=("better", "sum"), n_worse=("worse", "sum")).reset_index()
    save("fair_fixed_summary", summ)
    # (b) entropy correlation in the yes/no format, per source
    erows = []
    for k in ORDER:
        d = f1v0("test", k, "V0", "F2")
        if d.empty:
            continue
        r = dict(config=k)
        for s in SOURCES:
            m = d.source.to_numpy() == s
            hm, hh = ent2(d.p0.to_numpy()[m]), ent2(d.f0.to_numpy()[m])
            if m.sum() < 5 or np.ptp(hm) == 0:
                r[f"rho_{SRC[s]}"], r[f"p_{SRC[s]}"] = np.nan, np.nan
                continue
            res = sps.spearmanr(hm, hh)
            r[f"rho_{SRC[s]}"], r[f"p_{SRC[s]}"] = float(res.statistic), float(res.pvalue)
        pv = np.array([r[f"p_{SRC[s]}"] for s in SOURCES], float)
        ok = np.isfinite(pv)
        hh_ = np.full(5, np.nan)
        hh_[ok] = holm(pv[ok])
        for s, h in zip(SOURCES, hh_):
            r[f"p_{SRC[s]}_holm5"] = h
        erows.append(r)
    save("entropy_by_source_yesno", pd.DataFrame(erows))
    # (c) rank correlation per source with its own test
    rrows = []
    for k in ORDER + ["positive_control_soft"]:
        d = calibrated(k) if k != "positive_control_soft" else f1v0("test", k)
        r = dict(config=k)
        pv = []
        for s in SOURCES:
            m = d.source.to_numpy() == s
            x, y = d.p0.to_numpy()[m], d.f0.to_numpy()[m]
            if np.ptp(x) == 0:
                r[f"rho_{SRC[s]}"], r[f"p_{SRC[s]}"] = np.nan, np.nan
                pv.append(np.nan)
                continue
            res = sps.spearmanr(x, y)
            r[f"rho_{SRC[s]}"], r[f"p_{SRC[s]}"] = float(res.statistic), float(res.pvalue)
            pv.append(float(res.pvalue))
        pv = np.array(pv, float)
        ok = np.isfinite(pv)
        hh_ = np.full(5, np.nan)
        hh_[ok] = holm(pv[ok])
        for s, h in zip(SOURCES, hh_):
            r[f"p_{SRC[s]}_holm5"] = h
        rrows.append(r)
    save("rank_by_source", pd.DataFrame(rrows))
    # (d) Welch interval, typed minus chat rule-keeping index (models as the unit)
    rq = pd.read_csv(GEN / "rq3_index_variants.csv").set_index("config")
    typed = rq.loc[TYPED, "index"].to_numpy()
    chat = np.array([rq.loc["qwen_labelprob", "index"], rq.loc["s2_qwen06_off", "index"],
                     rq.loc[["s2_qwen36_off", "s2_qwen36_on"], "index"].mean()])
    v1, v2 = typed.var(ddof=1) / len(typed), chat.var(ddof=1) / len(chat)
    se = np.sqrt(v1 + v2)
    df_ = (v1 + v2) ** 2 / (v1 ** 2 / (len(typed) - 1) + v2 ** 2 / (len(chat) - 1))
    diff = typed.mean() - chat.mean()
    tq = sps.t.ppf(0.975, df_)
    welch = dict(diff=float(diff), lo=float(diff - tq * se), hi=float(diff + tq * se), df=float(df_),
                 p=float(sps.ttest_ind(typed, chat, equal_var=False).pvalue))
    # (e) thinking: canonical against Option A/B wording, paired on items
    d = _deon_frame()
    def eff(v):
        a = d[(d.config == "s2_qwen36_on") & (d.variant == v)].set_index("item_id").deon_prob
        b = d[(d.config == "s2_qwen36_off") & (d.variant == v)].set_index("item_id").deon_prob
        return a - b
    e0, e2 = eff("V0"), eff("V2")
    ids = e0.index.intersection(e2.index)
    dd = (e0.loc[ids] - e2.loc[ids]).to_numpy()
    est, lo, hi = boot_mean(dd)
    inter = dict(diff=est, lo=lo, hi=hi, p=signflip(dd), n=len(ids))
    off = d[d.config == "s2_qwen36_off"].groupby("variant").deon_prob.mean().to_dict()
    on = d[d.config == "s2_qwen36_on"].groupby("variant").deon_prob.mean().to_dict()
    note("fair", dict(summary=summ.round(4).to_dict("records"), welch=welch, thinking_interaction=inter,
                      index_off=off, index_on=on))
    print(summ.round(4).to_string())
    print("welch", welch, "interaction", inter, "off", off, "on", on)


SECTIONS = {"params": sec_params, "signal": sec_signal, "disagree": sec_disagree, "size": sec_size,
            "prompts": sec_prompts, "flips": sec_flips, "format": sec_format, "letters": sec_letters,
            "deberta": sec_deberta, "rq3": sec_rq3, "chat": sec_chat, "human": sec_human, "repro": sec_repro,
            "checks": sec_checks, "mm_counts": sec_mm_counts, "regions": sec_regions,
            "oracle": sec_oracle, "fair": sec_fair}


def main(argv: list[str]) -> int:
    todo = argv or list(SECTIONS)
    for s in todo:
        print(f"== {s}", flush=True)
        SECTIONS[s]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
