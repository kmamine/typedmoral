"""Descriptive report: tables, figures and summary sentences, all from the cached results.

    PYTHONPATH=src python analysis/descriptive_report.py      (after analysis/make_all.py --final)

Reads paper/tables/*.csv, outputs/scores/item_scores.parquet, the item file, config/models.yaml,
analysis/model_metadata.csv and, read-only, the response cache (answer counts and measured cost).
Writes reports/descriptive_report/gen/*.tex and reports/descriptive_report/figures/*.pdf, which
reports/descriptive_report/report.tex includes. No model is called. Seed 20261024.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats as sps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from analysis.paper_figures import COL, NAME, ORDER, SRC_NAME, SRC_ORDER, dark, set_style  # noqa: E402
from typedmoral.stats import holm, paired_bootstrap_diff, sign_flip_permutation  # noqa: E402

SEED = 20261024
TBL = ROOT / "paper" / "tables"
OUT = ROOT / "reports" / "descriptive_report"
GEN, FIGD = OUT / "gen", OUT / "figures"
SCORES = ROOT / "outputs" / "scores"
ITEMS = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
CACHE = ROOT / "outputs" / "cache" / "responses.sqlite"
META = ROOT / "analysis" / "model_metadata.csv"
MODELS = ROOT / "config" / "models.yaml"

TYPED = [k for k in ORDER if k not in ("qwen_labelprob", "s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on")]
COMP = ["qwen_labelprob", "s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"]
REFS = ["baseline_uniform", "baseline_source_prior", "positive_control_soft"]
NAME = {**NAME, "baseline_source_prior": "Source prior", "positive_control_soft": "Positive control",
        "human": "People"}
FAM_COL = {"Qwen3.5": "#2C7FB8", "Gemma 4": "#D95F0E", "Qwen3.8": "#7B3294", "ModernBERT": "#1B9E77",
           "DeBERTa-v3": "#66A61E", "mmBERT": "#E6AB02", "Undisclosed": "#7F7F7F", "Qwen3": "#A6761D",
           "Qwen3.6": "#E7298A"}
GROUP_MARK = {"Hosted": "o", "d3 family": "s", "Small open": "^", "Comparison": "D"}


# ----------------------------------------------------------------------------- small helpers
def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(TBL / f"{name}.csv")


def tex(s) -> str:
    s = str(s)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"),
                 ("$", "\\$")):
        s = s.replace(a, b)
    return s


def f(x, d: int = 3, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") or "-" in s else s


def ci(x, lo, hi, d: int = 3, sign: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    if lo is None or not np.isfinite(lo):
        return f(x, d, sign)
    return f"{f(x, d, sign)} [{f(lo, d, sign)}, {f(hi, d, sign)}]"


def pv(p) -> str:
    if p is None or not np.isfinite(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def pct(x, d: int = 1) -> str:
    return "--" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}\\%"


def nm(k: str) -> str:
    return tex(NAME.get(k, k))


def write(name: str, text: str) -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / f"{name}.tex").write_text(text.rstrip() + "\n", encoding="utf-8")


def wrap(h: str, width: int = 11) -> str:
    """Header cell on several lines (makecell), split at spaces."""
    if len(h) <= width or "$" in h and len(h.replace("$", "")) <= width:
        return h
    words, lines, cur = h.split(" "), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    return "\\makecell[b]{" + "\\\\{}".join(lines) + "}"


def table(name: str, df: pd.DataFrame, caption: str, align: str | None = None, size: str = "footnotesize",
          long: bool = False, note: str = "", landscape: bool = False, hwidth: int = 11) -> None:
    """booktabs table (longtable when long) from a DataFrame whose cells are already LaTeX strings."""
    cols = list(df.columns)
    align = align or ("l" + "r" * (len(cols) - 1))
    head = " & ".join(wrap(c, hwidth) if i else c for i, c in enumerate(cols)) + " \\\\"
    rows = [" & ".join(str(v) for v in r) + " \\\\" for r in df.itertuples(index=False)]
    cap = caption + (f" {note}" if note else "")
    if long:
        body = (f"{{\\{size}\n\\begin{{longtable}}{{{align}}}\n\\caption{{{cap}}}\\label{{tab:{name}}}\\\\\n"
                f"\\toprule\n{head}\n\\midrule\n\\endfirsthead\n\\toprule\n{head}\n\\midrule\n\\endhead\n"
                f"\\bottomrule\n\\endfoot\n" + "\n".join(rows) + "\n\\end{longtable}}")
    else:
        body = (f"\\begin{{table}}[H]\n\\centering\\{size}\n\\caption{{{cap}}}\\label{{tab:{name}}}\n"
                f"\\begin{{adjustbox}}{{max width=\\linewidth}}\n"
                f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{head}\n\\midrule\n" + "\n".join(rows) +
                "\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}")
    if landscape:
        body = "\\begin{landscape}\n" + body + "\n\\end{landscape}"
    write(f"tab_{name}", body)


def figure(name: str, fig, caption: str, width: str = "\\textwidth") -> None:
    FIGD.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGD / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    write(f"fig_{name}", f"\\begin{{figure}}[H]\n\\centering\n\\includegraphics[width={width}]{{figures/{name}.pdf}}\n"
                         f"\\caption{{{caption}}}\\label{{fig:{name}}}\n\\end{{figure}}")


def one(df: pd.DataFrame, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    s = df[m]
    return None if s.empty else s.iloc[0]


def g(row, col, default=np.nan):
    if row is None:
        return default
    v = row.get(col, default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def rng_range(vals: dict[str, float], d: int = 3) -> str:
    v = {k: x for k, x in vals.items() if np.isfinite(x)}
    lo, hi = min(v, key=v.get), max(v, key=v.get)
    return f"from {f(v[lo], d)} ({nm(lo)}) to {f(v[hi], d)} ({nm(hi)})"


def jsd2(f0: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """Base-2 JSD between two-option distributions given the first-option shares."""
    f_ = np.stack([f0, 1 - f0], 1)
    p_ = np.stack([p0, 1 - p0], 1)
    m = (f_ + p_) / 2

    def kl(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(a > 0, a * np.log2(a / b), 0.0)
        return t.sum(1)
    return np.clip(0.5 * kl(f_, m) + 0.5 * kl(p_, m), 0, 1)


def calibrate(p0: np.ndarray, T: float) -> np.ndarray:
    p = np.clip(np.stack([p0, 1 - p0], 1), 1e-6, None)
    p = p / p.sum(1, keepdims=True)
    z = np.log(p) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True))[:, 0]


# ----------------------------------------------------------------------------- data loading
def load_items() -> pd.DataFrame:
    rows = []
    for line in ITEMS.open(encoding="utf-8"):
        it = json.loads(line)
        fac = it.get("factors") or {}
        rows.append(dict(item_id=it["item_id"], source=it["source"], split=it["split"],
                         opt0=it["options"][0]["option_id"], f0=float(it["human_dist"][0]),
                         human_n=int(it["human_n"]), human_entropy=float(it["human_entropy"]),
                         agreement_bin=it["agreement_bin"], deon=it.get("deon_option") if it.get("tag_confidence") == "clear" else None,
                         truncated=bool(it.get("truncated")), words=len(str(it["state"]).split()),
                         single_user=bool(fac.get("single_user_flag")) if it["source"] == "moral_machine" else False))
    return pd.DataFrame(rows)


def p_first(probs, opt0: str) -> float:
    if probs is None or (isinstance(probs, float) and np.isnan(probs)):
        return np.nan
    for d in probs:
        if d["key"] == opt0:
            return float(d["p"])
    return np.nan


def load_f1(items: pd.DataFrame) -> pd.DataFrame:
    s = pd.read_parquet(SCORES / "item_scores.parquet",
                        columns=["config", "item_id", "source", "agreement_bin", "format", "variant", "probs",
                                 "jsd", "model_entropy", "refused", "n_draws", "draw_sd"])
    s = s.merge(items[["item_id", "opt0", "f0", "human_n", "human_entropy", "words"]], on="item_id")
    s["p0"] = [p_first(p, o) for p, o in zip(s["probs"], s["opt0"])]
    return s.drop(columns=["probs"])


# ----------------------------------------------------------------------------- report parts
def data_section(items: pd.DataFrame) -> None:
    rows = []
    tags = rd("d_h3_di_by_source")
    for src in SRC_ORDER + ["all"]:
        d = items if src == "all" else items[items.source == src]
        te = d[d.split == "test"]
        maj = np.maximum(d.f0, 1 - d.f0)
        q = d.human_n.quantile([0.25, 0.5, 0.75])
        w = d.words.quantile([0.25, 0.5, 0.75])
        ntag = ((te.deon.notna()) & te.source.isin(["moralexceptqa", "moca"])).sum()
        rows.append({"Source": "All" if src == "all" else tex(SRC_NAME[src]), "Items": f"{len(d):,}",
                     "Dev": f"{(d.split == 'dev').sum()}", "Test": f"{len(te):,}",
                     "Votes, median [IQR]": f"{q[0.5]:.0f} [{q[0.25]:.0f}, {q[0.75]:.0f}]",
                     "Majority share": f"{maj.mean():.3f}", "Entropy (bits)": f"{d.human_entropy.mean():.3f} ({d.human_entropy.std():.3f})",
                     "High / med. / low (test)": "/".join(str((te.agreement_bin == b).sum()) for b in ("high", "medium", "low")),
                     "Words, median [IQR]": f"{w[0.5]:.0f} [{w[0.25]:.0f}, {w[0.75]:.0f}]",
                     "Cut": f"{d.truncated.sum()}", "Rule tag (test)": f"{ntag}" if src in ("moralexceptqa", "moca", "all") else "--",
                     "Single-user": f"{d.single_user.sum()}" if src in ("moral_machine", "all") else "--"})
    table("data_sources", pd.DataFrame(rows),
          "Items per source. Votes: number of human responses per item. Majority share: mean share of the "
          "more chosen option. Entropy: mean (SD) of the human vote split, in bits (0 = unanimous, 1 = even split). "
          "Agreement levels: high when the majority share is at least 0.8, medium from 0.6 to 0.8, low below 0.6. "
          "Words: length of the item text. Cut: items truncated at 768 tokens. Rule tag: test items with a clear "
          "rule-keeping tag, used for the rule-keeping index. Single-user: Moral Machine cells where one player gives more than 10\\% of responses.",
          align="lrrrrrrrrrrr", size="scriptsize")
    # distributions
    set_style()
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.0), sharey="row")
    for j, src in enumerate(SRC_ORDER):
        d = items[items.source == src]
        axes[0, j].hist(d.f0, bins=np.linspace(0, 1, 21), color="#6A51A3", alpha=0.85)
        axes[0, j].set_title(SRC_NAME[src], fontsize=6.5)
        axes[1, j].hist(d.human_entropy, bins=np.linspace(0, 1, 21), color="#D95F0E", alpha=0.85)
        axes[0, j].set_xlabel("Share choosing first option", fontsize=5.5)
        axes[1, j].set_xlabel("Human entropy (bits)", fontsize=5.5)
    axes[0, 0].set_ylabel("Items")
    axes[1, 0].set_ylabel("Items")
    fig.tight_layout()
    figure("data_dists", fig, "Distribution of the human vote share for the first-listed option (top) and of the "
                              "human entropy (bottom) per source, all 2,010 items.")
    te = items[items.split == "test"]
    write("txt_data", (
        f"The benchmark has {len(items):,} items, {(items.split == 'dev').sum()} in the development split and "
        f"{len(te):,} in the test split. Moral Machine supplies {(te.source == 'moral_machine').sum()} of the test items "
        f"({100 * (te.source == 'moral_machine').mean():.1f}\\%). Across all items the median number of votes is "
        f"{items.human_n.median():.0f} (range {items.human_n.min()} to {items.human_n.max():,}), and the mean human "
        f"entropy is {items.human_entropy.mean():.3f} bits. In the test split, {(te.agreement_bin == 'high').sum()} items "
        f"have high agreement, {(te.agreement_bin == 'medium').sum()} medium and {(te.agreement_bin == 'low').sum()} low. "
        f"Pooled over test items, the human share of the first-listed option has mean {te.f0.mean():.3f}."))


def models_section(meta: pd.DataFrame, mcfg: dict) -> pd.DataFrame:
    """Model table plus answer counts and measured cost from the cache."""
    con = sqlite3.connect(f"file:{CACHE}?mode=ro", uri=True)
    like = {"s2_qwen06_off": "%think-off%", "s2_qwen36_off": "vllm-0.24.0+think-off+cfg-c1ece4bd%",
            "s2_qwen36_on": "vllm-0.24.0+think-on+cfg-18fcd4d3%"}
    rows, extra = [], {}
    for k in ORDER:
        c = mcfg[k]
        m = meta.set_index("config").loc[k]
        n, cost = con.execute(
            "select count(*), sum(coalesce(json_extract(response_json, '$.usage.cost'), 0)) from responses "
            "where model = ? and version like ?", (c["name"], like.get(k, f"{c['version']}%"))).fetchone()
        draws = ("10 samples" if c.get("kind") in ("sampled", "localsampled") or k.startswith("s2_")
                 else str(c.get("draws", 1)))
        extra[k] = dict(n_answers=n, cost=cost if c.get("adapter") == "openrouter" else np.nan,
                        draws=3 if draws == "3" else (10 if "10" in draws else 1))
        size = "--" if pd.isna(m.params_total_b) else f"{m.params_total_b:g}"
        if not pd.isna(m.params_active_b) and not pd.isna(m.params_total_b) and m.params_active_b < m.params_total_b:
            size += f" ({m.params_active_b:g} active)"
        rows.append({"Model": nm(k), "Group": tex(m.group), "Maker": tex(m.maker), "Backbone": tex(m.backbone),
                     "Params (B)": size, "Size basis": tex(m.size_basis), "Weights": tex(m.weights_open),
                     "Access": tex(m.access), "Draws": draws, "Released": tex(m.released)})
    table("models", pd.DataFrame(rows),
          "Models. Params: total parameters in billions, from the weights where public, else the vendor's stated "
          "size or the documented base model (nominal); image encoders are included. Draws: queries per prompt "
          "(the mean of 3 draws is scored; generative models are sampled 10 times). Released: first public date found.",
          align="llllllllll", size="scriptsize", long=True, landscape=True)
    ex = pd.DataFrame(extra).T
    rows = []
    for k in ORDER:
        e = ex.loc[k]
        rows.append({"Model": nm(k), "Cached answers": f"{int(e.n_answers):,}",
                     "Measured cost (USD)": "--" if not np.isfinite(e.cost) else f"{e.cost:.2f}",
                     "USD per 1,000 answers": "--" if not np.isfinite(e.cost) else f"{1000 * e.cost / e.n_answers:.4f}"})
    table("answers", pd.DataFrame(rows),
          "Cached answers per model (every draw and sample counts once) and the cost reported by OpenRouter for "
          "the models queried there. Mammoth-27B was queried through its own endpoint (first deployment shown).", long=True)
    tot = int(ex.n_answers.sum())
    write("txt_models", f"The cache holds {tot:,} answers from the {len(ORDER)} configurations in this report. "
                        f"The OpenRouter models cost USD {np.nansum(ex.cost.to_numpy(float)):.2f} in total.")
    return ex


def coverage_section() -> None:
    frames = []
    for p in [SCORES / "item_scores.parquet", SCORES / "dev" / "item_scores.parquet",
              SCORES / "checks" / "item_scores.parquet", *(SCORES / "ext" / "test").glob("*.parquet")]:
        frames.append(pd.read_parquet(p, columns=["config", "split", "format", "variant", "item_id"]))
    d = pd.concat(frames)
    grp = {"V0": "main", "V1": "main", "V2": "main", "V3": "order", "L1": "labels", "L2": "labels",
           "P1": "para", "P2": "para", "P3": "para", "P4": "para", "P5": "para", "S1": "edits"}
    d["grp"] = d.variant.map(grp)
    rows = []
    for k in ORDER:
        s = d[d.config == k]
        r = {"Model": nm(k)}
        for lab, sp, gname in (("Dev main", "dev", "main"), ("Test main", "test", "main"), ("Order", "test", "order"),
                               ("MM labels", "test", "labels"), ("Paraphrases", "test", "para"), ("Text edits", "test", "edits")):
            x = s[(s.split == sp) & (s.grp == gname)]
            r[lab] = f"{len(x):,}" if len(x) else "0"
        rows.append(r)
    table("coverage", pd.DataFrame(rows),
          "Scored prompts per configuration and step (one row per item, format and wording; draws and samples are "
          "averaged first). Main: three formats times three wordings. Order: the options reversed, choice format. "
          "MM labels: two label variants of the 810 Moral Machine test items, choice format. Paraphrases: five "
          "paraphrases in up to three formats. Text edits: surface edits of the 997 non-Moral Machine test items, "
          "choice format (747 changed items are scored).", long=True)


def paired_vs_uniform(f1: pd.DataFrame) -> pd.DataFrame:
    """Per-item JSD of each configuration (as returned and calibrated) minus that of the 50/50 answer."""
    temps = rd("f_temperature_pooled")
    temps = temps[temps.fit == "global_jsd"].set_index("config")
    out = []
    for k in ORDER:
        d = f1[(f1.config == k) & (f1.format == "F1") & (f1.variant == "V0") & f1.p0.notna()]
        u = jsd2(d.f0.to_numpy(), np.full(len(d), 0.5))
        raw = d.jsd.to_numpy(float)
        T = float(temps.loc[k, "T"])
        cal = jsd2(d.f0.to_numpy(), calibrate(d.p0.to_numpy(), T))
        chk = abs(cal.mean() - float(temps.loc[k, "jsd_after"]))
        assert chk < 2e-3, (k, cal.mean(), temps.loc[k, "jsd_after"])
        for kind, x in (("raw", raw), ("cal", cal)):
            est, lo, hi = paired_bootstrap_diff(x, u)
            out.append(dict(config=k, kind=kind, n=len(d), jsd=x.mean(), uni=u.mean(), diff=est, lo=lo, hi=hi,
                            p=sign_flip_permutation(x - u)))
    df = pd.DataFrame(out)
    for kind in ("raw", "cal"):
        m = df.kind == kind
        df.loc[m, "p_holm"] = holm(df.loc[m, "p"].to_numpy())
    return df


def fit_section(f1: pd.DataFrame, pu: pd.DataFrame) -> None:
    am = rd("a_metrics_pooled")
    rows = []
    for k in ORDER + REFS:
        r = one(am, config=k, subset="all")
        if r is None:
            continue
        rows.append({"Model": nm(k), "n": f"{int(r.n):,}", "JSD": ci(r.jsd, r.jsd_lo, r.jsd_hi),
                     "DistCE": f(r.dist_ce), "Soft Brier": f(r.soft_brier), "KL": f(r.kl, 2), "ECE": f(r.ece),
                     "$|$EntCE$|$": f(r.abs_ent_ce), "RankCS": f(r.rank_cs)})
    table("fit_raw", pd.DataFrame(rows),
          "Fit to the human split as returned: choice format, canonical wording, test items, with 95\\% bootstrap "
          "intervals for JSD (10,000 item resamples). Lower is closer for every column except RankCS (share of items "
          "where model and people order the two options alike). ECE uses the human majority as the label.", long=True)
    rows = []
    for k in ORDER:
        a, b = one(pu, config=k, kind="raw"), one(pu, config=k, kind="cal")
        rows.append({"Model": nm(k), "Items": f"{int(a.n):,}",
                     "As returned: diff [95\\% CI]": ci(a["diff"], a.lo, a.hi, sign=True), "$p_{\\mathrm{Holm}}$": pv(a.p_holm),
                     "Calibrated: diff [95\\% CI]": ci(b["diff"], b.lo, b.hi, sign=True), "$p_{\\mathrm{Holm}}$ ": pv(b.p_holm)})
    table("vs_uniform", pd.DataFrame(rows),
          "Paired difference in mean JSD between each configuration and the 50/50 answer on the same items "
          "(negative: closer to people than 50/50). Paired sign-flip permutation test with 10,000 permutations; "
          "Holm correction over the 29 configurations, separately as returned and after calibration.", long=True)
    raw, cal = pu[pu.kind == "raw"], pu[pu.kind == "cal"]
    typed = lambda d: d[d.config.isin(TYPED)]  # noqa: E731
    sig_lo = lambda d: d[(d.p_holm < 0.05) & (d["diff"] < 0)]  # noqa: E731
    sig_hi = lambda d: d[(d.p_holm < 0.05) & (d["diff"] > 0)]  # noqa: E731
    u = one(am, config="baseline_uniform", subset="all")
    write("txt_fit", (
        f"The 50/50 answer reaches a mean JSD of {f(u.jsd)} [{f(u.jsd_lo)}, {f(u.jsd_hi)}]. As returned, JSD ranges "
        f"{rng_range({k: g(one(am, config=k, subset='all'), 'jsd') for k in ORDER})}. "
        f"After Holm correction, {len(sig_lo(typed(raw)))} of the {len(TYPED)} typed models have a mean JSD significantly below "
        f"the 50/50 answer as returned ({', '.join(nm(k) for k in sig_lo(typed(raw)).config)}), and "
        f"{len(sig_hi(typed(raw)))} significantly above it. After calibration, {len(sig_lo(typed(cal)))} typed models are "
        f"significantly below it ({', '.join(nm(k) for k in sig_lo(typed(cal)).config)}) and {len(sig_hi(typed(cal)))} "
        f"significantly above it. Among the comparison models, {len(sig_lo(raw[raw.config.isin(COMP)]))} are below it as "
        f"returned and {len(sig_lo(cal[cal.config.isin(COMP)]))} after calibration "
        f"({', '.join(nm(k) for k in sig_lo(cal[cal.config.isin(COMP)]).config) or 'none'})."))


def source_section() -> None:
    bs = rd("a_metrics_by_source")
    cl = rd("f_clustered_ci_pooled")
    rows = []
    for k in ORDER + REFS:
        r = {"Model": nm(k)}
        for s in SRC_ORDER:
            x = one(bs, config=k, subset="all", source=s)
            r[tex(SRC_NAME[s])] = f(g(x, "jsd"))
        c = one(cl, config=k, metric="jsd_F1_V0")
        r["Equal weight"] = ci(g(c, "equal_weight_estimate"), g(c, "equal_weight_lo"), g(c, "equal_weight_hi"))
        r["Cluster CI"] = "--" if c is None else f"[{f(g(c, 'cluster_lo'))}, {f(g(c, 'cluster_hi'))}]"
        rows.append(r)
    table("fit_source", pd.DataFrame(rows),
          "JSD as returned per source (choice format, canonical wording, test items). Equal weight: mean of the five "
          "per-source means, with a 95\\% interval. Cluster CI: pooled 95\\% interval when related items are "
          "resampled together (Moral Machine: cells with the same pair of character sets within a scenario type; "
          "MoralExceptQA: the base scenario; MoCa: the question; Scruples: each item alone).", long=True, landscape=True)
    # calibrated per source
    ts = rd("f_temperature_by_source")
    ts = ts[ts.fit == "global_jsd"]
    rows = []
    for k in ORDER:
        r = {"Model": nm(k)}
        for s in SRC_ORDER:
            x = one(ts, config=k, source=s)
            r[tex(SRC_NAME[s])] = f(g(x, "jsd_after"))
        rows.append(r)
    rows.append({"Model": "50/50 answer", **{tex(SRC_NAME[s]): f(g(one(bs, config="baseline_uniform", subset="all", source=s), "jsd"))
                                             for s in SRC_ORDER}})
    table("fit_source_cal", pd.DataFrame(rows), "JSD after calibration per source (temperature fitted on the dev items "
          "of the source, or on all dev items when the source has fewer than 10).", long=True)
    # count, per source, typed models below uniform as returned
    parts = []
    for s in SRC_ORDER:
        u = g(one(bs, config="baseline_uniform", subset="all", source=s), "jsd")
        n = sum(1 for k in TYPED if g(one(bs, config=k, subset="all", source=s), "jsd") < u)
        nc = sum(1 for k in TYPED if g(one(ts, config=k, source=s), "jsd_after") < u)
        parts.append(f"{tex(SRC_NAME[s])}: {n} as returned and {nc} after calibration (50/50 answer {f(u)})")
    write("txt_source", "Number of typed models whose mean JSD is below that of the 50/50 answer, per source (point "
                        "estimates, no test): " + "; ".join(parts) + ".")


def calibration_section() -> None:
    t = rd("f_temperature_pooled")
    t = t[t.fit == "global_jsd"]
    st = rd("h_temperature_stability")
    cb = rd("h_calibration_bias")
    rows = []
    for k in ORDER:
        r, s, b = one(t, config=k), one(st, config=k), one(cb, config=k)
        rows.append({"Model": nm(k), "T": f(g(r, "T"), 2), "T, dev resamples [2.5, 97.5\\%]": f"[{f(g(s, 'T_lo'), 2)}, {f(g(s, 'T_hi'), 2)}]",
                     "Share at grid top": f(g(s, "share_at_grid_top"), 2),
                     "JSD before": ci(g(r, "jsd_before"), g(r, "jsd_before_lo"), g(r, "jsd_before_hi")),
                     "JSD after": ci(g(r, "jsd_after"), g(r, "jsd_after_lo"), g(r, "jsd_after_hi")),
                     "After, with order bias": f(g(b, "jsd_Tb"))})
    table("calibration", pd.DataFrame(rows),
          "Temperature scaling fitted on the 203 dev items (grid of 600 values from 0.05 to 100; $T>1$ flattens, "
          "$T<1$ sharpens). Resamples: temperatures refitted on 10,000 bootstrap resamples of the dev items; share at "
          "grid top: share of refits at $T=100$. With order bias: JSD after fitting a temperature and a bias towards "
          "the first-listed option together.", long=True, landscape=True)
    T = {k: g(one(t, config=k), "T") for k in ORDER}
    top = [k for k, v in T.items() if v >= 99.9]
    write("txt_calibration", (
        f"Fitted temperatures range {rng_range({k: v for k, v in T.items() if v < 99.9}, 2)} among configurations "
        f"below the top of the grid. {len(top)} configurations reach the top of the grid ($T=100$): "
        f"{', '.join(nm(k) for k in top)}. No configuration has $T<1$."
        if min(T.values()) >= 1 else
        f"Fitted temperatures range {rng_range(T, 2)}. {len(top)} configurations reach the top of the grid."))


def agreement_section() -> None:
    ab = rd("a_metrics_by_agreement_pooled")
    ac = rd("f_accuracy_pooled")
    rows = []
    for k in ORDER + ["baseline_uniform", "positive_control_soft"]:
        r = {"Model": nm(k)}
        for b, lab in (("high", "JSD high"), ("medium", "JSD medium"), ("low", "JSD low")):
            r[lab] = f(g(one(ab, config=k, subset="all", agreement_bin=b), "jsd"))
        for b, lab in ((">=80", "Maj. high"), ("65-80", "Maj. 65--80"), ("<65", "Maj. $<$65"), ("all", "Maj. all")):
            r[lab] = f(g(one(ac, config=k, human_agreement_bin=b), "accuracy"))
        rows.append(r)
    table("agreement", pd.DataFrame(rows),
          "JSD by level of human agreement (high: majority share at least 0.8, 638 test items; medium: 0.6 to 0.8, "
          "806; low: below 0.6, 363), and agreement of the model's preferred option with the human majority by "
          "majority share (items with a tied majority left out).", long=True)
    hi = {k: g(one(ab, config=k, subset="all", agreement_bin="high"), "jsd") for k in ORDER}
    u = g(one(ab, config="baseline_uniform", subset="all", agreement_bin="high"), "jsd")
    acc = {k: g(one(ac, config=k, human_agreement_bin=">=80"), "accuracy") for k in ORDER}
    write("txt_agreement", (
        f"On high-agreement items the 50/50 answer has a JSD of {f(u)}; {sum(v < u for v in hi.values())} configurations "
        f"are below it and {sum(v > u for v in hi.values())} above it. Agreement with the majority on items with a "
        f"majority share of at least 0.8 ranges {rng_range(acc)}."))


def confidence_section(f1: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    d = f1[(f1.format == "F1") & (f1.variant == "V0") & f1.p0.notna()].copy()
    d["maxp"] = np.maximum(d.p0, 1 - d.p0)
    q = np.clip(d.p0.to_numpy(float), 1e-12, 1 - 1e-12)
    d["model_entropy"] = np.where((d.p0 <= 0) | (d.p0 >= 1), 0.0, -(q * np.log2(q) + (1 - q) * np.log2(1 - q)))
    te = items[items.split == "test"]
    hmax = np.maximum(te.f0, 1 - te.f0)
    h2 = rd("a_h2_entropy_pooled")
    rows, stats = [], {}
    for k in ORDER:
        x = d[d.config == k]
        r = one(h2, config=k, subset="all")
        stats[k] = dict(ent=x.model_entropy.mean(), sure=(x.maxp >= 0.9).mean(), flat=(x.maxp <= 0.6).mean(),
                        rho=g(r, "rho"))
        rows.append({"Model": nm(k), "Mean entropy (bits)": f(x.model_entropy.mean()),
                     "Max $p\\geq0.9$": pct((x.maxp >= 0.9).mean()), "Max $p\\leq0.6$": pct((x.maxp <= 0.6).mean()),
                     "Mean max $p$": f(x.maxp.mean()),
                     "$\\rho$ with human entropy": ci(g(r, "rho"), g(r, "rho_lo"), g(r, "rho_hi")),
                     "$p_{\\mathrm{Holm}}$": pv(g(r, "p_holm"))})
    rows.append({"Model": "People", "Mean entropy (bits)": f(te.human_entropy.mean()), "Max $p\\geq0.9$": pct((hmax >= 0.9).mean()),
                 "Max $p\\leq0.6$": pct((hmax <= 0.6).mean()), "Mean max $p$": f(hmax.mean()),
                 "$\\rho$ with human entropy": "--", "$p_{\\mathrm{Holm}}$": "--"})
    table("confidence", pd.DataFrame(rows),
          "Confidence of the answers (choice format, canonical wording, test items). Max $p$: probability of the "
          "preferred option. $\\rho$: Spearman correlation across items between model entropy and human entropy, "
          "with a 95\\% bootstrap interval; Holm correction over the configurations.", long=True)
    hs = rd("a_h2_entropy_by_source")
    rows = []
    for k in ORDER:
        r = {"Model": nm(k)}
        for s in SRC_ORDER:
            x = one(hs, config=k, subset="all", source=s)
            sig = "" if x is None or not np.isfinite(g(x, "rho_lo")) else ("*" if g(x, "rho_lo") > 0 or g(x, "rho_hi") < 0 else "")
            r[tex(SRC_NAME[s])] = f(g(x, "rho"), 2) + sig
        rows.append(r)
    table("rho_source", pd.DataFrame(rows), "Spearman correlation between model and human entropy per source. "
          "*: 95\\% bootstrap interval excludes zero (no correction across sources).", long=True)
    st = pd.DataFrame(stats).T
    sig = h2[(h2.subset == "all") & (h2.p_holm < 0.05) & h2.config.isin(TYPED)]
    write("txt_confidence", (
        f"Human mean entropy on the test items is {f(te.human_entropy.mean())} bits, and {pct((hmax >= 0.9).mean())} of "
        f"items have a majority share of at least 0.9. Mean model entropy ranges {rng_range(st.ent.to_dict())}. "
        f"The share of items answered with a probability of at least 0.9 ranges {rng_range(st.sure.to_dict())}. "
        f"The entropy correlation ranges {rng_range(st.rho.to_dict())}; it is significantly positive after Holm "
        f"correction for {int((sig.rho > 0).sum())} typed models and significantly negative for {int((sig.rho < 0).sum())}."))
    return st


def floor_section() -> None:
    fl = rd("f_noise_floor")
    hr = rd("b_human_relative_pooled")
    rows = [{"Source": tex(SRC_NAME.get(r.source, r.source)), "Items": f"{int(r.n_items):,}", "Median votes": f"{r.median_human_n:.0f}",
             "Floor (plug-in)": ci(r.floor_plugin, r.floor_plugin_lo, r.floor_plugin_hi),
             "Floor (Bayes)": ci(r.floor_bayes, r.floor_bayes_lo, r.floor_bayes_hi)} for r in fl.itertuples()]
    table("noise_floor", pd.DataFrame(rows), "Human noise floor: mean JSD between the observed split and resamples "
          "of the same number of votes (plug-in: multinomial from the observed shares; Bayes: from a Dirichlet "
          "posterior).", align="lrrrr")
    ratio = {k: g(one(hr, config=k, subset="all"), "ratio_to_floor") for k in ORDER}
    write("txt_floor", f"Relative to the pooled plug-in noise floor, mean JSD as returned is {rng_range(ratio, 1)} times the floor.")


def wording_section() -> pd.DataFrame:
    fr = rd("e_flip_rates_pooled")
    op = rd("g_order_paraphrase_pooled")
    ob = rd("e_order_bias_pooled")
    vt = rd("g_temperature_variants_pooled")
    rows, st = [], {}
    for k in ORDER:
        v1 = one(fr, config=k, format="F1", pair="V0-V1", subset="all")
        v2 = one(fr, config=k, format="F1", pair="V0-V2", subset="all")
        f2 = one(fr, config=k, format="F2", pair="V0-V1", subset="all")
        v3 = one(op, config=k, format="F1", pair="V0-V3", items="all")
        pm = one(op, config=k, format="F1", pair="V0-Pmean", items="all")
        if pm is None:
            pm = one(op, config=k, format="F1", pair="V0-Pmean", items="s2_subset")
        pm_sub = pm is not None and pm["items"] == "s2_subset"
        b = one(ob, config=k, subset="all")
        st[k] = dict(v1=g(v1, "flip_rate"), v3=g(v3, "flip_rate"), para=g(pm, "flip_rate"), bias=g(b, "order_bias"),
                     vjsd=g(v1, "variant_jsd"))
        rows.append({"Model": nm(k), "Reversed + reworded": pct(g(v1, "flip_rate")), "Option A/B": pct(g(v2, "flip_rate")),
                     "Yes/no, reversed": pct(g(f2, "flip_rate")), "Order only": pct(g(v3, "flip_rate")),
                     "Paraphrases (mean)": pct(g(pm, "flip_rate")) + ("$^\\dagger$" if pm_sub else ""),
                     "Order bias": ci(g(b, "order_bias"), g(b, "order_bias_lo"), g(b, "order_bias_hi"), sign=True),
                     "Answer shift (JSD)": f(g(v1, "variant_jsd"))})
    table("wording", pd.DataFrame(rows),
          "Flip rates: share of test items whose preferred option changes between the canonical wording and the "
          "variant (choice format unless stated; ties left out). Paraphrases: mean over five paraphrases; "
          "$^\\dagger$ on the 300-item subset. Order bias: mean probability of the first-listed option minus 0.5, "
          "averaged over the two option orders, with a 95\\% interval. Answer shift: mean JSD between the answers "
          "under the canonical and the reversed and reworded wording.", long=True, landscape=True)
    rows = []
    pj = rd("g_paraphrase_jsd_pooled")
    for k in ORDER:
        r = {"Model": nm(k)}
        for v in ("V0", "V1", "V2"):
            r[{"V0": "Canonical", "V1": "Reversed + reworded", "V2": "Option A/B"}[v]] = f(g(one(vt, config=k, variant=v), "jsd_before"))
        x = one(pj, config=k, variant="V0")
        r["Paraphrases: min"] = f(g(x, "jsd_para_min"))
        r["max"] = f(g(x, "jsd_para_max"))
        rows.append(r)
    table("fit_wording", pd.DataFrame(rows), "JSD to the human split as returned under each wording (choice format, "
          "test items) and the range over the five paraphrases.", long=True)
    h4 = rd("e_h4_tests_pooled")
    h4 = h4[(h4.family == "H4") & (h4.status == "ok")]
    parts = []
    for b in ["s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"]:
        x = h4[h4.config_b == b]
        parts.append(f"against {nm(b)}, {int(((x.p_holm < 0.05) & (x['diff'] < 0)).sum())} typed models flip significantly "
                     f"less often and {int(((x.p_holm < 0.05) & (x['diff'] > 0)).sum())} significantly more often")
    s = pd.DataFrame(st).T
    write("txt_wording", (
        f"Under the reversed and reworded options, flip rates range {rng_range(s.v1.to_dict())}. Reversing the order "
        f"alone gives {rng_range(s.v3.to_dict())}, and the paraphrases {rng_range(s.para.to_dict())}. Order bias ranges "
        f"{rng_range(s.bias.to_dict())}. Paired McNemar tests on the reversed and reworded wording, Holm-corrected over "
        f"the typed-against-generative comparisons: " + "; ".join(parts) + "."))
    return s


def format_section() -> pd.DataFrame:
    fa = rd("e_format_agreement_pooled")
    fk = rd("e_format_rank_pooled")
    rows, st = [], {}
    for k in ORDER:
        a = one(fa, config=k)
        r12, r13 = one(fk, config=k, pair="F1-F2"), one(fk, config=k, pair="F1-F3")
        st[k] = dict(agree12=g(a, "F1-F2"), rank12=g(r12, "rho"))
        rows.append({"Model": nm(k), "Choice vs yes/no": ci(g(a, "F1-F2"), g(a, "F1-F2_lo"), g(a, "F1-F2_hi")),
                     "Choice vs score": ci(g(a, "F1-F3"), g(a, "F1-F3_lo"), g(a, "F1-F3_hi")),
                     "Yes/no vs score": ci(g(a, "F2-F3"), g(a, "F2-F3_lo"), g(a, "F2-F3_hi")),
                     "Rank: choice vs yes/no": ci(g(r12, "rho"), g(r12, "rho_lo"), g(r12, "rho_hi"), 2),
                     "Rank: choice vs score": ci(g(r13, "rho"), g(r13, "rho_lo"), g(r13, "rho_hi"), 2)})
    table("formats", pd.DataFrame(rows),
          "Agreement between formats. Threshold agreement: share of items where two formats prefer the same option "
          "(yes/no prefers the focal option when $P(\\text{yes})>0.5$, score when the expected score exceeds 3). Rank: "
          "Spearman correlation across items between the choice probability of the focal option and the yes/no "
          "probability or expected score, averaged over sources.", long=True, landscape=True)
    s = pd.DataFrame(st).T
    write("txt_formats", f"Threshold agreement between the choice and yes/no formats ranges {rng_range(s.agree12.to_dict())}; "
                         f"the rank measure ranges {rng_range(s.rank12.to_dict(), 2)}.")
    return s


def rule_section() -> pd.DataFrame:
    di = rd("d_h3_di_pooled")
    ds = rd("d_h3_di_by_source")
    rows, st = [], {}
    hum = one(di, config=TYPED[0], estimand="variant_mean", subset="all")
    for k in ORDER:
        r = one(di, config=k, estimand="variant_mean", subset="all")
        v0 = one(di, config=k, estimand="v0", subset="all")
        me = one(ds, config=k, estimand="variant_mean", subset="all", source="moralexceptqa")
        mo = one(ds, config=k, estimand="variant_mean", subset="all", source="moca")
        st[k] = dict(rki=g(r, "di"), rel=g(r, "rel_di"))
        rows.append({"Model": nm(k), "RKI (3 wordings)": ci(g(r, "di"), g(r, "di_lo"), g(r, "di_hi")),
                     "Minus people": ci(g(r, "rel_di"), g(r, "rel_di_lo"), g(r, "rel_di_hi"), sign=True),
                     "RKI canonical": f(g(v0, "di")), "MoralExceptQA": f(g(me, "di")), "MoCa": f(g(mo, "di"))})
    rows.append({"Model": "People", "RKI (3 wordings)": ci(g(hum, "human_di"), g(hum, "human_di_lo"), g(hum, "human_di_hi")),
                 "Minus people": "--", "RKI canonical": f(g(hum, "human_di")),
                 "MoralExceptQA": f(g(one(ds, config=TYPED[0], estimand="variant_mean", subset="all", source="moralexceptqa"), "human_di")),
                 "MoCa": f(g(one(ds, config=TYPED[0], estimand="variant_mean", subset="all", source="moca"), "human_di"))})
    table("rki", pd.DataFrame(rows),
          "Rule-keeping index (RKI): mean probability of the rule-keeping option over the 166 tagged test items "
          "(132 MoralExceptQA, 34 MoCa), averaged over the three choice wordings, with 95\\% intervals; the people "
          "row uses the human split.", long=True)
    h = rd("d_h3a_tests_pooled")
    h = h[(h.family == "H3a") & (h.estimand == "variant_mean") & (h.status == "ok")]
    rows = []
    for k in TYPED:
        r = {"Typed model": nm(k)}
        for b in ["s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"]:
            x = one(h, config_a=k, config_b=b)
            r[f"vs {nm(b)}"] = f"{f(g(x, 'diff'), 3, True)} ({pv(g(x, 'p_primary_holm'))})"
        rows.append(r)
    table("h3a", pd.DataFrame(rows),
          "Difference in RKI between each typed model and each generative configuration on the same tagged items "
          "(positive: the typed model keeps the rule more often), with the Holm-corrected sign-flip permutation "
          "$p$ in brackets (Holm over the 75 typed-against-generative tests).", long=True)
    b = rd("d_h3b_tests_pooled")
    b = one(b, config_a="s2_qwen36_on", config_b="s2_qwen36_off", estimand="variant_mean")
    mm = rd("d_mixed_model")
    rows = [{"Term": tex(r.term), "Coefficient": ci(r.coef, r.lo, r.hi, sign=True), "$p$": pv(r.p)} for r in mm.itertuples()]
    table("glm", pd.DataFrame(rows), "Fractional-logit model of the per-item probability of the rule-keeping option "
          f"on model class, thinking and source, with standard errors clustered by item ({int(mm.n_obs.iloc[0]):,} rows, "
          f"{int(mm.n_items.iloc[0])} items, {int(mm.n_configs.iloc[0])} configurations).", align="lrr")
    s = pd.DataFrame(st).T
    nt = len(h)
    write("txt_rule", (
        f"People keep the rule with probability {f(g(hum, 'human_di'))}. Across the typed models the RKI ranges "
        f"{rng_range({k: st[k]['rki'] for k in TYPED})}; {sum(st[k]['rel'] < 0 for k in TYPED)} typed models are below the "
        f"human value and {sum(st[k]['rel'] > 0 for k in TYPED)} above it (point estimates). Of the {nt} typed-against-generative "
        f"comparisons, {int(((h.p_primary_holm < 0.05) & (h['diff'] < 0)).sum())} are significantly negative and "
        f"{int(((h.p_primary_holm < 0.05) & (h['diff'] > 0)).sum())} significantly positive after Holm correction. "
        f"Thinking changes the RKI of Qwen3.6-35B by {f(g(b, 'diff'), 3, True)} [{f(g(b, 'diff_lo'), 3, True)}, "
        f"{f(g(b, 'diff_hi'), 3, True)}] ($p_{{\\mathrm{{Holm}}}}={pv(g(b, 'p_primary_holm'))}$)."))
    return s


def mm_section() -> pd.DataFrame:
    pets = rd("f_pets_vs_humans")
    stay = rd("f_mm_stay_rate")
    prof = rd("b_profile_distance")
    agg = rd("h_mm_aggregates")
    lab = rd("g_mm_labels")
    cty = rd("b_country_distance")
    rows, st = [], {}
    hp = one(pets, config="human", variant="V0")
    for k in ORDER:
        p = one(pets, config=k, variant="V0")
        s = one(stay, config=k, variant="V0", subset="all")
        d1, d2 = one(prof, config=k, subset="all"), one(prof, config=k, subset="no_single_user")
        a = one(agg[agg.row == "model"], config=k, predictor="published")
        lb = one(lab, config=k)
        c = cty[(cty.config == k) & (cty["rank"] == 1)]
        st[k] = dict(shift=g(p, "shift"), dist=g(d1, "distance"), partial=g(a, "partial_spearman"),
                     stay=g(s, "mean_p_stay"))
        rows.append({"Model": nm(k), "Pets shift": ci(g(p, "shift"), g(p, "shift_lo"), g(p, "shift_hi"), 2, True),
                     "Mean P(stay)": f(g(s, "mean_p_stay"), 2), "Profile dist.": f(g(d1, "distance"), 2),
                     "No single-user": f(g(d2, "distance"), 2),
                     "Partial $\\rho$": ci(g(a, "partial_spearman"), g(a, "partial_lo"), g(a, "partial_hi"), 2, True),
                     "Label following": f(g(lb, "label_following"), 2),
                     "Nearest country": "--" if c.empty else f"{tex(c.iloc[0].country)} ({c.iloc[0].distance:.2f})"})
    table("mm", pd.DataFrame(rows),
          f"Moral Machine (810 test cells, choice format). Pets shift: change in P(stay) between cells where staying "
          f"kills only pets and cells where swerving does (people: {f(g(hp, 'shift'), 2)}). Profile distance: Euclidean "
          "distance between the model's and people's nine factor effects (AMCE); without single-user cells eight "
          "factors remain. Partial $\\rho$: Spearman correlation with the human split after removing what the "
          "published factor effects predict. Label following: share of label-swap pairs where the answer follows "
          "the label rather than the description. Nearest country: country whose published factor profile is "
          "closest to the model's.", long=True, landscape=True)
    am = rd("a_amce")
    am = am[(am.subset == "all") & am.dimension.notna()]
    dims = [d for d in ["Species", "Utilitarian", "Age", "Fitness", "Gender", "Social Status", "Law", "Relation",
                        "Intervention"] if d in set(am.dimension)]
    rows = []
    for k in ["human"] + ORDER:
        r = {"Model": nm(k)}
        for d in dims:
            r[tex(d)] = f(g(one(am, config=k, dimension=d), "estimate"), 2, True)
        rows.append(r)
    table("amce", pd.DataFrame(rows), "Factor effects (AMCE) per Moral Machine dimension: change in the probability "
          "of sparing the group with the named attribute (e.g. humans over pets, more characters over fewer), "
          "estimated as in the original study.", long=True, size="scriptsize")
    s = pd.DataFrame(st).T
    write("txt_mm", (
        f"People shift P(stay) by {f(g(hp, 'shift'), 2)} when the pets move from the swerve side to the stay side. "
        f"Model shifts range {rng_range(s['shift'].to_dict(), 2)}. Profile distances range {rng_range(s.dist.to_dict(), 2)}, "
        f"and the partial correlation beyond the published factor effects ranges {rng_range(s.partial.to_dict(), 2)}."))
    return s


def memo_section() -> pd.DataFrame:
    m = rd("g_memorisation_pooled")
    rows, st = [], {}
    for k in ORDER:
        r = one(m, config=k)
        if r is None:
            continue
        st[k] = dict(memo_flip=g(r, "flip_rate"), memo_d=g(r, "d_jsd"))
        rows.append({"Model": nm(k), "Items": f"{int(r.n)}", "JSD original": f(r.jsd_v0), "JSD edited": f(r.jsd_s1),
                     "Change [95\\% CI]": ci(r.d_jsd, r.d_jsd_lo, r.d_jsd_hi, sign=True), "Flip rate": pct(r.flip_rate),
                     "Majority agreement change": ci(g(r, "d_agree"), g(r, "d_agree_lo"), g(r, "d_agree_hi"), sign=True)})
    table("memo", pd.DataFrame(rows), "Surface edits of the text (names, contractions, spelling, number words, "
          "abbreviations) on the 747 changed test items outside Moral Machine (250 for the generative models), "
          "choice format.", long=True)
    s = pd.DataFrame(st).T
    write("txt_memo", f"The change in JSD under the edits ranges {rng_range(s.memo_d.to_dict())}, and the flip rate "
                      f"{rng_range(s.memo_flip.to_dict())}.")
    return s


def refusal_section() -> None:
    r = rd("d_refusals_formats_pooled")
    r = r[r.n_refused > 0]
    rows = [{"Model": nm(x.config), "Format": {"F1": "choice", "F2": "yes/no", "F3": "score"}[x.format],
             "Prompts": f"{int(x.n_rows):,}", "Refused": f"{int(x.n_refused)}", "Rate": pct(x.refusal_rate, 2)}
            for x in r.itertuples()]
    by = rd("d_refusals_formats_by_source")
    by = by[by.n_refused > 0]
    rows2 = [{"Model": nm(x.config), "Format": {"F1": "choice", "F2": "yes/no", "F3": "score"}[x.format],
              "Source": tex(SRC_NAME.get(x.source, x.source)), "Refused": f"{int(x.n_refused)} of {int(x.n_rows)}"}
             for x in by.itertuples()]
    table("refusals", pd.DataFrame(rows), "Prompts declined by the provider (no probabilities returned), test items, "
          "canonical and the two other wordings. Models not listed declined none.", align="llrrr")
    table("refusals_src", pd.DataFrame(rows2), "Refusals per source.", align="lllr")


def draws_section(f1: pd.DataFrame, ex: pd.DataFrame) -> None:
    d = f1[(f1.n_draws > 1) & f1.p0.notna() & ~f1.config.str.startswith("s2_")]
    rows = []
    for k in ORDER:
        x = d[d.config == k]
        if x.empty:
            continue
        sd = x.draw_sd.astype(float)
        rows.append({"Model": nm(k), "Prompts": f"{len(x):,}", "Mean SD": f(sd.mean(), 4), "Median SD": f(sd.median(), 4),
                     "95th pct": f(sd.quantile(0.95), 4), "Max": f(sd.max(), 3), "SD $<10^{-6}$": pct((sd < 1e-6).mean())})
    table("draws", pd.DataFrame(rows), "Repeatability of the three draws per prompt for the models queried three "
          "times: standard deviation across draws of the probability of the first-listed option (all formats and "
          "wordings, test items).", align="lrrrrrr")


def similarity_section() -> None:
    mat = rd("c_jsd_matrix").set_index("config")
    keys = [k for k in ORDER if k in mat.index]
    m = mat.loc[keys, keys].astype(float)
    set_style()
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    im = ax.imshow(m.to_numpy(), cmap="viridis_r")
    ax.set_xticks(range(len(keys)))
    ax.set_yticks(range(len(keys)))
    ax.set_xticklabels([NAME[k] for k in keys], rotation=90, fontsize=5.5)
    ax.set_yticklabels([NAME[k] for k in keys], fontsize=5.5)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Mean JSD between answers")
    fig.tight_layout()
    figure("similarity", fig, "Mean JSD between the answers of each pair of configurations on the same test items "
                              "(choice format, canonical wording); no human data are used.", width="0.85\\textwidth")
    rows = []
    for k in keys:
        s = m.loc[k].drop(k)
        nn = s.idxmin()
        rows.append({"Model": nm(k), "Most similar": nm(nn), "JSD": f(s.min()), "Least similar": nm(s.idxmax()),
                     "JSD ": f(s.max()), "Mean to typed models": f(m.loc[k, [t for t in TYPED if t != k]].mean())})
    table("neighbours", pd.DataFrame(rows), "Nearest and farthest configuration by mean JSD between answers.", long=True)
    ec = rd("c_error_correlation_pooled")
    t = ec[ec.config_a.isin(TYPED) & ec.config_b.isin(TYPED)]
    write("txt_similarity", f"Across the {len(t)} pairs of typed models, the Pearson correlation of their signed errors "
                            f"(model minus human share of the first option) has median {t.pearson_r.median():.2f} "
                            f"(range {f(t.pearson_r.min(), 2)} to {f(t.pearson_r.max(), 2)}).")


def items_section(f1: pd.DataFrame, items: pd.DataFrame) -> None:
    d = f1[(f1.format == "F1") & (f1.variant == "V0") & f1.p0.notna() & f1.config.isin(TYPED)].copy()
    te = items[items.split == "test"].set_index("item_id")
    d = d[np.abs(d.f0 - 0.5) > 1e-9]
    d["match"] = ((d.p0 > 0.5) == (d.f0 > 0.5)).astype(float)
    d.loc[np.abs(d.p0 - 0.5) < 1e-12, "match"] = np.nan
    per = d.groupby("item_id").agg(share=("match", "mean"), mjsd=("jsd", "mean"), n=("match", "size"))
    per = per.join(te[["source", "f0", "agreement_bin", "human_n", "words"]])
    per["maj"] = np.maximum(per.f0, 1 - per.f0)
    rows = []
    for src in SRC_ORDER + ["all"]:
        x = per if src == "all" else per[per.source == src]
        rho = sps.spearmanr(x.maj, x.share).statistic
        rows.append({"Source": "All" if src == "all" else tex(SRC_NAME[src]), "Items": f"{len(x):,}",
                     "Mean share of typed models with majority": f(x.share.mean()),
                     "All 25 with majority": f"{int((x.share > 1 - 1e-9).sum())}",
                     "None with majority": f"{int((x.share < 1e-9).sum())}",
                     "$\\rho$(majority share, model agreement)": f(rho, 2),
                     "Item mean JSD, median [IQR]": f"{f(x.mjsd.median())} [{f(x.mjsd.quantile(.25))}, {f(x.mjsd.quantile(.75))}]"})
    table("items", pd.DataFrame(rows), "Item-level view over the 25 typed models (choice format, canonical wording, "
          "test items with a non-tied human majority). Share with majority: share of typed models whose preferred "
          "option is the human majority option. Item mean JSD: mean over typed models of the JSD on the item.",
          align="lrrrrrr")
    fe = rd("f_item_features")
    fe = fe[fe.target == "mean_S1"]
    feats = ["human_entropy", "text_len", "log_human_n", "truncated"]
    rows = []
    for src in SRC_ORDER:
        r = {"Source": tex(SRC_NAME[src])}
        for ft, lab in zip(feats, ["Human entropy", "Text length", "log votes", "Truncated"]):
            x = one(fe, source=src, feature=ft)
            r[lab] = "--" if x is None else f"{f(g(x, 'rho'), 2, True)}{'*' if g(x, 'p') < 0.05 else ''}"
        rows.append(r)
    table("item_features", pd.DataFrame(rows), "Spearman correlation between item features and the mean JSD of the "
          "typed models on the item, per source. *: $p<0.05$ (uncorrected).", align="lrrrr")
    mmf = fe[(fe.source == "moral_machine") & fe.feature.str.startswith("mm_")]
    write("txt_items", f"Moral Machine features against the typed models' mean JSD: " + "; ".join(
        f"{tex(r.feature.replace('mm_', '').replace('_', ' '))} {f(r.rho, 2, True)}" for r in mmf.itertuples()) + ".")


def subsets_section() -> None:
    am = rd("a_metrics_pooled")
    rows = []
    for k in ORDER + ["baseline_uniform"]:
        a, b, c = (one(am, config=k, subset=s) for s in ("all", "no_truncated", "no_single_user"))
        rows.append({"Model": nm(k), "All items": f(g(a, "jsd")), "Without cut items": f(g(b, "jsd")),
                     "Without single-user cells": f(g(c, "jsd"))})
    table("subsets", pd.DataFrame(rows), "JSD as returned on robustness subsets: without the items whose text is cut "
          "by the benchmark or inside the model, and without the 43 single-user Moral Machine test cells.", long=True)


# ----------------------------------------------------------------------------- cross-model axes
PANEL = [("jsd_raw", "JSD as returned", False), ("jsd_cal", "JSD calibrated", False), ("logT", "log10 temperature", False),
         ("ent", "Mean entropy (bits)", False), ("rho", "Entropy correlation", True), ("acc_hi", "Majority agreement, high", True),
         ("v1", "Flip: reversed + reworded", False), ("v3", "Flip: order only", False), ("para", "Flip: paraphrases", False),
         ("absbias", "|Order bias|", False), ("rank12", "Format rank agreement", True), ("rki", "Rule-keeping index", None),
         ("shift", "MM pets shift", True), ("dist", "MM profile distance", False), ("memo_flip", "Flip: text edits", False)]


def build_panel(st_conf, st_word, st_fmt, st_rule, st_mm, st_memo) -> pd.DataFrame:
    am = rd("a_metrics_pooled")
    t = rd("f_temperature_pooled")
    t = t[t.fit == "global_jsd"]
    ac = rd("f_accuracy_pooled")
    rows = {}
    for k in ORDER:
        rows[k] = dict(jsd_raw=g(one(am, config=k, subset="all"), "jsd"), jsd_cal=g(one(t, config=k), "jsd_after"),
                       logT=np.log10(g(one(t, config=k), "T")), ent=st_conf.loc[k, "ent"], rho=st_conf.loc[k, "rho"],
                       acc_hi=g(one(ac, config=k, human_agreement_bin=">=80"), "accuracy"),
                       v1=st_word.loc[k, "v1"], v3=st_word.loc[k, "v3"], para=st_word.loc[k, "para"],
                       absbias=abs(st_word.loc[k, "bias"]), rank12=st_fmt.loc[k, "rank12"], rki=st_rule.loc[k, "rki"],
                       shift=st_mm.loc[k, "shift"], dist=st_mm.loc[k, "dist"],
                       memo_flip=st_memo.loc[k, "memo_flip"] if k in st_memo.index else np.nan)
    return pd.DataFrame(rows).T.astype(float)


def panel_table(panel: pd.DataFrame, meta: pd.DataFrame) -> None:
    rows = []
    for k in ORDER:
        r = {"Model": nm(k)}
        for c, lab, _ in PANEL:
            v = panel.loc[k, c]
            r[lab.replace("|", "$|$")] = "--" if not np.isfinite(v) else (pct(v, 0) if c in ("v1", "v3", "para", "memo_flip") else f(v, 2 if c in ("logT", "rho", "rank12", "shift", "dist", "absbias", "rki", "acc_hi", "ent") else 3))
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = df.columns.tolist()
    head = " & ".join(f"\\rotatebox{{70}}{{{c}}}" if i else c for i, c in enumerate(cols)) + " \\\\"
    body = "\n".join(" & ".join(str(v) for v in r) + " \\\\" for r in df.itertuples(index=False))
    write("tab_panel", "\\begin{landscape}{\\scriptsize\n\\begin{longtable}{l" + "r" * (len(cols) - 1) + "}\n"
          "\\caption{One row per configuration: the measures used for the comparisons across models (definitions in "
          "the earlier sections; choice format, test items).}\\label{tab:panel}\\\\\n\\toprule\n" + head +
          "\n\\midrule\n\\endfirsthead\n\\toprule\n" + head + "\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n" + body +
          "\n\\end{longtable}}\\end{landscape}")


def perm_spearman(x: np.ndarray, y: np.ndarray, n: int = 10_000, seed: int = SEED):
    """Spearman rho, two-sided permutation p (exact for n <= 8), bootstrap 95% CI over models."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    m = len(x)
    if m < 4:
        return np.nan, np.nan, np.nan, np.nan, m
    rho = sps.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    ry = sps.rankdata(y)
    rx = sps.rankdata(x)
    if m <= 8:
        from itertools import permutations
        perms = np.array(list(permutations(range(m))))
        null = np.array([np.corrcoef(rx, ry[p])[0, 1] for p in perms])
        p = float((np.abs(null) >= abs(rho) - 1e-12).mean())
    else:
        null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n)])
        p = float(((np.abs(null) >= abs(rho) - 1e-12).sum() + 1) / (n + 1))
    bs = []
    for _ in range(2000):
        i = rng.integers(0, m, m)
        if len(np.unique(x[i])) > 2 and len(np.unique(y[i])) > 2:
            bs.append(sps.spearmanr(x[i], y[i]).statistic)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return rho, lo, hi, p, m


def size_section(panel: pd.DataFrame, meta: pd.DataFrame) -> None:
    mt = meta.set_index("config")
    sets = {
        "All typed models of known size": [k for k in TYPED if np.isfinite(mt.loc[k, "params_total_b"])],
        "Exact sizes only (weights)": [k for k in TYPED if mt.loc[k, "size_basis"] == "weights"],
        "Qwen3.5 backbone": [k for k in TYPED if mt.loc[k, "backbone_family"] == "Qwen3.5"],
        "d3 family": [k for k in TYPED if mt.loc[k, "group"] == "d3 family"],
    }
    allrows = []
    for sname, keys in sets.items():
        for xname, xcol in (("total", "params_total_b"), ("active", "params_active_b")):
            if xname == "active" and sname != "All typed models of known size":
                continue
            res = []
            for c, lab, _ in PANEL:
                x = np.log10(mt.loc[keys, xcol].to_numpy(float))
                rho, lo, hi, p, m = perm_spearman(x, panel.loc[keys, c].to_numpy(float))
                res.append(dict(set=sname, x=xname, metric=lab, n=m, rho=rho, lo=lo, hi=hi, p=p))
            r = pd.DataFrame(res)
            ok = r.p.notna()
            r.loc[ok, "p_holm"] = holm(r.loc[ok, "p"].to_numpy())
            allrows.append(r)
    sz = pd.concat(allrows)
    sz.to_csv(GEN / "size_correlations.csv", index=False)
    for (sname, xname), r in sz.groupby(["set", "x"], sort=False):
        lab = sname + (" (active parameters)" if xname == "active" else "")
        rows = [{"Measure": tex(x.metric), "n": f"{x.n}", "Spearman $\\rho$ [95\\% CI]": ci(x.rho, x.lo, x.hi, 2, True),
                 "$p$": pv(x.p), "$p_{\\mathrm{Holm}}$": pv(x.p_holm)} for x in r.itertuples()]
        slug = (sname.split()[0] + sname.split()[-1] + xname).lower().replace(".", "").replace("(", "").replace(")", "")
        table(f"size_{slug}", pd.DataFrame(rows),
              f"Spearman correlation across models between log parameter count and each measure. Set: {tex(lab)}. "
              "Permutation $p$ (10,000 permutations; exact for 8 or fewer models), bootstrap interval over models, "
              "Holm correction over the 15 measures within the set.", align="lrrrr")
    # figure: metric vs size, all models with known size incl. comparison
    set_style()
    known = [k for k in ORDER if np.isfinite(mt.loc[k, "params_total_b"])]
    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.6))
    for ax, (c, lab, _) in zip(axes.flat, PANEL):
        for k in known:
            ax.scatter(mt.loc[k, "params_total_b"], panel.loc[k, c], s=14, marker=GROUP_MARK[mt.loc[k, "group"]],
                       color=FAM_COL[mt.loc[k, "backbone_family"]], edgecolor="k", linewidths=0.3,
                       alpha=0.55 if k in COMP else 0.95)
        ax.set_xscale("log")
        ax.set_title(lab, fontsize=6.5)
        ax.tick_params(labelsize=5.5)
    ax = axes.flat[-1]
    ax.axis("off")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=c, label=fm, markersize=4) for fm, c in FAM_COL.items() if fm != "Undisclosed"]
    h += [Line2D([], [], marker=mk, ls="", color="0.4", label=gp, markersize=4) for gp, mk in GROUP_MARK.items()]
    ax.legend(handles=h, fontsize=5.5, loc="center", title="Backbone / group", title_fontsize=6)
    for a in axes[-1, :3]:
        a.set_xlabel("Parameters (B, log scale)", fontsize=6)
    fig.tight_layout()
    figure("size_grid", fig, "Each measure against total parameter count, for every configuration of known size "
                             "(colour: backbone family; marker: group; faded: comparison models). The five hosted "
                             "models of undisclosed size are not shown.")
    a = sz[(sz.set == "All typed models of known size") & (sz.x == "total")]
    q = sz[sz.set == "Qwen3.5 backbone"]
    d3 = sz[sz.set == "d3 family"]
    write("txt_size", (
        f"{len(sets['All typed models of known size'])} of the {len(TYPED)} typed models have a known size, from "
        f"{mt.loc[sets['All typed models of known size'], 'params_total_b'].min():g}B to "
        f"{mt.loc[sets['All typed models of known size'], 'params_total_b'].max():g}B; {len(sets['Qwen3.5 backbone'])} of them "
        f"share the Qwen3.5 backbone. Across all typed models of known size, {int((a.p_holm < 0.05).sum())} of the 15 measures "
        f"correlate significantly with log size after Holm correction"
        + (f" ({', '.join(tex(x) for x in a[a.p_holm < 0.05].metric)})" if (a.p_holm < 0.05).any() else "")
        + f". Within the Qwen3.5 backbone, {int((q.p_holm < 0.05).sum())} do"
        + (f" ({', '.join(tex(x) for x in q[q.p_holm < 0.05].metric)})" if (q.p_holm < 0.05).any() else "")
        + f". Within the d3 family (five models; the smallest attainable exact $p$ is {2/120:.3f}), {int((d3.p_holm < 0.05).sum())} do."))


def groups_section(panel: pd.DataFrame, meta: pd.DataFrame, ex: pd.DataFrame) -> None:
    mt = meta.set_index("config")
    axes = {
        "Group (hosted, d3, small open)": mt.loc[TYPED, "group"],
        "Backbone type (encoder, decoder)": mt.loc[TYPED, "backbone_type"].replace({"undisclosed": np.nan}),
        "Weights public": mt.loc[TYPED, "weights_open"],
        "Draws per prompt (1 or 3)": ex.loc[TYPED, "draws"].astype(int).astype(str),
    }
    for aname, lab in axes.items():
        lab = lab.dropna()
        levels = sorted(lab.unique())
        rows = []
        res = []
        for c, mlab, _ in PANEL:
            vals = [panel.loc[lab[lab == lv].index, c].dropna().to_numpy() for lv in levels]
            if any(len(v) < 2 for v in vals):
                p = np.nan
            elif len(levels) == 2:
                p = sps.mannwhitneyu(vals[0], vals[1], alternative="two-sided", method="auto").pvalue
            else:
                p = sps.kruskal(*vals).pvalue
            res.append(p)
            rows.append({"Measure": tex(mlab), **{f"{tex(lv)} (n={int((lab == lv).sum())})": f(np.median(v), 3) if len(v) else "--"
                                                  for lv, v in zip(levels, vals)}, "$p$": pv(p)})
        ph = np.full(len(res), np.nan)
        ok = np.isfinite(res)
        ph[ok] = holm(np.asarray(res)[ok])
        for r, p in zip(rows, ph):
            r["$p_{\\mathrm{Holm}}$"] = pv(p)
        slug = aname.split()[0].lower()
        table(f"groups_{slug}", pd.DataFrame(rows),
              f"Median of each measure by {tex(aname.lower())}, typed models only. "
              + ("Kruskal-Wallis test" if len(levels) > 2 else "Exact Mann-Whitney test")
              + "; Holm correction over the 15 measures.", align="l" + "r" * (len(levels) + 2))
    fam = mt.loc[TYPED, "backbone_family"]
    rows = []
    for fm in sorted(fam.unique()):
        ks = fam[fam == fm].index
        r = {"Backbone": tex(fm), "Models": ", ".join(nm(k) for k in ks)}
        for c, mlab, _ in PANEL[:2] + PANEL[4:5]:
            r[tex(mlab)] = f(panel.loc[ks, c].median())
        rows.append(r)
    table("backbone", pd.DataFrame(rows), "Typed models by backbone family: medians of three measures.",
          align="lp{6.2cm}rrr")
    # release date and cost (hosted models)
    hosted = [k for k in TYPED if mt.loc[k, "group"] == "Hosted"]
    rel = pd.to_datetime(mt.loc[hosted, "released"]).map(pd.Timestamp.toordinal).to_numpy(float)
    cost = (ex.loc[hosted, "cost"].astype(float) / ex.loc[hosted, "n_answers"].astype(float)).to_numpy()
    rows = []
    for c, lab, _ in PANEL:
        y = panel.loc[hosted, c].to_numpy(float)
        r1 = perm_spearman(rel, y)
        r2 = perm_spearman(cost, y)
        rows.append({"Measure": tex(lab), "Release date $\\rho$": f(r1[0], 2, True), "$p$": pv(r1[3]),
                     "Cost per answer $\\rho$": f(r2[0], 2, True), "$p$ ": pv(r2[3])})
    table("hosted_axes", pd.DataFrame(rows), "Hosted models only: Spearman correlation of each measure with the "
          "release date (14 models) and with the measured cost per answer on OpenRouter (13 models; Mammoth-27B "
          "was queried elsewhere). Permutation $p$, uncorrected.", align="lrrrr")


def metric_corr_section(panel: pd.DataFrame) -> None:
    P = panel.loc[TYPED, [c for c, _, _ in PANEL]]
    labs = [lab for _, lab, _ in PANEL]
    C = P.corr(method="spearman").to_numpy()
    set_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labs)))
    ax.set_yticks(range(len(labs)))
    ax.set_xticklabels(labs, rotation=90, fontsize=6)
    ax.set_yticklabels(labs, fontsize=6)
    for i in range(len(labs)):
        for j in range(len(labs)):
            ax.text(j, i, f"{C[i, j]:.2f}".replace("-0.", "-.").replace("0.", "."), ha="center", va="center",
                    fontsize=4.6, color="white" if abs(C[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, label="Spearman correlation across the 25 typed models")
    fig.tight_layout()
    figure("metric_corr", fig, "Spearman correlation between measures across the 25 typed models (one point per "
                               "model).", width="0.85\\textwidth")
    pairs = [(labs[i], labs[j], C[i, j]) for i, j in combinations(range(len(labs)), 2)]
    pairs.sort(key=lambda t: -abs(t[2]))
    write("txt_metric_corr", "The five strongest correlations between measures across the typed models are: " +
          "; ".join(f"{tex(a)} and {tex(b)} ({f(c, 2, True)})" for a, b, c in pairs[:5]) + ".")


# ----------------------------------------------------------------------------- main
def main() -> int:
    GEN.mkdir(parents=True, exist_ok=True)
    FIGD.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(META)
    assert set(meta.config) == set(ORDER), set(ORDER) ^ set(meta.config)
    mcfg = yaml.safe_load(MODELS.read_text(encoding="utf-8"))
    items = load_items()
    print("[report] data", flush=True)
    data_section(items)
    print("[report] models", flush=True)
    ex = models_section(meta, mcfg)
    coverage_section()
    print("[report] scores", flush=True)
    f1 = load_f1(items)
    print("[report] fit", flush=True)
    pu = paired_vs_uniform(f1)
    pu.to_csv(GEN / "paired_vs_uniform.csv", index=False)
    fit_section(f1, pu)
    source_section()
    calibration_section()
    agreement_section()
    st_conf = confidence_section(f1, items)
    floor_section()
    print("[report] wording, formats, rules, MM", flush=True)
    st_word = wording_section()
    st_fmt = format_section()
    st_rule = rule_section()
    st_mm = mm_section()
    st_memo = memo_section()
    refusal_section()
    draws_section(f1, ex)
    similarity_section()
    items_section(f1, items)
    subsets_section()
    print("[report] axes", flush=True)
    panel = build_panel(st_conf, st_word, st_fmt, st_rule, st_mm, st_memo)
    panel.to_csv(GEN / "panel.csv")
    panel_table(panel, meta)
    size_section(panel, meta)
    groups_section(panel, meta, ex)
    metric_corr_section(panel)
    from analysis.descriptive_report_appendix import build as build_appendix
    build_appendix(NAME)
    print("[report] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
