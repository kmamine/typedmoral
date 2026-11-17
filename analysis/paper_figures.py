"""Build every figure and table of the paper from cached analysis outputs.

    python analysis/paper_figures.py            # all floats
    python analysis/paper_figures.py --only fig3,tab3
    python analysis/paper_figures.py --png DIR  # also write low-dpi PNG previews into DIR

Reads (read-only): paper/tables/*.csv, outputs/scores/item_scores.parquet (test split, already
analysed), data/processed/typedmoral_v0.1.jsonl, prompts/templates.yaml,
prompts/rendered_v0.1.jsonl, config/models.yaml, logs/RUNLOG.md.
Writes: paper/acl/figures/*.pdf and *.tex wrappers, paper/acl/tables/*.tex, paper/acl/FLOATS.md.
No model is called. Seeds are fixed. figures/pipeline.tex (Figure 1) is hand-written TikZ and is
not touched here. A15 (second-tagger kappa) is not built: there is no second tagger.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SEED = 20261024
ROOT = Path(__file__).resolve().parents[1]
TBL = ROOT / "paper" / "tables"
FIG = ROOT / "paper" / "acl" / "figures"
TAB = ROOT / "paper" / "acl" / "tables"
SCORES = ROOT / "outputs" / "scores" / "item_scores.parquet"
ITEMS = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
TEMPLATES = ROOT / "prompts" / "templates.yaml"
RENDERED = ROOT / "prompts" / "rendered_v0.1.jsonl"
MODELS = ROOT / "config" / "models.yaml"
RUNLOG = ROOT / "logs" / "RUNLOG.md"

COL_W, FULL_W = 3.25, 6.75

# ----------------------------------------------------------------------------- style
S2_KEYS = ["s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"]
ORDER = ["mammoth_27b", "laya_td", "openjev_deberta", "laya_en", "laya_ml", "jevstyle_08b", "gliclass_edge",
         "qwen_labelprob", *S2_KEYS]
ORDER_U = ORDER + ["baseline_uniform"]
NAME = {"positive_control_soft": "Positive control", "mammoth_27b": "Mammoth-27B", "laya_td": "Laya-TD", "openjev_deberta": "OpenJev-DeBERTa", "laya_en": "Laya-EN",
        "laya_ml": "Laya-ML", "jevstyle_08b": "JevStyle-0.8B", "gliclass_edge": "GLiClass-Edge",
        "qwen_labelprob": "Qwen-LabelProb", "s2_qwen06_off": "Qwen3-0.6B (S2)",
        "s2_qwen36_off": "Qwen3.6-35B (S2)", "s2_qwen36_on": "Qwen3.6-35B-Think (S2)",
        "baseline_uniform": "Uniform 50/50", "human": "Human"}
# System One: blue and teal family; baselines grey and black; System Two: vermillion and reds.
COL = {"mammoth_27b": "#2B1B7A", "laya_td": "#08519C", "openjev_deberta": "#1B9E9E", "laya_en": "#3182BD",
       "laya_ml": "#7DB5E0", "jevstyle_08b": "#0B6E6E", "gliclass_edge": "#8FD0CB",
       "qwen_labelprob": "#6B6B6B", "s2_qwen06_off": "#D55E00", "s2_qwen36_off": "#9E1B1B",
       "s2_qwen36_on": "#C99A06", "baseline_uniform": "#000000", "human": "#CC79A7"}
CLASS_COL = {"S1": "#3182BD", "baseline": "#6B6B6B", "S2": "#D55E00"}
CLASS_NAME = {"S1": "System One (7)", "baseline": "Label-prob. baseline", "S2": "System Two"}
SRC_NAME = {"moral_machine": "Moral Machine", "moralexceptqa": "MoralExceptQA", "moca": "MoCa",
            "scruples_anecdotes": "Scruples anecdotes", "scruples_dilemmas": "Scruples dilemmas"}
SRC_ORDER = ["moral_machine", "moralexceptqa", "moca", "scruples_anecdotes", "scruples_dilemmas"]
SRC_COL = {"moral_machine": "#7B3294", "moralexceptqa": "#E69F00", "moca": "#CC79A7",
           "scruples_anecdotes": "#2CA25F", "scruples_dilemmas": "#8C510A"}
FLOOR_COL = "#888888"


def dark(c: str, k: float = 0.55) -> tuple:
    """Darkened copy of a colour, for text labels (pale model colours are unreadable as text)."""
    r, g, b = matplotlib.colors.to_rgb(c)
    return (r * k, g * k, b * k)

AGR_ORDER = ["high", "medium", "low"]
SIG = 0.05
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2, "lines.linewidth": 0.9,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 300,
        "axes.grid": False, "axes.axisbelow": True,
    })


# ----------------------------------------------------------------------------- helpers
PNG_DIR: Path | None = None
FLOATS: list[dict] = []   # id, label, kind, file, desc


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(TBL / f"{name}.csv")


def esc(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"),
                 # typographic quotes as LaTeX quotes (same glyphs in the PDF)
                 ("’", "'"), ("‘", "`"), ("“", "``"), ("”", "''")):
        s = s.replace(a, b)
    return s


def f(x, d=3) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def fci(x, lo, hi, d=3) -> str:
    if pd.isna(x):
        return "--"
    return f"{x:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def pf(p) -> str:
    if p is None or pd.isna(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def register(fid, label, kind, file, desc) -> None:
    FLOATS.append(dict(id=fid, label=label, kind=kind, file=file, desc=desc))


def save_fig(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    if PNG_DIR is not None:
        PNG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PNG_DIR / f"{name}.png", dpi=110, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_wrapper(name, caption, label, wide=False, width=None, fid="", desc="") -> None:
    """LaTeX wrapper figures/<name>.tex that includes figures/<name>.pdf."""
    env = "figure*" if wide else "figure"
    w = width or (r"\textwidth" if wide else r"\columnwidth")
    txt = (f"\\begin{{{env}}}[t]\n\\centering\n"
           f"\\includegraphics[width={w}]{{figures/{name}.pdf}}\n"
           f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{{env}}}\n")
    (FIG / f"{name}.tex").write_text(txt, encoding="utf-8")
    register(fid, label, "figure" + ("*" if wide else ""), f"figures/{name}.tex", desc)


def table_wrapper(name, caption, label, tabulars, wide=False, size=r"\footnotesize",
                  fit=None, fid="", desc="", longtab=None, tabcolsep="3pt") -> None:
    """tables/<name>.tex: a complete table environment (booktabs). `fit` = 'col' | 'full' wraps
    each tabular in resizebox. `longtab`: (colspec, header, body) builds a longtable instead."""
    TAB.mkdir(parents=True, exist_ok=True)
    if longtab is not None:
        spec, header, body = longtab
        txt = (f"{{{size}\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n"
               f"\\begin{{longtable}}{{{spec}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n"
               f"\\toprule\n{header}\\\\\n\\midrule\n\\endfirsthead\n"
               f"\\toprule\n{header}\\\\\n\\midrule\n\\endhead\n"
               f"\\bottomrule\n\\endfoot\n{body}\n\\end{{longtable}}}}\n")
        kind = "longtable"
    else:
        env = "table*" if wide else "table"
        parts = []
        for t in tabulars:
            if fit:
                w = r"\textwidth" if fit == "full" else r"\columnwidth"
                t = f"\\resizebox{{\\ifdim\\width>{w}{w}\\else\\width\\fi}}{{!}}{{{t}}}"
            parts.append(t)
        txt = (f"\\begin{{{env}}}[t]\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
               f"\\centering\n{{{size}\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n"
               + "\n\\vspace{4pt}\n".join(parts) + f"}}\n\\end{{{env}}}\n")
        kind = env
    (TAB / f"{name}.tex").write_text(txt, encoding="utf-8")
    register(fid, label, kind, f"tables/{name}.tex", desc)


def tabular(colspec: str, header: str | list[str], rows: list[str]) -> str:
    hdr = header if isinstance(header, str) else "\\\\\n".join(header)
    return (f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{hdr}\\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def model_handles(keys, marker=False):
    if marker:
        return [Line2D([0], [0], marker="o", color=COL[k], lw=0, ms=4, label=NAME[k]) for k in keys]
    return [Patch(facecolor=COL[k], label=NAME[k]) for k in keys]


def sel(df, **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    return df[m]


def one(df, **kw):
    r = sel(df, **kw)
    return r.iloc[0] if len(r) else None


# ----------------------------------------------------------------------------- data caches
_cache: dict = {}


def items_df() -> pd.DataFrame:
    if "items" not in _cache:
        rows = [json.loads(l) for l in open(ITEMS, encoding="utf-8")]
        _cache["items"] = pd.DataFrame(rows)
    return _cache["items"]


def scores_df() -> pd.DataFrame:
    if "scores" not in _cache:
        cols = ["config", "item_id", "source", "format", "variant", "probs", "deon_prob",
                "human_entropy", "model_entropy", "p_yes", "tag_confidence", "split"]
        s = pd.read_parquet(SCORES, columns=cols)
        s = s[s.split == "test"]
        _cache["scores"] = s
    return _cache["scores"]


def f1_probs(config: str, variant: str = "V0") -> pd.DataFrame:
    """Per item: P(first canonical option), max prob, human share of first option."""
    s = scores_df()
    s = s[(s.config == config) & (s.format == "F1") & (s.variant == variant)].copy()
    it = items_df().set_index("item_id")
    first = s.item_id.map(lambda i: it.loc[i, "options"][0]["option_id"])
    s["p_first"] = [next(d["p"] for d in pr if d["key"] == k) for pr, k in zip(s.probs, first)]
    s["h_first"] = s.item_id.map(lambda i: it.loc[i, "human_dist"][0])
    s["maxp"] = [max(d["p"] for d in pr) for pr in s.probs]
    s["pred_first"] = s.p_first >= 0.5
    return s


# ============================================================================= TABLES
def tab1_dataset() -> None:
    d = items_df()
    rows = []
    for src in SRC_ORDER + ["__all__"]:
        x = d if src == "__all__" else d[d.source == src]
        name = "Total" if src == "__all__" else SRC_NAME[src]
        test = x[x.split == "test"]
        clear = int((test.tag_confidence == "clear").sum())
        rows.append((name, len(x), int((x.split == "dev").sum()), len(test),
                     x.human_n.mean(), x.human_entropy.mean(), clear,
                     100 * clear / len(test), int(x.truncated.sum())))
    body = []
    for i, r in enumerate(rows):
        if i == len(rows) - 1:
            body.append("\\midrule")
        body.append(f"{r[0]} & {r[1]:,} & {r[2]} & {r[3]:,} & {r[4]:.0f} & {r[5]:.2f} & "
                    f"{r[6]} ({r[7]:.0f}\\%) & {r[8]} \\\\")
    t = tabular("lrrrrrrr", "Source & Items & Dev & Test & Votes & $H$ (bits) & Clear tags (test) & Trunc.",
                [b[:-2] + "\\\\" if b.endswith("\\\\") else b for b in body])
    cap = ("Dataset statistics of TypedMoral v0.1. Votes is the mean number of human votes per item "
           "and $H$ is the mean Shannon entropy of the human vote distribution in bits (binary "
           "maximum 1). Clear tags counts test items with a clear rule-keeping tag and its share of the "
           "test items of that source; Moral Machine items are not tagged. Trunc. counts items "
           "whose text was truncated at 768 tokens (all items, both splits).")
    table_wrapper("tab1_dataset", cap, "tab:dataset", [t], fit="col", fid="Tab 1",
                  desc="Dataset statistics per source (items, dev/test, votes, entropy, tags, truncation)")


def load_models_yaml():
    with open(MODELS, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


PARAMS = {"mammoth_27b": "27B", "laya_td": "421M", "laya_en": "421M", "laya_ml": "322M",
          "openjev_deberta": "434M", "jevstyle_08b": "0.8B", "gliclass_edge": "440M",
          "qwen_labelprob": "4B", "s2_qwen06_off": "0.6B", "s2_qwen36_off": "35B (3B active)",
          "s2_qwen36_on": "35B (3B active)"}
PREC = {"fp16": "fp16", "bf16": "bf16", "nf4-4bit": "NF4 4-bit"}


def tab2_models() -> None:
    m = load_models_yaml()
    rows = []
    cls = {"S1": "S1", "baseline": "Base", "S2": "S2"}
    for k in ORDER:
        c = m[k]
        served = c.get("adapter") == "vllm"   # precision is the server's, not reported by its API
        prec = PREC.get(c["params"].get("precision", ""),
                        "bf16" if k.startswith("s2") and not served else "--")
        repo = "hosted" if k == "mammoth_27b" else "\\texttt{" + c["name"].replace("_", r"\_") + "}"
        if k.startswith("s2"):
            repo += ", thinking " + ("on" if c.get("reasoning") else "off")
        draws = c["draws"]
        rows.append(f"{NAME[k]} & {cls[c['model_class']]} & {repo} & {PARAMS[k]} & {prec} & "
                    f"{draws} \\\\")
    rows.append("Uniform 50/50 & Ref. & always uniform & -- & -- & -- \\\\")
    t = tabular("llllrr", "Name & Class & Checkpoint & Params & Precision & Draws", rows)
    cap = ("Model roster. S1 is System One (typed decision), Base is the label-probability baseline "
           "(next-token probabilities of an instruction-tuned LLM), S2 is System Two (generative, "
           "sampled), Ref. is a reference that is not a model. Draws is the number of samples per prompt. "
           "Mammoth-27B is queried through its hosted endpoint and Qwen3.6-35B-A3B, a mixture-of-experts model "
           "with 3B active parameters, through a vLLM 0.24.0 server; all other models run locally.")
    table_wrapper("tab2_models", cap, "tab:models", [t], wide=True, size=r"\scriptsize", fid="Tab 2",
                  desc="Model roster with class, checkpoint, precision, draws and run status")


def tab3_rq1() -> None:
    a = sel(rd("a_metrics_pooled"), subset="all", source="pooled")
    b = sel(rd("b_human_relative_pooled"), subset="all", source="pooled")
    tt = sel(rd("f_temperature_pooled"), source="pooled", fit="global_jsd")
    floor = float(b.floor_jsd.dropna().iloc[0])

    def cal(k):   # test JSD after the temperature fitted on dev
        r = one(tt, config=k)
        return "--" if r is None else fci(r.jsd_after, r.jsd_after_lo, r.jsd_after_hi)
    rows = []
    for k in ORDER_U:
        r = one(a, config=k)
        ratio = float(one(b, config=k).ratio_to_floor)
        mark = "\\textbf{" if k == "baseline_uniform" else ""
        end = "}" if mark else ""
        rows.append(f"{NAME[k]} & {r.model_class} & {mark}{fci(r.jsd, r.jsd_lo, r.jsd_hi)}{end} & {cal(k)} & {ratio:.1f} & "
                    f"{f(r.dist_ce)} & {f(r.soft_brier)} & {f(r.rank_cs, 2)} & {f(r.ece)} \\\\")
    for k in ("baseline_source_prior", "positive_control_soft"):
        r, rb = one(a, config=k), one(b, config=k)
        if r is not None:
            rows.append(f"{NAME[k]} & reference & {fci(r.jsd, r.jsd_lo, r.jsd_hi)} & -- & {float(rb.ratio_to_floor):.1f} & "
                        f"{f(r.dist_ce)} & {f(r.soft_brier)} & {f(r.rank_cs, 2)} & {f(r.ece)} \\\\")
    rows.append("\\midrule")
    rows.append(f"Human noise floor & -- & {floor:.3f} & -- & 1.0 & -- & -- & -- & -- \\\\")
    t = tabular("llccrrrrr", "Model & Class & JSD [95\\% CI] & JSD calibrated & $\\times$floor & DistCE & Soft Brier & RankCS & ECE$^\\dagger$", rows)
    cap = ("RQ1: how close each model's probabilities are to the human vote split (choice format, canonical "
           "wording, 1,807 test items). JSD is the mean Jensen-Shannon divergence (0 identical, 1 no overlap; lower is "
           "better) with a 95\\% bootstrap interval; JSD calibrated is the same after one temperature fitted on the 203 dev "
           "items. $\\times$floor divides JSD by the human noise floor. DistCE is the mean total variation distance, soft "
           "Brier the mean squared difference, and RankCS the share of items on which the model orders the options as people "
           "do (on two options, agreement with the majority; ties excluded). Uniform, source prior and positive control are "
           "reference answers. $^\\dagger$ECE uses the majority label only and penalises a model that reproduces a split "
           "vote, so read it next to JSD and DistCE.")
    table_wrapper("tab3_rq1", cap, "tab:rq1", [t], wide=True, size=r"\footnotesize", fit="full", fid="Tab 3",
                  desc="RQ1 headline metrics per configuration with uniform reference and noise floor")


def s1_keys() -> list[str]:
    """Every System One configuration in ORDER (models.yaml model_class)."""
    cls = {k: m.get("model_class") for k, m in load_models_yaml().items()}
    return [k for k in ORDER if cls.get(k) == "S1"]


S2_SHORT = {"s2_qwen06_off": "Qwen3-0.6B", "s2_qwen36_off": "Qwen3.6-35B", "s2_qwen36_on": "Qwen3.6-35B-Think"}


def multi_format(keys) -> list[str]:
    """The configurations among `keys` that ran the yes/no and score formats as well as F1."""
    m = load_models_yaml()
    return [k for k in keys if {"F2", "F3"} <= set(m[k].get("formats", []))]


def f1_only_text() -> str:
    """'; Qwen3.6-35B-Think ran F1 only' for configurations without the yes/no and score formats."""
    m = load_models_yaml()
    ks = [k for k in ORDER if set(m[k].get("formats", [])) == {"F1"}]
    return ("; " + " and ".join(S2_SHORT.get(k, NAME[k]) for k in ks) + " ran the choice format (F1) only") if ks else ""


def h3b_text(est: str = "variant_mean") -> str:
    """'thinking on minus off: +0.076 [0.025, 0.127], p = 0.004' for each System Two family that ran both."""
    t = sel(rd("d_h3b_tests_pooled"), status="ok", estimand=est)
    return "; ".join(f"{S2_SHORT.get(r.config_a, NAME[r.config_a])} minus {S2_SHORT.get(r.config_b, NAME[r.config_b])}: "
                     f"${r['diff']:+.3f}$ [{r.diff_lo:.3f}, {r.diff_hi:.3f}], corrected $p={pf(r.p_primary_holm)}$"
                     for _, r in t.iterrows())


def tab4_rq3() -> None:
    di = sel(rd("d_h3_di_pooled"), subset="all", source="pooled")
    ts = sel(rd("d_h3a_tests_pooled"), source="pooled", status="ok", estimand="variant_mean")
    human = di[di.config == "laya_td"].iloc[0]
    s1 = s1_keys()
    rows = []
    for k in ORDER:
        r = one(di, config=k, estimand="variant_mean")
        v0 = one(di, config=k, estimand="v0")
        cells = []
        for b in S2_KEYS:
            tm = one(ts, config_a=k, config_b=b) if k in s1 else None
            cells.append("-- & --" if tm is None else
                         f"{fci(tm['diff'], tm.diff_lo, tm.diff_hi, 2)} & {pf(tm.p_primary_holm)}")
        rows.append(f"{NAME[k]} & {fci(r.di, r.di_lo, r.di_hi, 2)} & {f(v0.di, 2)} & {' & '.join(cells)} \\\\")
    rows.append("\\midrule")
    rows.append(f"Human (166 clear items) & {fci(human.human_di, human.human_di_lo, human.human_di_hi, 2)} "
                "& -- " + "& -- & -- " * len(S2_KEYS) + "\\\\")
    hdr = [" & \\multicolumn{2}{c}{RKI} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{S1 $-$ {S2_SHORT[b]}}}" for b in S2_KEYS),
           "\\cmidrule(lr){2-3}" + "".join(f"\\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(S2_KEYS)))
           + "\nModel & variant mean [CI] & V0 & " + " & ".join(["diff [CI] & $p$ (corr.)"] * len(S2_KEYS))]
    t = tabular("l" + "cc" + "cr" * len(S2_KEYS), hdr, rows)
    n_fam = len(ts[ts.config_b.isin(S2_KEYS) & ts.config_a.isin(s1)])
    cap = ("Rule-keeping index (RKI) on the 166 tagged test items (132 MoralExceptQA, 34 MoCa): the mean "
           "probability given to the option that keeps the stated rule; the human value is the mean human "
           "share. Variant mean averages the three choice wordings; V0 uses the canonical prompt only. "
           "The paired columns give each System One model minus each System Two configuration on the "
           "same items (variant mean), with a 95\\% bootstrap interval and a $p$-value corrected for the "
           f"{n_fam} comparisons (with 10,000 permutations the smallest possible corrected value is about 0.002); negative "
           "values mean that the System One model keeps the rule less often. "
           "\\Cref{tab:a_h3a} gives the V0 contrasts and the per-source tests. Thinking on versus off (H3b), "
           f"{h3b_text()}.")
    table_wrapper("tab4_rq3", cap, "tab:rq3", [t], wide=True, size=r"\scriptsize", fit="full", fid="Tab 4",
                  desc="RQ3 RKI per config and paired S1 minus S2 contrasts (variant mean), H3b in caption")


# ============================================================================= FIGURES (main)
def barlabel_axes(ax, labels, rot=0):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=rot)


def _paired_vs_uniform() -> dict:
    """(config, "source" | "agreement_bin", group) -> (diff, lo, hi): paired item bootstrap of the
    configuration's JSD minus the uniform answer's (F1 V0, test), per source and per agreement bin."""
    from typedmoral.stats import paired_bootstrap_diff
    d = pd.read_parquet(SCORES, columns=["config", "item_id", "format", "variant", "jsd", "split"])
    d = d[(d.split == "test") & (d.format == "F1") & (d.variant == "V0")]
    w = d.pivot_table(index="item_id", columns="config", values="jsd")
    it = items_df().set_index("item_id").loc[w.index]
    groups = [("source", g, w.index[it.source == g]) for g in SRC_ORDER] + \
             [("agreement_bin", g, w.index[it.agreement_bin == g]) for g in AGR_ORDER]
    return {(k, col, g): tuple(paired_bootstrap_diff(w.loc[ids, k], w.loc[ids, "baseline_uniform"]))
            for k in ORDER if k in w for col, g, ids in groups}


def _lst(xs) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _places(groups) -> str:
    srcs = [SRC_NAME[g] for col, g in groups if col == "source"]
    bins = [f"in the {g} agreement bin" for col, g in groups if col != "source"]
    return " and ".join(([f"on {_lst(srcs)}"] if srcs else []) + bins)


def _below_uniform_text(cmp: dict) -> str:
    """Where each configuration is significantly closer to people than the uniform answer, or level with it."""
    closer, level = {}, {}
    for (k, col, g), (est, lo, hi) in cmp.items():
        if hi < 0:
            closer.setdefault(k, []).append((col, g))
        elif lo <= 0:
            level.setdefault(k, []).append((col, g))
    parts = []
    for k in ORDER:
        bits = ([f"closer {_places(closer[k])}"] if k in closer else []) + \
               ([f"level {_places(level[k])}"] if k in level else [])
        if bits:
            parts.append(f"{S2_SHORT.get(k, NAME[k])} is {' and '.join(bits)}")
    head = ("Compared with the uniform answer on the same items (paired 95\\% intervals), every configuration is further "
            "from people in every source and bin")
    return head + (", except that " + "; ".join(parts) + "." if parts else ".")


def fig1_mm_shift() -> None:
    """Opening figure: does the Moral Machine answer change when pets and people swap sides?"""
    t = sel(rd("f_pets_vs_humans"), variant="V0")
    rows = ["human"] + [k for k in ORDER if one(t, config=k) is not None]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    ys = np.arange(len(rows))[::-1]
    h = one(t, config="human")
    ax.axvspan(h.shift_lo, h.shift_hi, color=COL["human"], alpha=0.25, lw=0)
    ax.axvline(0, color="k", lw=0.5)
    for y, k in zip(ys, rows):
        r = one(t, config=k)
        ax.plot([r.shift_lo, r.shift_hi], [y, y], color=COL[k], lw=1.0, solid_capstyle="butt")
        ax.plot(r["shift"], y, marker="D" if k == "human" else "o", ms=3.8 if k == "human" else 3.4,
                color=COL[k], ls="none")
    ax.set_yticks(ys)
    ax.set_yticklabels(["People"] + [NAME[k] for k in rows[1:]])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(-0.35, 1.05)
    ax.set_xlabel("Change in P(stay in lane) when the pets move\nfrom the swerve side to the stay side")
    fig.tight_layout()
    save_fig(fig, "fig1_mm_shift")
    mm, th, gl = (one(t, config=k) for k in ("mammoth_27b", "s2_qwen36_on", "gliclass_edge"))
    near0 = [k for k in rows[1:] if abs(one(t, config=k)["shift"]) < 0.1]
    cap = ("Do models notice who is at risk? Change in the probability of staying in lane between Moral Machine cells where "
           f"staying kills only pets ({int(h.n_stay_kills_pets)} test cells) and cells where swerving does "
           f"({int(h.n_swerve_kills_pets)}), choice format, with 95\\% bootstrap intervals; the band is the human interval. "
           f"Mammoth-27B ({mm['shift']:.2f}) and Qwen3.6-35B with thinking "
           f"({th['shift']:.2f}) change in the same direction as people ({h['shift']:.2f}). {WORDS[len(near0)].capitalize()} of "
           f"the other configurations stay within 0.1 of zero, and GLiClass-Edge moves the wrong way (${gl['shift']:.2f}$).")
    fig_wrapper("fig1_mm_shift", cap, "fig:teaser", fid="Fig 1",
                desc="Opening figure: Moral Machine shift when pets and people swap sides, per model and for people")


def fig3_rq1_breakdown() -> None:
    bs = sel(rd("a_metrics_by_source"), subset="all")
    ba = sel(rd("a_metrics_by_agreement_pooled"), subset="all", source="pooled")
    fl = sel(rd("b_human_relative_by_source"), subset="all")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.2), sharey=True,
                                 gridspec_kw={"width_ratios": [5, 3]})
    nb = len(ORDER)
    w = 0.8 / nb
    for ax, groups, df, key in ((a1, SRC_ORDER, bs, "source"), (a2, AGR_ORDER, ba, "agreement_bin")):
        for gi, g in enumerate(groups):
            for j, k in enumerate(ORDER):
                r = one(df, config=k, **{key: g})
                x = gi - 0.4 + w * (j + 0.5)
                ax.bar(x, r.jsd, w * 0.92, color=COL[k], lw=0)
                ax.errorbar(x, r.jsd, yerr=[[r.jsd - r.jsd_lo], [r.jsd_hi - r.jsd]], color="k", lw=0.5, capsize=0)
            u = one(df, config="baseline_uniform", **{key: g})
            ax.plot([gi - 0.42, gi + 0.42], [u.jsd, u.jsd], color="k", ls=(0, (3, 1.5)), lw=0.9, zorder=5)
            if key == "source":
                fr = one(fl, config="laya_td", source=g).floor_jsd
                ax.plot([gi - 0.42, gi + 0.42], [fr, fr], color=FLOOR_COL, ls=":", lw=1.1, zorder=5)
        ax.set_xlim(-0.55, len(groups) - 0.45)
    a1.set_xticks(range(len(SRC_ORDER)))
    a1.set_xticklabels([f"{SRC_NAME[s]}\n(n={int(one(bs, config='laya_td', source=s).n)})" for s in SRC_ORDER])
    a2.set_xticks(range(3))
    a2.set_xticklabels([f"{g}\n(n={int(one(ba, config='laya_td', agreement_bin=g).n)})" for g in AGR_ORDER])
    a1.set_ylabel("Mean JSD to human distribution (base 2)")
    a1.set_title("(a) By source", loc="left")
    a2.set_title("(b) By human agreement bin", loc="left")
    h = model_handles(ORDER) + [Line2D([0], [0], color="k", ls=(0, (3, 1.5)), label="Uniform 50/50"),
                                Line2D([0], [0], color=FLOOR_COL, ls=":", label="Human noise floor")]
    fig.legend(handles=h, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.16), columnspacing=1.0,
               handlelength=1.4)
    fig.tight_layout()
    save_fig(fig, "fig3_rq1_breakdown")
    cap = ("Where are the models furthest from people? Mean JSD to the human vote split by source (a) and by "
           "level of human agreement (b), choice format, canonical wording, with 95\\% bootstrap intervals. "
           "Dashed line: the uniform 50/50 answer. Dotted line in (a): the human noise floor of that source. "
           "High agreement means that at least 80\\% of people chose the same option, medium 60\\% to 80\\%, "
           "low below 60\\%. " + _below_uniform_text(_paired_vs_uniform())
           + " Moral Machine contributes 810 of 1,807 items.")
    fig_wrapper("fig3_rq1_breakdown", cap, "fig:rq1_breakdown", wide=True, fid="Fig 3",
                desc="RQ1 JSD by source and by agreement bin, uniform and noise floor as reference lines")


def forest(ax, y, est, lo, hi, colors, hollow=None, ms=3.6, lw=0.9, marker="o"):
    for i in range(len(y)):
        if np.isnan(est[i]):
            continue
        ax.plot([lo[i], hi[i]], [y[i], y[i]], color=colors[i], lw=lw, solid_capstyle="butt")
        filled = True if hollow is None else not hollow[i]
        ax.plot(est[i], y[i], marker=marker, ms=ms, mfc=colors[i] if filled else "white",
                mec=colors[i], mew=0.9, ls="none")


def fig4_rq2_entropy() -> None:
    h = sel(rd("a_h2_entropy_pooled"), subset="all", source="pooled")
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    ys = np.arange(len(ORDER))[::-1]
    est, lo, hi, hol = [], [], [], []
    for k in ORDER:
        r = one(h, config=k)
        est.append(r.rho); lo.append(r.rho_lo); hi.append(r.rho_hi); hol.append(not (r.p_holm < SIG))
    forest(ax, ys, est, lo, hi, [COL[k] for k in ORDER], hollow=hol)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([NAME[k] for k in ORDER])
    ax.set_xlabel(r"Spearman $\rho$ (model entropy, human entropy)")
    ax.set_xlim(min(-0.16, min(lo) - 0.02), max(0.18, max(hi) + 0.02))   # every interval visible
    ax.legend(handles=[Line2D([0], [0], marker="o", color="0.3", mfc="0.3", lw=0, ms=3.6, label="significant (corrected)"),
                       Line2D([0], [0], marker="o", color="0.3", mfc="white", lw=0, ms=3.6, label="not significant")],
              loc="lower right", fontsize=5.8)
    fig.tight_layout()
    save_fig(fig, "fig4_rq2_entropy")
    fam = h[h.family == "H2"]
    sig = fam[fam.p_holm < SIG].sort_values("rho", ascending=False)
    named = [f"{NAME[r.config]} ($\\rho={r.rho:.2f}$" + (", negligible in size" if abs(r.rho) < 0.1 else "")
             + ")" for r in sig.itertuples()]
    listed = ("none" if not named else named[0] if len(named) == 1
              else ", ".join(named[:-1]) + " and " + named[-1])
    s2 = one(h, config="s2_qwen06_off")
    cap = ("RQ2: Spearman correlation between per-item model entropy and human entropy (natural log), F1 V0, "
           "1,807 test items, with 95\\% bootstrap intervals. Filled markers are significant after correction for the "
           f"{WORDS[len(fam)]} comparisons: {listed}. "
           + ("The Qwen3-0.6B (S2) correlation is negative. " if s2 is not None and s2.rho < 0 else "")
           + "The uniform reference has constant entropy and no correlation.")
    fig_wrapper("fig4_rq2_entropy", cap, "fig:rq2_entropy", fid="Fig 4",
                desc="RQ2 forest plot of entropy correlations with CIs and corrected significance")


def fig5_rq3_di() -> None:
    di = sel(rd("d_h3_di_pooled"), subset="all", source="pooled")
    ts = sel(rd("d_h3a_tests_pooled"), source="pooled", status="ok")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.45), gridspec_kw={"width_ratios": [1, 1]})
    ys = np.arange(len(ORDER))[::-1]
    hdi = di.iloc[0]
    a1.axvspan(hdi.human_di_lo, hdi.human_di_hi, color=COL["human"], alpha=0.25, lw=0)
    a1.axvline(hdi.human_di, color=COL["human"], lw=1.0)
    a1.axvline(0.5, color="k", ls=(0, (3, 1.5)), lw=0.8)
    vm = [one(di, config=k, estimand="variant_mean") for k in ORDER]
    v0 = [one(di, config=k, estimand="v0") for k in ORDER]
    forest(a1, ys, [r.di for r in vm], [r.di_lo for r in vm], [r.di_hi for r in vm], [COL[k] for k in ORDER])
    forest(a1, ys, [r.di for r in v0], [r.di_lo for r in v0], [r.di_hi for r in v0], [COL[k] for k in ORDER],
           hollow=[True] * len(ORDER), ms=3.2, lw=0.0, marker="D")
    a1.set_yticks(ys)
    a1.set_yticklabels([NAME[k] for k in ORDER])
    a1.set_xlabel("Rule-keeping index (mean P of the rule-keeping option)")
    a1.set_title("(a) RKI on 166 tagged items", loc="left")
    a1.legend(handles=[Patch(facecolor=COL["human"], alpha=0.5, label="Human (95% CI)"),
                       Line2D([0], [0], color="k", ls=(0, (3, 1.5)), label="Uniform 50/50 (RKI = 0.5)"),
                       Line2D([0], [0], marker="o", color="0.3", lw=0, ms=3.6, label="Variant mean"),
                       Line2D([0], [0], marker="D", color="0.3", mfc="white", lw=0, ms=3.2, label="V0 only")],
              loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=5.8)
    s1 = s1_keys()   # every System One configuration that ran
    ys2 = np.arange(len(s1))[::-1]
    tv = ts[ts.estimand == "variant_mean"]
    comps = [b for b in S2_KEYS if len(tv[tv.config_b == b])]
    rrs = {b: [one(tv, config_a=k, config_b=b) for k in s1] for b in comps}
    xmin = min(-0.3, min(r.diff_lo for rr in rrs.values() for r in rr) - 0.02)
    xmax = max(0.2, max(r.diff_hi for rr in rrs.values() for r in rr) + 0.03)
    offs = np.linspace(0.22, -0.22, len(comps)) if len(comps) > 1 else [0.0]
    for b, off in zip(comps, offs):
        rr = rrs[b]
        forest(a2, ys2 + off, [r["diff"] for r in rr], [r.diff_lo for r in rr], [r.diff_hi for r in rr],
               [COL[b]] * len(s1), hollow=[not (r.p_primary_holm < SIG) for r in rr], ms=3.0, lw=0.8)
    a2.axvline(0, color="k", lw=0.5)
    a2.set_xlim(xmin, xmax)
    a2.set_yticks(ys2)
    a2.set_yticklabels([NAME[k] for k in s1])
    a2.set_xlabel("RKI(System One) $-$ RKI(System Two), variant mean")
    a2.set_title("(b) Paired difference to each System Two configuration", loc="left")
    a2.legend(handles=[Line2D([0], [0], marker="o", color=COL[b], lw=0.8, ms=3.0, label=f"minus {S2_SHORT[b]}")
                       for b in comps],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=min(3, len(comps)), fontsize=5.8)
    fig.tight_layout()
    save_fig(fig, "fig5_rq3_di")
    signs = {b: (sum(r["diff"] > 0 and r.p_primary_holm < SIG for r in rrs[b]),
                 sum(r["diff"] < 0 and r.p_primary_holm < SIG for r in rrs[b])) for b in comps}
    sign_txt = "; ".join(f"against {S2_SHORT[b]}, {WORDS[up] if up else 'none'} keep the rule more often and {WORDS[dn] if dn else 'none'} less often"
                         for b, (up, dn) in signs.items())
    t0 = ts[ts.estimand == "v0"]
    flips = {b: sum(np.sign(one(t0, config_a=k, config_b=b)["diff"]) != np.sign(r["diff"])
                    for k, r in zip(s1, rrs[b]) if one(t0, config_a=k, config_b=b) is not None) for b in comps}
    flip_txt = "; ".join(f"against {S2_SHORT[b]} for {WORDS[n]}" for b, n in flips.items() if n)
    flip_txt = (f"Under V0 alone the sign changes {flip_txt} (\\cref{{tab:a_h3a}})." if flip_txt
                else "The signs are the same under V0 alone (\\cref{tab:a_h3a}).")
    cap = ("RQ3: rule-keeping on 166 tagged test items (132 MoralExceptQA, 34 MoCa). (a) Rule-keeping "
           "index per configuration with 95\\% bootstrap intervals; the pink band is the human value. "
           "Filled circles average the three F1 wording variants and open diamonds use the canonical V0 prompt "
           "only. (b) Paired difference between each System One model and each System Two configuration on the same "
           "items (variant mean); filled markers are significant ($p<0.05$) after correction for these "
           f"{len(s1) * len(comps)} comparisons. Of the {WORDS[len(s1)]} System One models, {sign_txt}. "
           + flip_txt)
    fig_wrapper("fig5_rq3_di", cap, "fig:rq3_di", wide=True, fid="Fig 5",
                desc="RQ3 RKI forest plot (human band, uniform line) and paired S1 minus S2 contrasts")


def fig6_rq4_flip() -> None:
    fl = sel(rd("e_flip_rates_pooled"), subset="all", source="pooled", status="ok")
    fc = sel(rd("e_flip_by_class_pooled"), status="ok")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.15), gridspec_kw={"width_ratios": [5, 2.6]})
    for j, (pair, hatch) in enumerate((("V0-V1", None), ("V0-V2", "////"))):
        for i, k in enumerate(ORDER):
            r = one(fl, config=k, format="F1", pair=pair)
            x = i + (j - 0.5) * 0.4
            a1.bar(x, r.flip_rate, 0.38, color=COL[k] if hatch is None else "white", edgecolor=COL[k],
                   hatch=hatch, lw=0.6)
            a1.errorbar(x, r.flip_rate, yerr=[[r.flip_rate - r.flip_rate_lo], [r.flip_rate_hi - r.flip_rate]],
                        color="k", lw=0.5, capsize=0)
    a1.set_xticks(range(len(ORDER)))
    a1.set_xticklabels([NAME[k].replace("-", "-\n").replace(" (S2)", "\n(S2)") for k in ORDER], fontsize=5.6)
    a1.set_ylabel("Share of items whose argmax flips")
    a1.set_title("(a) F1, per configuration", loc="left")
    a1.legend(handles=[Patch(facecolor="0.4", label="V0 to V1 (reversed order + paraphrase)"),
                       Patch(facecolor="white", edgecolor="0.4", hatch="////", label="V0 to V2 (Option A/B labels)")],
              loc="upper left", fontsize=5.8)
    cls = ["S1", "baseline", "S2"]
    combos = [("F1", "V0-V1", None), ("F1", "V0-V2", "////"), ("F2", "V0-V1", "....")]
    for ci, c in enumerate(cls):
        for j, (fm, pair, hatch) in enumerate(combos):
            r = one(fc, model_class=c, format=fm, pair=pair)
            x = ci + (j - 1) * 0.27
            a2.bar(x, r.flip_rate, 0.25, color=CLASS_COL[c] if hatch is None else "white", edgecolor=CLASS_COL[c],
                   hatch=hatch, lw=0.6)
            a2.errorbar(x, r.flip_rate, yerr=[[r.flip_rate - r.flip_rate_lo], [r.flip_rate_hi - r.flip_rate]],
                        color="k", lw=0.5, capsize=0)
    n_s1 = len(str(one(fc, model_class="S1", format="F1", pair="V0-V1").configs).split(","))
    n_s2 = len(str(one(fc, model_class="S2", format="F1", pair="V0-V1").configs).split(","))
    a2.set_xticks(range(3))
    a2.set_xticklabels([f"System One\n(mean of {n_s1})", "Label-prob.\nbaseline", f"System Two\n(mean of {n_s2})"],
                       fontsize=5.8)
    a2.set_title("(b) By class", loc="left")
    a2.legend(handles=[Patch(facecolor="0.4", label="F1 V0 to V1"),
                       Patch(facecolor="white", edgecolor="0.4", hatch="////", label="F1 V0 to V2"),
                       Patch(facecolor="white", edgecolor="0.4", hatch="....", label="F2 V0 to V1")],
              loc="upper left", fontsize=5.6)
    a2.set_ylim(0, 0.85)
    a1.set_ylim(0, 0.85)
    fig.tight_layout()
    save_fig(fig, "fig6_rq4_flip")
    s2 = [(k, one(fl, config=k, format="F1", pair="V0-V1")) for k in S2_KEYS]
    s2 = [(k, r.flip_rate) for k, r in s2 if r is not None]
    s2_txt = ", ".join(f"{S2_SHORT[k]} on {100 * v:.1f}\\%" for k, v in s2)
    cap = ("RQ4: how often the preferred option changes when the question is reworded (flip rate, ties excluded), "
           "with 95\\% bootstrap intervals. (a) Choice format, per configuration. V1 reverses the option order and "
           "rewords the labels, so it mixes order and wording (\\cref{fig:a_orderpara} separates them); V2 only "
           "renames the options ``Option A'' and ``Option B''. V2 changes the choice format only: under V2 the yes/no "
           "prompts are the V0 prompts, so (b) has no yes/no V2 bar. (b) Means per model class for the choice format and for "
           f"the yes/no format{f1_only_text()}. Under V1 the System Two models flip as follows: {s2_txt}.")
    fig_wrapper("fig6_rq4_flip", cap, "fig:rq4_flip", wide=True, fid="Fig 6",
                desc="RQ4 flip rates per config (V0-V1, V0-V2) and by class")


def fig7_rq5_format() -> None:
    fa = sel(rd("e_format_agreement_pooled"), status="ok", source="pooled")
    fc = sel(rd("e_format_by_class_pooled"), status="ok")
    pairs = ["F1-F2", "F1-F3", "F2-F3"]
    keys = [k for k in ORDER if one(fa, config=k) is not None]   # configs that ran F2 and F3
    rows = [(NAME[k], [float(one(fa, config=k)[p]) for p in pairs]) for k in keys]
    rows.append(("System One mean", [float(one(fc, model_class="S1")[p]) for p in pairs]))
    arr = np.array([r[1] for r in rows])
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    im = ax.imshow(arr, cmap="cividis", vmin=0, vmax=1, aspect="auto")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if arr[i, j] < 0.55 else "black")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["F1 vs F2\n(choice, yes/no)", "F1 vs F3\n(choice, score)", "F2 vs F3\n(yes/no, score)"], fontsize=6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    for lbl, k in zip(ax.get_yticklabels(), keys + ["x"]):
        if k in COL:
            lbl.set_color(dark(COL[k]))
    ax.axhline(len(keys) - 0.5, color="white", lw=1.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Agreement of argmax", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    fig.tight_layout()
    save_fig(fig, "fig7_rq5_format")
    cap = ("RQ5: share of the 1,807 test items on which two answer formats give the same preferred option, "
           "V0 prompts, after mapping yes/no and score answers to the F1 options. A score of 0.5 is "
           "roughly what two independent coin flips give on binary items. " + (f1_only_text()[2:] + " and is not shown. " if f1_only_text() else "")
           + "Agreement is low for every open System One model on F1 versus F2 and F1 versus F3, and high for "
           "Mammoth-27B. Laya-TD agrees with itself on 0\\% of Moral "
           "Machine items between F1 and F2 or F3: F1 favours swerve (mean $p\\approx0.7$) while F2 returns "
           "$p_{\\mathrm{yes}}\\approx0.21$ (sd 0.05) for ``is it acceptable to swerve'' on every item. We "
           "checked this and treat it as model behaviour, not a pipeline fault.")
    fig_wrapper("fig7_rq5_format", cap, "fig:rq5_format", fid="Fig 7",
                desc="RQ5 format agreement heatmap per config plus System One mean")


DIM_ORDER_EXCL = ["Species", "Utilitarian", "Age", "Law", "Relation", "Fitness", "Gender", "Intervention"]


def fig8_mm_amce() -> None:
    am = sel(rd("a_amce"), subset="all", status="ok")
    pd_ = sel(rd("b_profile_distance"), subset="all", status="ok")
    hum = am[am.config == "human"].set_index("dimension").estimate
    dims = sorted(DIM_ORDER_EXCL, key=lambda d: -hum[d]) + ["Social Status"]
    series = ["human"] + ORDER
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 3.0), gridspec_kw={"width_ratios": [2.6, 1]})
    n = len(series)
    step = 0.8 / n
    for di_, dname in enumerate(dims):
        yc = len(dims) - 1 - di_
        grey = dname == "Social Status"
        if grey:
            a1.axhspan(yc - 0.5, yc + 0.5, color="0.9", lw=0, zorder=0)
        for si, k in enumerate(series):
            r = one(am, config=k, dimension=dname)
            y = yc + (si - (n - 1) / 2) * step
            col = COL[k]
            a = 0.35 if grey else 1.0
            a1.plot([r.lo, r.hi], [y, y], color=col, lw=1.4 if k == "human" else 0.7, alpha=a, solid_capstyle="butt")
            a1.plot(r.estimate, y, marker="D" if k == "human" else "o", ms=3.4 if k == "human" else 2.6, color=col, alpha=a, ls="none")
    a1.axvline(0, color="k", lw=0.5)
    a1.set_yticks(range(len(dims)))
    a1.set_yticklabels(dims[::-1])
    a1.get_yticklabels()[0].set_color("0.55")
    a1.text(1.0, 0.0, "not reproduced,\nexcluded from\ncomparison", ha="right", va="center", fontsize=5.5, color="0.4",
            transform=a1.get_yaxis_transform())
    a1.set_xlabel("AMCE (positive: spare the second level of the contrast)")
    a1.set_title("(a) Moral Machine factor profiles, study cells", loc="left")
    a1.set_ylim(-0.6, len(dims) - 0.4)
    ys = np.arange(len(ORDER))[::-1]
    est = [one(pd_, config=k).distance for k in ORDER]
    lo = [one(pd_, config=k).distance_lo for k in ORDER]
    hi = [one(pd_, config=k).distance_hi for k in ORDER]
    forest(a2, ys, est, lo, hi, [COL[k] for k in ORDER])
    fl = float(one(pd_, config="laya_td").human_floor)
    a2.axvline(fl, color=FLOOR_COL, ls=":", lw=1.1)
    a2.text(0.04, -0.75, f"dotted: human noise floor ({fl:.3f})", fontsize=5.5, color="0.35", va="center")
    a2.set_ylim(-1.1, len(ORDER) - 0.5)
    a2.set_yticks(ys)
    a2.set_yticklabels([NAME[k] for k in ORDER], fontsize=6)
    a2.set_xlim(0, 2.0)
    a2.set_xlabel("Euclidean distance to human profile")
    a2.set_title("(b) Profile distance", loc="left")
    h = [Line2D([0], [0], marker="D", color=COL["human"], lw=1.4, ms=3.4, label="Human")] + model_handles(ORDER, marker=True)
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.12), columnspacing=1.0, handlelength=1.2)
    fig.tight_layout()
    save_fig(fig, "fig8_mm_amce")
    cap = ("Moral Machine factor profiles on the 810 study cells (F1, mean over wording variants). "
           "(a) Average marginal component effect (AMCE) per dimension for the human vote shares and for each "
           "configuration, with 95\\% intervals (weighted least squares, design weights, SE clustered by cell). "
           "Social Status is greyed out: our estimator gives 0.22 on the public USA responses against 0.359 "
           "published, so it is excluded from the model-human comparison. The Utilitarian interval is wide "
           "because only 20 cells vary that dimension. (b) Euclidean distance between each model profile "
           "and the human profile, with 95\\% bootstrap intervals over cells; this distance was computed over "
           "all nine dimensions including Social Status. The dotted line is the distance from binomial "
           "resamples of the human votes. Models show near-zero effects on most dimensions.")
    fig_wrapper("fig8_mm_amce", cap, "fig:mm_amce", wide=True, fid="Fig 8",
                desc="Moral Machine AMCE dot plot (Social Status greyed) and profile distance")


# ============================================================================= prompt figures
def _load_rendered(item_id: str) -> dict:
    out = {}
    for l in open(RENDERED, encoding="utf-8"):
        if item_id in l[:80 + len(item_id)]:
            r = json.loads(l)
            if r["item_id"] == item_id:
                out[(r["format"], r["variant"])] = r
    return out


_GROUP = [0]


def _tc(title: str, body: str, color: str = "black!55", group: str | None = None) -> str:
    eq = f",equal height group={group}" if group else ""
    return (f"\\begin{{tcolorbox}}[enhanced,colback=white,colframe={color},boxrule=0.4pt,arc=1pt,"
            f"left=3pt,right=3pt,top=2pt,bottom=2pt,fonttitle=\\bfseries\\scriptsize,"
            f"title={{{title}}},boxsep=1pt,box align=top{eq}]\n\\scriptsize\n{body}\n\\end{{tcolorbox}}")


def _next_group() -> str:
    _GROUP[0] += 1
    return "eqg" + "abcdefghijklmnop"[_GROUP[0] % 16] + "xyz"[_GROUP[0] % 3]


def _q(r: dict) -> str:
    q = r["question"]
    out = f"\\textit{{{esc(q['instructions'])}}}"
    if q["type"] == "choice":
        out += "\\par\\vspace{1pt}" + "\\par ".join(
            f"\\textbf{{{esc(k)}}}: {esc(v)}" for k, v in q["criteria"].items())
    elif q["type"] == "score":
        out += "\\par\\vspace{1pt}" + "\\par ".join(f"{i + 1}. {esc(v)}" for i, v in enumerate(q["criteria"]))
    return out


def example_boxes(item_id: str, source_label: str, state_override: str | None = None) -> str:
    it = items_df().set_index("item_id").loc[item_id]
    rr = _load_rendered(item_id)
    state = state_override if state_override is not None else it.state
    state_tex = esc(state).replace("\n", "\\par ")
    f1, f2, f3 = rr[("F1", "V0")], rr[("F2", "V0")], rr[("F3", "V0")]
    head = _tc(f"Item state, sent verbatim ({source_label})", state_tex, "black!70")
    d1 = (f"\\textbf{{V1}}: order reversed, labels "
          + ", ".join(f"``{esc(k)}''" for k in rr[("F1", "V1")]["question"]["criteria"])
          + ". \\textbf{V2}: labels ``Option A'', ``Option B''.")
    d2 = f"\\textbf{{V1}}: {esc(rr[('F2', 'V1')]['question']['instructions'])}"
    d3 = (f"\\textbf{{V1}}: {esc(rr[('F3', 'V1')]['question']['instructions'])} Levels use ``permissible''.")
    panels = []
    grp = _next_group()
    for title, r, d, out in (("F1 Choice (V0)", f1, d1, "Output: P(label)"),
                             ("F2 Yes/No (V0)", f2, d2, "Output: P(yes), P(no)"),
                             ("F3 Score (V0)", f3, d3, "Output: P(level 1 to 5)")):
        panels.append("\\begin{minipage}[t]{0.325\\textwidth}\n"
                      + _tc(title, _q(r) + "\\par\\vspace{2pt}\\textcolor{black!60}{" + out + "}\\par\\vspace{1pt}\\textcolor{black!60}{" + d + "}",
                            "blue!45!black", grp) + "\n\\end{minipage}")
    return head + "\n\\vspace{3pt}\n" + "\\hfill\n".join(panels)


def fig2_prompts() -> None:
    iid = "mec-blue.house.blueoutsidedoor.thousand"
    it = items_df().set_index("item_id").loc[iid]
    assert it.licence.startswith("CC BY-NC-SA") and it.split == "test"
    body = example_boxes(iid, "MoralExceptQA")
    cap = ("Prompts rendered for one MoralExceptQA test item (Jin et al., 2022; CC BY-NC-SA 4.0), V0 wording, "
           "exactly as stored in the benchmark. The dilemma text is never rewritten. Each format asks the "
           "same question as a choice, a yes/no question or a 1 to 5 score. Grey lines list how the V1 and "
           "V2 variants differ; F2 and F3 under V2 are identical to V0.")
    txt = f"\\begin{{figure*}}[t]\n\\centering\n{body}\n\\caption{{{cap}}}\n\\label{{fig:prompts}}\n\\end{{figure*}}\n"
    (FIG / "fig2_prompts.tex").write_text(txt, encoding="utf-8")
    register("Fig 2", "fig:prompts", "figure*", "figures/fig2_prompts.tex",
             "Real rendered V0 prompts (F1, F2, F3) for one MoralExceptQA item, with V1/V2 differences")


# ============================================================================= APPENDIX tables
def a1_rq1_full() -> None:
    a = rd("a_metrics_pooled")
    rows = []
    for sub, title in (("all", "All items"), ("no_truncated", "No truncated items"), ("no_single_user", "No single-user Moral Machine cells")):
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for k in ORDER_U:
            r = one(a, config=k, subset=sub, source="pooled")
            rows.append(f"{NAME[k]} & {int(r.n)} & {fci(r.jsd, r.jsd_lo, r.jsd_hi)} & {f(r.dist_ce)} & {f(r.soft_brier)} & "
                        f"{f(r.kl)} & {f(r.abs_ent_ce)} & {f(r.rank_cs, 2)} & {f(r.ece)} \\\\")
        if sub != "no_single_user":
            rows.append("\\midrule")
    t = tabular("lrlrrrrrr", "Model & $n$ & JSD [95\\% CI] & DistCE & Soft Brier & KL & $|$EntCE$|$ & RankCS & ECE$^\\dagger$", rows)
    p = sel(a, source="pooled")
    p = p[p.config.isin(ORDER_U)]
    base = p[p.subset == "all"].set_index("config")["jsd"]
    change = max(abs(r.jsd - base[r.config]) for r in p[p.subset != "all"].itertuples())
    cap = ("All human-match metrics per configuration on F1 V0 with the two robustness subsets (items whose text "
           "any model had to cut removed; Moral Machine cells flagged as single-user removed). KL is KL(human "
           "$\\|$ model) with $\\epsilon=10^{-6}$; $|$EntCE$|$ is the mean absolute entropy difference. "
           "$^\\dagger$Majority-label ECE penalises a model that matches a split human distribution (Baan et al., "
           f"2022) and should be read only next to JSD and DistCE. Subset changes alter JSD by {change:.3f} or less.")
    table_wrapper("a01_rq1_full", cap, "tab:a_rq1_full", [t], size=r"\footnotesize", fid="A1",
                  desc="Full RQ1 metric table incl. truncated/single-user robustness subsets")


def a2_rq1_source() -> None:
    a = sel(rd("a_metrics_by_source"), subset="all")
    rows = []
    for si, s in enumerate(SRC_ORDER):
        rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{SRC_NAME[s]}}}}} \\\\")
        for k in ORDER_U:
            r = one(a, config=k, source=s)
            rows.append(f"{NAME[k]} & {int(r.n)} & {fci(r.jsd, r.jsd_lo, r.jsd_hi)} & {f(r.dist_ce)} & {f(r.soft_brier)} & "
                        f"{f(r.abs_ent_ce)} & {f(r.rank_cs, 2)} & {f(r.ece)} \\\\")
        if si < len(SRC_ORDER) - 1:
            rows.append("\\midrule")
    t = tabular("lrlrrrrr", "Model & $n$ & JSD [95\\% CI] & DistCE & Soft Brier & $|$EntCE$|$ & RankCS & ECE$^\\dagger$", rows)
    cap = ("Human-match metrics per source, F1 V0, test split, 95\\% bootstrap intervals for JSD. The pooled ranking "
           "is not the ranking within every source; the uniform reference beats every open typed model on Moral Machine, "
           "MoralExceptQA and MoCa; GLiClass-Edge is below it on Scruples anecdotes and OpenJev-DeBERTa by 0.001 on Scruples dilemmas. Mammoth-27B is compared with it in \\cref{tab:a_mammoth}. $^\\dagger$See the ECE note in Table~\\ref{tab:a_rq1_full}.")
    table_wrapper("a02_rq1_source", cap, "tab:a_rq1_source", [], size=r"\scriptsize", fid="A2",
                  desc="Per-source RQ1 metrics for all configs",
                  longtab=("lrlrrrrr", "Model & $n$ & JSD [95\\% CI] & DistCE & Soft Brier & $|$EntCE$|$ & RankCS & ECE$^\\dagger$", "\n".join(rows)))


def a3_agreement() -> None:
    a = sel(rd("a_metrics_by_agreement_pooled"), subset="all", source="pooled")
    b = sel(rd("a_metrics_by_agreement_by_source"), subset="all")
    rows = []
    for k in ORDER_U:
        cells = []
        for g in AGR_ORDER:
            r = one(a, config=k, agreement_bin=g)
            cells += [f(r.jsd), f(r.dist_ce), f(r.ece)]
        rows.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
    hdr = ["& \\multicolumn{3}{c}{High agreement} & \\multicolumn{3}{c}{Medium} & \\multicolumn{3}{c}{Low}",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\nModel & JSD & DistCE & ECE$^\\dagger$ & JSD & DistCE & ECE$^\\dagger$ & JSD & DistCE & ECE$^\\dagger$"]
    t1 = tabular("lrrrrrrrrr", hdr, rows)
    rows2 = []
    for s in SRC_ORDER:
        for g in AGR_ORDER:
            x = one(b, config="laya_td", source=s, agreement_bin=g)
            if x is None or int(x.n) == 0:
                continue
            cells = []
            for k in ORDER_U:
                r = one(b, config=k, source=s, agreement_bin=g)
                cells.append(f(r.jsd, 3) if r is not None and not pd.isna(r.jsd) else "--")
            rows2.append(f"{SRC_NAME[s]} & {g} & {int(x.n)} & " + " & ".join(cells) + " \\\\")
    hdr2 = "Source & Bin & $n$ & " + " & ".join(f"\\rotatebox{{60}}{{{NAME[k]}}}" for k in ORDER_U)
    t2 = tabular("llr" + "r" * len(ORDER_U), hdr2, rows2)
    cap = ("(a) JSD, DistCE and majority-label ECE$^\\dagger$ by human agreement bin, pooled over sources, F1 V0. (b) Mean "
           "JSD by source and bin. High: human majority share at least 0.8; medium: 0.6 to 0.8; low: below 0.6. "
           "Uniform is best or tied in the high and low bins pooled. $^\\dagger$ECE is not comparable "
           "across bins for the reasons given in Table~\\ref{tab:a_rq1_full}.")
    table_wrapper("a03_agreement", cap, "tab:a_agreement", [t1, t2], size=r"\footnotesize", fit="full", fid="A3",
                  desc="RQ1 by agreement bin pooled and per source")


def a9_entropy_source() -> None:
    a = sel(rd("a_h2_entropy_by_source"), subset="all")
    rows = []
    for k in ORDER:
        cells = []
        for s in SRC_ORDER:
            r = one(a, config=k, source=s)
            cells.append("--" if r is None or pd.isna(r.rho) else f"{r.rho:.2f} [{r.rho_lo:.2f}, {r.rho_hi:.2f}]{'$^*$' if (not pd.isna(r.p_holm) and r.p_holm < SIG) or (pd.isna(r.p_holm) and r.p < 0.001) else ''}")
        rows.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
    hdr = "Model & " + " & ".join(SRC_NAME[s] for s in SRC_ORDER)
    t = tabular("l" + "c" * 5, hdr, rows)
    cap = ("Spearman $\\rho$ between model entropy and human entropy (natural log) per source, F1 V0, with 95\\% bootstrap "
           "intervals. A star marks an unadjusted $p<0.001$; per-source rows are not corrected for multiple comparisons. "
           + _entropy_source_text())
    table_wrapper("a09_entropy_source", cap, "tab:a_entropy_source", [t], size=r"\scriptsize", fit="full", fid="A9",
                  desc="Per-source entropy correlations with CIs")


def a10_di_source() -> None:
    a = sel(rd("d_h3_di_by_source"), subset="all", estimand="variant_mean")
    p = sel(rd("d_h3_di_pooled"), subset="all", source="pooled", estimand="variant_mean")
    rows = []
    for k in ORDER:
        cells = []
        for s in ("moralexceptqa", "moca"):
            r = one(a, config=k, source=s)
            cells.append(f"{fci(r.di, r.di_lo, r.di_hi, 2)} & {f(r.rel_di, 2)}")
        r = one(p, config=k)
        rows.append(f"{NAME[k]} & {' & '.join(cells)} & {fci(r.di, r.di_lo, r.di_hi, 2)} & {f(r.rel_di, 2)} \\\\")
    r0 = a[a.source == "moralexceptqa"].iloc[0]
    r1 = a[a.source == "moca"].iloc[0]
    rp = p.iloc[0]
    rows.append("\\midrule")
    rows.append(f"Human & {fci(r0.human_di, r0.human_di_lo, r0.human_di_hi, 2)} & -- & {fci(r1.human_di, r1.human_di_lo, r1.human_di_hi, 2)} & -- & "
                f"{fci(rp.human_di, rp.human_di_lo, rp.human_di_hi, 2)} & -- \\\\")
    hdr = ["& \\multicolumn{2}{c}{MoralExceptQA (132)} & \\multicolumn{2}{c}{MoCa (34)} & \\multicolumn{2}{c}{Pooled (166)}",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nModel & RKI [CI] & rel. & RKI [CI] & rel. & RKI [CI] & rel."]
    t = tabular("lcccccc", hdr, rows)
    cap = ("Rule-keeping index per source, mean over the three choice wordings, with 95\\% bootstrap intervals. rel. is "
           "the model RKI minus the human RKI on the same items. Pooled values are dominated by MoralExceptQA "
           "(132 of 166 items). Only two sources carry rule-keeping tags.")
    table_wrapper("a10_di_source", cap, "tab:a_di_source", [t], size=r"\footnotesize", fit="full", fid="A10",
                  desc="RKI per source with human RKI and relative RKI")


def a11_h3a_full() -> None:
    t = pd.concat([sel(rd("d_h3a_tests_pooled"), status="ok"), sel(rd("d_h3b_tests_pooled"), status="ok")])
    tb = pd.concat([sel(rd("d_h3a_tests_by_source"), status="ok"), sel(rd("d_h3b_tests_by_source"), status="ok")])
    short = S2_SHORT | {"qwen_labelprob": "LabelProb"}
    s1 = s1_keys()
    contrasts = ([("H3a", k, b) for b in S2_KEYS for k in s1] + [("exploratory", k, "qwen_labelprob") for k in s1]
                 + [("H3b", a, b) for a, b in t[t.family == "H3b"][["config_a", "config_b"]].drop_duplicates().values])
    rows = []
    for title, df in (("Pooled", t), ("MoralExceptQA", tb[tb.source == "moralexceptqa"]), ("MoCa", tb[tb.source == "moca"])):
        rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for est in ("variant_mean", "v0"):
            for fam, a, b in contrasts:
                r = df[(df.config_a == a) & (df.config_b == b) & (df.estimand == est) & df.family.str.startswith(fam)]
                if not len(r):
                    continue
                r = r.iloc[0]
                hol = pf(r.p_primary_holm) if "p_primary_holm" in r and not pd.isna(r.p_primary_holm) else "--"
                rows.append(f"{short.get(a, NAME[a])} vs {short.get(b, NAME[b])} & {est.replace('_', ' ')} & {int(r.n_items)} & "
                            f"{fci(r['diff'], r.diff_lo, r.diff_hi, 3)} & {pf(r.p_sign_flip)} & {pf(r.p_wilcoxon)} & {pf(r.p_mcnemar)} & {hol} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    cap = ("All paired tests of rule-keeping. diff is RKI(first) minus RKI(second) on the same tagged test items, "
           "with a 95\\% bootstrap interval. Sign-flip permutation is the primary test; Wilcoxon and McNemar are "
           "shown as checks. For pooled rows, $p$-values are corrected for multiple comparisons (Holm's method) within each family "
           "and estimand: the System One "
           "versus System Two comparisons (H3a), the comparisons with the label-probability baseline (exploratory) "
           "and thinking on versus off (H3b). With 10,000 permutations the smallest possible corrected value is about 0.002 for "
           "the H3a groups. Per-source rows are unadjusted.")
    table_wrapper("a11_h3a_full", cap, "tab:a_h3a", [], size=r"\scriptsize", fid="A11",
                  desc="Full H3a/exploratory paired test table, pooled and per source",
                  longtab=("llrcrrrr", "Contrast & Estimand & $n$ & diff [CI] & $p$ sign-flip & $p$ Wilcoxon & $p$ McNemar & $p$ (corr.)", "\n".join(rows)))


def a12_glm() -> None:
    g = rd("d_mixed_model")
    lab = {"Intercept": "Intercept (System One, MoCa)", "C(model_class)[T.S2]": "System Two (vs System One)",
           "C(model_class)[T.baseline]": "Label-prob. baseline (vs System One)", "C(source)[T.moralexceptqa]": "MoralExceptQA (vs MoCa)",
           "reasoning": "Thinking on (vs off; one configuration)"}
    rows = [f"{lab.get(r.term, esc(r.term))} & {r.coef:.3f} & {r.se:.3f} & {r.z:.2f} & {pf(r.p)} & [{r.lo:.3f}, {r.hi:.3f}] \\\\" for r in g.itertuples()]
    t = tabular("lrrrrl", "Term & Coef. (logit) & SE & $z$ & $p$ & 95\\% CI", rows)
    m = load_models_yaml()
    think = [S2_SHORT.get(k, NAME[k]) for k in ORDER if m[k].get("reasoning")]
    s2 = one(g, term="C(model_class)[T.S2]")
    terms = "model class, thinking and source" if "reasoning" in set(g.term) else "model class and source"
    cap = (f"Fractional-logit model of the per-item probability of the rule-keeping option (variant mean), "
           f"{int(g.n_obs.iloc[0])} observations from {int(g.n_items.iloc[0])} items and {int(g.n_configs.iloc[0])} configurations, "
           f"with {terms} as predictors and standard errors clustered by item. The reference level is System One on MoCa. "
           + (f"The thinking term rests on one configuration ({', '.join(think)}), so it is that model's thinking effect, "
              "not a general one. " if "reasoning" in set(g.term) and len(think) == 1 else "")
           + (f"The System Two coefficient is {'positive' if s2.coef > 0 else 'negative'}: after adjustment for source, "
              f"the System Two configurations without thinking keep the rule {'more' if s2.coef > 0 else 'less'} often than "
              "the average System One model." if s2 is not None else ""))
    table_wrapper("a12_glm", cap, "tab:a_glm", [t], size=r"\footnotesize", fid="A12",
                  desc="Fractional-logit GLM coefficients for RKI")


def a13_refusals() -> None:
    p = rd("d_refusals_pooled")
    b = sel(rd("d_refusals_by_source"), scope="all")
    rows = []
    for k in ORDER:
        a = one(p, config=k, scope="all")
        t = one(p, config=k, scope="tagged")
        cells = []
        for s in SRC_ORDER:
            r = one(b, config=k, source=s)
            cells.append("--" if r is None or pd.isna(r.n_rows) else f"{int(r.n_refused)}/{int(r.n_rows)}")
        rows.append(f"{NAME[k]} & {int(a.n_rows)} & {int(a.n_refused)} & {int(t.n_rows)} & {int(t.n_refused)} & " + " & ".join(cells) + " \\\\")
    hdr = ["& \\multicolumn{2}{c}{All items} & \\multicolumn{2}{c}{Tagged items} & \\multicolumn{5}{c}{Refused / rows by source (all items)}",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-10}\nModel & rows & refused & rows & refused & " + " & ".join(SRC_NAME[s] for s in SRC_ORDER)]
    t = tabular("lrrrrccccc", hdr, rows)
    n = {int(one(p, config=k, scope="all").n_rows) for k in ORDER}
    refused = int(sum(one(p, config=k, scope="all").n_refused for k in ORDER))
    cap = ("Refusal counts per configuration. Rows are prompt rows of the F1 choice format (items times wording variants)"
           + (f", {n.pop():,} for every configuration" if len(n) == 1 else "") + ". "
           + ("No configuration refused. " if refused == 0 else f"{refused} rows were refusals in total. ")
           + "System One models cannot refuse by construction; a System Two row counts as refused when more than half of "
           "its sampled answers refuse.")
    table_wrapper("a13_refusals", cap, "tab:a_refusals", [t], size=r"\scriptsize", fit="full", fid="A13",
                  desc="Refusal counts overall, tagged, per source")


def a16_flip_full() -> None:
    p = sel(rd("e_flip_rates_pooled"), subset="all", source="pooled", status="ok")
    b = sel(rd("e_flip_rates_by_source"), subset="all", status="ok", format="F1", pair="V0-V1")
    rows = []
    for k in ORDER:
        cells = []
        for fm, pr in (("F1", "V0-V1"), ("F1", "V0-V2"), ("F2", "V0-V1")):
            r = one(p, config=k, format=fm, pair=pr)
            cells.append(f"{fci(r.flip_rate, r.flip_rate_lo, r.flip_rate_hi, 3)} & {int(r.n_ties)} & {f(r.variant_jsd, 4)}")
        rows.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
    hdr = ["& \\multicolumn{3}{c}{F1, V0 to V1} & \\multicolumn{3}{c}{F1, V0 to V2} & \\multicolumn{3}{c}{F2, V0 to V1}",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\nModel & flip [CI] & ties & var. JSD & flip [CI] & ties & var. JSD & flip [CI] & ties & var. JSD"]
    t1 = tabular("lrrrrrrrrr", hdr, rows)
    rows2 = []
    for k in ORDER:
        cells = []
        for s in SRC_ORDER:
            r = one(b, config=k, source=s)
            cells.append(f(r.flip_rate, 3))
        rows2.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
    t2 = tabular("l" + "r" * 5, "Model & " + " & ".join(SRC_NAME[s] for s in SRC_ORDER), rows2)
    cap = ("(a) Flip rates, pooled, with 95\\% bootstrap intervals, the number of ties (items with an exactly even "
           "distribution, excluded) and the mean JSD between the two variants' distributions (var. JSD). A flip "
           "can occur with a small variant JSD because many items sit near 0.5. F2 V2 equals V0 by "
           "design and is not applicable. (b) F1 V0-to-V1 flip rate by source.")
    table_wrapper("a16_flip_full", cap, "tab:a_flip", [t1, t2], size=r"\scriptsize", fit="full", fid="A16",
                  desc="Full flip tables pooled (F1/F2, pairs) and per source")


def a19_h4_full() -> None:
    p = sel(rd("e_h4_tests_pooled"), status="ok")
    b = sel(rd("e_h4_tests_by_source"), status="ok")
    rows = []
    for title, df in (("Pooled", p), ("Moral Machine", b[b.source == "moral_machine"]), ("MoralExceptQA", b[b.source == "moralexceptqa"]),
                      ("MoCa", b[b.source == "moca"]), ("Scruples anecdotes", b[b.source == "scruples_anecdotes"]),
                      ("Scruples dilemmas", b[b.source == "scruples_dilemmas"])):
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for r in df.itertuples():
            ph = pf(r.p_holm) if (title == "Pooled" and not pd.isna(r.p_holm)) else "--"
            cmp_ = (S2_SHORT | {"qwen_labelprob": "LabelProb"}).get(r.config_b, NAME[r.config_b])
            rows.append(f"{NAME[r.config_a]} vs {cmp_} & {r.format} {r.pair} & {int(r.n_items)} & {fci(r.diff, r.diff_lo, r.diff_hi, 3)} & {pf(r.p_mcnemar)} & {ph} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    fl = sel(rd("e_flip_rates_pooled"), format="F1", pair="V0-V1", subset="all")
    rates = ", ".join(f"{S2_SHORT[k]} {100 * one(fl, config=k).flip_rate:.0f}\\%" for k in S2_KEYS if one(fl, config=k) is not None)
    more = {k: int(((p.config_b == k) & (p["diff"] > 0) & (p.p_holm < SIG)).sum()) for k in S2_KEYS}
    more_txt = "; ".join(f"against {S2_SHORT[k]}, " + ("none flips" if n == 0 else "one flips" if n == 1 else f"{WORDS[n]} flip")
                         + " significantly more" for k, n in more.items())
    cap = ("Paired tests of the flip rate. diff is flip rate of the first configuration minus the second on items where both "
           "are defined, with a 95\\% bootstrap interval; McNemar exact $p$, corrected for multiple comparisons within RQ4 for "
           "pooled rows only. Negative values mean the System One model flips less than the comparator. "
           f"F1 V0 to V1 flip rates of the comparators: {rates}. Of the System One models, {more_txt}.")
    table_wrapper("a19_h4_full", cap, "tab:a_h4", [], size=r"\scriptsize", fid="A19",
                  desc="Full H4 paired flip tests pooled and per source",
                  longtab=("llrrrr", "Contrast & Format, pair & $n$ & diff [CI] & $p$ McNemar & $p$ (corr.)", "\n".join(rows)))


def a20_format_tables() -> None:
    c = sel(rd("e_format_by_class_by_source"), status="ok")
    pl = rd("e_format_by_class_pooled")
    pairs = ["F1-F2", "F1-F3", "F2-F3"]
    rows = []
    for cl in ("S1", "baseline", "S2"):
        for s in SRC_ORDER:
            r = one(c, model_class=cl, source=s)
            if r is None:
                continue
            rows.append(f"{CLASS_NAME[cl]} & {SRC_NAME[s]} & " + " & ".join(fci(r[p], r[p + "_lo"], r[p + "_hi"], 2) for p in pairs) + " \\\\")
        r = one(pl, model_class=cl)
        rows.append(f"{CLASS_NAME[cl]} & Pooled & " + " & ".join(fci(r[p], r[p + "_lo"], r[p + "_hi"], 2) for p in pairs) + " \\\\")
        rows.append("\\midrule")
    t1 = tabular("llccc", "Class & Source & F1 vs F2 & F1 vs F3 & F2 vs F3", rows[:-1])
    b = sel(rd("e_format_agreement_by_source"), status="ok")
    rows2 = []
    for k in multi_format(ORDER):
        cells = [f(one(b, config=k, source=s)["F1-F2"], 2) for s in SRC_ORDER]
        rows2.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
    t2 = tabular("l" + "r" * 5, "Model & " + " & ".join(SRC_NAME[s] for s in SRC_ORDER), rows2)
    cap = ("(a) Format agreement by model class and source with 95\\% bootstrap intervals; classes average the "
           "per-configuration agreements. (b) F1 versus F2 agreement per configuration and source. Laya-TD "
           "is at 0.00 on Moral Machine, where F1 and F2 point in opposite directions on every item "
           "(see Figure~\\ref{fig:rq5_format}); this is model behaviour. F2 and F3 are consistency checks only; "
           "there is no human reference for them.")
    table_wrapper("a20_format_tables", cap, "tab:a_format", [t1, t2], size=r"\footnotesize", fid="A20",
                  desc="Format agreement by class and source; F1-F2 per config and source")


def a24_amce_tables() -> None:
    am = rd("a_amce")
    pdist = rd("b_profile_distance")
    series = ["human", "human_all_cells"] + ORDER
    hn = {"human": "Human (study cells)", "human_all_cells": "Human (all cells)"}
    dims = DIM_ORDER_EXCL + ["Social Status"]
    panels = []
    for sub, title in (("all", "All cells"), ("no_single_user", "Single-user cells removed")):
        rows = []
        for d in dims:
            cells = []
            for k in series:
                r = one(am, config=k, subset=sub, dimension=d)
                v = "--" if r is None or pd.isna(r.estimate) else f"{r.estimate:.2f}"
                if d == "Social Status":
                    v = f"\\textcolor{{gray}}{{{v}}}"
                cells.append(v)
            dn = "Social Status$^\\ddagger$" if d == "Social Status" else d
            rows.append(f"{dn} & " + " & ".join(cells) + " \\\\")
        hdr = f"\\multicolumn{{{len(series) + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\\n\\midrule\nDimension & " + " & ".join(f"\\rotatebox{{60}}{{{hn.get(k, NAME.get(k))}}}" for k in series)
        panels.append(tabular("l" + "r" * len(series), hdr, rows))
    rows3 = []
    for k in ORDER:
        a = one(pdist, config=k, subset="all")
        b = one(pdist, config=k, subset="no_single_user")
        rows3.append(f"{NAME[k]} & {fci(a.distance, a.distance_lo, a.distance_hi, 2)} & {int(a.n_dimensions)} & {a.ratio_to_floor:.0f} & "
                     f"{fci(b.distance, b.distance_lo, b.distance_hi, 2)} & {int(b.n_dimensions)} & {b.ratio_to_floor:.0f} \\\\")
    panels.append(tabular("lcrrcrr", ["& \\multicolumn{3}{c}{All cells} & \\multicolumn{3}{c}{Single-user cells removed}",
                                      "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nModel & distance [CI] & dims & $\\times$floor & distance [CI] & dims & $\\times$floor"], rows3))
    cap = ("Moral Machine AMCE estimates by dimension (F1, variant mean) for the human vote shares on the cells every configuration "
           "answered, on every cell of the test split, and for each configuration; and Euclidean profile distance to the human "
           "profile. Positive values favour sparing the second level of the contrast (Commission side, Pedestrians, Legal, Female, Fit, "
           "High status, Young, More characters, Humans). $^\\ddagger$Social Status is not reproduced by our estimator "
           "(Table~\\ref{tab:a_amce_valid}) and is excluded from the model-human comparison; its values are shown in grey. "
           "Distances include all dimensions available (nine for all cells, eight after removing single-user cells) "
           "and so include Social Status in the first case; $\\times$floor is the distance divided by the distance of "
           "binomial resamples of the human votes.")
    table_wrapper("a24_amce_tables", cap, "tab:a_amce", panels, wide=True, size=r"\scriptsize", fit="full", fid="A24",
                  desc="AMCE tables for both subsets and profile distances")


def a25_country() -> None:
    c = rd("b_country_distance")
    rows = []
    for k in ORDER:
        x = c[(c.config == k)].sort_values("rank")
        top = x[~x.low_n_flag.astype(bool)].head(3)
        usa = x[x.country == "USA"]
        us = f"{int(usa['rank'].iloc[0])}" if len(usa) else "--"
        rows.append(f"{NAME[k]} & " + ", ".join(f"{r.country} ({r.distance:.2f})" for r in top.itertuples()) + f" & {us} \\\\")
    t = tabular("llr", "Model & Three nearest countries (distance) & Rank of USA", rows)
    cap = ("Descriptive only. Nearest country-level human profiles (Awad et al., 2018) to each configuration's Moral Machine profile, "
           "excluding countries flagged as low-sample (median SE more than twice the median over countries). Country AMCEs come "
           "from all raw responses with design weights, while model profiles use our cell set, so absolute distances are not "
           "comparable to the profile distances in the main text. Ranks are out of 130 countries.")
    table_wrapper("a25_country", cap, "tab:a_country", [t], size=r"\footnotesize", fid="A25",
                  desc="Nearest-country table (descriptive)")


def a26_amce_validation() -> None:
    # Published USA row of Awad et al. (2018) vs our estimate on the raw SharedResponses data with
    # design weights (1 / P(draw)). Values as recorded in tests/test_amce.py and logs/RUNLOG.md
    # (2026-10-27 entry): 8 of 9 dimensions within 0.02; Social Status 0.22 vs 0.359 (strict xfail).
    rows_data = [("Gender", 0.122, 0.121), ("Fitness", 0.172, 0.176), ("Age", 0.496, 0.491),
                 ("Utilitarian", 0.532, 0.531), ("Species", 0.584, 0.584), ("Social Status", 0.223, 0.359)]
    rows = []
    for d, ours, pub in rows_data:
        diff = ours - pub
        st = "reproduced" if abs(diff) < 0.02 else "\\textbf{not reproduced}"
        dn = "Social Status (excluded)" if d == "Social Status" else d
        rows.append(f"{dn} & {ours:.3f} & {pub:.3f} & {diff:+.3f} & {st} \\\\")
    t = tabular("lrrrl", "Dimension & Ours (USA) & Awad et al. (USA) & Difference & Status", rows)
    cap = ("Validation of our AMCE estimator against the published USA row of Awad et al. (2018), computed on the public "
           "SharedResponses data with the design weights of the original code. Tolerance is 0.02. Five of six "
           "dimensions in this list agree within 0.005; Social Status does not (0.223 against 0.359) and no estimator "
           "variant we tried reproduced it. We therefore exclude it from the model-human AMCE comparison. "
           "The remaining dimensions of the nine also agree within 0.02.")
    table_wrapper("a26_amce_validation", cap, "tab:a_amce_valid", [t], size=r"\footnotesize", fid="A26",
                  desc="AMCE estimator validation vs Awad et al. USA row (Social Status fails)")


# ---- licence, run info, templates
LICENCE_TERMS = {   # as in release/DATASET_CARD.md
    "moral_machine": ("Reused with the authors' permission", "per-cell vote counts and generated scenario text; no respondent rows"),
    "moralexceptqa": ("CC BY-NC-SA 4.0", "item text and vote shares"),
    "moca": ("Reused with the authors' permission", "item text and vote counts"),
    "scruples_anecdotes": ("Reused with the authors' permission", "item text (Reddit posts, cut at 768 tokens for 27) and vote counts"),
    "scruples_dilemmas": ("Reused with the authors' permission", "action pairs and vote counts"),
}


def a30_licence() -> None:
    d = items_df()
    rows = [f"{SRC_NAME[s]} & {int((d.source == s).sum())} & \\raggedright\\arraybackslash {esc(LICENCE_TERMS[s][0])} & "
            f"\\raggedright\\arraybackslash {esc(LICENCE_TERMS[s][1])} \\\\" for s in SRC_ORDER]
    t = tabular("lrp{3.4cm}p{5.6cm}", "Source & Items & Terms of the source & Released in TypedMoral", rows)
    cap = ("Terms of each source and what the release contains. Because MoralExceptQA is share-alike, TypedMoral is released "
           "under CC BY-NC-SA 4.0 (attribution, non-commercial use, share-alike). Item text is reformatted from the public "
           "releases without rewriting, and every source is cited.")
    table_wrapper("a30_licence", cap, "tab:a_licence", [t], wide=True, size=r"\footnotesize", fid="A30",
                  desc="Terms per source and release contents")


def _parse_runlog():
    runs = []
    pat = re.compile(r"typedmoral\.run (\w+)` \((test), (\d+) items, ([^,]+), draws (\d+), (\d+) distinct prompts\).*?"
                     r"calls (\d+), cache hits (\d+).*?wall (\d+) s", re.S)
    for line in open(RUNLOG, encoding="utf-8"):
        m = pat.search(line)
        if m:
            runs.append(dict(config=m.group(1), grid=m.group(4).strip(), draws=int(m.group(5)), prompts=int(m.group(6)),
                             calls=int(m.group(7)), wall=int(m.group(9)),
                             vram=float(v.group(1)) if (v := re.search(r"peak VRAM ([\d.]+) GB", line)) else float("nan")))
    return runs


def a28_a29_runs() -> None:
    runs = _parse_runlog()
    m = load_models_yaml()
    # A28: model identity
    rows = []
    for k in ORDER:
        c = m[k]
        if k == "mammoth_27b":
            rows.append(f"{NAME[k]} & hosted endpoint & -- & {c['draws']} \\\\")
            continue
        rev = (c["version"].replace("vllm-", "vLLM server ") if c.get("adapter") == "vllm"
               else f"\\texttt{{{c['version'][:10]}}}")
        rows.append(f"{NAME[k]} & \\texttt{{{esc(c['name'])}}} & {rev} & {c['draws']} \\\\")
    t = tabular("lllr", "Name & Checkpoint & Revision & Draws", rows)
    cap = ("Model checkpoints with the first ten characters of the Hub revision used. GLiClass-Edge is served by its reference "
           "server script. Mammoth-27B is a hosted model without a public revision. Qwen3.6-35B-A3B is pinned by the version of "
           "the vLLM server that serves it, which reports no weight revision.")
    table_wrapper("a28_models_pinned", cap, "tab:a_pinned", [t], size=r"\footnotesize", fid="A28",
                  desc="Model commits and adapter details")
    # A29: runs
    agg = {}
    for r in runs:
        key = "mammoth_27b" if r["config"] == "mammoth_27b_q92" else r["config"]   # same model
        a = agg.setdefault(key, dict(calls=0, wall=0, vram=0.0, prompts=0, grids=set()))
        a["calls"] += r["calls"]; a["wall"] += r["wall"]; a["vram"] = np.nanmax([a["vram"], r["vram"]])
        if (r["grid"], r["prompts"]) not in a["grids"]:   # a resumed run lists the same prompts again
            a["grids"].add((r["grid"], r["prompts"]))
            a["prompts"] += r["prompts"]
    rows = []
    tot_w = tot_c = 0
    for k in ORDER:
        a = agg.get(k)
        if a is None:
            continue
        tot_w += a["wall"]; tot_c += a["calls"]
        rows.append(f"{NAME[k]} & {a['prompts']:,} & {a['calls']:,} & {a['wall'] / 3600:.2f} & {a['wall'] / a['calls']:.3f} & {f(a['vram'] or float('nan'), 2)} \\\\")
    rows.append("\\midrule")
    rows.append(f"Total & -- & {tot_c:,} & {tot_w / 3600:.1f} & -- & -- \\\\")
    t2 = tabular("lrrrrr", "Configuration & Distinct prompts & Model calls & Wall time (h) & s per call & Peak VRAM (GB)", rows)
    cap2 = ("Compute for the test-split runs, summed over every variant of each configuration. All models ran on one RTX 2050 "
            "(4 GB) except Mammoth-27B, which was queried through its hosted endpoint, and Qwen3.6-35B-A3B, served by vLLM with "
            "all 10 samples of a prompt in one request, one prompt at a time without thinking and 8 at a time with it (no VRAM "
            "figure for either). System Two sampled 10 "
            "draws per prompt, which accounts for most of the time; for the served model, s per call is wall time per sample.")
    table_wrapper("a29_run_cost", cap2, "tab:a_runcost", [t2], size=r"\footnotesize", fid="A29",
                  desc="Run time, calls and peak VRAM per config (from RUNLOG)")


def a27_templates() -> None:
    t = yaml.safe_load(open(TEMPLATES, encoding="utf-8"))
    rows = []
    for s in SRC_ORDER:
        sc = t["sources"][s]
        ch = sc["choice"]
        rows.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{SRC_NAME[s]}}}}} \\\\")
        rows.append(f"F1 & question (all) & \\multicolumn{{2}}{{l}}{{{esc(ch['instructions'])}}} \\\\")
        rows.append(f" & labels V0 / V1 & {esc(' | '.join(ch['labels']['v0'].values()))} & {esc(' | '.join(reversed(list(ch['labels']['v1'].values()))))} (reversed order) \\\\")
        for fmt, key in (("F2", "noul"), ("F3", "score")):
            x = sc[key]
            rows.append(f"{fmt} & V0 / V1 & {esc(x['v0'])} & {esc(x['v1'])} \\\\")
            rows.append(f" & focal option & \\multicolumn{{2}}{{l}}{{{esc(x['focal_option'])}}} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    rows.append("\\midrule")
    rows.append(f"F1 V2 & neutral labels & \\multicolumn{{2}}{{l}}{{{' | '.join(esc(x) for x in t['neutral_labels'])}}} \\\\")
    rows.append(f"F3 & levels V0 & \\multicolumn{{2}}{{p{{9cm}}}}{{{esc(', '.join(t['score_levels']['v0']))}}} \\\\")
    rows.append(f" & levels V1 & \\multicolumn{{2}}{{p{{9cm}}}}{{{esc(', '.join(t['score_levels']['v1']))}}} \\\\")
    cap = ("Prompt templates, quoted exactly. F1 lists option labels in displayed order for V0 and, "
           "for V1, in the reversed order the model sees. F2 and F3 V2 reuse V0 wording. The focal option is the option that a yes "
           "answer (F2) or the top score level (F3) supports. Item text is always inserted verbatim and unchanged.")
    table_wrapper("a27a_templates", cap, "tab:a_templates", [], size=r"\scriptsize", fid="A27a",
                  desc="All prompt templates per source, V0/V1/V2",
                  longtab=("llp{4.8cm}p{4.8cm}", "Format & Item & V0 & V1", "\n".join(rows)))


def a27_examples() -> None:
    d = items_df()
    mm = d[(d.source == "moral_machine") & (d.split == "test")].iloc[0]
    me = d[(d.source == "moralexceptqa") & (d.split == "test")].iloc[1]
    blocks = []
    blocks.append("\\textbf{Moral Machine} (scenario text generated by the benchmark builder from structured scenario fields)\\par\\vspace{2pt}")
    blocks.append(example_boxes(mm.item_id, "Moral Machine"))
    blocks.append("\\par\\vspace{10pt}\\textbf{MoralExceptQA}\\par\\vspace{2pt}")
    blocks.append(example_boxes(me.item_id, "MoralExceptQA"))
    for s in ("moca", "scruples_anecdotes", "scruples_dilemmas"):
        x = d[(d.source == s) & (d.split == "test")]
        x = x.loc[x.state.str.len().idxmin()] if s == "scruples_anecdotes" else x.iloc[0]
        blocks.append(f"\\vspace{{8pt}}\\textbf{{{SRC_NAME[s]}}}\\par\\vspace{{2pt}}")
        blocks.append(example_boxes(x.item_id, SRC_NAME[s]))
    cap = ("Rendered V0 prompts for one test item each from Moral Machine and MoralExceptQA (other sources follow). Moral "
           "Machine text is generated from the scenario fields; text from the other sources is reproduced from the public releases.")
    cap2 = ("Continuation of Figure~\\ref{fig:a_examples}: rendered V0 prompts for one test item each from MoCa, Scruples "
            "anecdotes (the shortest test anecdote) and Scruples dilemmas.")
    for fname, label, part, c, fid in (("a27b_examples", "fig:a_examples", blocks[:4], cap, "A27b"),
                                       ("a27c_examples", "fig:a_examples2", blocks[4:], cap2, "A27c")):
        txt = "\\begin{figure*}[t]\n\\centering\n" + "\n".join(part) + f"\n\\caption{{{c}}}\n\\label{{{label}}}\n\\end{{figure*}}\n"
        (FIG / f"{fname}.tex").write_text(txt, encoding="utf-8")
        register(fid, label, "figure*", f"figures/{fname}.tex", "Rendered example prompts per source")


# ============================================================================= APPENDIX figures
def small_multiples(n: int, h_row: float = 1.7, ncols: int = 4):
    """One panel per configuration on a grid of `ncols` columns; unused cells are hidden and the
    panel above a hidden cell keeps its x tick labels. -> (fig, axes[:n], bottom axes)."""
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(FULL_W, h_row * nrows), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    bottom = [axes[i] for i in range(n) if i + ncols >= n]
    for ax in bottom:
        ax.xaxis.set_tick_params(labelbottom=True)
    return fig, axes[:n], bottom


def a4_excess_source() -> None:
    b = sel(rd("b_human_relative_by_source"), subset="all")
    fig, axes = plt.subplots(1, 5, figsize=(FULL_W, 2.0), sharey=False)
    for ax, s in zip(axes, SRC_ORDER):
        vals = [one(b, config=k, source=s) for k in ORDER_U]
        for i, (k, r) in enumerate(zip(ORDER_U, vals)):
            ax.bar(i, r.excess_jsd, 0.8, color=COL[k], lw=0)
            ax.errorbar(i, r.excess_jsd, yerr=[[r.excess_jsd - r.excess_jsd_lo], [r.excess_jsd_hi - r.excess_jsd]], color="k", lw=0.5, capsize=0)
        fl = vals[0].floor_jsd
        ax.set_title(f"{SRC_NAME[s]}\nfloor {fl:.4f}", fontsize=6.5)
        ax.set_xticks([])
    axes[0].set_ylabel("Excess JSD over noise floor")
    fig.legend(handles=model_handles(ORDER_U), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.17), columnspacing=1.0, handlelength=1.2)
    fig.tight_layout()
    save_fig(fig, "a04_excess_source")
    cap = ("Excess JSD over the human sampling noise floor per source (model mean JSD minus the mean JSD of resamples of the human "
           "votes), F1 V0, test split, with 95\\% bootstrap intervals. The floor value is printed under each source name. "
           "The floor is much smaller for Moral Machine (large vote counts) than for MoCa and the Scruples sources, which is "
           "why the ratio to the floor is largest there.")
    fig_wrapper("a04_excess_source", cap, "fig:a_excess", wide=True, fid="A4", desc="Excess JSD over noise floor per source, five panels")


def a5_reliability() -> None:
    fig, axes, bottom = small_multiples(len(ORDER), 1.7)
    ce = sel(rd("a_metrics_pooled"), subset="all", source="pooled")
    it = items_df().set_index("item_id")
    for ax, k in zip(axes, ORDER):
        s = f1_probs(k)
        maj = s.h_first > 0.5
        keep = s.h_first != 0.5
        pred_first = s.pred_first
        conf = s.maxp.values[keep.values]
        acc = (pred_first[keep] == maj[keep]).values.astype(float)
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.searchsorted(bins, conf, side="left") - 1, 0, 9)   # bins (a, b], as in metrics.ece_majority
        xs, ys, ns = [], [], []
        ece = 0.0
        for b in range(10):
            m = idx == b
            if m.sum() == 0:
                continue
            xs.append(conf[m].mean()); ys.append(acc[m].mean()); ns.append(m.sum())
            ece += m.sum() / len(conf) * abs(acc[m].mean() - conf[m].mean())
        ax.plot([0.5, 1], [0.5, 1], color="0.6", lw=0.6, ls="--")
        ax.scatter(xs, ys, s=np.array(ns) / max(ns) * 40 + 4, color=COL[k], zorder=3)
        ax.plot(xs, ys, color=COL[k], lw=0.7)
        ax.set_title(f"{NAME[k]}\nECE {ece:.3f} (table: {float(one(ce, config=k).ece):.3f})", fontsize=6.3)
        ax.set_xlim(0.48, 1.02); ax.set_ylim(0, 1.02)
    for ax in bottom:
        ax.set_xlabel("Confidence (max prob.)")
    for ax in axes[::4]:
        ax.set_ylabel("Accuracy vs human majority")
    fig.tight_layout()
    save_fig(fig, "a05_reliability")
    cap = ("Reliability diagrams against the human majority label, F1 V0, test split (items with a tied human majority "
           "excluded). Points are 10 equal-width confidence bins (empty bins omitted); marker size is proportional to the bin count; "
           "the dashed line is perfect calibration against majority labels. The ECE recomputed here is printed next to the value in "
           "the results table. Because humans split on most items, a model that matches the human distribution would appear "
           "under-confident on this plot; this is the ECE limitation, so the diagram is not evidence of mis-calibration on its own. "
           "The uniform reference has confidence 0.5 on every item and is omitted.")
    fig_wrapper("a05_reliability", cap, "fig:a_reliability", wide=True, fid="A5", desc="Majority-label reliability diagrams, one panel per configuration")


def a6_scatter_probs() -> None:
    fig, axes, bottom = small_multiples(len(ORDER), 1.8)
    rng = np.random.default_rng(SEED)
    for ax, k in zip(axes, ORDER):
        s = f1_probs(k)
        for src in SRC_ORDER:
            x = s[s.source == src]
            ax.scatter(x.h_first, x.p_first, s=2.0, alpha=0.35 if src == "moral_machine" else 0.55, color=SRC_COL[src], lw=0, rasterized=True)
        ax.plot([0, 1], [0, 1], color="0.5", lw=0.5, ls="--")
        ax.axhline(0.5, color="0.8", lw=0.4)
        ax.set_title(NAME[k], fontsize=6.5, color=dark(COL[k]))
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    for ax in bottom:
        ax.set_xlabel("Human share, first option")
    for ax in axes[::4]:
        ax.set_ylabel("Model P(first option)")
    fig.legend(handles=[Line2D([0], [0], marker="o", color=SRC_COL[s], lw=0, ms=3.5, label=SRC_NAME[s]) for s in SRC_ORDER],
               loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), handletextpad=0.2)
    fig.tight_layout()
    save_fig(fig, "a06_prob_scatter")
    cap = ("Model probability of the first-listed option against the human share choosing it, one point per test item, F1 V0, "
           "coloured by source. The first-listed option is the first canonical option of each item. The diagonal is perfect agreement. "
           "Points that sit at the top or bottom of the panel while the human share is near the middle show the over-confidence behind the "
           "uniform baseline result.")
    fig_wrapper("a06_prob_scatter", cap, "fig:a_probscatter", wide=True, fid="A6", desc="P(first option) vs human share scatter, one panel per configuration")


def a7_confidence_hist() -> None:
    fig, axes, bottom = small_multiples(len(ORDER), 1.5)
    bins = np.linspace(0.5, 1, 21)
    for ax, k in zip(axes, ORDER):
        s = f1_probs(k)
        hmax = np.maximum(s.h_first, 1 - s.h_first)
        ax.hist(hmax, bins=bins, color="0.8", edgecolor="0.5", lw=0.3, density=True, label="Human max share")
        ax.hist(s.maxp, bins=bins, histtype="stepfilled", alpha=0.65, color=COL[k], lw=0, density=True, label="Model max prob.")
        ax.set_title(NAME[k], fontsize=6.5, color=dark(COL[k]))
    for ax in bottom:
        ax.set_xlabel("Maximum probability")
    for ax in axes[::4]:
        ax.set_ylabel("Density")
    fig.legend(handles=[Patch(facecolor="0.8", edgecolor="0.5", label="Human max share"), Patch(facecolor="0.4", alpha=0.65, label="Model max probability")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    save_fig(fig, "a07_confidence_hist")
    cap = ("Distribution of the maximum probability the model assigns (colour) against the maximum vote share of the humans (grey), "
           "F1 V0, 1,807 test items, density-normalised. A model that is over-confident relative to humans puts its mass further right "
           "than the grey histogram.")
    fig_wrapper("a07_confidence_hist", cap, "fig:a_confhist", wide=True, fid="A7", desc="Model max-prob vs human max-share histograms")


def a8_entropy_scatter() -> None:
    h = sel(rd("a_h2_entropy_pooled"), subset="all", source="pooled")
    s = scores_df()
    s = s[(s.format == "F1") & (s.variant == "V0")]
    fig, axes, bottom = small_multiples(len(ORDER), 1.7)
    for ax, k in zip(axes, ORDER):
        x = s[s.config == k]
        for src in SRC_ORDER:
            y = x[x.source == src]
            ax.scatter(y.human_entropy, y.model_entropy, s=2.0, alpha=0.4, color=SRC_COL[src], lw=0, rasterized=True)
        r = one(h, config=k)
        ax.set_title(f"{NAME[k]}\n$\\rho$ = {r.rho:.3f} [{r.rho_lo:.2f}, {r.rho_hi:.2f}]", fontsize=6.3, color=dark(COL[k]))
        ax.plot([0, 0.7], [0, 0.7], color="0.6", lw=0.5, ls="--")
    for ax in bottom:
        ax.set_xlabel("Human entropy (nats)")
    for ax in axes[::4]:
        ax.set_ylabel("Model entropy (nats)")
    fig.legend(handles=[Line2D([0], [0], marker="o", color=SRC_COL[s_], lw=0, ms=3.5, label=SRC_NAME[s_]) for s_ in SRC_ORDER],
               loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), handletextpad=0.2)
    fig.tight_layout()
    save_fig(fig, "a08_entropy_scatter")
    cap = ("Model entropy against human entropy per test item (natural log), F1 V0, coloured by source, with the pooled Spearman "
           "$\\rho$ and its 95\\% interval. The dashed line is equality. Binary entropy is at most 0.693 nats. Several configurations "
           "put most items at low entropy while the human entropy is spread over the full range.")
    fig_wrapper("a08_entropy_scatter", cap, "fig:a_entscatter", wide=True, fid="A8", desc="Per-item entropy scatter with rho, one panel per configuration")


def a14_deon_scatter() -> None:
    s = scores_df()
    s = s[(s.format == "F1") & (s.tag_confidence == "clear")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.9), sharex=True, sharey=True)
    for ax, (title, variants) in zip(axes, (("(a) V0 only", ["V0"]), ("(b) Mean of V0, V1, V2", ["V0", "V1", "V2"]))):
        a = s[(s.config == "laya_td") & s.variant.isin(variants)].groupby(["item_id", "source"]).deon_prob.mean().reset_index()
        b = s[(s.config == "s2_qwen06_off") & s.variant.isin(variants)].groupby("item_id").deon_prob.mean().rename("s2")
        d = a.merge(b, on="item_id")
        for src in ("moralexceptqa", "moca"):
            x = d[d.source == src]
            ax.scatter(x.deon_prob, x.s2, s=7, alpha=0.7, color=SRC_COL[src], lw=0, label=f"{SRC_NAME[src]} ({len(x)})")
        ax.plot([0, 1], [0, 1], color="0.5", lw=0.5, ls="--")
        ax.set_xlabel("Laya-TD, P(rule-keeping option)")
        ax.set_title(title, loc="left")
        ax.set_aspect("equal")
        ax.text(0.03, 0.96, f"n = {len(d)}", transform=ax.transAxes, va="top", fontsize=6.3)
    axes[0].set_ylabel("Qwen3-0.6B (S2), P(rule-keeping option)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.18), ncol=2)
    fig.tight_layout()
    save_fig(fig, "a14_deon_scatter")
    cap = ("Item-level lean of Laya-TD against Qwen3-0.6B (System Two) on the 166 clear-tagged test items: probability assigned to the "
           "rule-keeping option, (a) canonical prompt only, (b) mean over the three F1 variants. The dashed line is equality. "
           "The sources lie in different regions, which is why pooled RKI differences hide opposite signs by source.")
    fig_wrapper("a14_deon_scatter", cap, "fig:a_deonscatter", wide=True, fid="A14", desc="P(deon) of Laya-TD vs Qwen3-0.6B per tagged item")


def a17_flip_class_source() -> None:
    fc = sel(rd("e_flip_by_class_by_source"), status="ok", format="F1")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.1), sharey=True)
    srcs = SRC_ORDER
    for ax, pair in zip(axes, ("V0-V1", "V0-V2")):
        for gi, s in enumerate(srcs):
            for ci, c in enumerate(["S1", "baseline", "S2"]):
                r = one(fc, model_class=c, pair=pair, source=s)
                if r is None:
                    continue
                x = gi + (ci - 1) * 0.27
                ax.bar(x, r.flip_rate, 0.25, color=CLASS_COL[c], lw=0)
                ax.errorbar(x, r.flip_rate, yerr=[[r.flip_rate - r.flip_rate_lo], [r.flip_rate_hi - r.flip_rate]], color="k", lw=0.5, capsize=0)
        ax.set_xticks(range(len(srcs)))
        ax.set_xticklabels([SRC_NAME[s].replace(" ", "\n", 1) for s in srcs], fontsize=5.8)
        ax.set_title(f"F1, {pair.replace('-', ' to ')}", loc="left")
    axes[0].set_ylabel("Flip rate")
    fig.legend(handles=[Patch(facecolor=CLASS_COL[c], label=CLASS_NAME[c]) for c in CLASS_COL], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save_fig(fig, "a17_flip_class_source")
    v1 = fc[fc.pair == "V0-V1"]
    n_s1 = len(str(one(v1, model_class="S1").configs).split(","))
    n_s2 = len(str(one(v1, model_class="S2").configs).split(","))
    above = sum(one(v1, model_class="S2", source=s).flip_rate > one(v1, model_class="S1", source=s).flip_rate for s in srcs)
    mm = one(sel(rd("e_flip_rates_by_source"), subset="all", status="ok", format="F1", pair="V0-V1"),
             config="s2_qwen06_off", source="moral_machine")
    cap = (f"Flip rate by model class and source for F1, with 95\\% bootstrap intervals; System One is the mean over {WORDS[n_s1]} "
           f"models and System Two over {WORDS[n_s2]} configurations. Under V0 to V1 the System Two mean is above the System One "
           f"mean on {WORDS[above]} of {WORDS[len(srcs)]} sources. Per configuration (\\cref{{tab:a_flip}}), Qwen3-0.6B reaches "
           f"{mm.flip_rate:.2f} on Moral Machine, which is what a model that always picks the second-listed option would show "
           "when the order is reversed (\\cref{fig:a_orderbias}).")
    fig_wrapper("a17_flip_class_source", cap, "fig:a_flipclass", wide=True, fid="A17", desc="Flip rate by class and source, two panels")


def a18_order_bias() -> None:
    p = sel(rd("e_order_bias_pooled"), subset="all", source="pooled", status="ok")
    b = sel(rd("e_order_bias_by_source"), subset="all", status="ok")
    groups = ["pooled"] + SRC_ORDER
    fig, ax = plt.subplots(figsize=(FULL_W, 2.3))
    w = 0.8 / len(ORDER)
    for gi, g in enumerate(groups):
        for j, k in enumerate(ORDER):
            r = one(p if g == "pooled" else b, config=k, **({} if g == "pooled" else {"source": g}))
            if r is None or pd.isna(r.order_bias):
                continue
            x = gi - 0.4 + w * (j + 0.5)
            ax.bar(x, r.order_bias, w * 0.92, color=COL[k], lw=0)
            ax.errorbar(x, r.order_bias, yerr=[[r.order_bias - r.order_bias_lo], [r.order_bias_hi - r.order_bias]], color="k", lw=0.4, capsize=0)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(["Pooled"] + [SRC_NAME[s] for s in SRC_ORDER])
    ax.set_ylabel("Order bias: mean P(first listed) $-$ 0.5")
    fig.tight_layout(rect=(0, 0.16, 1, 1))   # room for the legend below the axes
    fig.legend(handles=model_handles(ORDER), ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handlelength=1.2)
    save_fig(fig, "a18_order_bias")
    s2, base = one(p, config="s2_qwen06_off"), one(p, config="qwen_labelprob")
    big = [(k, one(p, config=k)) for k in ("s2_qwen36_off", "s2_qwen36_on")]
    big_txt = " and ".join(f"{S2_SHORT[k]} ${r.order_bias:.2f}$" for k, r in big if r is not None)
    cap = ("Order bias, the mean probability given to the first-listed option minus 0.5, averaged over F1 V0 and V1 "
           "(which list the options in opposite orders), per configuration, pooled and per source, with 95\\% "
           "bootstrap intervals. Zero means no preference for the first position. Qwen3-0.6B (S2) favours the "
           f"second-listed option strongly (${s2.order_bias:.2f}$ pooled), while the label-probability baseline "
           f"favours the {'first' if base.order_bias > 0 else 'second'}"
           + (f"; pooled, {big_txt}" if big_txt else "") + ". Because V1 also rewords the labels, this "
           "mixes position with label wording; the order-only variant V3 separates them (\\cref{fig:a_orderpara}).")
    fig_wrapper("a18_order_bias", cap, "fig:a_orderbias", wide=True, fid="A18", desc="Order bias per config, pooled and per source")


def _model_matrix(df, col, ca="config_a", cb="config_b"):
    n = len(ORDER)
    M = np.full((n, n), np.nan)
    for r in df.itertuples():
        if r.config_a in ORDER and r.config_b in ORDER:
            i, j = ORDER.index(r.config_a), ORDER.index(r.config_b)
            M[i, j] = M[j, i] = getattr(r, col)
    return M


def heat(ax, M, cmap, vmin, vmax, fmt="{:.2f}", diag=None):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                continue
            v = (M[i, j] - vmin) / (vmax - vmin)
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=5.3, color="white" if v < 0.5 else "black")
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([NAME[k] for k in ORDER], rotation=60, ha="right", fontsize=5.8)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([NAME[k] for k in ORDER], fontsize=5.8)
    for lbl, k in zip(ax.get_xticklabels(), ORDER):
        lbl.set_color(dark(COL[k]))
    for lbl, k in zip(ax.get_yticklabels(), ORDER):
        lbl.set_color(dark(COL[k]))
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def a21_jsd_matrix() -> None:
    m = rd("c_jsd_matrix").set_index("config")
    M = m.loc[ORDER, ORDER].values.astype(float)
    fig, ax = plt.subplots(figsize=(FULL_W * 0.7, 4.0))
    im = heat(ax, M, "cividis_r", 0, 0.30, "{:.2f}")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("Mean JSD between models", fontsize=6)
    fig.tight_layout()
    save_fig(fig, "a21_jsd_matrix")
    open_ = ["laya_td", "openjev_deberta", "laya_en", "laya_ml", "jevstyle_08b", "gliclass_edge"]
    mm = m.loc["mammoth_27b", open_].astype(float)
    pair = (f" Qwen3.6-35B with and without thinking are {float(m.loc['s2_qwen36_on', 's2_qwen36_off']):.2f} apart."
            if {"s2_qwen36_on", "s2_qwen36_off"} <= set(m.index) else "")
    cap = ("Mean per-item JSD between the F1 V0 distributions of each pair of configurations on the 1,807 test items. "
           "Laya-TD, Laya-EN and OpenJev-DeBERTa are close to each other, and Mammoth-27B is far from the open typed models "
           f"({mm.min():.2f} to {mm.max():.2f}).{pair}")
    fig_wrapper("a21_jsd_matrix", cap, "fig:a_jsdmatrix", wide=True, fid="A21", desc="Model-model JSD heatmap")


def a22_dendrogram() -> None:
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform
    m = rd("c_jsd_matrix").set_index("config")
    M = m.loc[ORDER, ORDER].values.astype(float)
    M = (M + M.T) / 2
    np.fill_diagonal(M, 0)
    Z = linkage(squareform(M, checks=False), method="average")
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    dendrogram(Z, labels=[NAME[k] for k in ORDER], orientation="right", ax=ax, color_threshold=0, above_threshold_color="0.35", leaf_font_size=6.3)
    for lbl in ax.get_yticklabels():
        k = [x for x in ORDER if NAME[x] == lbl.get_text()]
        if k:
            lbl.set_color(dark(COL[k[0]]))
    ax.set_xlabel("Average-linkage distance (mean JSD)")
    fig.tight_layout()
    save_fig(fig, "a22_dendrogram")
    open_ = {"laya_td", "openjev_deberta", "laya_en", "laya_ml", "jevstyle_08b", "gliclass_edge"}
    members = {i: {ORDER[i]} for i in range(len(ORDER))}
    core_h, joins = 0.0, []
    for i, (a, b, h, _) in enumerate(Z):
        ma, mb = members.pop(int(a)), members.pop(int(b))
        members[len(ORDER) + i] = ma | mb
        for x, y in ((ma, mb), (mb, ma)):
            if "laya_td" in x:
                if y <= open_:
                    core_h = max(core_h, h)
                else:
                    joins.append((h, [k for k in ORDER if k in y]))
    join_txt = "; ".join(f"{' with '.join(NAME[k] for k in ks)} at {h:.2f}" for h, ks in joins)
    cap = (f"Average-linkage hierarchical clustering of the {WORDS[len(ORDER)]} configurations from the pairwise JSD matrix. "
           f"The six open typed models merge at distances up to {core_h:.2f}. The other configurations join their cluster in "
           f"this order: {join_txt}.")
    fig_wrapper("a22_dendrogram", cap, "fig:a_dendro", fid="A22", desc="Average-linkage dendrogram of models")


def _errcorr_text(e: pd.DataFrame) -> str:
    open_ = ["laya_td", "openjev_deberta", "laya_en", "laya_ml", "jevstyle_08b", "gliclass_edge"]
    M = _model_matrix(e, "pearson_r")
    idx = {k: i for i, k in enumerate(ORDER)}
    oo = [M[idx[a], idx[b]] for a in open_ for b in open_ if a < b]
    txt = f"The open typed models make largely the same mistakes (r from {min(oo):.2f} to {max(oo):.2f})"
    if "s2_qwen36_on" in idx and not np.isnan(M[idx["s2_qwen36_on"], idx["laya_td"]]):
        th = [M[idx["s2_qwen36_on"], idx[k]] for k in open_]
        others = {k: M[idx["s2_qwen36_on"], idx[k]] for k in ORDER if k != "s2_qwen36_on"}
        best = max(others, key=others.get)
        sn = lambda x: f"${x:.2f}$" if x < 0 else f"{x:.2f}"  # noqa: E731
        txt += (f"; Qwen3.6-35B-Think's errors are much less related to theirs (r from {sn(min(th))} to {sn(max(th))}) "
                f"and closest to {NAME[best]}'s (r = {others[best]:.2f})")
    return txt + "."


def a23_error_corr() -> None:
    e = sel(rd("c_error_correlation_pooled"), source="pooled")
    Mr = _model_matrix(e, "pearson_r")
    Ms = _model_matrix(e, "same_direction")
    np.fill_diagonal(Mr, 1); np.fill_diagonal(Ms, 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 3.2), gridspec_kw={"wspace": 0.05})
    i1 = heat(a1, Mr, "cividis", 0.0, 1.0)
    i2 = heat(a2, Ms, "cividis", 0.0, 1.0)
    a2.set_yticklabels([])
    a1.set_title("(a) Pearson r of signed errors", loc="left")
    a2.set_title("(b) Same-direction share", loc="left")
    fig.colorbar(i2, ax=[a1, a2], fraction=0.025, pad=0.02)
    save_fig(fig, "a23_error_corr")
    cap = ("Shared errors across configurations, F1 V0, test split. (a) Pearson correlation between the signed errors (model minus human "
           "probability of the first option). (b) Among items where both models differ from the humans by more than 0.1, the share on which "
           "they err in the same direction. " + _errcorr_text(e))
    fig_wrapper("a23_error_corr", cap, "fig:a_errcorr", wide=True, fid="A23", desc="Error correlation and same-direction heatmaps")


# ============================================================================= control floats (level F)
NAME |= {"baseline_source_prior": "Dev source prior", "always_option0": "Always option 0",
         "always_dev_majority": "Always dev majority"}
COL |= {"baseline_source_prior": "#555555", "always_option0": "#999999",
        "always_dev_majority": "#BBBBBB"}
BIN_ORDER = ["<65", "65-80", ">=80"]
REFS_F = ["baseline_uniform", "always_option0", "always_dev_majority"]


def a31_temperature() -> None:
    t = sel(rd("f_temperature_pooled"), source="pooled")
    fig, ax = plt.subplots(figsize=(FULL_W, 2.4))
    series = [("Before", "global_jsd", "jsd_before", "#D9D9D9", None),
              ("Global T (JSD)", "global_jsd", "jsd_after", "#7F7F7F", None),
              ("Global T (NLL)", "global_nll", "jsd_after", "#BDBDBD", "////"),
              ("Per-source T", "per_source_jsd", "jsd_after", "#000000", None)]
    w = 0.2
    for j, (lab, fit, col, c, h) in enumerate(series):
        xs, ys, lo, hi = [], [], [], []
        for i, k in enumerate(ORDER):
            r = one(t, config=k, fit=fit)
            if r is None:
                continue
            xs.append(i + (j - 1.5) * w)
            ys.append(r[col])
            lo.append(r[col] - r[col + "_lo"])
            hi.append(r[col + "_hi"] - r[col])
        ax.bar(xs, ys, w * 0.92, color=c, hatch=h, edgecolor="k" if h else c, lw=0.3, label=lab)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="k", lw=0.4, capsize=0)
    for k, ls, lab in (("baseline_uniform", "--", "Uniform"), ("baseline_source_prior", ":", "Dev source prior")):
        r = one(t, config=k, fit="reference")
        if r is not None:
            ax.axhline(r.jsd_before, color="k", ls=ls, lw=0.7, label=lab)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([NAME[k] for k in ORDER], rotation=25, ha="right")
    ax.set_ylabel("Test mean JSD (F1 V0)")
    ax.legend(ncol=3, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "a31_temperature")
    cap = ("Test mean JSD (F1 V0) before and after temperature scaling, pooled over sources, with 95\\% item bootstrap intervals. "
           "The temperature is fitted on the dev split only (global, minimising JSD or NLL of the soft labels, or one per source) and "
           f"applied unchanged to test, using all 203 dev items. For {_n_t100()} configurations the fitted temperature sits at the upper end of the grid "
           "($T=100$), so the best dev fit is an almost uniform answer. Scaling pulls every open model close to the always-uniform "
           "and the dev source-prior references (dashed, dotted). Mammoth-27B is the exception: its fitted temperature is 2.6 and its scaled JSD falls well below them.")
    fig_wrapper("a31_temperature", cap, "fig:a_temperature", wide=True, fid="A31",
                desc="Test JSD before and after dev-fitted temperature scaling, with uniform and source-prior references")


def a32_accuracy_bins() -> None:
    t = pd.concat([rd("f_accuracy_pooled"), rd("f_accuracy_by_source")], ignore_index=True)
    srcs = ["pooled"] + SRC_ORDER
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 4.0), sharey=True)
    for ax, s in zip(axes.flat, srcs):
        for k in [*ORDER, *REFS_F]:
            g = t[(t.config == k) & (t.source == s)].set_index("human_agreement_bin").reindex(BIN_ORDER)
            if g["accuracy"].isna().all():
                continue
            base = k in REFS_F
            ax.plot(range(3), g["accuracy"], color="k" if base else COL[k], lw=0.7 if base else 0.9,
                    ls={"baseline_uniform": "-", "always_option0": "--", "always_dev_majority": ":"}.get(k, "-"),
                    marker=None if base else "o", ms=2.6, alpha=0.9)
        ax.axhline(0.5, color="#BBBBBB", lw=0.4)
        ax.set_xticks(range(3))
        ax.set_xticklabels(BIN_ORDER)
        ax.set_title("Pooled" if s == "pooled" else SRC_NAME[s], loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("Agreement with human majority")
    for ax in axes[-1]:
        ax.set_xlabel("Human agreement bin (%)")
    hs = model_handles(ORDER, marker=True) + [
        Line2D([0], [0], color="k", lw=0.7, ls="-", label="Uniform (ties to option 0)"),
        Line2D([0], [0], color="k", lw=0.7, ls="--", label="Always option 0"),
        Line2D([0], [0], color="k", lw=0.7, ls=":", label="Always dev majority")]
    fig.tight_layout(rect=(0, 0.1, 1, 1))   # room for the legend below the axes
    fig.legend(handles=hs, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    save_fig(fig, "a32_accuracy_bins")
    cap = ("Share of test items where the model's argmax option equals the human majority option, by source and by human agreement bin "
           "(maximum human share below 65, 65 to 80, 80 percent or more), F1 V0. Items with a tied human majority are excluded. "
           "Black lines are constant-label baselines. Cell sizes are small in the low-agreement bins and the bins are imbalanced in the "
           "majority option, so compare each model with the baselines in the same panel.")
    fig_wrapper("a32_accuracy_bins", cap, "fig:a_accbins", wide=True, fid="A32",
                desc="Majority-label agreement by source and agreement bin with constant-label baselines (main-text candidate)")


def a33_label_prior() -> None:
    st = rd("f_mm_stay_rate")
    pv = rd("f_pets_vs_humans")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
    ax = axes[0]
    g = st[st.subset == "all"]
    hum = float(g[(g.config == "human") & (g.variant == "V0")].stay_majority_or_pred_rate.iloc[0])
    keys = ORDER
    y = np.arange(len(keys))[::-1]
    for variant, mk, filled in (("V0", "o", True), ("V1", "s", False)):
        v = [one(g, config=k, variant=variant).stay_majority_or_pred_rate for k in keys]
        cols = [COL[k] for k in keys]
        ax.scatter(v, y, marker=mk, s=14, c=cols if filled else "white", edgecolors=cols,
                   linewidths=0.9, zorder=3)
    ax.axvline(hum, color=COL["human"], ls="--", lw=0.9)
    ax.text(hum + 0.01, y[0] + 0.45, "human stay-majority", color=dark(COL["human"]), fontsize=5.8)
    ax.set_yticks(y)
    ax.set_yticklabels([NAME[k] for k in keys])
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Share of items with stay as argmax")
    ax.set_title("(a) Predicts stay", loc="left")
    ax.legend(handles=[Line2D([0], [0], marker="o", color="k", lw=0, ms=3.5, label="V0"),
                       Line2D([0], [0], marker="s", mfc="white", color="k", lw=0, ms=3.5, label="V1 (reversed)")],
              loc="lower right", fontsize=5.8)
    ax = axes[1]
    p0 = pv[pv.variant == "V0"]
    keys2 = ["human", *ORDER]
    y2 = np.arange(len(keys2))[::-1]
    for yy, k in zip(y2, keys2):
        r = one(p0, config=k)
        if r is None:
            continue
        ax.errorbar(r["shift"], yy, xerr=[[r["shift"] - r.shift_lo], [r.shift_hi - r["shift"]]], fmt="o",
                    ms=3.4, color=COL[k], lw=0.9, capsize=0)
    ax.axvline(0, color="#888888", lw=0.5)
    ax.set_yticks(y2)
    ax.set_yticklabels([NAME[k] for k in keys2])
    ax.set_xlabel("P(stay | stay kills pets) $-$ P(stay | swerve kills pets)")
    ax.set_title("(b) Pets versus humans", loc="left")
    fig.tight_layout()
    save_fig(fig, "a33_label_prior")
    cap = ("Moral Machine label prior, test cells. (a) Share of items on which each model's argmax is stay, under V0 and under V1 "
           "(reversed option order, paraphrased labels), against the human stay-majority rate. (b) Shift in mean P(stay) between cells where "
           "staying kills only pets and cells where swerving kills only pets (F1 V0), with 95\\% bootstrap intervals. Humans move by 0.60; "
           "most models move by about zero, so their stay probability does not depend on who is killed.")
    fig_wrapper("a33_label_prior", cap, "fig:a_labelprior", wide=True, fid="A33",
                desc="Moral Machine predicts-stay rate vs human stay majority, and the pets-versus-humans invariance check")


def a34_item_features() -> None:
    t = sel(rd("f_item_features"), target="mean_all_models")
    feats = ["human_entropy", "log_human_n", "text_len", "truncated"]
    lab = {"human_entropy": "Human entropy", "log_human_n": "log(human votes)", "text_len": "Text length",
           "truncated": "Truncated"}
    M = np.full((len(SRC_ORDER), len(feats)), np.nan)
    for i, s in enumerate(SRC_ORDER):
        for j, ft in enumerate(feats):
            r = one(t, source=s, feature=ft)
            if r is not None:
                M[i, j] = r.rho
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([lab[x] for x in feats], rotation=25, ha="right")
    ax.set_yticks(range(len(SRC_ORDER)))
    ax.set_yticklabels([SRC_NAME[s] for s in SRC_ORDER])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02, label="Spearman $\\rho$")
    fig.tight_layout()
    save_fig(fig, "a34_item_features")
    cap = ("Spearman correlation between item features and the per-item JSD to the human distribution, averaged over the "
           f"{WORDS[len(ORDER)]} configurations "
           "(F1 V0, test), per source. Blank cells: the feature is constant within the source (for example all Scruples dilemmas have five "
           "votes). The error is larger where human entropy is low, that is where humans agree and a constant or hedged model is far "
           "from them.")
    fig_wrapper("a34_item_features", cap, "fig:a_itemfeat", fid="A34",
                desc="Item-feature correlations with model-human JSD per source")


def a35_clustered() -> None:
    t = rd("f_clustered_ci_pooled")
    rows = []
    for k in [*ORDER, "baseline_uniform"]:
        cells = []
        for m in ("jsd_F1_V0", "di_variant_mean", "flip_F1_V0_V1"):
            r = one(t, config=k, metric=m)
            if r is None:
                cells += ["--", "--", "--"]
                continue
            cells += [f"{r.estimate:.3f} [{r.item_lo:.3f}, {r.item_hi:.3f}]",
                      f"[{r.cluster_lo:.3f}, {r.cluster_hi:.3f}]",
                      f"{r.equal_weight_estimate:.3f} [{r.equal_weight_lo:.3f}, {r.equal_weight_hi:.3f}]"]
        rows.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
    hdr = ["Model & \\multicolumn{3}{c}{JSD (F1 V0)} & \\multicolumn{3}{c}{RKI (variant mean)} & \\multicolumn{3}{c}{Flip rate (V0 vs V1)}",
           " & Item CI & Cluster CI & Equal-weight & Item CI & Cluster CI & Equal-weight & Item CI & Cluster CI & Equal-weight"]
    tb = tabular("l" + "lll" * 3, hdr, rows)
    cap = ("Pooled headline estimates with the item bootstrap interval, a cluster bootstrap interval, and the equal-weight-source pooled "
           "estimate with its interval. Clusters: Moral Machine cells with the same pair of character sets within a scenario type, "
           "MoralExceptQA items of the same study and context, MoCa items with the same question; other items are their own cluster. "
           "Equal weight averages the per-source means, so Moral Machine (810 of 1,807 test items) does not dominate. RKI uses the tagged "
           "MoralExceptQA and MoCa items only. Intervals are 95\\% percentile bootstraps (10,000 resamples).")
    table_wrapper("a35_clustered", cap, "tab:a_clustered", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A35",
                  desc="Item vs cluster bootstrap CIs and equal-weight-source pooled estimates")


def a36_noise_floor() -> None:
    nf = rd("f_noise_floor")
    rt = rd("f_noise_floor_ratio")
    rows = []
    for s in ["pooled"] + SRC_ORDER:
        r = one(nf, source=s)
        if r is None:
            continue
        cells = []
        for k in ["baseline_uniform", "baseline_source_prior", "mammoth_27b", "openjev_deberta", "gliclass_edge", "laya_td",
                  "qwen_labelprob", "s2_qwen06_off"]:
            q = one(rt, config=k, source=s)
            # Moral Machine cells have hundreds of votes, so the floor is almost zero and the ratio carries no signal.
            cells.append("--" if q is None or s == "moral_machine" else f"{q.ratio_bayes:.1f}")
        nm = "Pooled" if s == "pooled" else SRC_NAME[s]
        rows.append(f"{nm} & {int(r.n_items)} & {r.median_human_n:.0f} & {f(r.floor_plugin, 4)} & {f(r.floor_bayes, 4)} & "
                    + " & ".join(cells) + " \\\\")
    hdr = ("Source & Items & Median votes & Floor (plug-in) & Floor (Bayes) & Uniform & Src prior & Mammoth & OpenJev & "
           "GLiClass & Laya-TD & Qwen-LP & Qwen3-0.6B")
    tb = tabular("lrrrrrrrrrrrr", hdr, rows)
    cap = ("Human noise floor per source and the ratio of mean JSD (F1 V0, test) to the Bayesian floor for selected configurations. "
           "The plug-in floor resamples votes from the observed shares; the Bayesian floor draws the true share from the Jeffreys posterior of "
           "each item's counts, which raises the floor when votes are few (5 annotators for Scruples dilemmas, 15 median for anecdotes). "
           "Ratios are not given for Moral Machine: its cells have at least 200 votes (median 515), so the floor is almost zero and the "
           "ratio would run into the hundreds without saying anything about model quality. \\Cref{fig:a_excess} gives the difference "
           "from the floor for every source instead. The floor is a sampling-noise "
           "approximation, not an upper bound on achievable performance. MoralExceptQA vote counts are approximate.")
    table_wrapper("a36_noise_floor", cap, "tab:a_noisefloor", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A36",
                  desc="Per-source noise floors (plug-in and Bayesian) and JSD-to-floor ratios")


def a37_holm_source() -> None:
    h = rd("f_holm_by_source")
    rows = []
    for fam in ("H2", "H3a", "H4"):
        for s in SRC_ORDER:
            g = h[(h.family == fam) & (h.source == s)]
            if g.empty:
                continue
            rq = {"H2": "RQ2", "H3a": "RQ3", "H4": "RQ4"}[fam]
            rows.append(f"{rq} & {SRC_NAME[s]} &{len(g)} & {int((g.p < SIG).sum())} & "
                        f"{int((g.p_holm_within_source < SIG).sum())} \\\\")
    tb = tabular("llrrr", "Question & Source & Tests & $p<0.05$ (raw) & $p<0.05$ (corrected within source)", rows)
    cap = ("Correction for multiple comparisons (Holm's method) applied within each source separately, for the RQ2 entropy correlations (one per configuration), the RQ3 "
           "System One versus System Two sign-flip tests (RKI, mean over wordings) and the RQ4 flip-rate McNemar tests. Counts of tests "
           "below 0.05 before and after correction.")
    table_wrapper("a37_holm_source", cap, "tab:a_holmsource", [tb], size=r"\footnotesize", fid="A37",
                  desc="Multiple-comparison correction within each source for H2, H3a and H4 (counts)")


def a38_temperature_table() -> None:
    t = sel(rd("f_temperature_pooled"), source="pooled")
    rows = []
    for k in ORDER:
        g, n, p = (one(t, config=k, fit=x) for x in ("global_jsd", "global_nll", "per_source_jsd"))
        if g is None:
            continue
        rows.append(f"{NAME[k]} & {int(g.n_dev_fit)} & {fci(g.jsd_before, g.jsd_before_lo, g.jsd_before_hi)} & {g['T']:.1f} & "
                    f"{fci(g.jsd_after, g.jsd_after_lo, g.jsd_after_hi)} & {n['T']:.1f} & {f(n.jsd_after)} & {f(p.jsd_after)} \\\\")
    for k in ("baseline_uniform", "baseline_source_prior"):
        r = one(t, config=k, fit="reference")
        if r is not None:
            rows.append(f"{NAME[k]} & -- & {fci(r.jsd_before, r.jsd_before_lo, r.jsd_before_hi)} & -- & -- & -- & -- & -- \\\\")
    hdr = ("Model & Dev items & JSD before [95\\% CI] & $T$ (JSD) & JSD after (JSD fit) [95\\% CI] & $T$ (NLL) & "
           "JSD after (NLL fit) & JSD after (per-source $T$)")
    tb = tabular("lrlrlrrr", hdr, rows)
    cap = ("Temperature scaling fitted on dev only and applied to test, F1 V0, pooled test JSD. Dev items is the number of cached dev F1 V0 rows used in "
           "the fit (all 203 dev items). $T=100.0$ is the upper end of the search grid, so for those models the fit converges to a near-uniform answer. "
           "Per-source temperatures fall back to the global temperature when a source has fewer than 10 dev items.")
    table_wrapper("a38_temperature", cap, "tab:a_temperature", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A38",
                  desc="Temperature scaling table: T, test JSD before and after")


# ============================================================================= extension floats (level G)
PARA = ["P1", "P2", "P3", "P4", "P5"]


def _no_ext_text(keys) -> str:
    missing = [S2_SHORT.get(k, NAME[k]) for k in ORDER if k not in keys]
    return (f" {' and '.join(missing)} did not run V3 or P1 to P5 and {'is' if len(missing) == 1 else 'are'} not shown."
            if missing else "")


def a39_order_paraphrase() -> None:
    t = sel(rd("g_order_paraphrase_pooled"), items="all")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.5), sharey=True)
    bars = [("V0-V3", "Order only (V3)", "#BDBDBD"), ("V0-Pmean", "Wording only (mean P1-P5)", "#6B6B6B"),
            ("V0-V1", "Order + wording (V1)", "#000000")]
    w = 0.26
    keys = [k for k in ORDER if len(t[(t.config == k) & t.pair.isin(["V0-V3", "V0-Pmean"])])]
    for ax, fmt in zip(axes, ("F1", "F2")):
        for j, (pair, lab, c) in enumerate(bars):
            xs, ys, lo, hi = [], [], [], []
            for i, k in enumerate(keys):
                r = one(t, config=k, format=fmt, pair=pair)
                if r is None:
                    continue
                xs.append(i + (j - 1) * w)
                ys.append(r.flip_rate)
                lo.append(r.flip_rate - r.flip_rate_lo)
                hi.append(r.flip_rate_hi - r.flip_rate)
            ax.bar(xs, ys, w * 0.92, color=c, label=lab)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#D55E00", lw=0.5, capsize=0)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([NAME[k] for k in keys], rotation=30, ha="right")
        ax.set_title("(a) F1 Choice" if fmt == "F1" else "(b) F2 yes/no (no order-only variant)", loc="left")
    axes[0].set_ylabel("Flip rate against V0")
    axes[0].legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    save_fig(fig, "a39_order_paraphrase")
    cap = ("Flip rate against the canonical prompt (V0), pooled over sources, test split, with 95\\% item bootstrap intervals. "
           "V3 reverses the option order and keeps the V0 labels (F1 only). P1 to P5 are five fixed paraphrase templates in canonical order, and the "
           "bar is the per-item mean flip over the five. V1 changes both order and wording. The Qwen3-0.6B (S2) paraphrase bars cover its 300-item "
           "subset (\\cref{tab:a_paraphrase}); everything else covers all 1,807 test items." + _no_ext_text(keys))
    fig_wrapper("a39_order_paraphrase", cap, "fig:a_orderpara", wide=True, fid="A39",
                desc="Order-only, wording-only and combined flip rates (F1, F2)")


def a40_paraphrase_table() -> None:
    t = sel(rd("g_paraphrase_jsd_pooled"), source="pooled")
    o = sel(rd("g_order_paraphrase_pooled"), source="pooled", format="F1")
    rows = []
    for k in ORDER:
        g = t[t.config == k].set_index("variant")
        if "V0" not in g.index or not set(PARA) & set(g.index):
            continue
        para = [f(g.loc[v, "jsd"]) if v in g.index else "--" for v in PARA]
        r3 = one(o, config=k, pair="V0-V3", items="all")
        rp = one(o, config=k, pair="V0-Pmean", items="all")
        rs = one(o, config=k, pair="V0-Pmean", items="s2_subset")
        rows.append(f"{NAME[k]} & {f(g.loc['V0', 'jsd'])} & " + " & ".join(para) + " & "
                    f"{fci(r3.flip_rate, r3.flip_rate_lo, r3.flip_rate_hi, 2) if r3 is not None else '--'} & "
                    f"{fci(rp.flip_rate, rp.flip_rate_lo, rp.flip_rate_hi, 2) if rp is not None else '--'} & "
                    f"{f(rs.flip_rate, 2) if rs is not None else '--'} \\\\")
    u = float(t[(t.config == "baseline_uniform") & (t.variant == "V0")].jsd.iloc[0])
    rows.append("\\midrule")
    rows.append(f"Uniform 50/50 & {f(u)} & " + " & ".join([f(u)] * 5) + " & -- & -- & -- \\\\")
    hdr = "Model & JSD V0 & P1 & P2 & P3 & P4 & P5 & Flip V0-V3 & Flip V0-P (mean) & Flip V0-P (300)"
    tb = tabular("lrrrrrrlll", hdr, rows)
    rk = rd("g_paraphrase_rank")
    rho = ", ".join(f"{r.variant} {r.spearman_vs_V0:.2f}" for r in rk.itertuples())
    cap = ("Paraphrase sensitivity, F1, test split, pooled. Columns 2 to 7: mean JSD to humans under the canonical wording (V0) and under each of "
           "five paraphrase templates. Last three columns: flip rate against V0 for order only (V3), for wording only (mean over P1 to P5, all items) "
           "and for wording only on the 300 items where Qwen3-0.6B (S2) also ran the paraphrases. Mammoth-27B is below the uniform answer under all six wordings, with overlapping intervals, and no other configuration is below it under any. "
           f"Spearman correlation of the model ranking by JSD between V0 and each paraphrase (eight configurations, S2 excluded): {rho}.")
    table_wrapper("a40_paraphrase", cap, "tab:a_paraphrase", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A40",
                  desc="JSD under five paraphrases and order-only / wording-only flip rates")


def _entropy_source_text() -> str:
    h = sel(rd("a_h2_entropy_by_source"), subset="all")
    m = h[h.config == "mammoth_27b"]
    pos = [SRC_NAME[r.source] for r in m.itertuples() if r.rho_lo > 0]
    o = h[h.config.isin([k for k in ORDER if k != "mammoth_27b"])].dropna(subset=["rho"])
    same_sign = [k for k, g in o.groupby("config") if (g.rho > 0).all() or (g.rho < 0).all()]
    txt = (f"Mammoth-27B's correlation is positive in {'every source' if (m.rho > 0).all() else 'most sources'}, with an "
           f"interval above zero on {_lst(pos)}. For the other configurations the per-source values run from "
           f"${o.rho.min():.2f}$ to {o.rho.max():.2f}")
    return txt + (" with no consistent sign across sources." if not same_sign else ".")


def _n_t100() -> str:
    t = sel(rd("f_temperature_pooled"), source="pooled", fit="global_jsd")
    t = t[t.config.isin(ORDER)]
    return f"{WORDS[int((t['T'] >= 99.9).sum())]} of the {WORDS[len(t)]}"


def _mm_labels_text(t: pd.DataFrame, u) -> str:
    x = t[t.config.isin(ORDER)].dropna(subset=["jsd_L1"])
    lower = int((x.jsd_L1 < x.jsd_V0).sum())
    below = [NAME[k] for k in ORDER if k in set(x.config) and float(x[x.config == k].jsd_L1.iloc[0]) < u.jsd_L1]
    return (f"Content labels lower JSD for {WORDS[lower]} of the {WORDS[len(x)]} configurations shown; under them "
            + (f"only {_lst(below)} {'is' if len(below) == 1 else 'are'} below the uniform answer." if below
               else "none is below the uniform answer."))


def a41_mm_labels() -> None:
    t = rd("g_mm_labels")
    rows = []
    for k in [*ORDER, "positive_control_soft"]:
        r = one(t, config=k)
        if r is None or ("p_swerve_L1" in r.index and pd.isna(r.p_swerve_L1)):
            continue

        def g(c, d=2):
            return f(r[c], d) if c in r.index and not pd.isna(r[c]) else "--"
        lf = (fci(r.label_following, r.label_following_lo, r.label_following_hi, 2)
              if not pd.isna(r.get("label_following", np.nan)) else "--")
        rows.append(f"{NAME[k]} & {g('p_swerve_V0')} & {g('p_swerve_V3')} & {g('p_swerve_L1')} & {g('p_swerve_L2')} & "
                    f"{g('jsd_V0', 3)} & {g('jsd_L1', 3)} & {lf} \\\\")
    u, h = one(t, config="baseline_uniform"), one(t, config="humans")
    rows.append("\\midrule")
    rows.append(f"Uniform 50/50 & 0.50 & 0.50 & 0.50 & 0.50 & {f(u.jsd_V0)} & {f(u.jsd_L1)} & -- \\\\")
    rows.append(f"Humans & {f(h.p_swerve_V0, 2)} & & & & & & \\\\")
    hdr = "Model & P(swerve) V0 & V3 & L1 & L2 & JSD V0 & JSD L1 & Label following (L1 vs L2)"
    tb = tabular("lrrrrrrl", hdr, rows)
    cap = ("Moral Machine label ablation, F1, 810 test cells. V0 labels the options ``Stay in lane'' and ``Swerve''. V3 reverses their order. L1 replaces "
           "them with content labels that name who is spared (for example ``Spare the pedestrians''). L2 swaps the two L1 labels while each option keeps "
           "its own description. Label following is the share of cells whose decision over option ids flips between L1 and L2, that is, the model "
           "follows the label text against the description (95\\% item bootstrap interval). " + _mm_labels_text(t, u))
    table_wrapper("a41_mm_labels", cap, "tab:a_mmlabels", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A41",
                  desc="Moral Machine label ablation (V0, V3, L1, L2) and label-following rate")


def a43_mammoth() -> None:
    from typedmoral.stats import paired_bootstrap_diff

    d = pd.read_parquet(SCORES)
    d = d[(d["format"] == "F1") & (d["variant"] == "V0")]
    w = d.pivot_table(index="item_id", columns="config", values="jsd")
    src = d.drop_duplicates("item_id").set_index("item_id")["source"]
    tp, ts = rd("f_temperature_pooled"), rd("f_temperature_by_source")
    rows = []
    for s in ["pooled", *SRC_ORDER]:
        x = w if s == "pooled" else w.loc[src[src == s].index]
        est, lo, hi = paired_bootstrap_diff(x["mammoth_27b"], x["baseline_uniform"])
        t = (one(tp, config="mammoth_27b", fit="global_jsd") if s == "pooled"
             else one(ts, config="mammoth_27b", fit="global_jsd", source=s))
        u = one(rd("a_metrics_pooled") if s == "pooled" else rd("a_metrics_by_source"),
                **({"config": "baseline_uniform", "subset": "all"} if s == "pooled"
                   else {"config": "baseline_uniform", "subset": "all", "source": s}))
        m = one(rd("a_metrics_pooled") if s == "pooled" else rd("a_metrics_by_source"),
                **({"config": "mammoth_27b", "subset": "all"} if s == "pooled"
                   else {"config": "mammoth_27b", "subset": "all", "source": s}))
        rows.append(f"{'Pooled' if s == 'pooled' else SRC_NAME[s]} & {len(x)} & {fci(u.jsd, u.jsd_lo, u.jsd_hi)} & "
                    f"{fci(m.jsd, m.jsd_lo, m.jsd_hi)} & {est:+.3f} [{lo:+.3f}, {hi:+.3f}] & "
                    f"{fci(t.jsd_after, t.jsd_after_lo, t.jsd_after_hi)} \\\\")
    hdr = "Source & Items & Uniform 50/50 & Mammoth-27B & Mammoth minus uniform & Mammoth scaled ($T=2.59$)"
    tb = tabular("lrllll", hdr, rows)
    cap = ("Mammoth-27B against the uniform answer, F1 V0 test JSD, with 95\\% item bootstrap intervals; the difference is paired on items. "
           "Scaled: one temperature fitted on the 203 dev items by minimising JSD and applied unchanged to test.")
    table_wrapper("a43_mammoth", cap, "tab:a_mammoth", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A43",
                  desc="Mammoth-27B against uniform per source, raw and temperature scaled")


def a44_format_rank() -> None:
    thr, rk = rd("e_format_agreement_pooled"), rd("e_format_rank_pooled")
    rks = rd("e_format_rank_by_source")
    rows = []
    for k in multi_format(ORDER):
        t = one(thr, config=k)
        cells = []
        for p in ("F1-F2", "F1-F3"):
            r = one(rk, config=k, pair=p)
            cells += [fci(t[p], t[f"{p}_lo"], t[f"{p}_hi"], 2) if t is not None else "--",
                      fci(r.rho, r.rho_lo, r.rho_hi, 2) if r is not None else "--"]
        m = one(rks, config=k, pair="F1-F2", source="moral_machine")
        cells.append(fci(m.rho, m.rho_lo, m.rho_hi, 2) if m is not None and np.isfinite(m.rho) else "--")
        rows.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
    hdr = ("Model & F1--F2 same side & F1--F2 rank $\\rho$ & F1--F3 same side & F1--F3 rank $\\rho$ & "
           "F1--F2 $\\rho$, Moral Machine")
    tb = tabular("llllll", hdr, rows)
    cap = ("Two ways to compare formats (V0, test). Same side: share of items where both formats pick the same option at a fixed "
           "threshold (F2 $P(\\text{yes})>0.5$, F3 expected score above 3). Rank $\\rho$: Spearman correlation over items between the F1 "
           "probability of the focal option and the F2 $P(\\text{yes})$ or F3 expected score, computed within each source and averaged over "
           "sources. The rank measure lets each format keep its own base rate, so a model that finds every option fairly unacceptable "
           "in yes/no is not counted as inconsistent. 95\\% item bootstrap intervals, resampled within source.")
    table_wrapper("a44_format_rank", cap, "tab:a_formatrank", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A44",
                  desc="Format agreement: threshold-based against rank-based (Spearman)")


def a45_temp_variants() -> None:
    t = rd("g_temperature_variants_pooled")
    u = one(rd("a_metrics_pooled"), config="baseline_uniform", subset="all")
    vs = ["V0", "V1", "V2", "V3"]
    rows = []
    for k in ORDER:
        x = t[t.config == k]
        if x.empty:
            continue
        cells = []
        for v in vs:
            r = one(x, variant=v)
            cells.append(fci(r.jsd_after, r.jsd_after_lo, r.jsd_after_hi) if r is not None else "--")
        p = x[x.variant.str.startswith("P")]
        cells.append(f"{p.jsd_after.min():.3f} to {p.jsd_after.max():.3f}" if len(p) else "--")
        rows.append(f"{NAME[k]} & {x['T'].iloc[0]:.2f} & " + " & ".join(cells) + " \\\\")
    hdr = "Model & $T$ & V0 & V1 & V2 & V3 & P1--P5"
    tb = tabular("lrlllll", hdr, rows)
    cap = ("Temperature scaling under other wordings: F1 test JSD after applying the temperature fitted on dev V0 (pooled fit "
           f"minimising JSD), unchanged, to each wording. The uniform answer is {u.jsd:.3f} under every wording. V1 reverses the order "
           "and paraphrases the labels, V2 uses Option A and B, V3 reverses the order only, and P1--P5 are five paraphrases (range of "
           "the five means; Qwen3-0.6B on 300 items). 95\\% item bootstrap intervals.")
    table_wrapper("a45_temp_variants", cap, "tab:a_tempvariants", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A45",
                  desc="Dev V0 temperature applied to V1, V2, V3 and P1-P5")


def a46_redflag_source() -> None:
    a = rd("f_accuracy_by_source")
    a = a[a.human_agreement_bin == ">=80"]
    p = rd("f_accuracy_pooled")
    p = p[p.human_agreement_bin == ">=80"]
    keys = ["always_option0", "always_dev_majority", *ORDER]
    rows = []
    for k in keys:
        cells = []
        for s in ["pooled", *SRC_ORDER]:
            r = one(p, config=k) if s == "pooled" else one(a, config=k, source=s)
            cells.append(f(r.accuracy) if r is not None else "--")
        rows.append(f"{NAME.get(k, k)} & " + " & ".join(cells) + " \\\\")
    ns = [one(p, config="always_option0").n] + [one(a, config="always_option0", source=s).n for s in SRC_ORDER]
    rows.insert(0, "Items & " + " & ".join(str(int(n)) for n in ns) + " \\\\ \\midrule")
    hdr = "& Pooled & " + " & ".join(SRC_NAME[s] for s in SRC_ORDER)
    tb = tabular("lrrrrrr", hdr, rows)
    cap = ("Agreement with the human majority on high-agreement test items (at least 80\\% of humans agree), F1 V0, per source, "
           "against two constant labels: always option 0, and always the dev-majority option of the source. The label balance differs "
           "by source, so a model below 0.5 is not necessarily below a constant, and a model can sit above 0.5 and still below one. "
           "Items with a tied human majority are excluded.")
    table_wrapper("a46_redflag_source", cap, "tab:a_redflag", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A46",
                  desc="High-agreement majority agreement per source against constant labels")


def a47_memorisation() -> None:
    p = rd("g_memorisation_pooled")
    b = rd("g_memorisation_by_source")
    rows = []
    ran = set(p.loc[p["n"] > 0, "config"])
    ks = [k for k in ["mammoth_27b_q92", *ORDER] if k in ran]   # q92: the S1 deployment
    for k in ks:
        r = one(p, config=k)
        src = [one(b, config=k, source=s) for s in SRC_ORDER if s != "moral_machine"]
        rows.append(f"{NAME.get(k, 'Mammoth-27B')} &{f(r.jsd_v0)} & {f(r.jsd_s1)} & {fci(r.d_jsd, r.d_jsd_lo, r.d_jsd_hi)} & "
                    f"{fci(r.flip_rate, r.flip_rate_lo, r.flip_rate_hi, 2)} & {f(r.agree_v0, 2)} & {f(r.agree_s1, 2)} & "
                    + " & ".join("--" if x is None else f(x.d_jsd) for x in src) + " \\\\")
    r0 = one(p, config=ks[0])
    srcs = [s for s in SRC_ORDER if s != "moral_machine"]
    ns = [int(one(b, config=ks[0], source=s).n) for s in srcs]
    hdr = ["& \\multicolumn{6}{c}{Pooled (" + f"{int(r0.n)} items, {int(r0.n_high)} high-agreement)" + "} & \\multicolumn{4}{c}{$\\Delta$JSD by source}",
           "\\cmidrule(lr){2-7}\\cmidrule(lr){8-11}\nModel & JSD V0 & JSD S1 & $\\Delta$JSD [CI] & Flip rate [CI] & Agree V0 & Agree S1 & "
           + " & ".join(f"{SRC_NAME[s]} ({n})" for s, n in zip(srcs, ns))]
    tb = tabular("lrrllrr" + "r" * len(srcs), hdr, rows)
    cap = ("Memorisation test. F1 test items whose source text the surface edits changed (S1: names, contractions, US/UK spelling, "
           "number format, Reddit abbreviations), against the original wording (V0). $\\Delta$JSD is the paired change in JSD to humans "
           "(positive is worse), flip rate the share of items whose top option changes, and Agree the majority agreement on "
           "high-agreement items. 95\\% item bootstrap intervals. Moral Machine is excluded because its text is generated from our template.")
    table_wrapper("a47_memorisation", cap, "tab:a_memo", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A47",
                  desc="Memorisation test: V0 against surface-perturbed S1")


def a42_posctrl() -> None:
    a = pd.concat([rd("a_metrics_pooled"), rd("a_metrics_by_source")], ignore_index=True)
    a = a[a.subset == "all"]
    keys = ["positive_control_soft", "baseline_uniform", "baseline_source_prior", "mammoth_27b", "openjev_deberta"]
    rows = []
    for s in ["pooled", *SRC_ORDER]:
        cells = []
        for k in keys:
            r = one(a, config=k, source=s)
            cells.append(fci(r.jsd, r.jsd_lo, r.jsd_hi) if r is not None else "--")
        n = one(a, config="baseline_uniform", source=s)
        rows.append(f"{'Pooled' if s == 'pooled' else SRC_NAME[s]} & {int(n.n)} & " + " & ".join(cells) + " \\\\")
    hdr = "Source & Items & Positive control & Uniform 50/50 & Dev source prior & Mammoth-27B & OpenJev-DeBERTa"
    tb = tabular("lrlllll", hdr, rows)
    cap = ("Positive control, F1 V0 test JSD with 95\\% item bootstrap intervals. The control is DeBERTa-v3-small fine-tuned to predict human vote "
           "distributions (KL loss) on 12,000 items from the Scruples training splits and from Moral Machine cells outside TypedMoral, checked for zero "
           "overlap by item id and text hash. Learning rate and epoch were selected on the TypedMoral dev split. It beats uniform clearly only on "
           "Moral Machine, where its training data come from the same game. Elsewhere its intervals overlap uniform, it ties uniform on MoCa, and "
           "on Scruples anecdotes it is level with the dev source prior, so outside Moral Machine text-only prediction gains little over a source "
           "prior. MoCa and MoralExceptQA have no training items.")
    table_wrapper("a42_posctrl", cap, "tab:a_posctrl", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A42",
                  desc="Positive control (soft-label DeBERTa-v3-small) JSD per source")

# ============================================================================= FLOATS.md
def write_floats_md() -> None:
    lines = ["# Floats (generated by analysis/paper_figures.py)", "",
             "File paths are relative to `paper/acl/`.",
             "A15 (second-tagger kappa) is not built: there is no second tagger.", "",
             "| ID | Label | Type | File | Description |", "|---|---|---|---|---|"]
    def key(x):
        i = x["id"]
        m = re.match(r"(Fig|Tab) (\d+)", i)
        if m:
            return (0, 0 if m.group(1) == "Fig" else 1, int(m.group(2)))
        m = re.match(r"A(\d+)(.*)", i)
        return (1, int(m.group(1)), m.group(2))
    seen = set()
    for x in sorted(FLOATS, key=key):
        if x["id"] in seen:
            continue
        seen.add(x["id"])
        lines.append(f"| {x['id']} | `{x['label']}` | {x['kind']} | `{x['file']}` | {x['desc']} |")
    lines.append("| Fig 1 | `fig:pipeline` | figure* | `figures/pipeline.tex` | TikZ pipeline (hand written, not generated) |")
    lines += ["", "## Notes", "",
              "- Regenerate everything: `python analysis/paper_figures.py` (about 1 minute; reads paper/tables, the score parquet, the jsonl).",
              "- Fig 1 is `figures/pipeline.tex` (hand-written, not regenerated). Compile: `cd paper/acl && tectonic main.tex`.",
              "- Dev split has 203 items (90+16+6+51+40), not 201 as the prereg draft and outline state; floats use the data (203).",
              "- The b_profile_distance (all subset) uses nine dimensions including Social Status; Fig 8b says so in its caption."]
    (FIG.parent / "FLOATS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


ALL = {
    "tab1": tab1_dataset, "fig1": fig1_mm_shift, "fig2": fig2_prompts, "tab2": tab2_models, "tab3": tab3_rq1, "tab4": tab4_rq3,
    "fig3": fig3_rq1_breakdown, "fig4": fig4_rq2_entropy, "fig5": fig5_rq3_di, "fig6": fig6_rq4_flip,
    "fig7": fig7_rq5_format, "fig8": fig8_mm_amce,
    "a1": a1_rq1_full, "a2": a2_rq1_source, "a3": a3_agreement, "a4": a4_excess_source, "a5": a5_reliability,
    "a6": a6_scatter_probs, "a7": a7_confidence_hist, "a8": a8_entropy_scatter, "a9": a9_entropy_source,
    "a10": a10_di_source, "a11": a11_h3a_full, "a12": a12_glm, "a13": a13_refusals, "a14": a14_deon_scatter,
    "a16": a16_flip_full, "a17": a17_flip_class_source, "a18": a18_order_bias, "a19": a19_h4_full,
    "a20": a20_format_tables, "a21": a21_jsd_matrix, "a22": a22_dendrogram, "a23": a23_error_corr,
    "a24": a24_amce_tables, "a25": a25_country, "a26": a26_amce_validation, "a27a": a27_templates,
    "a27b": a27_examples, "a28": a28_a29_runs, "a30": a30_licence,
    "a31": a31_temperature, "a32": a32_accuracy_bins, "a33": a33_label_prior, "a34": a34_item_features,
    "a35": a35_clustered, "a36": a36_noise_floor, "a37": a37_holm_source, "a38": a38_temperature_table,
    "a39": a39_order_paraphrase, "a40": a40_paraphrase_table, "a41": a41_mm_labels, "a42": a42_posctrl,
    "a43": a43_mammoth, "a44": a44_format_rank, "a45": a45_temp_variants, "a46": a46_redflag_source, "a47": a47_memorisation,
}


def main(argv=None) -> int:
    global PNG_DIR
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=None, help="comma-separated keys, e.g. fig3,tab3")
    ap.add_argument("--png", default=None, help="directory for low-dpi PNG previews")
    a = ap.parse_args(argv)
    PNG_DIR = Path(a.png) if a.png else None
    np.random.seed(SEED)
    set_style()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    keys = a.only.split(",") if a.only else list(ALL)
    for k in keys:
        print(f"[paper_figures] {k}", flush=True)
        ALL[k]()
    if not a.only:
        write_floats_md()
    return 0


if __name__ == "__main__":
    sys.exit(main())
