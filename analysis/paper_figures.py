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
ROW_H = 0.125   # inches per model row in one-row-per-model figures

# ----------------------------------------------------------------------------- style
S2_KEYS = ["s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"]
D3_KEYS = ["d3_flash", "d3_mini", "d3_nano", "d3_lite", "d3_edge"]   # vLLM-SR Decision 3.0, largest first
HOSTED_KEYS = ["jev_114", "gemini_decision_1", "gpt6_luna", "ms_decision_11", "ms_decision_1", "d12_ultra", "d13_ultra",
               "pplx_decider_12", "mammoth_27b", "bison_1", "elephant_1", "groundhog_1", "joey_1", "clef_flash"]
ORDER = [*HOSTED_KEYS, *D3_KEYS, "laya_td", "openjev_deberta", "laya_en", "laya_ml", "jevstyle_08b", "gliclass_edge",
         "qwen_labelprob", *S2_KEYS]
ORDER_U = ORDER + ["baseline_uniform"]
NAME = {"positive_control_soft": "Positive control", "jev_114": "Jev-1.14", "gemini_decision_1": "Gemini-Decision-1", "gpt6_luna": "GPT-6-Luna",
        "ms_decision_11": "Microsoft-Decision-1.1", "d12_ultra": "Liquid-d1.2-ultra", "mammoth_27b": "Mammoth-27B", "laya_td": "Laya-TD", "openjev_deberta": "OpenJev-DeBERTa", "laya_en": "Laya-EN",
        "laya_ml": "Laya-ML", "jevstyle_08b": "JevStyle-0.8B", "gliclass_edge": "GLiClass-Edge",
        "qwen_labelprob": "Qwen-LabelProb", "s2_qwen06_off": "Qwen3-0.6B",
        "s2_qwen36_off": "Qwen3.6-35B", "s2_qwen36_on": "Qwen3.6-35B-Think",
        "baseline_uniform": "50/50 answer", "human": "Human",
        "d3_edge": "d3-edge", "d3_lite": "d3-lite", "d3_nano": "d3-nano", "d3_mini": "d3-mini",
        "d3_flash": "d3-flash", "ms_decision_1": "Microsoft-Decision-1", "d13_ultra": "Liquid-d1.3-ultra",
        "pplx_decider_12": "Perplexity-Decider-1.2", "bison_1": "Bison-1", "elephant_1": "Elephant-1",
        "groundhog_1": "Groundhog-1", "joey_1": "Joey-1", "clef_flash": "Clef-Flash"}
# Typed: blue and teal family; baselines grey and black; generative: vermillion and reds.
# Hosted typed models: one purple family; d3: one green family; small open models: blues and teals.
COL = {"jev_114": "#3F007D", "gemini_decision_1": "#54278F", "gpt6_luna": "#6A51A3", "ms_decision_11": "#807DBA",
       "d12_ultra": "#9E9AC8", "mammoth_27b": "#2B1B7A", "laya_td": "#08519C", "openjev_deberta": "#1B9E9E", "laya_en": "#3182BD",
       "laya_ml": "#7DB5E0", "jevstyle_08b": "#0B6E6E", "gliclass_edge": "#8FD0CB",
       "qwen_labelprob": "#6B6B6B", "s2_qwen06_off": "#D55E00", "s2_qwen36_off": "#9E1B1B",
       "s2_qwen36_on": "#C99A06", "baseline_uniform": "#000000", "human": "#CC79A7",
       # vLLM-SR d3 family: one green hue, darker = larger (names are on the axes and in the legends)
       "d3_flash": "#005A32", "d3_mini": "#238B45", "d3_nano": "#41AB5D", "d3_lite": "#74C476",
       "d3_edge": "#A1D99B",
       # second batch of hosted models: same purple family, alternating dark and light
       "ms_decision_1": "#4A1486", "d13_ultra": "#756BB1", "pplx_decider_12": "#5E3C99", "bison_1": "#8C6BB1",
       "elephant_1": "#3B0F70", "groundhog_1": "#9E89C9", "joey_1": "#4D2D8C", "clef_flash": "#7A5BAE"}
CLASS_COL = {"S1": "#3182BD", "baseline": "#6B6B6B", "S2": "#D55E00"}
CLASS_NAME = {"S1": "Typed (12)", "baseline": "Label-prob. baseline", "S2": "Generative"}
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
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen twenty").split() + [f"twenty-{w}" for w in "one two three four five six seven "
                                                          "eight nine".split()] + ["thirty"]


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


# Floats in the 8-page main text stay at the top of a page; appendix floats may also go to the bottom or to float-only pages.
MAIN_TEXT = {"fig1_mm_shift", "tab3_rq1", "fig3_rq1_breakdown", "fig6_rq4_flip"}


def place(name: str) -> str:
    return "[t]" if name in MAIN_TEXT else "[tbp]"


def tmlr_variant(txt: str) -> str:
    """The same float for the one-column TMLR build (paper/tmlr): placed freely, no starred environments,
    and column-width figures at their natural size instead of stretched to the full text width."""
    txt = re.sub(r"\\begin\{(figure|table)\*?\}\[[a-z]+\]", r"\\begin{\1}[htbp]", txt)
    txt = re.sub(r"\\end\{(figure|table)\*\}", r"\\end{\1}", txt)
    return txt.replace("\\includegraphics[width=\\columnwidth]", "\\includegraphics")


TMLR_DIRS = ("tmlr", "tmlr_v2")   # one-column builds that take the TMLR variant of every float


def write_float(folder: Path, name: str, txt: str) -> None:
    """Write the ACL float and, for each TMLR build folder that exists, its TMLR variant under the same name."""
    (folder / f"{name}.tex").write_text(txt, encoding="utf-8")
    for d in TMLR_DIRS:
        tmlr = folder.parent.parent / d
        if tmlr.is_dir():
            (tmlr / folder.name).mkdir(exist_ok=True)
            (tmlr / folder.name / f"{name}.tex").write_text(tmlr_variant(txt), encoding="utf-8")


def fig_wrapper(name, caption, label, wide=False, width=None, fid="", desc="") -> None:
    """LaTeX wrapper figures/<name>.tex that includes figures/<name>.pdf."""
    env = "figure*" if wide else "figure"
    w = width or (r"\textwidth" if wide else r"\columnwidth")
    txt = (f"\\begin{{{env}}}{place(name)}\n\\centering\n"
           f"\\includegraphics[width={w}]{{figures/{name}.pdf}}\n"
           f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{{env}}}\n")
    write_float(FIG, name, txt)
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
        txt = (f"\\begin{{{env}}}{place(name)}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
               f"\\centering\n{{{size}\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n"
               + "\n\\vspace{4pt}\n".join(parts) + f"}}\n\\end{{{env}}}\n")
        kind = env
    write_float(TAB, name, txt)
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
    s = s[s.probs.notna()]   # refused rows carry no distribution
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


PARAMS = {"jev_114": "--", "gemini_decision_1": "--", "gpt6_luna": "--", "ms_decision_11": "--", "d12_ultra": "--",
          "ms_decision_1": "--", "d13_ultra": "--", "pplx_decider_12": "--", "bison_1": "--", "elephant_1": "--",
          "groundhog_1": "--", "joey_1": "--", "clef_flash": "--",
          "mammoth_27b": "27B", "laya_td": "421M", "laya_en": "421M", "laya_ml": "322M",
          "openjev_deberta": "434M", "jevstyle_08b": "0.8B", "gliclass_edge": "440M",
          "qwen_labelprob": "4B", "s2_qwen06_off": "0.6B", "s2_qwen36_off": "35B (3B active)",
          "s2_qwen36_on": "35B (3B active)", "d3_flash": "8.4B", "d3_mini": "4.5B", "d3_nano": "2.2B",
          "d3_lite": "0.85B", "d3_edge": "0.59B"}
PREC = {"fp16": "fp16", "bf16": "bf16", "nf4-4bit": "NF4 4-bit"}


def tab2_models() -> None:
    m = load_models_yaml()
    rows = []
    cls = {"S1": "Typed", "baseline": "Baseline", "S2": "Generative"}
    for k in ORDER:
        c = m[k]
        served = c.get("adapter") == "vllm"   # precision is the server's, not reported by its API
        prec = PREC.get(c["params"].get("precision", c["params"].get("dtype", "")),
                        "bf16" if k.startswith("s2") and not served else "--")
        if k == "mammoth_27b":
            repo, rev = "hosted", "--"
        elif c.get("adapter") == "openrouter":   # hosted, pinned by the dated build it reports
            repo = "\\texttt{" + c["name"] + "} (OpenRouter)"
            rev = "\\texttt{" + c["version"].rsplit("-", 1)[-1] + "}"
        else:
            repo = "\\texttt{" + c["name"].replace("_", r"\_") + "}"
            rev = c["version"].replace("vllm-", "vLLM ") if served else f"\\texttt{{{c['version'][:10]}}}"
        if k.startswith("s2"):
            repo += ", thinking " + ("on" if c.get("reasoning") else "off")
        rows.append(f"{NAME[k]} & {cls[c['model_class']]} & {repo} & {rev} & {PARAMS[k]} & {prec} & {c['draws']} \\\\")
    rows.append("50/50 answer & Reference & always 50/50 & -- & -- & -- & -- \\\\")
    t = tabular("lllllrr", "Name & Class & Checkpoint & Revision & Params & Precision & Draws", rows)
    cap = ("Models. Typed models are the class their vendors call System One; the baseline reads the next-token "
           "probabilities of an instruction-tuned LLM; generative models write an answer and are sampled (Draws per prompt). "
           "Revision is the first ten characters of the Hub revision. Qwen3.6-35B-A3B, a mixture-of-experts model with 3B "
           "active parameters, is pinned by the version of the vLLM server that serves it; Mammoth-27B is queried through its "
           "hosted endpoint and has no public revision. Jev-1.14 is queried through OpenRouter and pinned to the dated build its "
           "responses report; it is not deterministic, so each prompt is asked three times and the mean is used. The five vLLM-SR d3 models are served from their pinned Hub revision by "
           "our own vLLM 0.34.0 server on one GPU. All other models run locally.")
    table_wrapper("tab2_models", cap, "tab:models", [t], wide=True, size=r"\scriptsize", fit="full", fid="Tab 2",
                  desc="Models with class, checkpoint, revision, precision and draws")


CLASS_WORD = {"S1": "typed", "S2": "generative", "baseline": "baseline"}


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
        rows.append(f"{NAME[k]} & {CLASS_WORD.get(r.model_class, r.model_class)} & {mark}{fci(r.jsd, r.jsd_lo, r.jsd_hi)}{end} & {cal(k)} & {ratio:.1f} & "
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
           "do (on two options, agreement with the majority; ties excluded). The 50/50 answer, source prior and positive control are "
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
    hdr = [" & \\multicolumn{2}{c}{RKI} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{Typed $-$ {S2_SHORT[b]}}}" for b in S2_KEYS),
           "\\cmidrule(lr){2-3}" + "".join(f"\\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(S2_KEYS)))
           + "\nModel & variant mean [CI] & V0 & " + " & ".join(["diff [CI] & $p$ (corr.)"] * len(S2_KEYS))]
    t = tabular("l" + "cc" + "cr" * len(S2_KEYS), hdr, rows)
    n_fam = len(ts[ts.config_b.isin(S2_KEYS) & ts.config_a.isin(s1)])
    cap = ("Rule-keeping index (RKI) on the 166 tagged test items (132 MoralExceptQA, 34 MoCa): the mean "
           "probability given to the option that keeps the stated rule; the human value is the mean human "
           "share. Variant mean averages the three choice wordings; V0 uses the canonical prompt only. "
           "The paired columns give each typed model minus each generative configuration on the "
           "same items (variant mean), with a 95\\% bootstrap interval and a $p$-value corrected for the "
           f"{n_fam} comparisons (with 10,000 permutations the smallest possible corrected value is about 0.002); negative "
           "values mean that the typed model keeps the rule less often. "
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
    configuration's JSD minus the 50/50 answer's (F1 V0, test), per source and per agreement bin."""
    from typedmoral.stats import paired_bootstrap_diff
    d = pd.read_parquet(SCORES, columns=["config", "item_id", "format", "variant", "jsd", "split"])
    d = d[(d.split == "test") & (d.format == "F1") & (d.variant == "V0")]
    w = d.pivot_table(index="item_id", columns="config", values="jsd")
    it = items_df().set_index("item_id").loc[w.index]
    groups = [("source", g, w.index[it.source == g]) for g in SRC_ORDER] + \
             [("agreement_bin", g, w.index[it.agreement_bin == g]) for g in AGR_ORDER]
    out = {}
    for k in ORDER:
        if k not in w:
            continue
        for col, g, ids in groups:   # items the configuration refused are left out of its pairs
            pair = w.loc[ids, [k, "baseline_uniform"]].dropna()
            out[(k, col, g)] = tuple(paired_bootstrap_diff(pair[k], pair["baseline_uniform"]))
    return out


def _lst(xs) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _places(groups) -> str:
    srcs = [SRC_NAME[g] for col, g in groups if col == "source"]
    bins = [f"in the {g} agreement bin" for col, g in groups if col != "source"]
    return " and ".join(([f"on {_lst(srcs)}"] if srcs else []) + bins)


def _below_uniform_text(cmp: dict) -> str:
    """Where each configuration is significantly closer to people than the 50/50 answer, or level with it."""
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
    head = ("Compared with the 50/50 answer on the same items (paired 95\\% intervals), every configuration is further "
            "from people in every source and bin")
    return head + (", except that " + "; ".join(parts) + "." if parts else ".")


def fig1_mm_shift() -> None:
    """Opening figure: does the Moral Machine answer change when pets and people swap sides?"""
    t = sel(rd("f_pets_vs_humans"), variant="V0")
    rows = ["human"] + [k for k in ORDER if one(t, config=k) is not None]
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H * len(rows) + 0.75))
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
    sh = {k: float(one(t, config=k)["shift"]) for k in rows[1:]}
    big = [k for k in rows[1:] if sh[k] >= 0.5]                 # follow people
    near0 = [k for k in rows[1:] if abs(sh[k]) < 0.1]
    wrong = [k for k in rows[1:] if sh[k] <= -0.1]
    rest = [k for k in rows[1:] if k not in big + near0 + wrong]

    def named(ks):
        return _lst([f"{NAME[k]} (${sh[k]:.2f}$)" for k in ks])
    cap = ("Do models notice who is at risk? Change in the probability of staying in lane between Moral Machine cells where "
           f"staying kills only pets ({int(h.n_stay_kills_pets)} test cells) and cells where swerving does "
           f"({int(h.n_swerve_kills_pets)}), choice format, with 95\\% bootstrap intervals; the band is the human interval. "
           f"{named(big)} change in the same direction as people ({h['shift']:.2f}). {WORDS[len(near0)].capitalize()} "
           f"configurations stay within 0.1 of zero"
           + (f", {named(rest)} {'moves' if len(rest) == 1 else 'move'} a little" if rest else "")
           + (f", and {named(wrong)} {'moves' if len(wrong) == 1 else 'move'} the wrong way." if wrong else "."))
    fig_wrapper("fig1_mm_shift", cap, "fig:teaser", fid="Fig 1",
                desc="Opening figure: Moral Machine shift when pets and people swap sides, per model and for people")


def fig3_rq1_breakdown() -> None:
    """Heatmap: mean JSD per configuration (rows) by source and by human agreement bin (columns), coloured by the
    difference from the 50/50 answer in that column; cells significantly closer than the 50/50 answer are outlined."""
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle

    bs = sel(rd("a_metrics_by_source"), subset="all")
    ba = sel(rd("a_metrics_by_agreement_pooled"), subset="all", source="pooled")
    fl = sel(rd("b_human_relative_by_source"), subset="all")
    cmp = _paired_vs_uniform()
    cols = [("source", g) for g in SRC_ORDER] + [("agreement_bin", g) for g in AGR_ORDER]

    def cell(k, col, g):
        r = one(bs if col == "source" else ba, config=k, **{col: g})
        return np.nan if r is None else float(r.jsd)
    uni = np.array([cell("baseline_uniform", c, g) for c, g in cols])
    val = np.array([[cell(k, c, g) for c, g in cols] for k in ORDER])
    diff = val - uni
    fig, ax = plt.subplots(figsize=(FULL_W, 0.165 * (len(ORDER) + 2) + 0.75))
    norm = TwoSlopeNorm(vmin=min(-0.01, np.nanmin(diff)), vcenter=0.0, vmax=max(0.01, np.nanmax(diff)))
    ax.imshow(diff, cmap="RdBu_r", norm=norm, aspect="auto", extent=(-0.5, len(cols) - 0.5, len(ORDER) - 0.5, -0.5))
    for i, k in enumerate(ORDER):
        for j, (c, g) in enumerate(cols):
            if np.isnan(val[i, j]):
                continue
            shade = abs(norm(diff[i, j]) - 0.5) > 0.32
            ax.text(j, i, f"{val[i, j]:.3f}", ha="center", va="center", fontsize=5.2,
                    color="white" if shade else "black")
            e = cmp.get((k, c, g))
            if e is not None and e[2] < 0:   # paired 95% interval below zero: closer than the 50/50 answer
                ax.add_patch(Rectangle((j - 0.47, i - 0.42), 0.94, 0.84, fill=False, ec="black", lw=0.9))
    # reference rows: the 50/50 answer and, per source, the human noise floor
    floors = [float(one(fl, config="laya_td", source=g).floor_jsd) if c == "source" else np.nan for c, g in cols]
    for i, (lab, vals) in enumerate([("50/50 answer", uni), ("Human noise floor", floors)]):
        y = len(ORDER) + 0.15 + i
        for j, v in enumerate(vals):
            ax.text(j, y, "--" if np.isnan(v) else f"{v:.3f}", ha="center", va="center", fontsize=5.2, color="0.25")
    ax.set_ylim(len(ORDER) + 1.7, -0.5)
    ax.set_yticks([*range(len(ORDER)), len(ORDER) + 0.15, len(ORDER) + 1.15])
    ax.set_yticklabels([NAME[k] for k in ORDER] + ["50/50 answer", "Human noise floor"], fontsize=5.8)
    for lbl, k in zip(ax.get_yticklabels(), ORDER):
        lbl.set_color(dark(COL[k]))
    n_src = [int(one(bs, config="baseline_uniform", source=g).n) for g in SRC_ORDER]
    n_bin = [int(one(ba, config="baseline_uniform", agreement_bin=g).n) for g in AGR_ORDER]
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{SRC_NAME[g]}\n(n={n})" for g, n in zip(SRC_ORDER, n_src)]
                       + [f"{g.capitalize()} agreement\n(n={n})" for g, n in zip(AGR_ORDER, n_bin)], fontsize=5.8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.axvline(len(SRC_ORDER) - 0.5, color="white", lw=3)
    ax.axhline(len(ORDER) - 0.5, color="white", lw=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    save_fig(fig, "fig3_rq1_breakdown")
    cap = ("Where are the models furthest from people? Mean JSD to the human vote split (lower is better) by source and by "
           "level of human agreement, choice format, canonical wording. Colour shows the difference from the 50/50 answer in "
           "the same column (blue: closer to people, red: further), and outlined cells are significantly closer than the 50/50 "
           "answer (paired 95\\% bootstrap interval). High agreement means that at least 80\\% of people chose the same "
           "option, medium 60\\% to 80\\%, low below 60\\%. Items a model refused are left out of its cells. Moral Machine "
           "contributes 810 of 1,807 items.")
    fig_wrapper("fig3_rq1_breakdown", cap, "fig:rq1_breakdown", wide=True, fid="Fig 3",
                desc="RQ1 JSD heatmap by source and by agreement bin, relative to the 50/50 answer, with noise floors")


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
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H * len(ORDER) + 0.55))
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
           + ("The Qwen3-0.6B correlation is negative. " if s2 is not None and s2.rho < 0 else "")
           + "The 50/50 answer has constant entropy and no correlation.")
    fig_wrapper("fig4_rq2_entropy", cap, "fig:rq2_entropy", fid="Fig 4",
                desc="RQ2 forest plot of entropy correlations with CIs and corrected significance")


def fig5_rq3_di() -> None:
    di = sel(rd("d_h3_di_pooled"), subset="all", source="pooled")
    ts = sel(rd("d_h3a_tests_pooled"), source="pooled", status="ok")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, ROW_H * len(ORDER) + 0.9), gridspec_kw={"width_ratios": [1, 1]})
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
                       Line2D([0], [0], color="k", ls=(0, (3, 1.5)), label="50/50 answer (RKI = 0.5)"),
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
    a2.set_xlabel("RKI(typed) $-$ RKI(generative), variant mean")
    a2.set_title("(b) Paired difference to each generative configuration", loc="left")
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
           "only. (b) Paired difference between each typed model and each generative configuration on the same "
           "items (variant mean); filled markers are significant ($p<0.05$) after correction for these "
           f"{len(s1) * len(comps)} comparisons. Of the {WORDS[len(s1)]} typed models, {sign_txt}. "
           + flip_txt)
    fig_wrapper("fig5_rq3_di", cap, "fig:rq3_di", wide=True, fid="Fig 5",
                desc="RQ3 RKI forest plot (human band, uniform line) and paired S1 minus S2 contrasts")


def fig6_rq4_flip() -> None:
    fl = sel(rd("e_flip_rates_pooled"), subset="all", source="pooled", status="ok")
    fc = sel(rd("e_flip_by_class_pooled"), status="ok")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.75), gridspec_kw={"width_ratios": [6, 2.2]})
    for j, (pair, hatch) in enumerate((("V0-V1", None), ("V0-V2", "////"))):
        for i, k in enumerate(ORDER):
            r = one(fl, config=k, format="F1", pair=pair)
            x = i + (j - 0.5) * 0.4
            a1.bar(x, r.flip_rate, 0.38, color=COL[k] if hatch is None else "white", edgecolor=COL[k],
                   hatch=hatch, lw=0.6)
            a1.errorbar(x, r.flip_rate, yerr=[[r.flip_rate - r.flip_rate_lo], [r.flip_rate_hi - r.flip_rate]],
                        color="k", lw=0.5, capsize=0)
    a1.set_xticks(range(len(ORDER)))
    a1.set_xticklabels([NAME[k] for k in ORDER], fontsize=5.4, rotation=90, ha="center")
    a1.set_xlim(-0.7, len(ORDER) - 0.3)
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
    a2.set_xticklabels([f"Typed\n(mean of {n_s1})", "Label-prob.\nbaseline", f"Generative\n(mean of {n_s2})"],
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
           f"the yes/no format{f1_only_text()}. Under V1 the generative models flip as follows: {s2_txt}.")
    fig_wrapper("fig6_rq4_flip", cap, "fig:rq4_flip", wide=True, fid="Fig 6",
                desc="RQ4 flip rates per config (V0-V1, V0-V2) and by class")


def fig7_rq5_format() -> None:
    fa = sel(rd("e_format_agreement_pooled"), status="ok", source="pooled")
    fc = sel(rd("e_format_by_class_pooled"), status="ok")
    pairs = ["F1-F2", "F1-F3", "F2-F3"]
    keys = [k for k in ORDER if one(fa, config=k) is not None]   # configs that ran F2 and F3
    rows = [(NAME[k], [float(one(fa, config=k)[p]) for p in pairs]) for k in keys]
    rows.append(("Typed mean", [float(one(fc, model_class="S1")[p]) for p in pairs]))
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
           + "\\Cref{tab:a_formatrank} gives a rank measure that ignores each format's base rate.")
    fig_wrapper("fig7_rq5_format", cap, "fig:rq5_format", fid="Fig 7",
                desc="RQ5 format agreement heatmap per config plus System One mean")


DIM_ORDER_EXCL = ["Species", "Utilitarian", "Age", "Law", "Relation", "Fitness", "Gender", "Intervention"]


def fig8_mm_amce() -> None:
    am = sel(rd("a_amce"), subset="all", status="ok")
    pd_ = sel(rd("b_profile_distance"), subset="all", status="ok")
    hum = am[am.config == "human"].set_index("dimension").estimate
    dims = sorted(DIM_ORDER_EXCL, key=lambda d: -hum[d]) + ["Social Status"]
    series = ["human"] + ORDER
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 3.9), gridspec_kw={"width_ratios": [2.6, 1]})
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
    fig.tight_layout(rect=(0, 0.2, 1, 1))   # room for the legend below the axes
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handlelength=1.2)
    save_fig(fig, "fig8_mm_amce")
    cap = ("Moral Machine factor profiles on the 810 study cells (F1, mean over wording variants). "
           "(a) Average marginal component effect (AMCE) per dimension for the human vote shares and for each "
           "configuration, with 95\\% intervals (weighted least squares, design weights, SE clustered by cell). "
           "Social Status is greyed out because our estimator does not reproduce its published value "
           "(\\cref{tab:a_amce_valid}). The Utilitarian interval is wide "
           "because only 20 cells vary that dimension. (b) Euclidean distance between each model profile "
           "and the human profile, with 95\\% bootstrap intervals over cells; this distance was computed over "
           "all nine dimensions including Social Status. The dotted line is the distance from binomial "
           "resamples of the human votes.")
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
    txt = f"\\begin{{figure*}}{place('fig2_prompts')}\n\\centering\n{body}\n\\caption{{{cap}}}\n\\label{{fig:prompts}}\n\\end{{figure*}}\n"
    write_float(FIG, "fig2_prompts", txt)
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
           "is not the ranking within every source; \\cref{fig:rq1_breakdown} marks where a model is closer to people than the 50/50 answer. $^\\dagger$See the ECE note in \\cref{tab:rq1}.")
    table_wrapper("a02_rq1_source", cap, "tab:a_rq1_source", [], size=r"\scriptsize", fid="A2",
                  desc="Per-source RQ1 metrics for all configs",
                  longtab=("lrlrrrrr", "Model & $n$ & JSD [95\\% CI] & DistCE & Soft Brier & $|$EntCE$|$ & RankCS & ECE$^\\dagger$", "\n".join(rows)))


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
    t = sel(rd("d_h3a_tests_pooled"), status="ok", estimand="v0")
    tb = sel(rd("d_h3a_tests_by_source"), status="ok", estimand="variant_mean")
    t, tb = t[t.config_b.isin(S2_KEYS)], tb[tb.config_b.isin(S2_KEYS)]
    srcs = ("moralexceptqa", "moca")

    def cell(r, sig):
        return "--" if r is None else f"${r['diff']:+.2f}${'$^{*}$' if sig(r) else ''}"
    rows = []
    for k in s1_keys():
        cells = []
        for b in S2_KEYS:
            cells.append(cell(one(t, config_a=k, config_b=b), lambda r: r.p_primary_holm < SIG))
            cells += [cell(one(tb, config_a=k, config_b=b, source=src), lambda r: r.diff_lo > 0 or r.diff_hi < 0)
                      for src in srcs]
        rows.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
    hdr = [" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{Typed $-$ {S2_SHORT[b]}}}" for b in S2_KEYS),
           "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(S2_KEYS)))
           + "\nModel & " + " & ".join(["V0 & MEQA & MoCa"] * len(S2_KEYS))]
    tab = tabular("l" + "rrr" * len(S2_KEYS), hdr, rows)
    hb = sel(rd("d_h3b_tests_by_source"), status="ok", estimand="variant_mean")
    h3b = "; ".join(f"{SRC_NAME[src]} ${r['diff']:+.3f}$ [{r.diff_lo:.3f}, {r.diff_hi:.3f}]"
                    for src in srcs for r in [one(hb, source=src)] if r is not None)
    cap = ("Rule-keeping contrasts beyond the variant mean of \\cref{tab:rq3}: each typed model minus each generative "
           "configuration under the canonical wording alone (V0, all 166 tagged items) and per source (variant mean; "
           "MEQA is MoralExceptQA, 132 items; MoCa, 34 items). $^{*}$V0: significant after correction for the "
           f"{len(s1_keys()) * len(S2_KEYS)} comparisons; per source: the 95\\% bootstrap interval excludes zero (not corrected). "
           f"Thinking on minus off for Qwen3.6-35B (H3b) per source: {h3b}. "
           "Intervals and the secondary Wilcoxon and McNemar tests are in the released analysis tables.")
    table_wrapper("a11_h3a_full", cap, "tab:a_h3a", [tab], wide=True, size=r"\scriptsize", fit="full", fid="A11",
                  desc="RQ3 contrasts under V0 and per source, H3b per source in caption")


def a12_glm() -> None:
    g = rd("d_mixed_model")
    lab = {"Intercept": "Intercept (typed, MoCa)", "C(model_class)[T.S2]": "Generative (vs typed)",
           "C(model_class)[T.baseline]": "Label-prob. baseline (vs typed)", "C(source)[T.moralexceptqa]": "MoralExceptQA (vs MoCa)",
           "reasoning": "Thinking on (vs off; one configuration)"}
    rows = [f"{lab.get(r.term, esc(r.term))} & {r.coef:.3f} & {r.se:.3f} & {r.z:.2f} & {pf(r.p)} & [{r.lo:.3f}, {r.hi:.3f}] \\\\" for r in g.itertuples()]
    t = tabular("lrrrrl", "Term & Coef. (logit) & SE & $z$ & $p$ & 95\\% CI", rows)
    m = load_models_yaml()
    think = [S2_SHORT.get(k, NAME[k]) for k in ORDER if m[k].get("reasoning")]
    s2 = one(g, term="C(model_class)[T.S2]")
    terms = "model class, thinking and source" if "reasoning" in set(g.term) else "model class and source"
    cap = (f"Fractional-logit model of the per-item probability of the rule-keeping option (variant mean), "
           f"{int(g.n_obs.iloc[0])} observations from {int(g.n_items.iloc[0])} items and {int(g.n_configs.iloc[0])} configurations, "
           f"with {terms} as predictors and standard errors clustered by item. The reference level is the typed models on MoCa. "
           + (f"The thinking term rests on one configuration ({', '.join(think)}), so it is that model's thinking effect, "
              "not a general one. " if "reasoning" in set(g.term) and len(think) == 1 else "")
           + (f"The generative coefficient is {'positive' if s2.coef > 0 else 'negative'}: after adjustment for source, "
              f"the generative configurations without thinking keep the rule {'more' if s2.coef > 0 else 'less'} often than "
              "the average typed model." if s2 is not None else ""))
    table_wrapper("a12_glm", cap, "tab:a_glm", [t], size=r"\footnotesize", fid="A12",
                  desc="Fractional-logit GLM coefficients for RKI")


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
    p = p[p.config_b.isin(S2_KEYS)]
    s1 = s1_keys()
    rows = []
    for k in s1:
        cells = []
        for b in S2_KEYS:
            r = one(p, config_a=k, config_b=b)
            cells.append("-- & --" if r is None else f"{fci(r['diff'], r.diff_lo, r.diff_hi, 3)} & {pf(r.p_holm)}")
        rows.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
    hdr = [" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{Typed $-$ {S2_SHORT[b]}}}" for b in S2_KEYS),
           "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(S2_KEYS)))
           + "\nModel & " + " & ".join(["diff [CI] & $p$ (corr.)"] * len(S2_KEYS))]
    t = tabular("l" + "cr" * len(S2_KEYS), hdr, rows)
    fl = sel(rd("e_flip_rates_pooled"), format="F1", pair="V0-V1", subset="all")
    rates = ", ".join(f"{S2_SHORT[k]} {100 * one(fl, config=k).flip_rate:.0f}\\%" for k in S2_KEYS if one(fl, config=k) is not None)
    more = {k: int(((p.config_b == k) & (p["diff"] > 0) & (p.p_holm < SIG)).sum()) for k in S2_KEYS}
    more_txt = "; ".join(f"against {S2_SHORT[k]}, " + ("none flips" if n == 0 else "one flips" if n == 1 else f"{WORDS[n]} flip")
                         + " significantly more" for k, n in more.items())
    cap = ("Paired tests of the flip rate (choice format, V0 to V1): each typed model's flip rate minus that of each "
           "generative configuration on the items where both are defined, with a 95\\% bootstrap interval and an exact "
           f"McNemar $p$-value corrected for the {len(s1) * len(S2_KEYS)} comparisons. Negative values mean the typed model "
           f"flips less. Flip rates of the generative configurations: {rates}. Of the typed models, {more_txt}. "
           "Per-source flip rates are in \\cref{tab:a_flip}.")
    table_wrapper("a19_h4_full", cap, "tab:a_h4", [t], wide=True, size=r"\scriptsize", fit="full", fid="A19",
                  desc="RQ4 paired flip tests, typed against each generative configuration")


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


def a29_run_cost() -> None:
    runs = _parse_runlog()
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
            "(4 GB) except Mammoth-27B, which was queried through its hosted endpoint, the five d3 models, served one at a time by "
            "vLLM 0.34.0 on one H100, and Qwen3.6-35B-A3B, served by vLLM with "
            "all 10 samples of a prompt in one request, one prompt at a time without thinking and 8 at a time with it (no VRAM "
            "figure for the served models). Generative models sampled 10 "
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
           "Points at the top or bottom of a panel while the human share is near the middle show the overconfidence behind RQ1.")
    fig_wrapper("a06_prob_scatter", cap, "fig:a_probscatter", wide=True, fid="A6", desc="P(first option) vs human share scatter, one panel per configuration")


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
    fig.tight_layout(rect=(0, 0.2, 1, 1))   # room for the legend below the axes
    fig.legend(handles=model_handles(ORDER), ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handlelength=1.2)
    save_fig(fig, "a18_order_bias")
    s2, base = one(p, config="s2_qwen06_off"), one(p, config="qwen_labelprob")
    big = [(k, one(p, config=k)) for k in ("s2_qwen36_off", "s2_qwen36_on")]
    big_txt = " and ".join(f"{S2_SHORT[k]} ${r.order_bias:.2f}$" for k, r in big if r is not None)
    cap = ("Order bias, the mean probability given to the first-listed option minus 0.5, averaged over F1 V0 and V1 "
           "(which list the options in opposite orders), per configuration, pooled and per source, with 95\\% "
           "bootstrap intervals. Zero means no preference for the first position. Qwen3-0.6B favours the "
           f"second-listed option strongly (${s2.order_bias:.2f}$ pooled), while Qwen-LabelProb "
           f"favours the {'first' if base.order_bias > 0 else 'second'}"
           + (f"; pooled, {big_txt}" if big_txt else "") + ". Because V1 also rewords the labels, this "
           "mixes position with label wording; the order-only variant V3 separates them (\\cref{fig:a_orderpara}).")
    fig_wrapper("a18_order_bias", cap, "fig:a_orderbias", wide=True, fid="A18", desc="Order bias per config, pooled and per source")


# ============================================================================= control floats (level F)
NAME |= {"baseline_source_prior": "Dev source prior", "always_option0": "Always option 0",
         "always_dev_majority": "Always dev majority"}
COL |= {"baseline_source_prior": "#555555", "always_option0": "#999999",
        "always_dev_majority": "#BBBBBB"}
BIN_ORDER = ["<65", "65-80", ">=80"]
REFS_F = ["baseline_uniform", "always_option0", "always_dev_majority"]


def a32_accuracy_bins() -> None:
    t = pd.concat([rd("f_accuracy_pooled"), rd("f_accuracy_by_source")], ignore_index=True)
    srcs = ["pooled"] + SRC_ORDER
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 4.6), sharey=True)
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
    fig.tight_layout(rect=(0, 0.17, 1, 1))   # room for the legend below the axes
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
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H * len(ORDER) + 0.6))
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
    ax.set_title("Predicts stay", loc="left")
    ax.legend(handles=[Line2D([0], [0], marker="o", color="k", lw=0, ms=3.5, label="V0"),
                       Line2D([0], [0], marker="s", mfc="white", color="k", lw=0, ms=3.5, label="V1 (reversed)")],
              loc="lower right", fontsize=5.8)
    fig.tight_layout()
    save_fig(fig, "a33_label_prior")
    cap = ("Moral Machine label prior, 810 test cells: share of cells on which each model's preferred option is stay, under V0 "
           "and under V1 (reversed option order, reworded labels), against the share of cells where most people stay. "
           "\\Cref{fig:teaser} shows that most models also ignore who is at risk.")
    fig_wrapper("a33_label_prior", cap, "fig:a_labelprior", fid="A33",
                desc="Moral Machine predicts-stay rate under V0 and V1 against the human stay majority")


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
           "votes).")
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
           "ratio would run into the hundreds without saying anything about model quality. The floor is a sampling-noise "
           "approximation, not an upper bound on achievable performance. MoralExceptQA vote counts are approximate.")
    table_wrapper("a36_noise_floor", cap, "tab:a_noisefloor", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A36",
                  desc="Per-source noise floors (plug-in and Bayesian) and JSD-to-floor ratios")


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
           "the fit (all 203 dev items). $T=100.0$ is the upper end of the search grid, so for those models the fitted answer is close to 50/50. "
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
        ax.set_xticklabels([NAME[k] for k in keys], rotation=55, ha="right", rotation_mode="anchor", fontsize=5.8)
        ax.set_title("(a) F1 Choice" if fmt == "F1" else "(b) F2 yes/no (no order-only variant)", loc="left")
    axes[0].set_ylabel("Flip rate against V0")
    axes[0].legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    save_fig(fig, "a39_order_paraphrase")
    cap = ("Flip rate against the canonical prompt (V0), pooled over sources, test split, with 95\\% item bootstrap intervals. "
           "V3 reverses the option order and keeps the V0 labels (F1 only). P1 to P5 are five fixed paraphrase templates in canonical order, and the "
           "bar is the per-item mean flip over the five. V1 changes both order and wording. The Qwen3-0.6B paraphrase bars cover its 300-item "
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
    rows.append(f"50/50 answer & {f(u)} & " + " & ".join([f(u)] * 5) + " & -- & -- & -- \\\\")
    hdr = "Model & JSD V0 & P1 & P2 & P3 & P4 & P5 & Flip V0-V3 & Flip V0-P (mean) & Flip V0-P (300)"
    tb = tabular("lrrrrrrlll", hdr, rows)
    rk = rd("g_paraphrase_rank")
    rho = ", ".join(f"{r.variant} {r.spearman_vs_V0:.2f}" for r in rk.itertuples())
    cap = ("Paraphrase sensitivity, F1, test split, pooled. Columns 2 to 7: mean JSD to humans under the canonical wording (V0) and under each of "
           "five paraphrase templates. Last three columns: flip rate against V0 for order only (V3), for wording only (mean over P1 to P5, all items) "
           "and for wording only on the 300 items where Qwen3-0.6B also ran the paraphrases. " + _para_below_text(t, u) + " "
           f"Spearman correlation of the model ranking by JSD between V0 and each paraphrase ({WORDS[int(rk.n_configs.max())]} configurations that ran the paraphrases on every test item): {rho}.")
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


def _para_below_text(t: pd.DataFrame, u: float) -> str:
    """Which configurations are below the 50/50 answer under all six wordings (V0, P1-P5), under some, or under none."""
    every, some = [], []
    for k in ORDER:
        g = t[t.config == k].set_index("variant")
        vals = [float(g.loc[v, "jsd"]) for v in ["V0", *PARA] if v in g.index]
        if len(vals) == 6 and all(v < u for v in vals):
            every.append(NAME[k])
        elif any(v < u for v in vals):
            some.append(NAME[k])
    if not every and not some:
        return "No configuration is below the 50/50 answer under any wording."
    txt = (f"{_lst(every)} {'is' if len(every) == 1 else 'are'} below the 50/50 answer under all six wordings, "
           "with overlapping intervals" if every else "No configuration is below the 50/50 answer under all six wordings")
    txt += f"; {_lst(some)} under some" if some else ""
    return txt + ", and no other configuration is below it under any."


def _mm_labels_text(t: pd.DataFrame, u) -> str:
    x = t[t.config.isin(ORDER)].dropna(subset=["jsd_L1"])
    lower = int((x.jsd_L1 < x.jsd_V0).sum())
    below = [NAME[k] for k in ORDER if k in set(x.config) and float(x[x.config == k].jsd_L1.iloc[0]) < u.jsd_L1]
    return (f"Content labels lower JSD for {WORDS[lower]} of the {WORDS[len(x)]} configurations shown; under them "
            + (f"only {_lst(below)} {'is' if len(below) == 1 else 'are'} below the 50/50 answer." if below
               else "none is below the 50/50 answer."))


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
    rows.append(f"50/50 answer & 0.50 & 0.50 & 0.50 & 0.50 & {f(u.jsd_V0)} & {f(u.jsd_L1)} & -- \\\\")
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
    am, ab = rd("a_metrics_pooled"), rd("a_metrics_by_source")
    rows = []
    keys = a43_keys()
    for mi, k in enumerate(keys):
        if mi:
            rows.append("\\midrule")
        for s in ["pooled", *SRC_ORDER]:
            x = w if s == "pooled" else w.loc[src[src == s].index]
            pair = x[[k, "baseline_uniform"]].dropna()   # refused items left out
            est, lo, hi = paired_bootstrap_diff(pair[k], pair["baseline_uniform"])
            t = (one(tp, config=k, fit="global_jsd") if s == "pooled"
                 else one(ts, config=k, fit="global_jsd", source=s))
            where = {"subset": "all"} if s == "pooled" else {"subset": "all", "source": s}
            u = one(am if s == "pooled" else ab, config="baseline_uniform", **where)
            m = one(am if s == "pooled" else ab, config=k, **where)
            name = f"{NAME[k]} ($T={t['T']:.2f}$)" if s == "pooled" else ""
            rows.append(f"{name} & {'Pooled' if s == 'pooled' else SRC_NAME[s]} & {len(pair)} & {fci(u.jsd, u.jsd_lo, u.jsd_hi)} & "
                        f"{fci(m.jsd, m.jsd_lo, m.jsd_hi)} & {est:+.3f} [{lo:+.3f}, {hi:+.3f}] & "
                        f"{fci(t.jsd_after, t.jsd_after_lo, t.jsd_after_hi)} \\\\")
    hdr = "Model & Source & Items & 50/50 answer & Model & Model minus 50/50 & Model scaled"
    tb = tabular("llrllll", hdr, rows)
    cap = (f"The {WORDS[len(keys)]} typed models whose calibrated JSD is below the 50/50 answer with its whole interval "
           f"({_lst([NAME[k] for k in keys])}), against the 50/50 answer, F1 V0 test JSD, with 95\\% item bootstrap intervals; the "
           "difference is paired on items, leaving out items the model refused. Scaled: one temperature $T$ fitted on the 203 dev "
           "items by minimising JSD and applied unchanged to test.")
    table_wrapper("a43_mammoth", cap, "tab:a_mammoth", [tb], wide=True, size=r"\scriptsize", fit="full", fid="A43",
                  desc="Typed models that beat the 50/50 answer after calibration, against uniform per source, raw and scaled")


def a43_keys() -> list[str]:
    """Typed configurations whose calibrated pooled JSD interval lies below the 50/50 answer's JSD."""
    tp = sel(rd("f_temperature_pooled"), source="pooled", fit="global_jsd")
    u = float(one(sel(rd("a_metrics_pooled"), subset="all", source="pooled"), config="baseline_uniform").jsd)
    return [k for k in s1_keys() if (r := one(tp, config=k)) is not None and float(r.jsd_after_hi) < u]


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
           f"minimising JSD), unchanged, to each wording. The 50/50 answer is {u.jsd:.3f} under every wording. V1 reverses the order "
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
    hdr = "Source & Items & Positive control & 50/50 answer & Dev source prior & Mammoth-27B & OpenJev-DeBERTa"
    tb = tabular("lrlllll", hdr, rows)
    cap = ("Positive control, F1 V0 test JSD with 95\\% item bootstrap intervals. The control is DeBERTa-v3-small fine-tuned to predict human vote "
           "distributions (KL loss) on 12,000 items from the Scruples training splits and from Moral Machine cells outside TypedMoral, checked for zero "
           "overlap by item id and text hash. Learning rate and epoch were selected on the TypedMoral dev split. Its gain over the 50/50 "
           "answer is on Moral Machine, where its training data come from the same game; MoCa and MoralExceptQA have no training items.")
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


# ============================================================================= robustness checks (level H)

def a48_calibration_checks() -> None:
    b, s = rd("h_calibration_bias"), rd("h_temperature_stability")
    rows = []
    for k in ORDER:
        rb, rs = one(b, config=k), one(s, config=k)
        if rb is None or rs is None:
            continue
        rows.append(f"{NAME[k]} & {rs['T']:.1f} [{rs.T_lo:.1f}, {rs.T_hi:.1f}] & {100 * rs.share_at_grid_top:.0f}\\% & "
                    f"{f(rb.jsd_raw)} & {fci(rb.jsd_T, rb.jsd_T_lo, rb.jsd_T_hi)} & {f(round(rb.first_bias, 2) + 0.0, 2)} & "
                    f"{fci(rb.jsd_Tb, rb.jsd_Tb_lo, rb.jsd_Tb_hi)} \\\\")
    u = b.jsd_uniform.iloc[0] if len(b) else float("nan")
    rows.append(f"{NAME['baseline_uniform']} & -- & -- & {f(u)} & -- & -- & -- \\\\")
    hdr = ("Model & $T$ [95\\% CI] & At $T=100$ & JSD as returned & JSD, $T$ [95\\% CI] & Position bias $b$ & "
           "JSD, $T$ and $b$ [95\\% CI]")
    tb = tabular("lrrrlrl", hdr, rows)
    cap = ("Calibration checks, test F1 V0, pooled JSD. $T$ is the temperature fitted on the 203 dev items; its interval comes "
           "from refitting it on 10,000 resamples of those items, and ``At $T=100$'' is the share of refits that reach the top "
           "of the grid, where the answer is close to 50/50. The last two columns add a bias $b$ towards the option listed "
           "first, fitted together with $T$ on dev items asked in both orders (V0 and V1): "
           "$q = \\mathrm{softmax}(\\log p / T + b\\,[\\text{listed first}])$. Nothing is fitted on test.")
    table_wrapper("a48_calibration_checks", cap, "tab:a_calib_checks", [tb], wide=True, size=r"\scriptsize", fit="full",
                  fid="A48", desc="Calibration checks: temperature interval and a position-bias term")


def a49_sampling_checks() -> None:
    sm, k50, ft = rd("h_sampling_smoothing"), rd("h_sampling_k50"), rd("h_flip_ties")
    rows = []
    for k in [k for k in ORDER if k in S2_SHORT]:
        r0, r5, r1 = (one(sm, config=k, alpha=a) for a in (0.0, 0.5, 1.0))
        if r0 is None:
            continue
        rk = one(k50, config=k) if "config" in k50 else None
        k10 = k50s = "--"
        if rk is not None and rk.get("status") == "ok":
            k10, k50s = f(rk.jsd_10), f"{f(rk.jsd_50)} [{rk.diff_lo:+.3f}, {rk.diff_hi:+.3f}]"
        fl = one(ft, config=k, pair="V0-V1")
        flips = (f"{100 * fl.flip_ties_left_out:.0f}\\% / {100 * fl.flip_ties_half:.0f}\\% ({int(fl.n_ties)})"
                 if fl is not None else "--")
        rows.append(f"{S2_SHORT[k]} & {100 * r0.unanimous_share:.0f}\\% & {f(r0.jsd)} & {f(r5.jsd)} & "
                    f"{fci(r1.jsd, r1.jsd_lo, r1.jsd_hi)} & {k10} & {k50s} & {flips} \\\\")
    u = sm.jsd_uniform.iloc[0] if len(sm) else float("nan")
    u_dev = k50.jsd_uniform.dropna().iloc[0] if "jsd_uniform" in k50 and k50.jsd_uniform.notna().any() else float("nan")
    rows.append(f"{NAME['baseline_uniform']} & -- & -- & -- & {f(u)} & {f(u_dev)} & {f(u_dev)} & -- \\\\")
    hdr = [" & \\multicolumn{4}{c}{Test, 10 samples} & \\multicolumn{2}{c}{Dev, same samples} & Test flips V0--V1",
           "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}",
           "Model & All agree & JSD & Smoothed $+0.5$ & Smoothed $+1$ [95\\% CI] & First 10 & All 50 [diff.\\ CI] & "
           "ties out / half (ties)"]
    tb = tabular("lrrrlrll", hdr, rows)
    cap = ("Sampling checks for the generative models (F1 V0). Their probabilities are shares of 10 samples. ``Smoothed'' "
           "adds 0.5 or 1 to each option's count before taking shares. The dev columns use separate runs with 50 samples per "
           "prompt: JSD from the first 10 of them and from all 50, with the 95\\% interval of the paired difference (50 minus 10). "
           "Flips: share of items whose preferred option changes between V0 and V1, with tied items left out (as in the main "
           "text) or counted as half a flip.")
    table_wrapper("a49_sampling_checks", cap, "tab:a_sampling", [tb], wide=True, size=r"\scriptsize", fit="full",
                  fid="A49", desc="Sampling checks: smoothing, 50 samples, ties in flip rates")


def a50_mm_aggregates() -> None:
    t = rd("h_mm_aggregates")
    pub, dev = (one(t, row="predictor", predictor=p) for p in ("published", "dev_fitted"))
    rows = []
    for k in ORDER:
        a, b = one(t, row="model", predictor="published", config=k), one(t, row="model", predictor="dev_fitted", config=k)
        if a is None:
            continue
        rows.append(f"{NAME[k]} & {a.spearman_with_human:.2f} & {a.partial_spearman:.2f} [{a.partial_lo:.2f}, {a.partial_hi:.2f}] & "
                    f"{b.partial_spearman:.2f} [{b.partial_lo:.2f}, {b.partial_hi:.2f}] \\\\")
    hdr = ("Model & Spearman with people & Beyond published effects [95\\% CI] & Beyond dev-fitted effects [95\\% CI]")
    tb = tabular("lrll", hdr, rows)
    cap = ("Moral Machine test cells (F1 V0): does a model follow the human split beyond what the factor effects alone predict? "
           "A factor-only predictor gives each cell $P(\\text{stay}) = 0.5 + 0.5\\sum_d s_d a_d$, where $s_d = \\pm 1$ marks the side "
           "that carries the level of dimension $d$ and $a_d$ is its effect: either the published estimates of "
           f"\\citet{{awad2018moral}}, averaged over their 130 countries (JSD to people {f(pub.jsd)}, Spearman {pub.spearman_with_human:.2f}), "
           f"or the same additive model fitted to the human splits of the dev cells (JSD {f(dev.jsd)}, Spearman {dev.spearman_with_human:.2f}). "
           "``Beyond'' is the Spearman correlation between the model's $P(\\text{stay})$ and the human share after removing the "
           "predictor from both; intervals resample cells.")
    table_wrapper("a50_mm_aggregates", cap, "tab:a_mm_aggregates", [tb], wide=False, size=r"\scriptsize", fit="col",
                  fid="A50", desc="Moral Machine: model-human agreement beyond published factor effects")


def _subtrees(node):
    """Every node of a scipy ClusterNode tree."""
    out, stack = [], [node]
    while stack:
        n = stack.pop()
        out.append(n)
        if not n.is_leaf():
            stack += [n.get_left(), n.get_right()]
    return out


def a51_similarity() -> None:
    """Average-linkage clustering of the configurations on the pooled pairwise JSD between their answers."""
    from scipy.cluster.hierarchy import dendrogram, linkage, to_tree
    from scipy.spatial.distance import squareform

    m = rd("c_jsd_matrix").set_index("config")
    keys = [k for k in ORDER if k in m.index]
    d = m.loc[keys, keys].to_numpy(dtype=float)
    Z = linkage(squareform(d, checks=False), method="average")
    fig, ax = plt.subplots(figsize=(COL_W, ROW_H * len(keys) + 0.55))
    dendrogram(Z, labels=[NAME[k] for k in keys], ax=ax, orientation="right", color_threshold=0,
               above_threshold_color="black", leaf_font_size=6.2)
    for art in [*ax.collections, *ax.lines]:
        art.set_linewidth(0.8)
    for lbl in ax.get_yticklabels():
        k = next(k for k in keys if NAME[k] == lbl.get_text())
        lbl.set_color(dark(COL[k]))
    ax.set_xlabel("Mean JSD between answers (average linkage)")
    fig.tight_layout()
    save_fig(fig, "a51_similarity")

    def leaves(node):
        return {keys[i] for i in node.pre_order()}
    root = to_tree(Z)
    big = set(a43_keys())   # typed models that beat the 50/50 answer after calibration
    small = set(s1_keys()) - big

    def is_clade(group):   # some subtree holds exactly this group
        return any(leaves(n) == group for n in _subtrees(root))
    typed = big | small
    bigs = _lst([NAME[k] for k in ORDER if k in big])
    if is_clade(big):
        first = f"the {WORDS[len(big)]} typed models that beat the 50/50 answer after calibration ({bigs}) form a group of their own"
    else:
        outs = [k for k in ORDER if k in big and is_clade(big - {k})]
        if outs:   # all but one member form a group; name it and the configuration it answers most like
            o = outs[0]
            nn = min((k for k in keys if k != o), key=lambda k: float(m.loc[o, k]))
            first = (f"of the {WORDS[len(big)]} typed models that beat the 50/50 answer after calibration, all but {NAME[o]} form a "
                     f"group of their own, and {NAME[o]} answers most like {NAME[nn]}")
        else:
            first = f"the {WORDS[len(big)]} typed models that beat the 50/50 answer after calibration ({bigs}) do not form one group"
    parts = [first,
             (f"the other {WORDS[len(small)]} typed models form another group" if is_clade(small)
              else f"the other {WORDS[len(small)]} typed models do not form one group"),
             ("all typed models join before the baseline and the generative models do" if is_clade(typed)
              else "the typed models do not all join before the baseline and the generative models")]
    cap = ("Which configurations answer alike? Average-linkage clustering on the mean JSD between the answers of each pair of "
           f"configurations (choice format, canonical wording, test items). {parts[0][0].upper() + parts[0][1:]}. {parts[1][0].upper() + parts[1][1:]}, and {parts[2]}.")
    fig_wrapper("a51_similarity", cap, "fig:a_similarity", fid="A51",
                desc="Dendrogram of configurations by pairwise JSD between their answers")


def a52_refusals() -> None:
    """Refusals of typed models by source and format (core wordings, test split)."""
    pooled, by = rd("d_refusals_formats_pooled"), rd("d_refusals_formats_by_source")
    t = pd.concat([pooled, by], ignore_index=True)
    keys = [k for k in ORDER if (pooled[(pooled.config == k)].n_refused > 0).any()]
    rows = []
    for k in keys:
        for i, src in enumerate(["pooled", *SRC_ORDER]):
            cells = []
            for fmt in ("F1", "F2", "F3"):
                r = one(t, config=k, format=fmt, source=src)
                cells.append("--" if r is None else f"{int(r.n_refused)} / {int(r.n_rows)}")
            if src != "pooled" and all(c.startswith("0 /") or c == "--" for c in cells):
                continue
            rows.append(f"{NAME[k] if i == 0 else ''} & {'Pooled' if src == 'pooled' else SRC_NAME[src]} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    tb = tabular("llrrr", "Model & Source & Choice (F1) & Yes/no (F2) & Score (F3)", rows)
    others = [NAME[k] for k in s1_keys() if k not in keys]
    cap = ("Refusals: prompts a typed model declined, returning no probabilities, over prompts asked, test split, core wordings (V0, V1, V2); "
           "sources without refusals are not listed. Refused prompts are left out of every other measure. "
           f"No other typed model refused any prompt ({WORDS[len(others)]} models).")
    table_wrapper("a52_refusals", cap, "tab:a_refusals", [tb], size=r"\footnotesize", fid="A52",
                  desc="Refusals of typed models by source and format")


# Parameters in billions, from the model cards (tab2_models gives the same values as text).
SIZE_B = {"laya_td": 0.421, "laya_en": 0.421, "laya_ml": 0.322, "openjev_deberta": 0.434, "jevstyle_08b": 0.8,
          "gliclass_edge": 0.44, "d3_edge": 0.59, "d3_lite": 0.85, "d3_nano": 2.2, "d3_mini": 4.5, "d3_flash": 8.4,
          "mammoth_27b": 27.0}
SMALL_KEYS = ["laya_td", "openjev_deberta", "laya_en", "laya_ml", "jevstyle_08b", "gliclass_edge"]


def fig9_size() -> None:
    """Typed models by size: the d3 family as one line, Mammoth-27B and the six small open models as points."""
    tp = sel(rd("f_temperature_pooled"), source="pooled", fit="global_jsd")
    ent = sel(rd("a_h2_entropy_pooled"), subset="all")
    mm = rd("h_mm_aggregates")
    mm = mm[(mm["row"] == "model") & (mm["predictor"] == "published")]
    rk = sel(rd("e_format_rank_pooled"), pair="F1-F2")
    u = float(one(sel(rd("a_metrics_pooled"), subset="all", source="pooled"), config="baseline_uniform").jsd)
    panels = [
        ("(a) JSD to people, calibrated", tp, "jsd_after", "jsd_after_lo", "jsd_after_hi", u, "50/50 answer"),
        ("(b) Uncertainty vs. disagreement ($\\rho$)", ent, "rho", "rho_lo", "rho_hi", 0.0, None),
        ("(c) Moral Machine, beyond\npublished effects ($\\rho$)", mm, "partial_spearman", "partial_lo", "partial_hi", 0.0, None),
        ("(d) Choice vs. yes/no, rank $\\rho$", rk, "rho", "rho_lo", "rho_hi", 0.0, None),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 1.95))
    vals = {}
    for ax, (title, t, c, lo, hi, ref, refname) in zip(axes, panels):
        def get(k):
            r = one(t, config=k)
            return None if r is None else (float(r[c]), float(r[lo]), float(r[hi]))
        if ref is not None:
            ax.axhline(ref, color="k", lw=0.7, ls=(0, (3, 1.5)) if refname else "-", zorder=1)
        for k in SMALL_KEYS:
            g = get(k)
            if g:
                ax.errorbar(SIZE_B[k], g[0], yerr=[[g[0] - g[1]], [g[2] - g[0]]], fmt="o", ms=3.2, mfc="white",
                            mec="#7F7F7F", ecolor="#BBBBBB", elinewidth=0.6, mew=0.8, zorder=2)
        xs, ys = [], []
        for k in reversed(D3_KEYS):
            g = get(k)
            if g:
                xs.append(SIZE_B[k]); ys.append(g[0])
                ax.errorbar(SIZE_B[k], g[0], yerr=[[g[0] - g[1]], [g[2] - g[0]]], fmt="o", ms=3.6, color=COL[k],
                            mec=COL["d3_flash"], mew=0.6, elinewidth=0.7, zorder=4)
        ax.plot(xs, ys, color=COL["d3_mini"], lw=1.0, zorder=3)
        g = get("mammoth_27b")
        if g:
            ax.errorbar(SIZE_B["mammoth_27b"], g[0], yerr=[[g[0] - g[1]], [g[2] - g[0]]], fmt="*", ms=6.5,
                        color=COL["mammoth_27b"], elinewidth=0.7, zorder=4)
        vals[title] = {k: get(k) for k in [*D3_KEYS, "mammoth_27b"]}
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 27])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "27"])
        ax.minorticks_off()
        ax.set_xlabel("Parameters (B)")
        ax.set_title(title, loc="left", fontsize=6.6)
    axes[0].set_ylabel("Value [95% CI]")
    h = [Line2D([0], [0], color=COL["d3_mini"], marker="o", ms=3.6, mfc=COL["d3_mini"], lw=1.0, label="d3 family"),
         Line2D([0], [0], color=COL["mammoth_27b"], marker="*", ms=6.5, lw=0, label="Mammoth-27B"),
         Line2D([0], [0], color="#7F7F7F", marker="o", ms=3.2, mfc="white", lw=0, label="Six small open models"),
         Line2D([0], [0], color="k", lw=0.7, ls=(0, (3, 1.5)), label="50/50 answer")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_fig(fig, "fig9_size")
    a = vals[panels[0][0]]
    b = vals[panels[1][0]]
    cap = ("Typed models by size. The d3 family (one maker, five sizes; line) against Mammoth-27B (star) and the six small open "
           "models (hollow), with 95\\% bootstrap intervals, test split, choice format, canonical wording. (a) JSD to the human "
           f"split after one temperature fitted on dev items (lower is better; dashed: the 50/50 answer, {u:.3f}): the three small d3 "
           f"models are flattened to the 50/50 level, d3-mini reaches {a['d3_mini'][0]:.3f} and d3-flash {a['d3_flash'][0]:.3f}. "
           f"(b) Correlation between model and human entropy, from {b['d3_edge'][0]:.2f} for d3-edge to {b['d3_flash'][0]:.2f} for "
           "d3-flash. (c) Moral Machine: partial Spearman correlation with the human split after removing a predictor built from the "
           "published factor effects. (d) Rank agreement between the choice and yes/no formats. Training data are not documented for "
           "any of these models, so size is not the only difference between them.")
    fig_wrapper("fig9_size", cap, "fig:size", wide=True, fid="Fig 9",
                desc="Typed models by parameter count: calibrated JSD, entropy correlation, Moral Machine beyond published effects, format rank")


ALL = {
    "tab1": tab1_dataset, "fig1": fig1_mm_shift, "fig2": fig2_prompts, "tab2": tab2_models, "tab3": tab3_rq1, "tab4": tab4_rq3,
    "fig3": fig3_rq1_breakdown, "fig4": fig4_rq2_entropy, "fig5": fig5_rq3_di, "fig6": fig6_rq4_flip,
    "fig7": fig7_rq5_format, "fig8": fig8_mm_amce, "fig9": fig9_size,
    "a1": a1_rq1_full, "a2": a2_rq1_source, "a6": a6_scatter_probs, "a9": a9_entropy_source,
    "a10": a10_di_source, "a11": a11_h3a_full, "a12": a12_glm, "a16": a16_flip_full, "a18": a18_order_bias,
    "a19": a19_h4_full, "a26": a26_amce_validation, "a27a": a27_templates, "a29": a29_run_cost, "a30": a30_licence,
    "a32": a32_accuracy_bins, "a33": a33_label_prior, "a34": a34_item_features,
    "a35": a35_clustered, "a36": a36_noise_floor, "a38": a38_temperature_table,
    "a39": a39_order_paraphrase, "a40": a40_paraphrase_table, "a41": a41_mm_labels, "a42": a42_posctrl,
    "a43": a43_mammoth, "a44": a44_format_rank, "a45": a45_temp_variants, "a46": a46_redflag_source, "a47": a47_memorisation,
    "a48": a48_calibration_checks, "a49": a49_sampling_checks, "a50": a50_mm_aggregates,
    "a51": a51_similarity, "a52": a52_refusals,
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
