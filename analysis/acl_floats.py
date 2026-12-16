"""Floats and numbers for the ACL 2027 paper (paper/acl2027), from cached results only.

    PYTHONPATH=src python analysis/acl_floats.py      (after analysis/descriptive_report.py)

Reads paper/tables/*.csv, reports/descriptive_report/gen/{panel,paired_vs_uniform}.csv (written by
analysis/descriptive_report.py), analysis/model_metadata.csv and the item file. Writes
paper/acl2027/tables/*.tex, paper/acl2027/figures/*.pdf and paper/acl2027/numbers.tex.
No model is called.

numbers.tex defines every number the text uses:
    \\sv{name}          a scalar, e.g. \\sv{n_test}
    \\mv{config}{key}   a per-model value, e.g. \\mv{jev_114}{jsd_cal}
An undefined name prints a bold "??" and a LaTeX warning, so a stale or missing number is visible.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.paper_figures import ORDER, SRC_NAME, SRC_ORDER, set_style  # noqa: E402

TBL = ROOT / "paper" / "tables"
GEN = ROOT / "reports" / "descriptive_report" / "gen"
META = ROOT / "analysis" / "model_metadata.csv"
ITEMS = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
OUT = ROOT / "paper" / "acl2027"
TAB, FIG = OUT / "tables", OUT / "figures"
REV = ROOT / "reports" / "acl_revision" / "gen"    # analysis/acl_revision.py (re-analysis for the ACL revision)

COL_W, FULL_W = 3.03, 6.30          # ACL column and text width in inches
SIG = 0.05

COMP = ["s2_qwen36_off", "s2_qwen36_on", "qwen_labelprob", "s2_qwen06_off"]
TYPED = [k for k in ORDER if k not in COMP]
GROUPS = [("Hosted", "Hosted typed models"), ("d3 family", "Open typed models: d3 family"),
          ("Small open", "Small open typed models"), ("Comparison", "Comparison: Qwen chat models")]
NAME = {"jev_114": "Jev-1.14", "gemini_decision_1": "Gemini-Decision-1", "gpt6_luna": "GPT-6-Luna-Decisions",
        "ms_decision_11": "Microsoft-Decision-1.1", "ms_decision_1": "Microsoft-Decision-1",
        "d12_ultra": "Liquid d1.2-ultra", "d13_ultra": "Liquid d1.3-ultra", "pplx_decider_12": "Perplexity-Decider-1.2",
        "mammoth_27b": "Mammoth-27B", "bison_1": "Bison-1", "elephant_1": "Elephant-1", "groundhog_1": "Groundhog-1",
        "joey_1": "Joey-1", "clef_flash": "Clef-Flash", "d3_flash": "d3-flash", "d3_mini": "d3-mini",
        "d3_nano": "d3-nano", "d3_lite": "d3-lite", "d3_edge": "d3-edge", "laya_td": "Laya-TD",
        "openjev_deberta": "OpenJev-DeBERTa", "laya_en": "Laya-EN", "laya_ml": "Laya-ML",
        "jevstyle_08b": "JevStyle-0.8B", "gliclass_edge": "GLiClass-Edge",
        "qwen_labelprob": "Qwen3-4B, label prob.", "s2_qwen06_off": "Qwen3-0.6B",
        "s2_qwen36_off": "Qwen3.6-35B-A3B", "s2_qwen36_on": "Qwen3.6-35B-A3B, thinking"}
GROUP_COL = {"Hosted": "#5E3C99", "d3 family": "#1B7837", "Small open": "#2171B5", "Comparison": "#D55E00"}
GROUP_MARK = {"Hosted": "o", "d3 family": "s", "Small open": "^", "Comparison": "D"}
GROUP_SHORT = {"Hosted": "Hosted", "d3 family": "d3 family", "Small open": "Small open", "Comparison": "Qwen chat"}


# ----------------------------------------------------------------------------- helpers
def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(TBL / f"{name}.csv")


def one(df: pd.DataFrame, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    s = df[m]
    return None if s.empty else s.iloc[0]


def fx(x, d: int = 3, sign: bool = False) -> str:
    """Number for LaTeX text: fixed decimals, true minus sign, '--' when missing."""
    if x is None or not np.isfinite(x):
        return "--"
    x = round(float(x), d) + 0.0          # no negative zero
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def pc(x, d: int = 0) -> str:
    return "--" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}\\%"


def size_txt(r) -> str:
    if not np.isfinite(r.params_total_b):
        return "--"
    s = f"{r.params_total_b:.1f}" if r.params_total_b >= 1 else f"{r.params_total_b:.2f}"
    if np.isfinite(r.params_active_b) and r.params_active_b < r.params_total_b:
        s += f" ({r.params_active_b:g} act.)"
    if "nominal" in str(r.size_basis):
        s += "$^{*}$"
    return s


def rv(name: str) -> pd.DataFrame:
    return pd.read_csv(REV / f"{name}.csv")


def lm_sizes(meta: pd.DataFrame) -> pd.DataFrame:
    """Language-model parameters without image encoders or multi-token-prediction layers (from the weight
    files, analysis/acl_revision.py params); active parameters for mixture-of-experts models; nominal flag
    when the weights are not public and the base model's count is used."""
    hf = rv("lm_params_hf").set_index("config")
    out = meta.set_index("config")[["params_active_b", "size_basis", "backbone_family"]].copy()
    out["lm_b"] = hf.lm_b.reindex(out.index)
    out.loc["s2_qwen36_on", "lm_b"] = hf.loc["s2_qwen36_off", "lm_b"]
    out["active_b"] = np.where(out.params_active_b < meta.set_index("config").params_total_b - 1e-9,
                               out.params_active_b, np.nan)
    out["nominal"] = out.index.isin(["ms_decision_1", "ms_decision_11"])
    return out


def lm_txt(r) -> str:
    if not np.isfinite(r.lm_b):
        return "--"
    s = f"{r.lm_b:.1f}" if r.lm_b >= 1 else f"{r.lm_b:.2f}"
    if np.isfinite(r.active_b):
        s += f" ({r.active_b:g} act.)"
    if r.nominal:
        s += "$^{*}$"
    return s


BACKBONE = {"Qwen3.5": "Qwen3.5", "Gemma 4": "Gemma 4", "Qwen3.8": "Qwen3.8", "ModernBERT": "ModernBERT",
            "DeBERTa-v3": "DeBERTa-v3", "mmBERT": "mmBERT", "Undisclosed": "--", "Qwen3": "Qwen3",
            "Qwen3.6": "Qwen3.6"}


def load_items() -> pd.DataFrame:
    rows = []
    for line in ITEMS.open(encoding="utf-8"):
        it = json.loads(line)
        rows.append(dict(source=it["source"], split=it["split"], f0=float(it["human_dist"][0]),
                         human_n=int(it["human_n"]), human_entropy=float(it["human_entropy"]),
                         agreement_bin=it["agreement_bin"], truncated=bool(it.get("truncated")),
                         deon=it.get("deon_option") if it.get("tag_confidence") == "clear" else None))
    return pd.DataFrame(rows)


def ordered(meta: pd.DataFrame, group: str) -> list[str]:
    """Configurations of one group, largest first, undisclosed sizes last."""
    m = meta[meta.group == group].copy()
    m["_s"] = m.params_total_b.fillna(-1)
    keys = m.sort_values(["_s", "config"], ascending=[False, True]).config.tolist()
    if group == "Comparison":
        keys = [k for k in COMP if k in keys]
    return keys


# ----------------------------------------------------------------------------- numbers
SV: dict[str, str] = {}
MV: dict[tuple[str, str], str] = {}


def write_numbers() -> None:
    lines = ["% Generated by analysis/acl_floats.py. Do not edit by hand.",
             "\\newcommand{\\sv}[1]{\\ifcsname tms:#1\\endcsname\\csname tms:#1\\endcsname"
             "\\else\\textbf{??}\\PackageWarning{numbers}{Undefined number #1}\\fi}",
             "\\newcommand{\\mv}[2]{\\ifcsname tmm:#1:#2\\endcsname\\csname tmm:#1:#2\\endcsname"
             "\\else\\textbf{??}\\PackageWarning{numbers}{Undefined number #1:#2}\\fi}"]
    for k, v in sorted(SV.items()):
        lines.append(f"\\expandafter\\def\\csname tms:{k}\\endcsname{{{v}}}")
    for (c, k), v in sorted(MV.items()):
        lines.append(f"\\expandafter\\def\\csname tmm:{c}:{k}\\endcsname{{{v}}}")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- Table 1
def table_benchmark(items: pd.DataFrame) -> None:
    rows = []
    for src in SRC_ORDER + ["all"]:
        d = items if src == "all" else items[items.source == src]
        te = d[d.split == "test"]
        name = "All" if src == "all" else {"scruples_anecdotes": "\\quad anecdotes",
                                           "scruples_dilemmas": "\\quad dilemmas"}.get(src, SRC_NAME[src])
        if src == "scruples_anecdotes":
            rows.append("Scruples \\\\")
        agree = " & ".join(f"{(te.agreement_bin == b).sum():,}" for b in ("high", "medium", "low"))
        rows.append(f"{name} & {(d.split == 'dev').sum():,} & {len(te):,} & {d.human_n.median():,.0f} & "
                    f"{d.human_entropy.mean():.2f} & {agree} \\\\")
        if src == SRC_ORDER[-1]:
            rows.append("\\midrule")
    body = ("\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n"
            " & \\multicolumn{2}{c}{Items} & \\multicolumn{2}{c}{Votes} & "
            "\\multicolumn{3}{c}{Test agreement} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-8}\n"
            "Source & Dev & Test & $n$ & $H$ & High & Med. & Low \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{Items per source. Votes: median number of human votes per item ($n$) and mean entropy of the "
            "human split in bits ($H$; 0: unanimous, 1: even). Test agreement: test items whose majority share is at "
            "least 0.8 (high), 0.6 to 0.8 (medium) or below 0.6 (low). Rule-keeping tags cover \\sv{n_rule_mexqa} "
            "MoralExceptQA and \\sv{n_rule_moca} MoCa test items.}\n\\label{tab:benchmark}\n\\end{table}")
    (TAB / "benchmark.tex").write_text(body + "\n", encoding="utf-8")
    te = items[items.split == "test"]
    SV.update(n_items=f"{len(items):,}", n_dev=f"{(items.split == 'dev').sum():,}", n_test=f"{len(te):,}",
              n_test_mm=f"{(te.source == 'moral_machine').sum():,}",
              pct_test_mm=f"{100 * (te.source == 'moral_machine').mean():.0f}\\%",
              n_rule_items=f"{int(((te.deon.notna()) & te.source.isin(['moralexceptqa', 'moca'])).sum())}",
              n_rule_mexqa=f"{int(((te.deon.notna()) & (te.source == 'moralexceptqa')).sum())}",
              n_rule_moca=f"{int(((te.deon.notna()) & (te.source == 'moca')).sum())}",
              n_moca_ambig=f"{int(((te.deon.isna()) & (te.source == 'moca')).sum())}",
              n_sources=f"{items.source.nunique()}", human_entropy=f"{te.human_entropy.mean():.2f}",
              n_high=f"{(te.agreement_bin == 'high').sum()}", n_medium=f"{(te.agreement_bin == 'medium').sum()}",
              n_low=f"{(te.agreement_bin == 'low').sum()}", n_truncated=f"{int(items.truncated.sum())}")
    slug = {"moral_machine": "mm", "moralexceptqa": "mexqa", "moca": "moca", "scruples_anecdotes": "anec",
            "scruples_dilemmas": "dil"}
    for src, s in slug.items():
        d = items[items.source == src]
        SV[f"n_{s}"] = f"{len(d):,}"
        SV[f"votes_{s}"] = f"{d.human_n.median():,.0f}"
        SV[f"votes_min_{s}"] = f"{d.human_n.min():,}"


# ----------------------------------------------------------------------------- Table 2
def table_main(meta: pd.DataFrame, panel: pd.DataFrame, pu: pd.DataFrame) -> None:
    mt = meta.set_index("config")
    lm = lm_sizes(meta)
    di = rd("d_h3_di_pooled")
    hum = one(di, config=TYPED[0], estimand="variant_mean", subset="all")
    uni = rd("a_metrics_pooled")
    u = one(uni, config="baseline_uniform", subset="all")
    sg = rv("signal").set_index("config")
    en = rv("entropy_by_source").set_index("config")
    sig_set = set(sg[sg.signal_paper].index)

    def sig(k, kind):
        r = one(pu, config=k, kind=kind)
        return r is not None and r.p_holm < SIG and r["diff"] < 0

    def bold_if(txt, cond):
        return f"\\textbf{{{txt}}}" if cond else txt

    ncol = 10
    lines = []
    for gkey, glabel in GROUPS:
        keys = ordered(meta, gkey)
        lines.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{glabel}}}}} \\\\")
        for k in keys:
            p = panel.loc[k]
            raw = bold_if(fx(p.jsd_raw), sig(k, "raw"))
            cal = bold_if(fx(p.jsd_cal), sig(k, "cal")) + ("$^{\\dagger}$" if k in sig_set else "")
            rk = bold_if(fx(sg.loc[k, "rho_within"], 2), sg.loc[k, "rho_within_p_holm"] < SIG and sg.loc[k, "rho_within"] > 0)
            ent = bold_if(fx(en.loc[k, "rho_strat"], 2), en.loc[k, "rho_strat_p_holm"] < SIG and en.loc[k, "rho_strat"] > 0)
            lines.append(f"\\quad {NAME[k]} & {BACKBONE.get(mt.loc[k, 'backbone_family'], '--')} & {lm_txt(lm.loc[k])} & "
                         f"{raw} & {cal} & {rk} & {ent} & {pc(p.v1)} & {fx(p.rank12, 2)} & {fx(p.rki, 2)} \\\\")
        lines.append("\\addlinespace[2pt]")
    lines.append("\\midrule")
    prior = float(sg.prior_jsd.iloc[0])
    pcs = sg.loc["positive_control_soft"]
    pce = en.loc["positive_control_soft"]
    lines.append(f"50/50 answer & & & {fx(u.jsd)} & {fx(u.jsd)} & -- & -- & -- & -- & -- \\\\")
    lines.append(f"Per-source constant & & & {fx(prior)} & {fx(prior)} & -- & -- & -- & -- & -- \\\\")
    lines.append(f"Trained on vote splits & DeBERTa-v3 & 0.14 & {fx(pcs.jsd_raw)} & {fx(pcs.jsd_cal)} & "
                 f"{fx(pcs.rho_within, 2)} & {fx(pce.rho_strat, 2)} & -- & -- & -- \\\\")
    lines.append(f"People & & & -- & -- & -- & -- & -- & -- & {fx(hum.human_di, 2)} \\\\")
    body = ("\\begin{table*}[!t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3.2pt}\n"
            "\\begin{adjustbox}{max width=\\textwidth}\n"
            "\\begin{tabular}{llrrrrrrrr}\n\\toprule\n"
            " & & LM & \\multicolumn{2}{c}{JSD $\\downarrow$} & Rank & Entropy & & Format & Rule- \\\\\n"
            "\\cmidrule(lr){4-5}\n"
            "Model & Backbone & params (B) & returned & calibrated & $\\rho$ & $\\rho$ & Flip & $\\rho$ & keeping \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n"
            "\\caption{Test items, choice format (measures defined in \\cref{sec:protocol}). LM params: language-model "
            "parameters in billions without image encoders (act.: active); $^{*}$: base model, weights not public; --: "
            "undisclosed. Bold JSD: significantly below the 50/50 answer (paired, Holm over the 29 configurations); "
            "$^{\\dagger}$: carries signal. Bold $\\rho$: significantly positive (Holm). Rank and entropy $\\rho$: within "
            "sources, equal weight. Flip: options reversed and reworded. Rule-keeping: averaged over three wordings.}\n\\label{tab:main}\n\\end{table*}")
    (TAB / "main.tex").write_text(body + "\n", encoding="utf-8")
    h2 = rd("a_h2_entropy_pooled")
    h2 = h2[h2.subset == "all"].set_index("config")
    pets = rd("f_pets_vs_humans")
    hp = one(pets, config="human", variant="V0")

    # per-model numbers
    for k in ORDER:
        p = panel.loc[k]
        MV[(k, "jsd_raw")] = fx(p.jsd_raw)
        MV[(k, "jsd_cal")] = fx(p.jsd_cal)
        MV[(k, "rho")] = fx(p.rho, 2)
        MV[(k, "flip")] = pc(p.v1)
        MV[(k, "flip_order")] = pc(p.v3)
        MV[(k, "flip_para")] = pc(p.para)
        MV[(k, "format_rho")] = fx(p.rank12, 2)
        MV[(k, "pets")] = fx(p["shift"], 2, sign=True)
        MV[(k, "rki")] = fx(p.rki, 2)
        MV[(k, "temp")] = f"{10 ** p.logT:.1f}" if p.logT < 1.999 else "100"
        MV[(k, "params")] = size_txt(mt.loc[k]).replace("$^{*}$", "")
        for kind in ("raw", "cal"):
            r = one(pu, config=k, kind=kind)
            MV[(k, f"diff_{kind}")] = f"{fx(r['diff'], 3, True)} [{fx(r.lo, 3, True)}, {fx(r.hi, 3, True)}]"
    SV.update(jsd_uniform=fx(u.jsd), pets_people=fx(hp["shift"], 2, sign=True),
              p_stay_people_pets_stay=fx(hp.p_stay_stay_kills_pets, 2),
              p_stay_people_pets_swerve=fx(hp.p_stay_swerve_kills_pets, 2),
              rki_people=fx(hum.human_di, 2),
              rki_people_ci=f"[{fx(hum.human_di_lo, 2)}, {fx(hum.human_di_hi, 2)}]")

    # counts used in the text
    raw, cal = pu[pu.kind == "raw"], pu[pu.kind == "cal"]
    t_raw = raw[raw.config.isin(TYPED)]
    t_cal = cal[cal.config.isin(TYPED)]
    below_raw = t_raw[(t_raw.p_holm < SIG) & (t_raw["diff"] < 0)]
    above_raw = t_raw[(t_raw.p_holm < SIG) & (t_raw["diff"] > 0)]
    below_cal = t_cal[(t_cal.p_holm < SIG) & (t_cal["diff"] < 0)]
    clear_cal = below_cal[below_cal["diff"] < -0.005]
    tiny = below_cal[below_cal["diff"] >= -0.005]
    hosted = meta[meta.group == "Hosted"].config.tolist()
    SV.update(n_configs=f"{len(ORDER)}", n_typed=f"{len(TYPED)}", n_hosted=f"{len(hosted)}",
              n_d3=f"{(meta.group == 'd3 family').sum()}", n_small_open=f"{(meta.group == 'Small open').sum()}",
              n_comp=f"{len(COMP)}",
              n_below_raw=f"{len(below_raw)}", n_above_raw=f"{len(above_raw)}",
              n_below_cal=f"{len(below_cal)}", n_below_cal_clear=f"{len(clear_cal)}",
              below_raw_names=", ".join(NAME[k] for k in below_raw.config),
              below_cal_tiny_names=", ".join(NAME[k] for k in tiny.config),
              below_cal_hosted=f"{len(below_cal[below_cal.config.isin(hosted)])}",
              no_signal_hosted=", ".join(NAME[k] for k in hosted if k not in set(clear_cal.config)),
              range_flip_typed=f"{pc(panel.loc[TYPED, 'v1'].min())} to {pc(panel.loc[TYPED, 'v1'].max())}",
              range_rki_typed=f"{fx(panel.loc[TYPED, 'rki'].min(), 2)} to {fx(panel.loc[TYPED, 'rki'].max(), 2)}",
              rho_max_typed=fx(panel.loc[TYPED, "rho"].max(), 2))
    # size: typed models of known size, split by whether they are clearly below 50/50 after calibration
    known = [k for k in TYPED if np.isfinite(mt.loc[k, "params_total_b"])]
    sigk = [k for k in known if k in set(clear_cal.config)]
    nosig = [k for k in known if k not in set(clear_cal.config)]
    SV.update(n_known_size=f"{len(known)}", n_undisclosed=f"{len(TYPED) - len(known)}",
              undisclosed_names=", ".join(NAME[k] for k in TYPED if k not in known),
              size_signal_min_total=f"{mt.loc[sigk, 'params_total_b'].min():.1f}",
              size_signal_min_active=f"{mt.loc[sigk, 'params_active_b'].min():.0f}",
              size_nosignal_max=f"{mt.loc[nosig, 'params_total_b'].max():.1f}",
              n_known_signal=f"{len(sigk)}", n_known_nosignal=f"{len(nosig)}")
    # roster facts: makers, models averaged over three draws, refusals
    import yaml
    mcfg = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
    three = [k for k in TYPED if mcfg[k].get("kind") == "jev_draws"]
    ref = rd("d_refusals_formats_pooled")
    ref = ref[(ref.n_refused > 0) & (ref.source == "pooled")]
    small = mt.loc[ordered(meta, "Small open")]
    SV.update(n_makers_hosted=f"{mt.loc[hosted, 'maker'].nunique()}", n_three_draws=f"{len(three)}",
              three_draw_names=", ".join(NAME[k] for k in three),
              refusal_names=" and ".join(NAME[k] for k in dict.fromkeys(ref.config)),
              refusal_max=pc(ref.refusal_rate.max(), 1),
              d3_min=f"{lm.loc[ordered(meta, 'd3 family'), 'lm_b'].min():.2f}",
              d3_max=f"{lm.loc[ordered(meta, 'd3 family'), 'lm_b'].max():.1f}",
              small_min=f"{lm.loc[ordered(meta, 'Small open'), 'lm_b'].min():.2f}",
              small_max=f"{lm.loc[ordered(meta, 'Small open'), 'lm_b'].max():.2f}")
    # thinking on RKI (H3b) and chat models after calibration
    b = one(rd("d_h3b_tests_pooled"), config_a="s2_qwen36_on", config_b="s2_qwen36_off", estimand="variant_mean")
    SV.update(think_rki_diff=f"{fx(b['diff'], 3, True)} [{fx(b.diff_lo, 3, True)}, {fx(b.diff_hi, 3, True)}]",
              think_rki_p=f"{b.p_primary_holm:.3f}")


# ----------------------------------------------------------------------------- numbers for Section 5
def rng_txt(s: pd.Series, d: int = 3, sign: bool = False, pct: bool = False) -> str:
    """'a (Model) to b (Model)' over a Series indexed by config."""
    f = (lambda v: pc(v)) if pct else (lambda v: fx(v, d, sign))
    return f"{f(s.min())} ({NAME[s.idxmin()]}) to {f(s.max())} ({NAME[s.idxmax()]})"


def numbers_results(meta: pd.DataFrame, panel: pd.DataFrame, pu: pd.DataFrame) -> None:
    mt = meta.set_index("config")
    cal = pu[(pu.kind == "cal") & pu.config.isin(TYPED)]
    signal = cal[(cal.p_holm < SIG) & (cal["diff"] < -0.005)].config.tolist()
    nosig = [k for k in TYPED if k not in signal]
    chat = ["s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"]
    P = panel

    # 5.1 fit
    u = float(one(rd("a_metrics_pooled"), config="baseline_uniform", subset="all").jsd)
    pcr = one(rd("a_metrics_pooled"), config="positive_control_soft", subset="all")
    h2 = rd("a_h2_entropy_pooled")
    h2 = h2[h2.subset == "all"].set_index("config")
    T = 10 ** P.logT
    top = [k for k in ORDER if P.loc[k, "logT"] >= 1.999]
    sig_T = T[signal].drop("gpt6_luna", errors="ignore")
    cb = rd("h_calibration_bias")
    SV.update(jsd_raw_range_typed=rng_txt(P.loc[TYPED, "jsd_raw"]),
              jsd_raw_qwen06=fx(P.loc["s2_qwen06_off", "jsd_raw"]),
              jsd_raw_chat_min=fx(P.loc[chat, "jsd_raw"].min()),
              jsd_cal_signal=f"{fx(P.loc[signal, 'jsd_cal'].min())} to {fx(P.loc[signal, 'jsd_cal'].max())}",
              jsd_cal_think=fx(P.loc["s2_qwen36_on", "jsd_cal"]),
              posctrl_jsd=fx(pcr.jsd), posctrl_rho=fx(h2.loc["positive_control_soft", "rho"], 2),
              n_grid_top=f"{len(top)}", grid_top_names=", ".join(NAME[k] for k in top),
              n_grid_top_typed=f"{len([k for k in top if k in TYPED])}",
              temp_signal=f"{T[signal].min():.1f} to {sig_T.max():.1f}", temp_luna=f"{T['gpt6_luna']:.1f}",
              temp_min_all=f"{T.min():.1f}", bias_max_change=fx((cb.jsd_Tb - cb.jsd_T).abs().max(), 4),
              n_signal=f"{len(signal)}", n_nosignal=f"{len(nosig)}",
              n_below_posctrl=f"{int((P.loc[signal, 'jsd_cal'] < pcr.jsd).sum())}")
    cc = pu[(pu.kind == "cal") & pu.config.isin(COMP)]
    ccs = cc[(cc.p_holm < SIG) & (cc["diff"] < 0)]
    SV.update(n_comp_below_cal=f"{len(ccs)}",
              comp_cal_diffs=", ".join(f"{NAME[r.config]} {fx(r['diff'], 3, True)}" for _, r in ccs.iterrows()))
    # per source: typed models below 50/50 (point estimates)
    a = rd("a_metrics_by_source")
    a = a[a.subset == "all"]
    ft = rd("f_temperature_by_source")
    ft = ft[ft.fit == "global_jsd"]
    slug = {"moral_machine": "mm", "moralexceptqa": "mexqa", "moca": "moca", "scruples_anecdotes": "anec",
            "scruples_dilemmas": "dil"}
    for src, s in slug.items():
        us = float(one(a, config="baseline_uniform", source=src).jsd)
        raw = a[(a.source == src) & a.config.isin(TYPED)].set_index("config").jsd
        aft = ft[(ft.source == src) & ft.config.isin(TYPED)].set_index("config").jsd_after
        SV[f"src_uniform_{s}"] = fx(us)
        SV[f"src_below_raw_{s}"] = f"{int((raw < us).sum())}"
        SV[f"src_below_cal_{s}"] = f"{int((aft < us).sum())}"
        sg = ft[(ft.source == src) & ft.config.isin(signal)].set_index("config")
        SV[f"src_signal_below_{s}"] = f"{int((sg.jsd_after < us).sum())}"
        SV[f"src_signal_ci_{s}"] = f"{int((sg.jsd_after_hi < us).sum())}"

    # 5.2 size
    sc = pd.read_csv(GEN / "size_correlations.csv")
    allk = sc[(sc.set == "All typed models of known size") & (sc.x == "total")]
    q35 = sc[(sc.set == "Qwen3.5 backbone") & (sc.x == "total")]
    d3 = sc[(sc.set == "d3 family") & (sc.x == "total")]

    def rr(df, metric):
        r = one(df, metric=metric)
        return f"{fx(r.rho, 2, True)} [{fx(r.lo, 2, True)}, {fx(r.hi, 2, True)}]"
    SV.update(size_rho_jsdcal=rr(allk, "JSD calibrated"), size_rho_entropy=rr(allk, "Entropy correlation"),
              size_rho_jsdraw=rr(allk, "JSD as returned"), size_rho_flip=rr(allk, "Flip: reversed + reworded"),
              size_rho_rki=rr(allk, "Rule-keeping index"), size_rho_pets=rr(allk, "MM pets shift"),
              size_n_measures=f"{len(allk)}", size_n_sig=f"{int((allk.p_holm < SIG).sum())}",
              size_n_q35=f"{int(one(q35, metric='JSD calibrated').n)}",
              size_q35_sig=f"{int((q35.p_holm < SIG).sum())}",
              size_rho_jsdcal_q35=rr(q35, "JSD calibrated"),
              size_d3_sig=f"{int((d3.p_holm < SIG).sum())}")

    # 5.3 uncertainty, pets, labels
    pos = h2.loc[TYPED]
    pets = rd("f_pets_vs_humans")
    pets = pets[pets.variant == "V0"].set_index("config")["shift"]
    lab = rd("g_mm_labels").set_index("config")
    SV.update(n_rho_pos_typed=f"{int(((pos.p_holm < SIG) & (pos.rho > 0)).sum())}",
              n_rho_neg_typed=f"{int(((pos.p_holm < SIG) & (pos.rho < 0)).sum())}",
              rho_signal=f"{fx(P.loc[signal, 'rho'].min(), 2)} to {fx(P.loc[signal, 'rho'].max(), 2)}",
              rho_nosignal=f"{fx(P.loc[nosig, 'rho'].min(), 2)} to {fx(P.loc[nosig, 'rho'].max(), 2)}",
              rho_chat_max=fx(P.loc[chat, "rho"].max(), 2),
              n_rho_above_posctrl=f"{int((P.loc[signal, 'rho'] > h2.loc['positive_control_soft', 'rho']).sum())}",
              pets_signal=f"{fx(pets[signal].min(), 2, True)} to {fx(pets[signal].max(), 2, True)}",
              pets_nosignal=f"{fx(pets[nosig].min(), 2, True)} to {fx(pets[nosig].max(), 2, True)}",
              pets_chat=f"{fx(pets[chat].min(), 2, True)} to {fx(pets[chat].max(), 2, True)}",
              labfollow_signal=f"{pc(lab.loc[signal, 'label_following'].min())} to "
                               f"{pc(lab.loc[signal, 'label_following'].max())}",
              labfollow_laya_td=pc(lab.loc["laya_td", "label_following"]),
              labjsd_laya_en=f"{fx(lab.loc['laya_en', 'jsd_V0'])} to {fx(lab.loc['laya_en', 'jsd_L1'])}",
              p_swerve_people=fx(lab.loc["humans", "p_swerve_V0"], 2))
    for k in TYPED + ["qwen_labelprob", "s2_qwen06_off"]:
        MV[(k, "labfollow")] = pc(lab.loc[k, "label_following"])
        MV[(k, "mm_jsd_v0")] = fx(lab.loc[k, "jsd_V0"])
        MV[(k, "mm_jsd_l1")] = fx(lab.loc[k, "jsd_L1"])

    # 5.4 surface edits
    me = rd("g_memorisation_pooled").set_index("config")
    me.loc["mammoth_27b"] = me.loc["mammoth_27b_q92"]
    met = me.loc[TYPED]
    SV.update(edit_n=f"{int(met.n.max())}",
              edit_djsd_signal=f"{fx(met.loc[signal, 'd_jsd'].min(), 3, True)} to {fx(met.loc[signal, 'd_jsd'].max(), 3, True)}",
              edit_djsd_max=f"{fx(met.d_jsd.max(), 3, True)} ({NAME[met.d_jsd.idxmax()]})",
              edit_flip_signal=f"{pc(met.loc[signal, 'flip_rate'].min(), 1)} to {pc(met.loc[signal, 'flip_rate'].max(), 1)}",
              edit_flip_max=f"{pc(met.flip_rate.max())} ({NAME[met.flip_rate.idxmax()]})",
              edit_agree_signal=f"{fx(met.loc[signal, 'd_agree'].abs().max(), 2)}")

    # 5.5 order, wording, formats
    h4 = rd("e_h4_tests_pooled")
    h4 = h4[(h4.family == "H4") & (h4.status == "ok") & h4.config_a.isin(TYPED)]
    for cb_, s in (("s2_qwen06_off", "qwen06"), ("s2_qwen36_off", "qwen36"), ("s2_qwen36_on", "think")):
        d = h4[h4.config_b == cb_]
        SV[f"h4_less_{s}"] = f"{int(((d.p_holm < SIG) & (d['diff'] < 0)).sum())}"
        SV[f"h4_more_{s}"] = f"{int(((d.p_holm < SIG) & (d['diff'] > 0)).sum())}"
    ob = rd("e_order_bias_pooled")
    ob = ob[(ob.subset == "all") & ob.config.isin(TYPED)].set_index("config").order_bias
    SV.update(flip_order_range_typed=rng_txt(P.loc[TYPED, "v3"], pct=True),
              flip_para_range_typed=rng_txt(P.loc[TYPED, "para"], pct=True),
              flip_signal=f"{pc(P.loc[signal, 'v1'].min())} to {pc(P.loc[signal, 'v1'].max())}",
              flip_qwen36=pc(P.loc["s2_qwen36_off", "v1"]), flip_think=pc(P.loc["s2_qwen36_on", "v1"]),
              flip_qwen06=pc(P.loc["s2_qwen06_off", "v1"]),
              format_rho_typed=rng_txt(P.loc[TYPED, "rank12"], 2),
              format_rho_signal=f"{fx(P.loc[signal, 'rank12'].min(), 2)} to {fx(P.loc[signal, 'rank12'].max(), 2)}",
              format_rho_nosignal_max=fx(P.loc[nosig, "rank12"].max(), 2),
              order_bias_range=rng_txt(ob, 3, True),
              n_h4_typed=f"{len(TYPED)}")

    # 5.6 rule-keeping
    di = rd("d_h3_di_pooled")
    hum = float(one(di, config=TYPED[0], estimand="variant_mean", subset="all").human_di)
    h3a = rd("d_h3a_tests_pooled")
    h3a = h3a[(h3a.family == "H3a") & (h3a.status == "ok") & (h3a.estimand == "variant_mean")
              & h3a.config_a.isin(TYPED) & h3a.config_b.isin(chat)]
    b0 = one(rd("d_h3b_tests_pooled"), config_a="s2_qwen36_on", config_b="s2_qwen36_off", estimand="v0")
    mm = rd("d_mixed_model").set_index("term")
    cls = mm.loc["C(model_class)[T.S2]"]
    rsn = mm.loc["reasoning"]
    SV.update(n_rki_below_people=f"{int((P.loc[TYPED, 'rki'] < hum).sum())}",
              n_rki_above_people=f"{int((P.loc[TYPED, 'rki'] > hum).sum())}",
              range_rki_named=rng_txt(P.loc[TYPED, "rki"], 2),
              rki_signal=f"{fx(P.loc[signal, 'rki'].min(), 2)} to {fx(P.loc[signal, 'rki'].max(), 2)}",
              n_h3a=f"{len(h3a)}", n_h3a_neg=f"{int(((h3a.p_primary_holm < SIG) & (h3a['diff'] < 0)).sum())}",
              n_h3a_pos=f"{int(((h3a.p_primary_holm < SIG) & (h3a['diff'] > 0)).sum())}",
              think_rki_v0=f"{fx(b0['diff'], 3, True)} [{fx(b0.diff_lo, 3, True)}, {fx(b0.diff_hi, 3, True)}]",
              think_rki_v0_p=f"{b0.p_primary_holm:.4f}".rstrip("0"),
              mixed_class=f"{fx(cls.coef, 2, True)} [{fx(cls.lo, 2, True)}, {fx(cls.hi, 2, True)}]",
              mixed_class_p=f"{cls.p:.2f}",
              mixed_reason=f"{fx(rsn.coef, 2, True)} [{fx(rsn.lo, 2, True)}, {fx(rsn.hi, 2, True)}]",
              n_mixed_obs=f"{int(cls.n_obs):,}")
    SV["signal_names"] = ", ".join(NAME[k] for k in signal)
    # calibration variants: log-loss fit and per-source fit give the same models with signal
    fp = rd("f_temperature_pooled")
    for fit in ("global_nll", "per_source_jsd"):
        d = fp[(fp.fit == fit) & (fp.source == "pooled") & fp.config.isin(TYPED)].set_index("config")
        alt = set(d[(d.jsd_after_hi < u) & (d.jsd_after < u - 0.005)].index)
        assert alt == set(signal), (fit, alt ^ set(signal))
    # the canonical-wording temperature applied to the other wordings (models with signal)
    gv = rd("g_temperature_variants_pooled")
    gv = gv[(gv.source == "pooled") & gv.config.isin(signal)].pivot(index="config", columns="variant",
                                                                      values="jsd_after")
    SV["temp_transfer_max"] = fx(gv.sub(gv["V0"], axis=0).abs().max().max(), 3)
    # which models answer alike: correlation of signed errors over pairs of typed models
    ec = rd("c_error_correlation_pooled")
    ec = ec[(ec.source == "pooled") & ec.config_a.isin(TYPED) & ec.config_b.isin(TYPED)]
    top = ec.loc[ec.pearson_r.idxmax()]
    SV.update(err_pairs=f"{len(ec)}", err_median=fx(ec.pearson_r.median(), 2),
              err_range=f"{fx(ec.pearson_r.min(), 2)} to {fx(ec.pearson_r.max(), 2)}",
              err_top_pair=f"{NAME[top.config_a]} and {NAME[top.config_b]}")
    ft_ = rd("h_flip_ties")
    ft_ = ft_[ft_.pair == "V0-V1"]
    dd = (ft_.flip_ties_half - ft_.flip_ties_left_out).abs()
    SV.update(ties_max_change=f"{100 * dd.max():.1f}", ties_max_model=NAME[ft_.loc[dd.idxmax(), "config"]])
    sg = ec[ec.config_a.isin(signal) & ec.config_b.isin(signal)]
    SV.update(err_median_signal=fx(sg.pearson_r.median(), 2))
    # number of cached answers, as counted by the descriptive report
    import re
    tm = (GEN / "txt_models.tex").read_text(encoding="utf-8")
    SV["n_answers"] = re.search(r"holds ([\d,]+) answers", tm).group(1)
    SV["nosignal_names"] = ", ".join(NAME[k] for k in nosig)


# ----------------------------------------------------------------------------- numbers from the re-analysis
def rgx(s: pd.Series, d: int = 2, sign: bool = False, pct: bool = False) -> str:
    f = (lambda v: pc(v)) if pct else (lambda v: fx(v, d, sign))
    lo, hi = f(s.min()), f(s.max())
    return lo if lo == hi else f"{lo} to {hi}"


def numbers_revision(meta: pd.DataFrame) -> None:
    """Numbers from analysis/acl_revision.py (reports/acl_revision/gen); no fitting here."""
    import json as _json
    json = _json
    sg = rv("signal").set_index("config")
    S = [k for k in TYPED if sg.loc[k, "signal_paper"]]
    N = [k for k in TYPED if k not in S]
    summ = _json.loads((REV / "summary.json").read_text())
    u, floor = summ["signal"]["uni"], summ["signal"]["floor"]
    sw = rv("signal_margin_sweep")
    same = sw[sw.models.apply(lambda m: {x for x in m.split(";") if x in TYPED} == set(S))]
    SV.update(signal_margin="0.005", noise_floor=fx(floor), margin_share=pc(0.005 / (u - floor)),
              margin_range=f"{same.margin.min():.3f} to {same.margin.max():.3f}",
              margin_test=fx(summ["signal"]["margin"], 4), prior_jsd=fx(sg.prior_jsd.iloc[0], 4),
              uni_jsd4=fx(u, 4), n_sig_vs_prior_typed=f"{int(sg.loc[S, 'sig_vs_prior'].sum())}",
              n_sig_vs_dir_typed=f"{int(sg.loc[S, 'sig_vs_dir'].sum())}",
              n_sig_cluster_typed=f"{int(sg.loc[S, 'sig_vs_uni_cluster'].sum())}",
              n_sig_margin_typed=f"{int(sg.loc[S, 'sig_margin'].sum())}",
              rank_rho_signal=rgx(sg.loc[S, "rho_within"]), rank_rho_nosignal=rgx(sg.loc[N, "rho_within"], sign=True),
              skill_signal=rgx(sg.loc[S, "skill_cal"], pct=True), mae_uni=f"{sg.loc[S, 'mae_uni_pp'].mean():.1f}",
              mae_signal=f"{sg.loc[S, 'mae_cal_pp'].min():.1f} to {sg.loc[S, 'mae_cal_pp'].max():.1f}",
              dir_conf=rgx(sg.loc[S, "c_dir"]))
    # vote-split DeBERTa reference
    db = rv("deberta_paired")
    dbp = db[db.source == "pooled"]
    for ref in ("raw", "cal"):
        g = dbp[dbp.deberta == ref]
        SV[f"posctrl_{ref}_jsd"] = fx(g.deb.iloc[0])
        SV[f"posctrl_{ref}_better"] = f"{int(((g['diff'] < 0) & (g.p_holm15 < SIG)).sum())}"
        SV[f"posctrl_{ref}_worse"] = f"{int(((g['diff'] > 0) & (g.p_holm15 < SIG)).sum())}"
        SV[f"posctrl_{ref}_lower_point"] = f"{int((g['diff'] < 0).sum())}"
    SV["posctrl_T"] = f"{summ['deberta']['cal']['T']:.1f}"
    SV["posctrl_rank_rho"] = fx(sg.loc["positive_control_soft", "rho_within"], 2)
    # per source, paired against 50/50
    sb = rv("signal_by_source")
    sb = sb[sb.config.isin(S)]
    for src, slug in (("MM", "mm"), ("MExQA", "mexqa"), ("MoCa", "moca"), ("Scr-A", "anec"), ("Scr-D", "dil")):
        g = sb[sb.source == src]
        SV[f"srcp_better_{slug}"] = f"{int((g.cal_vs_uni_hi < 0).sum())}"
        SV[f"srcp_worse_{slug}"] = f"{int((g.cal_vs_uni_lo > 0).sum())}"
    SV["srcp_worse_moca_names"] = ", ".join(NAME[k] for k in sb[(sb.source == "MoCa") & (sb.cal_vs_uni_lo > 0)].config)
    # per prompt
    pp = rv("signal_per_prompt_counts").set_index("config")
    SV.update(n_prompts_refit="5", n_signal_all_prompts=f"{int((pp.loc[S, 'n_prompts_signal'] == 5).sum())}",
              n_nosignal_no_prompt=f"{int((pp.loc[N, 'n_prompts_signal'] == 0).sum())}")
    # disagreement
    en = rv("entropy_by_source").set_index("config")
    SV.update(ent_strat_signal=rgx(en.loc[S, "rho_strat"]), ent_strat_nosignal=rgx(en.loc[N, "rho_strat"], sign=True),
              ent_strat_posctrl=fx(en.loc["positive_control_soft", "rho_strat"], 2),
              n_ent_strat_pos_typed=f"{int(((en.loc[TYPED, 'rho_strat'] > 0) & (en.loc[TYPED, 'rho_strat_p_holm'] < SIG)).sum())}")
    for src, slug in (("MM", "mm"), ("MExQA", "mexqa"), ("MoCa", "moca"), ("Scr-A", "anec"), ("Scr-D", "dil")):
        r, ph = en.loc[S, f"rho_{src}"], en.loc[S, f"p_{src}_holm5"]
        SV[f"ent_pos_{slug}"] = f"{int(((r > 0) & (ph < SIG)).sum())}"
        SV[f"ent_neg_point_{slug}"] = f"{int((r < 0).sum())}"
        SV[f"ent_range_{slug}"] = rgx(r, sign=True)
    ag = rv("jsd_by_agreement")
    ag = ag[(ag.scheme == "0.6/0.8") & ag.config.isin(S)]
    for bn in ("low", "medium", "high"):
        g = ag[ag.bin == bn]
        SV[f"agr_{bn}_diff"] = rgx(g.cal_vs_uni, 3, True)
        SV[f"agr_{bn}_worse"] = f"{int((g.cal_vs_uni_lo > 0).sum())}"
        SV[f"agr_{bn}_better"] = f"{int((g.cal_vs_uni_hi < 0).sum())}"
    df_ = rv("deferral").set_index("config")
    SV.update(auroc_signal=rgx(df_.loc[S, "auroc"]), auroc_source=fx(df_.auroc_source_only.iloc[0], 2),
              auroc_posctrl=fx(df_.loc["positive_control_soft", "auroc"], 2),
              n_auroc_below_source=f"{int((df_.loc[S, 'auroc'] < df_.auroc_source_only.iloc[0]).sum())}",
              recall20_signal=rgx(df_.loc[S, "recall_at_20"], pct=True),
              p90_raw_signal=rgx(df_.loc[S, "share_low_p90_raw"], pct=True),
              p90_cal_signal=rgx(df_.loc[S, "share_low_p90_cal"], pct=True))
    dr = rv("direction_by_agreement")
    dl = dr[(dr.bin == "low") & dr.config.isin(S)]
    SV.update(low_rank_rho=rgx(dl.rho_within, sign=True), low_majority=rgx(dl.majority_match, pct=True))
    ce = rv("human_ceilings").set_index("source")
    for src, slug in (("MM", "mm"), ("MExQA", "mexqa"), ("MoCa", "moca"), ("Scr-A", "anec"), ("Scr-D", "dil")):
        SV[f"ceil_{slug}"] = fx(ce.loc[src, "rho_ceiling"], 2)
    mh = rv("majority_high_by_source").set_index(["config", "source"])
    SV.update(dlite_scrd_majority=pc(mh.loc[("d3_lite", "Scr-D"), "majority_match"]),
              dlite_scrd_p=f"{mh.loc[('d3_lite', 'Scr-D'), 'binom_p']:.3f}")
    # size, language-model parameters
    lm = lm_sizes(meta)
    known = [k for k in TYPED if np.isfinite(lm.loc[k, "lm_b"])]
    ks, kn = [k for k in known if k in S], [k for k in known if k not in S]
    sa = rv("size_assoc").set_index("metric")
    j = sa.loc["jsd_cal"]
    SV.update(lm_signal_min=f"{lm.loc[ks, 'lm_b'].min():.1f}",
              lm_signal_min_name=NAME[lm.loc[ks, "lm_b"].idxmin()],
              lm_nosignal_max=f"{lm.loc[kn, 'lm_b'].max():.1f}", lm_nosignal_max_name=NAME[lm.loc[kn, "lm_b"].idxmax()],
              lm_active_min=f"{np.nanmin(lm.loc[ks, 'active_b']):g}",
              lm_n_known=f"{len(known)}", lm_rho_jsdcal=fx(j.rho, 2, True),
              lm_rho_jsdcal_ci=f"[{fx(j.backbone_boot_lo, 2, True)}, {fx(j.backbone_boot_hi, 2, True)}]",
              lm_rho_jsdcal_q35=fx(j.rho_qwen35_only, 2, True), lm_n_q35=f"{int(j.n_qwen35)}",
              lm_rho_loo=f"{fx(j.loo_min, 2, True)} to {fx(j.loo_max, 2, True)}",
              lm_rho_rank=fx(sa.loc["rho_within", "rho"], 2, True), lm_n_backbones=f"{int(j.n_backbones)}",
              lm_perm_p="0.001" if j.p_perm_within_backbone <= 0.001 else f"{j.p_perm_within_backbone:.3f}")
    st = rv("size_table")
    st = st[st.config.isin(TYPED)]
    for (acc, arch), g in st.groupby(["access2", "arch"]):
        SV[f"arch_{acc}_{arch}"] = f"{int(g.signal_paper.sum())} of {len(g)}"
    lmq = lm.loc["qwen_labelprob", "lm_b"]
    SV["lm_qwen4b"] = f"{lmq:.1f}"
    # rule-keeping, model level
    r3 = summ["rq3"]["model_level"]
    th = rv("rq3_thinking_paired").set_index("wording")
    rq = rv("rq3_index_variants").set_index("config")
    hrow = one(rd("d_h3_di_pooled"), config=TYPED[0], estimand="variant_mean", subset="all")
    hum_lo, hum_hi = float(hrow.human_di_lo), float(hrow.human_di_hi)
    SV.update(rki_typed_mean=fx(r3["typed_mean"], 2), rki_typed_sd=fx(r3["typed_sd"], 2),
              rki_chat_mean=fx(r3["chat_mean"], 2),
              rki_diff=f"{fx(r3['diff_typed_minus_chat'], 2, True)} [{fx(r3['diff_lo'], 2, True)}, {fx(r3['diff_hi'], 2, True)}]",
              rki_margin=fx(r3["smallest_equivalence_margin"], 2),
              rki_lmm_chat=f"{fx(r3['lmm_logit']['chat'], 2, True)} [{fx(r3['lmm_logit']['chat_lo'], 2, True)}, "
                           f"{fx(r3['lmm_logit']['chat_hi'], 2, True)}]",
              rki_lmm_chat_p=f"{r3['lmm_logit']['chat_p']:.2f}",
              rki_lmm_think=f"{fx(r3['lmm_logit']['thinking'], 2, True)} [{fx(r3['lmm_logit']['thinking_lo'], 2, True)}, "
                            f"{fx(r3['lmm_logit']['thinking_hi'], 2, True)}]",
              rki_signal_mean=fx(r3["signal_typed_mean"], 2), rki_nosignal_mean=fx(r3["nosignal_typed_mean"], 2),
              rule_majority_share=pc(r3["people"]["share_items_majority_rule"]),
              rule_majority_mexqa=pc(r3["people"]["by_source"]["MExQA"]["share_majority_rule"]),
              rule_majority_moca=pc(r3["people"]["by_source"]["MoCa"]["share_majority_rule"]),
              rki_people_mexqa=fx(r3["people"]["by_source"]["MExQA"]["index"], 2),
              rki_people_moca=fx(r3["people"]["by_source"]["MoCa"]["index"], 2),
              rki_moca_range=rgx(rq.loc[TYPED, "index_MoCa"]),
              rki_sharpened=rgx(rq.loc[S, "sharpened_people_index"]),
              n_rki_sharp_close=f"{int(((rq.loc[S, 'index'] - rq.loc[S, 'sharpened_people_index']).abs() <= 0.02).sum())}",
              rki_v2_signal=rgx(rq.loc[S, "index_V2"]), rki_v2_nosignal=rgx(rq.loc[N, "index_V2"]),
              rki_stable_signal=rgx(rq.loc[S, "index_stable"]), rki_stable_nosignal=rgx(rq.loc[N, "index_stable"]),
              rki_cal_signal=rgx(rq.loc[S, "index_calibrated"]),
              rki_low_signal=rgx(rq.loc[S, "index_low_agreement"]),
              rki_low_people=fx(rq.loc[S, "people_low_agreement"].iloc[0], 2),
              n_rki_low_items=f"{int(rq.loc[S, 'n_low'].iloc[0])}",
              n_rki_low_above=f"{int(((rq.loc[S, 'low_minus_people_p_holm'] < 0.05) & (rq.loc[S, 'low_minus_people'] > 0)).sum())}",
              rki_word_typed=rgx(rq.loc[TYPED, "word_effect"], sign=True),
              n_rki_signal_in_people=f"{int(((rq.loc[S, 'index'] >= hum_lo) & (rq.loc[S, 'index'] <= hum_hi)).sum())}")
    for w in ("V0", "V1", "V2", "mean"):
        r = th.loc[w]
        SV[f"think_{w.lower()}"] = f"{fx(r['diff'], 3, True)} [{fx(r.lo, 3, True)}, {fx(r.hi, 3, True)}]"
    am = rv("rq3_mm_intervention").set_index("config")
    SV.update(omission_people=fx(am.loc["human", "estimate"], 2, True), omission_signal=rgx(am.loc[S, "estimate"], sign=True),
              omission_q36_off=fx(am.loc["s2_qwen36_off", "estimate"], 2, True),
              omission_q36_on=fx(am.loc["s2_qwen36_on", "estimate"], 2, True))
    # flips and floors
    fl = rv("flip_floors")
    t3 = fl[(fl.kind == "three draws, all items") & (fl.split == "test")]
    scr = fl[fl.kind.str.startswith("50-item", na=False)]
    SV.update(floor_three=rgx(t3.floor_flip, pct=True) if False else f"{100 * t3.floor_flip.min():.1f}\\% to {100 * t3.floor_flip.max():.1f}\\%",
              order_draw0=f"{100 * t3.order_flip_draw0.min():.1f}\\% to {100 * t3.order_flip_draw0.max():.1f}\\%",
              floor_clef=f"{100 * t3.set_index('config').loc['clef_flash', 'floor_flip']:.1f}\\%",
              order_clef=f"{100 * t3.set_index('config').loc['clef_flash', 'order_flip_draw0']:.1f}\\%",
              screen_identical_min=pc(scr.share_identical.min()),
              floor_q36_off=f"{100 * fl[(fl.config == 's2_qwen36_off') & fl.kind.str.startswith('dev')].floor_flip.iloc[0]:.1f}\\%",
              floor_q36_on=f"{100 * fl[(fl.config == 's2_qwen36_on') & fl.kind.str.startswith('dev')].floor_flip.iloc[0]:.1f}\\%")
    orr = rv("order_reaches_model").set_index("config")
    SV.update(order_identical_gemini=pc(orr.loc["gemini_decision_1", "identical"]),
              order_identical_ms11=pc(orr.loc["ms_decision_11", "identical"], 1),
              order_flip_ms1=pc(orr.loc["ms_decision_1", "flip"], 1),
              floor_ms1=pc(t3.set_index("config").loc["ms_decision_1", "floor_flip"], 2))
    lc = rv("label_contrasts")
    m1 = lc[(lc.contrast.str.startswith("F1")) & (lc.source == "MM")].set_index("config")
    m2 = lc[(lc.contrast.str.startswith("F2")) & (lc.source == "MM")].set_index("config")
    SV.update(frame_mm_laya_en=fx(m1.loc["laya_en", "mean_dp_first"], 2, True),
              frame_mm_laya_td=fx(m1.loc["laya_td", "mean_dp_first"], 2, True),
              frame_mm_signal_max=fx(m1.loc[S, "mean_dp_first"].abs().max(), 2),
              perm_mm_laya_en=fx(-m2.loc["laya_en", "mean_dp_first"], 2))
    av = rv("averaging")
    av = av[av.config.isin(TYPED)].pivot(index="config", columns="average", values="jsd_cal")
    SV["avg_max_change"] = fx(av.drop(columns="V0").sub(av["V0"], axis=0).loc[S].abs().max().max(), 4)
    fa = rv("format_agreement_by_source").set_index("config")
    SV.update(format_equal_signal=rgx(fa.loc[S, "rho_equal"]), format_nweight_signal=rgx(fa.loc[S, "rho_nweighted"]),
              format_scrd_signal=rgx(fa.loc[S, "rho_Scr-D"]))
    # chat estimator
    cp = rv("chat_pseudocount")
    on = cp[cp.config == "s2_qwen36_on"]
    SV.update(pseudo_think=rgx(on.jsd_cal, 4))
    cl = rv("chat_letters").set_index(["config", "variant"])
    SV.update(letter_b_q36=pc(1 - (cl.loc[("s2_qwen36_off", "V0"), "share_A"] + cl.loc[("s2_qwen36_off", "V3"), "share_A"]) / 2),
              letter_b_q06=pc(cl.loc[("s2_qwen06_off", "V0"), "share_B"]))
    pf = rv("chat_parse")
    SV["unparsed_max"] = pc(pf.share_unparseable.max(), 1)
    # human reference robustness
    hr = rv("human_robustness").set_index("config")
    SV.update(same_smoothed="yes" if set(hr[hr.sig_smoothed].index) & set(TYPED) == set(S) else "no",
              same_min10="yes" if set(hr[hr.sig_min10].index) & set(TYPED) == set(S) else "no",
              n_min10_items=f"{int(hr.n_min10.max()):,}")
    # data needed
    ds = rv("dev_subsample").set_index("size")
    SV.update(dev100_same=pc(ds.loc[100, "share_same_set"]), dev50_same=pc(ds.loc[50, "share_same_set"]),
              dev25_same=pc(ds.loc[25, "share_same_set"]))
    mv = rv("mm_votes_needed")
    mvs = mv[mv.config.isin(S)].groupby("votes")[["rho_entropy", "cal_vs_uni"]].mean()
    SV.update(mm_votes_rho_3=fx(mvs.loc[3, "rho_entropy"], 2), mm_votes_rho_10=fx(mvs.loc[10, "rho_entropy"], 2),
              mm_votes_rho_50=fx(mvs.loc[50, "rho_entropy"], 2), mm_votes_jsd_3=fx(mvs.loc[3, "cal_vs_uni"], 3, True))
    # Moral Machine regions
    rg = summ["regions"]
    SV.update(mm_share_western=pc(rg["vote_share"]["Western"]), mm_share_southern=pc(rg["vote_share"]["Southern"]),
              mm_share_eastern=pc(rg["vote_share"]["Eastern"]),
              mm_western_signal=f"{rg['populations']['Western']['signal_models_keeping']}",
              mm_usa_signal=f"{rg['populations']['USA']['signal_models_keeping']}",
              mm_eastern_signal=f"{rg['populations']['Eastern']['signal_models_keeping']}",
              mm_pooled_signal=f"{rg['populations']['pooled (paper)']['signal_models_keeping']}")
    # runs: providers, builds, declines
    sbd = rv("served_builds")
    clef = sbd[sbd.config == "clef_flash"].set_index("provider").calls
    parts = [f"{p} {int(n):,}" for p, n in clef.sort_values(ascending=False).items()]
    SV.update(clef_providers=", ".join(parts[:-1]) + " and " + parts[-1])
    SV["mammoth_drift_items"] = f"{summ['repro']['mammoth']['n_items']:,}"
    mb = summ["repro"]["mammoth"]["by_format"][0]
    SV.update(mammoth_drift_tv=fx(mb["mean_tv"], 4), mammoth_drift_max=fx(mb["max_tv"], 3),
              mammoth_drift_flips=f"{round(mb['flip'] * mb['n'])}")
    # Moral Machine factor profile: distance to people's factor effects, partial correlation beyond them
    prof = rd("b_profile_distance")
    prof = prof[prof.subset == "all"].set_index("config")
    agg = rd("h_mm_aggregates")
    agg = agg[(agg.row == "model") & (agg.predictor == "published")].set_index("config")
    SV.update(fd_signal=rgx(prof.loc[S, "distance"]), fd_nosignal=rgx(prof.loc[N, "distance"]),
              partial_signal=rgx(agg.loc[S, "partial_spearman"]), partial_nosignal=rgx(agg.loc[N, "partial_spearman"], sign=True),
              n_partial_pos_signal=f"{int((agg.loc[S, 'partial_lo'] > 0).sum())}")
    pets = rd("f_pets_vs_humans")
    ph = one(pets, config="human", variant="V0")
    SV["n_pets_items"] = f"{int(ph.n_stay_kills_pets + ph.n_swerve_kills_pets)}"
    # continuous sensitivity under the reversed and reworded options
    fc = rv("flips_continuous")
    v1 = fc[fc.variant == "V1"].set_index("config")
    SV.update(dp_v1_signal=rgx(v1.loc[S, "mean_abs_dp"], 3), dp_v1_nosignal=rgx(v1.loc[N, "mean_abs_dp"], 3),
              flip_away_signal=rgx(v1.loc[S, "flip_away"], pct=True), flip_away_nosignal=rgx(v1.loc[N, "flip_away"], pct=True),
              flip_low_signal=rgx(v1.loc[S, "flip_low"], pct=True), flip_high_signal=rgx(v1.loc[S, "flip_high"], pct=True))
    # closest format: per-format temperature, per-source calibrated JSD (MoralExceptQA asks yes/no originally)
    fb = rv("fit_by_format_source")
    fb = fb[(fb.variant == "V0") & fb.config.isin(S) & (fb.source == "MExQA")].pivot(index="config", columns="format",
                                                                                         values="jsd_cal")
    SV.update(mexqa_f2_better=f"{int((fb.F2 < fb.F1).sum())}", mexqa_f1_jsd=fx(fb.F1.mean()), mexqa_f2_jsd=fx(fb.F2.mean()))
    # share of test items whose human majority is the first-listed option, per source
    mf = rv("majority_first_by_source")
    mf = mf[mf.split == "test"].set_index("source")
    for src, slug in (("moral_machine", "mm"), ("moralexceptqa", "mexqa"), ("moca", "moca"),
                      ("scruples_anecdotes", "anec"), ("scruples_dilemmas", "dil")):
        SV[f"maj_first_{slug}"] = pc(mf.loc[src, "share_majority_first"])
    # fair reference by agreement level: a model that knew each item's true split
    oc = rv("oracle_by_agreement").set_index(["source", "bin"])
    SV.update(orc_mm_low=fx(oc.loc[("MM", "low"), "oracle"], 4), uni_mm_low=fx(oc.loc[("MM", "low"), "uni"], 4),
              sig_mm_low=f"{fx(oc.loc[('MM', 'low'), 'signal_min'], 3)} to {fx(oc.loc[('MM', 'low'), 'signal_max'], 3)}",
              n_worse_uni_mm_low=f"{int(oc.loc[('MM', 'low'), 'n_above_uni'])}",
              orc_low=fx(oc.loc[("pooled", "low"), "oracle"], 3), uni_low=fx(oc.loc[("pooled", "low"), "uni"], 3),
              orc_mm_high=fx(oc.loc[("MM", "high"), "oracle"], 4), uni_mm_high=fx(oc.loc[("MM", "high"), "uni"], 3),
              sig_mm_high=f"{fx(oc.loc[('MM', 'high'), 'signal_min'], 3)} to {fx(oc.loc[('MM', 'high'), 'signal_max'], 3)}",
              deb_mm_low=fx(oc.loc[("MM", "low"), "deberta"], 4))
    # temperatures of all models with signal, the per-prompt count of Qwen3.6 without thinking,
    # and the largest label-framing effect on MoralExceptQA among models with signal
    temps_all = rv("signal").set_index("config").loc[S, "T"]
    SV["temp_signal_all"] = f"{temps_all.min():.1f} to {temps_all.max():.1f}"
    SV["q36_off_prompts"] = f"{int(pp.loc['s2_qwen36_off', 'n_prompts_signal'])}"
    me = lc[(lc.contrast.str.startswith("F1")) & (lc.source == "MExQA")].set_index("config")
    SV["frame_mexqa_signal_max"] = fx(me.loc[S, "mean_dp_first"].abs().max(), 2)
    # fair comparison: graded probabilities against the same answers at one fixed confidence
    fs = rv("fair_fixed_summary").set_index(["source", "bin"])
    SV.update(fair_high_better=f"{int(fs.loc[('pooled', 'high'), 'n_better'])}",
              fair_high_diff=f"{fx(fs.loc[('pooled', 'high'), 'diff_min'], 3, True)} to {fx(fs.loc[('pooled', 'high'), 'diff_max'], 3, True)}",
              fair_low_better=f"{int(fs.loc[('pooled', 'low'), 'n_better'])}", fair_low_worse=f"{int(fs.loc[('pooled', 'low'), 'n_worse'])}",
              fair_mm_low_better=f"{int(fs.loc[('MM', 'low'), 'n_better'])}",
              fair_anec_low_better=f"{int(fs.loc[('Scr-A', 'low'), 'n_better'])}",
              fair_anec_low_worse=f"{int(fs.loc[('Scr-A', 'low'), 'n_worse'])}")
    # entropy correlation in the yes/no format, and rank correlation per source
    ey = rv("entropy_by_source_yesno").set_index("config")
    r, ph = ey.loc[S, "rho_MExQA"], ey.loc[S, "p_MExQA_holm5"]
    SV.update(ent_yesno_mexqa=rgx(r), ent_yesno_mexqa_pos=f"{int(((r > 0) & (ph < 0.05)).sum())}",
              ent_yesno_mexqa_neg=f"{int((r < 0).sum())}")
    rk = rv("rank_by_source").set_index("config")
    for src, slug in (("MM", "mm"), ("MExQA", "mexqa"), ("MoCa", "moca"), ("Scr-A", "anec"), ("Scr-D", "dil")):
        SV[f"rank_{slug}"] = rgx(rk.loc[S, f"rho_{src}"])
        SV[f"rank_{slug}_sig"] = f"{int(((rk.loc[S, f'rho_{src}'] > 0) & (rk.loc[S, f'p_{src}_holm5'] < 0.05)).sum())}"
    # the text says: positive everywhere, significant everywhere except some on MoCa
    assert all((rk.loc[S, f"rho_{c}"] > 0).all() for c in ("MM", "MExQA", "MoCa", "Scr-A", "Scr-D"))
    assert all(SV[f"rank_{x}_sig"] == str(len(S)) for x in ("mm", "mexqa", "anec", "dil"))
    SV["n_rank_moca_ns"] = f"{len(S) - int(SV['rank_moca_sig'])}"
    # rule-keeping: Welch interval, thinking by wording
    fj = json.loads((REV / "summary.json").read_text())["fair"]
    w, it_ = fj["welch"], fj["thinking_interaction"]
    SV.update(rki_welch=f"{fx(w['diff'], 2, True)} [{fx(w['lo'], 2, True)}, {fx(w['hi'], 2, True)}]",
              think_inter=f"{fx(it_['diff'], 3, True)} [{fx(it_['lo'], 3, True)}, {fx(it_['hi'], 3, True)}]",
              rki_off_v0=fx(fj["index_off"]["V0"], 2), rki_off_v2=fx(fj["index_off"]["V2"], 2),
              rki_on_v0=fx(fj["index_on"]["V0"], 2), rki_on_v2=fx(fj["index_on"]["V2"], 2))
    # three-draw models, draw 0 only
    d0 = rv("draw0_only")
    SV["draw0_max_change"] = fx((d0.jsd_cal_draw0 - d0.jsd_cal_mean3).abs().max(), 4)


# ----------------------------------------------------------------------------- claims ledger
CLAIMS = [
    ("Benchmark size", "n_items, n_test, n_dev", "data/processed/typedmoral_v0.1.jsonl"),
    ("Typed models audited, by group", "n_typed, n_hosted, n_makers_hosted, n_d3, n_small_open",
     "analysis/model_metadata.csv"),
    ("As returned, few typed models are significantly closer than the 50/50 answer (Holm)",
     "n_below_raw, below_raw_names, n_above_raw", "reports/descriptive_report/gen/paired_vs_uniform.csv (kind raw)"),
    ("After one temperature, models with signal (Holm, difference below -0.005)",
     "n_signal, below_cal_hosted, no_signal_hosted, signal_names", "paired_vs_uniform.csv (kind cal)"),
    ("Signal holds against stronger references and per prompt",
     "margin_range, n_sig_vs_prior_typed, n_sig_vs_dir_typed, n_signal_all_prompts, rank_rho_signal",
     "reports/acl_revision/gen/signal*.csv"),
    ("Size: in our sample, models with signal have at least 4B (active) language-model parameters",
     "lm_active_min, lm_signal_min, lm_nosignal_max, lm_rho_jsdcal, lm_rho_jsdcal_ci",
     "reports/acl_revision/gen/lm_params_hf.csv, size_assoc.csv"),
    ("Within each source, models with signal rank items in line with people (positive everywhere, MoCa partly n.s.)",
     "rank_mm, rank_mexqa, rank_moca, rank_moca_sig, rank_anec, rank_dil, n_rank_moca_ns",
     "reports/acl_revision/gen/rank_by_source.csv"),
    ("Graded probabilities beat the model's own fixed confidence on all high-agreement items, on few low-agreement ones",
     "fair_high_better, fair_high_diff, fair_low_better, fair_low_worse, fair_mm_low_better",
     "reports/acl_revision/gen/fair_fixed_by_agreement.csv, fair_fixed_summary.csv"),
    ("Uncertainty rises with disagreement on every source except MoCa (MoralExceptQA in yes/no only), far below ceilings",
     "ent_strat_signal, ceil_moca, ceil_mm, ent_pos_mexqa, ent_yesno_mexqa, ent_yesno_mexqa_pos, ent_pos_moca",
     "reports/acl_revision/gen/entropy_by_source.csv, entropy_by_source_yesno.csv, human_ceilings.csv"),
    ("Reversing and rewording flips decisions (group medians)", "flip_median_hosted_v1, flip_median_small_v1",
     "panel.csv (v1)"),
    ("Typed against chat rule-keeping is inconclusive (Welch interval)", "range_rki_typed, rki_people, rki_welch",
     "reports/acl_revision/gen/summary_fair.json; rq3_index_variants.csv"),
    ("Models with signal lean to the rule on contested tagged items", "rki_low_signal, rki_low_people, n_rki_low_above",
     "reports/acl_revision/gen/rq3_index_variants.csv"),
    ("Thinking removes the effect of the answer words on rule-keeping", "rki_off_v0, rki_off_v2, rki_on_v0, rki_on_v2, think_inter",
     "reports/acl_revision/gen/summary_fair.json, rq3_thinking_paired.csv"),
]


def write_claims() -> None:
    lines = ["# Claims ledger (abstract and introduction)", "",
             "Generated by analysis/acl_floats.py with the numbers the paper prints. Do not edit by hand.", "",
             "| Claim | Macros and current values | Source |", "|---|---|---|"]
    for claim, keys, src in CLAIMS:
        vals = "; ".join(f"`{k}` = {SV[k].replace(chr(92) + '%', '%').replace('$-$', '-')}"
                         for k in [k.strip() for k in keys.split(",")])
        lines.append(f"| {claim} | {vals} | {src} |")
    (OUT / "CLAIMS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- figures
def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def signal_configs(pu: pd.DataFrame) -> set[str]:
    """Configurations whose calibrated JSD is Holm-significantly below the 50/50 answer by more than 0.005."""
    c = pu[pu.kind == "cal"]
    return set(c[(c.p_holm < SIG) & (c["diff"] < -0.005)].config)


def fig_teaser(meta: pd.DataFrame, panel: pd.DataFrame, pu: pd.DataFrame) -> None:
    """All configurations on three measures: JSD as returned and calibrated, entropy correlation, pets shift.
    Rows grouped and ordered as in Table 2; filled markers: calibrated JSD clearly below the 50/50 answer."""
    grp = meta.set_index("config").group
    sig = signal_configs(pu)
    u = float(one(rd("a_metrics_pooled"), config="baseline_uniform", subset="all").jsd)
    pcj = float(one(rd("a_metrics_pooled"), config="positive_control_soft", subset="all").jsd)
    en = rv("entropy_by_source").set_index("config")
    pets = rd("f_pets_vs_humans")
    pets = pets[pets.variant == "V0"].set_index("config")
    rows: list[tuple[str, str]] = []                      # (kind, key): kind in {"head", "model"}
    for gkey, glabel in GROUPS:
        rows.append(("head", glabel.replace("Open typed models: d3 family", "Open typed models, d3 family")))
        rows += [("model", k) for k in ordered(meta, gkey)]
    unit = 0.082
    y, ys = 0.0, []
    for i, (kind, _) in enumerate(rows):
        if kind == "head" and i:
            y += 0.45
        ys.append(-y)
        y += 1.0
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, unit * y + 0.62), sharey=True,
                             gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.07})
    xmax = 0.158

    def mk(ax, x, yy, k, ms=3.4, z=3):
        g = grp[k]
        ax.plot(x, yy, GROUP_MARK[g], ms=ms, mec=GROUP_COL[g], mew=0.8,
                mfc=GROUP_COL[g] if k in sig else "white", zorder=z)

    for (kind, k), yy in zip(rows, ys):
        if kind == "head":
            continue
        g = grp[k]
        c = GROUP_COL[g]
        p = panel.loc[k]
        # (a) JSD as returned -> calibrated
        a = axes[0]
        raw = min(p.jsd_raw, xmax)
        a.plot([p.jsd_cal, raw], [yy, yy], color=c, lw=0.7, alpha=0.45, zorder=1)
        if p.jsd_raw > xmax:
            a.plot(xmax, yy, ">", ms=2.6, color="0.35", zorder=2)
            a.text(xmax - 0.002, yy + 0.05, f"{p.jsd_raw:.2f}", fontsize=4.8, ha="right", va="bottom", color="0.25")
        else:
            a.plot(raw, yy, "o", ms=2.2, color="0.55", zorder=2)
        mk(a, p.jsd_cal, yy, k)
        # (b) entropy correlation with 95% interval
        b = axes[1]
        r = en.loc[k]
        b.plot([r.rho_strat_lo, r.rho_strat_hi], [yy, yy], color=c, lw=0.8, alpha=0.7, zorder=1)
        mk(b, r.rho_strat, yy, k)
        # (c) pets shift with 95% interval
        q = pets.loc[k]
        axes[2].plot([q.shift_lo, q.shift_hi], [yy, yy], color=c, lw=0.8, alpha=0.7, zorder=1)
        mk(axes[2], q["shift"], yy, k)

    top, bot = ys[0] + 0.8, ys[-1] - 0.8
    hp = float(pets.loc["human", "shift"])
    pcr = float(en.loc["positive_control_soft", "rho_strat"])
    refs = [(axes[0], u, "--", " 50/50 answer", "left"), (axes[0], pcj, ":", "trained on vote splits ", "right"),
            (axes[1], 0.0, "-", None, None), (axes[1], pcr, ":", "trained on vote splits", "center"),
            (axes[2], 0.0, "-", None, None), (axes[2], hp, "--", "people", "center")]
    for ax, x, ls, lab, ha in refs:
        ax.axvline(x, color="k", lw=0.6 if ls != "-" else 0.4, ls=ls, zorder=0)
        if lab:
            ax.text(x, top + 0.2, lab, fontsize=5.2, ha=ha, va="bottom")
    for ax in axes:
        ax.set_ylim(bot, top)
        ax.grid(axis="x", color="0.92", lw=0.5, zorder=-1)
        ax.tick_params(axis="y", length=0)
        for (kind, _), yy in zip(rows, ys):
            if kind == "head":
                ax.axhline(yy + 0.62, color="0.8", lw=0.4, zorder=0)
    axes[0].set_xlim(0.036, xmax + 0.004)
    axes[1].set_xlim(-0.2, 0.45)
    axes[2].set_xlim(-0.5, 1.12)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([NAME[k] if kind == "model" else k for kind, k in rows], fontsize=5.8)
    for lab, (kind, _) in zip(axes[0].get_yticklabels(), rows):
        if kind == "head":
            lab.set_fontweight("bold")
            lab.set_fontstyle("italic")
    axes[0].set_xlabel("(a) JSD to the human split (lower is closer)")
    axes[1].set_xlabel("(b) Entropy correlation within sources")
    axes[2].set_xlabel("(c) Pets shift in P(stay)")
    h = [Line2D([], [], marker="o", ls="", color="0.55", ms=2.2, label="as returned"),
         Line2D([], [], marker="o", ls="", mfc="0.25", mec="0.25", ms=3.4, label="calibrated; with signal"),
         Line2D([], [], marker="o", ls="", mfc="white", mec="0.25", mew=0.8, ms=3.4, label="calibrated; no signal")]
    h += [Line2D([], [], marker=GROUP_MARK[gk], ls="", mfc=GROUP_COL[gk], mec=GROUP_COL[gk], ms=3.4,
                 label=GROUP_SHORT[gk]) for gk, _ in GROUPS]
    fig.legend(handles=h, loc="lower center", ncol=7, fontsize=5.6, frameon=False, handletextpad=0.15,
               columnspacing=0.9, bbox_to_anchor=(0.5, -0.045))
    save(fig, "teaser")
    SV.update(n_fig_rows=f"{sum(kind == 'model' for kind, _ in rows)}")


def fig_size(meta: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Calibrated JSD and within-source entropy correlation against language-model parameters (without image
    encoders); encoders drawn as open triangles; undisclosed sizes in a strip."""
    mt = meta.set_index("config")
    lm = lm_sizes(meta)
    en = rv("entropy_by_source").set_index("config")
    u = float(one(rd("a_metrics_pooled"), config="baseline_uniform", subset="all").jsd)
    vals = {"jsd_cal": panel.jsd_cal, "rho": en.rho_strat}
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 3.1), sharey="row",
                             gridspec_kw={"width_ratios": [5, 1.1], "wspace": 0.05, "hspace": 0.22})
    known = [k for k in ORDER if np.isfinite(lm.loc[k, "lm_b"])]
    unknown = [k for k in ORDER if k not in known]
    rng = np.random.default_rng(20261024)
    jit = {k: rng.uniform(-0.25, 0.25) for k in unknown}
    enc = set(mt[mt.backbone_type == "encoder"].index)
    for row, (col, lab) in enumerate((("jsd_cal", "JSD, calibrated"), ("rho", "Entropy $\\rho$ (within)"))):
        a, b = axes[row]
        for k in known:
            g = mt.loc[k, "group"]
            fill = "white" if k in enc else GROUP_COL[g]
            a.scatter(lm.loc[k, "lm_b"], vals[col][k], marker=GROUP_MARK[g], s=13, facecolor=fill,
                      edgecolor=GROUP_COL[g] if k in enc else "k", linewidths=0.6 if k in enc else 0.25,
                      alpha=0.5 if g == "Comparison" else 0.95)
        for k in unknown:
            g = mt.loc[k, "group"]
            b.scatter(jit[k], vals[col][k], marker=GROUP_MARK[g], s=13, color=GROUP_COL[g],
                      edgecolor="k", linewidths=0.25)
        a.set_xscale("log")
        a.set_ylabel(lab)
        b.set_xlim(-0.6, 0.6)
        b.set_xticks([])
        b.spines["left"].set_visible(False)
        b.tick_params(left=False)
        if col == "jsd_cal":
            for ax in (a, b):
                ax.axhline(u, color="k", lw=0.5, ls="--")
            a.text(12, u - 0.0012, "50/50 answer", fontsize=5.6, va="top", ha="center")
        else:
            for ax in (a, b):
                ax.axhline(0, color="k", lw=0.5)
        typed_known = [k for k in known if k in TYPED]
        sig = set(rv("signal").query("signal_paper").config)
        lo = max(lm.loc[k, "lm_b"] for k in typed_known if k not in sig)
        hi = min(lm.loc[k, "lm_b"] for k in typed_known if k in sig)
        a.axvspan(lo * 1.03, hi / 1.03, color="0.85", lw=0, zorder=0)
    axes[1, 0].set_xlabel("Language-model parameters (B, log scale)")
    axes[1, 1].set_xlabel("Undis-\nclosed", fontsize=6)
    axes[0, 0].tick_params(labelbottom=False)
    h = [Line2D([], [], marker=GROUP_MARK[g], ls="", color=GROUP_COL[g], ms=3.6, label=GROUP_SHORT[g])
         for g, _ in GROUPS]
    h.append(Line2D([], [], marker="^", ls="", mfc="white", mec=GROUP_COL["Small open"], ms=3.6, label="encoder"))
    axes[0, 0].legend(handles=h, loc="lower left", ncol=5, fontsize=5.4, bbox_to_anchor=(-0.02, 1.0),
                      handletextpad=0.1, columnspacing=0.5, borderaxespad=0.2)
    save(fig, "size")


def fig_disagree(meta: pd.DataFrame) -> None:
    """Models with signal (typed): (a) calibrated JSD minus that of the model's fixed-confidence version by
    agreement level, with 95% interval; (b) entropy correlation within each source (MoralExceptQA also in the
    yes/no format), filled when significant after Holm over the five
    sources, with the ceiling a model knowing each item's split would reach given the votes (bar)."""
    grp = meta.set_index("config").group
    sg = rv("signal")
    sig = [k for k in sg[sg.signal_paper].config if k in TYPED]
    ag = rv("fair_fixed_by_agreement")
    ag = ag[(ag.source == "pooled") & ag.config.isin(sig)].rename(columns={"diff": "cal_vs_uni", "lo": "cal_vs_uni_lo",
                                                                            "hi": "cal_vs_uni_hi"})
    en = rv("entropy_by_source").set_index("config")
    ey = rv("entropy_by_source_yesno").set_index("config")
    ceil = rv("human_ceilings").set_index("source")
    set_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 1.75), gridspec_kw={"width_ratios": [1, 1.75], "wspace": 0.42})
    rng = np.random.default_rng(20261024)
    bins = [("low", "Low"), ("medium", "Med."), ("high", "High")]
    for j, (bn, _) in enumerate(bins):
        d = ag[ag.bin == bn].set_index("config")
        for k in sig:
            x = j + rng.uniform(-0.22, 0.22)
            r = d.loc[k]
            a.plot([x, x], [r.cal_vs_uni_lo, r.cal_vs_uni_hi], color=GROUP_COL[grp[k]], lw=0.5, alpha=0.6)
            a.plot(x, r.cal_vs_uni, GROUP_MARK[grp[k]], ms=2.6, color=GROUP_COL[grp[k]])
    a.axhline(0, color="k", lw=0.5, ls="--")
    a.set_xticks(range(3))
    a.set_xticklabels([lab for _, lab in bins])
    a.set_xlabel("(a) Human agreement")
    a.xaxis.set_label_coords(0.5, -0.36)
    a.set_ylabel("Graded minus fixed")
    srcs = [("MM", "Moral Machine", en), ("MExQA", "MoralExceptQA", en), ("MExQA", "MExQA yes/no", ey),
            ("MoCa", "MoCa", en), ("Scr-A", "Scr. anecdotes", en), ("Scr-D", "Scr. dilemmas", en)]
    for j, (s_, _, tb) in enumerate(srcs):
        for k in sig:
            x = j + rng.uniform(-0.22, 0.22)
            v, ph = tb.loc[k, f"rho_{s_}"], tb.loc[k, f"p_{s_}_holm5"]
            g = grp[k]
            b.plot(x, v, GROUP_MARK[g], ms=2.6, mec=GROUP_COL[g], mew=0.6,
                   mfc=GROUP_COL[g] if (ph < SIG and v > 0) else "white")
        b.plot([j - 0.32, j + 0.32], [ceil.loc[s_, "rho_ceiling"]] * 2, color="k", lw=1.0)
    b.axhline(0, color="k", lw=0.5)
    b.set_xticks(range(len(srcs)))
    b.set_xticklabels([lab for _, lab, _ in srcs], fontsize=5.4, rotation=35, ha="right", rotation_mode="anchor")
    b.set_ylim(-0.35, 1.02)
    b.set_ylabel("Entropy $\\rho$")
    b.set_xlabel("(b) Source")
    b.xaxis.set_label_coords(0.5, -0.36)
    for ax in (a, b):
        ax.grid(axis="y", color="0.92", lw=0.5, zorder=-1)
    save(fig, "disagree")


def fig_wording(meta: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Flip rates for order only, paraphrases, and reversed and reworded, per group (one dot per model)."""
    grp = meta.set_index("config").group
    set_style()
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    kinds = [("v3", "Order only"), ("para", "Paraphrase"), ("v1", "Both")]
    rng = np.random.default_rng(20261024)
    for gi, (gkey, _) in enumerate(GROUPS):
        ks = [k for k in ORDER if grp[k] == gkey]
        for j, (col, _) in enumerate(kinds):
            x0 = gi * 4 + j
            v = panel.loc[ks, col].to_numpy(float)
            ax.scatter(x0 + rng.uniform(-0.18, 0.18, len(v)), v, s=7, color=GROUP_COL[gkey],
                       marker=GROUP_MARK[gkey], alpha=0.8, edgecolor="none")
            ax.plot([x0 - 0.3, x0 + 0.3], [np.median(v)] * 2, color="k", lw=0.9)
    ax.set_xticks([gi * 4 + j for gi in range(len(GROUPS)) for j in range(3)])
    ax.set_xticklabels([lab for _ in GROUPS for _, lab in kinds], rotation=90, fontsize=5.6)
    for gi, (gkey, _) in enumerate(GROUPS):
        ax.text(gi * 4 + 1, 0.82, GROUP_SHORT[gkey], ha="center", fontsize=6.2, color=GROUP_COL[gkey])
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Share of items that flip")
    fig.tight_layout()
    save(fig, "wording")
    med = {g: {c: float(np.median(panel.loc[[k for k in ORDER if grp[k] == g], c])) for c, _ in kinds}
           for g, _ in GROUPS}
    for g, _ in GROUPS:
        slug = g.split()[0].lower()
        for c, _ in kinds:
            SV[f"flip_median_{slug}_{c}"] = pc(med[g][c])


# ----------------------------------------------------------------------------- main
def main() -> int:
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(META)
    assert set(meta.config) == set(ORDER), set(ORDER) ^ set(meta.config)
    panel = pd.read_csv(GEN / "panel.csv", index_col=0)
    pu = pd.read_csv(GEN / "paired_vs_uniform.csv")
    assert set(panel.index) == set(ORDER)
    items = load_items()
    table_benchmark(items)
    table_main(meta, panel, pu)
    fig_teaser(meta, panel, pu)
    fig_size(meta, panel)
    fig_disagree(meta)
    fig_wording(meta, panel)
    numbers_results(meta, panel, pu)
    numbers_revision(meta)
    write_numbers()
    write_claims()
    print(f"[acl] {len(SV)} scalars, {len(MV)} per-model values; tables and figures in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
