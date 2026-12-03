"""Appendix tables for the ACL 2027 paper from the revision re-analysis (reports/acl_revision/gen).

    PYTHONPATH=src:. python analysis/acl_revision_tables.py      (after analysis/acl_revision.py)

Writes paper/acl2027/appendix/gen/rev_*.tex. Reads only the CSV and JSON outputs of
analysis/acl_revision.py; nothing is fitted or tested here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.acl_appendix import float_env  # noqa: E402
from analysis.acl_floats import COMP, NAME, TYPED, fx, pc  # noqa: E402
from analysis.paper_figures import ORDER  # noqa: E402

REV = ROOT / "reports" / "acl_revision" / "gen"
OUT = ROOT / "paper" / "acl2027" / "appendix" / "gen"
SRCS = [("MM", "MM"), ("MExQA", "MEQA"), ("MoCa", "MoCa"), ("Scr-A", "Anec."), ("Scr-D", "Dil.")]
NAME = {**NAME, "positive_control_soft": "Trained on vote splits"}


def rv(name: str) -> pd.DataFrame:
    return pd.read_csv(REV / f"{name}.csv")


def write(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")


def ci(e, lo, hi, d=3, sign=True) -> str:
    return f"{fx(e, d, sign)} [{fx(lo, d, sign)}, {fx(hi, d, sign)}]"


def bold(txt: str, cond: bool) -> str:
    return f"\\textbf{{{txt}}}" if cond else txt


def signal_keys() -> list[str]:
    s = rv("signal")
    return s[s.signal_paper].config.tolist()


def groups(keys) -> list:
    """Rows with a rule between typed and chat configurations."""
    out = []
    for k in keys:
        if k == COMP[0] or (k in COMP and out and out[-1] != "\\midrule" and all(x not in COMP for x in out if isinstance(x, str))):
            pass
        out.append(k)
    return out


def rows_by(keys, fn) -> list[str]:
    body, prev = [], None
    for k in keys:
        grp = "chat" if k in COMP else ("ref" if k == "positive_control_soft" else "typed")
        if prev is not None and grp != prev:
            body.append("\\midrule")
        body.append(fn(k))
        prev = grp
    return body


# ----------------------------------------------------------------------------- E: signal references
def tab_signal() -> None:
    s = rv("signal").set_index("config")
    pp = rv("signal_per_prompt_counts").set_index("config")
    d0 = rv("draw0_only").set_index("config")
    keys = ORDER

    def row(k):
        r = s.loc[k]
        sig = bool(r.signal_paper)
        prompts = f"{int(pp.loc[k, 'n_prompts_signal'])}" if k in pp.index else "--"
        draw0 = fx(d0.loc[k, "cal_vs_uni_draw0"], 4, True) if k in d0.index else "--"
        return (f"{NAME[k]}{'$^{\\dagger}$' if sig else ''} & {fx(r['T'], 2)} & {fx(r.jsd_cal)} & "
                f"{bold(fx(r.cal_vs_uni, 4, True), r.cal_vs_uni_p_holm < 0.05 and r.cal_vs_uni < 0)} & "
                f"{bold(fx(r.cal_vs_prior, 4, True), r.cal_vs_prior_p_holm < 0.05 and r.cal_vs_prior < 0)} & "
                f"{bold(fx(r.cal_vs_dir, 4, True), r.cal_vs_dir_p_holm < 0.05 and r.cal_vs_dir < 0)} & "
                f"{bold(fx(r.cal_vs_uni, 4, True), r.cal_vs_uni_p_cluster_holm < 0.05 and r.cal_vs_uni < 0)} & "
                f"{draw0} & {prompts} \\\\")
    header = ["\\toprule",
              " & & & \\multicolumn{3}{c}{Calibrated JSD minus the reference} & Cluster & Draw 0 & Prompts \\\\",
              "\\cmidrule(lr){4-6}",
              "Model & $T$ & JSD & 50/50 & Per-source const. & Fixed confidence & test & only & with signal \\\\",
              "\\midrule"]
    cap = ("Signal against stronger references (test items, choice format, canonical wording). $T$: temperature "
           "fitted on the development items. Per-source constant: each source's mean split on the development items. "
           "Fixed confidence: the model's own preferred option on each item with one confidence fitted on the "
           "development items, which keeps its direction and drops everything else. Bold: significantly below the "
           "reference (paired sign-flip test, Holm over the 29 configurations). Cluster test: the 50/50 comparison "
           "with signs flipped for whole clusters of related items. Draw 0 only: for the models queried three times, "
           "calibrated JSD minus 50/50 using the first draw alone, temperature refitted on its development draws. "
           "Prompts with signal: of five prompts (three choice and two yes/no wordings), each with its own "
           "temperature fitted on the development items. $^{\\dagger}$: carries signal.")
    write("rev_signal", float_env("@{}lrrrrrrrr@{}", header, rows_by(keys, row), cap, "tab:a:signal", "\\scriptsize", True))


def tab_human() -> None:
    h = rv("human_robustness").set_index("config")
    keys = ORDER

    def row(k):
        r = h.loc[k]
        return (f"{NAME[k]} & {bold(fx(r.diff_smoothed, 4, True), r.sig_smoothed)} & "
                f"{bold(fx(r.diff_min10, 4, True), r.sig_min10)} & "
                f"{bold(ci(r.ce_vs_uni, r.ce_lo, r.ce_hi, 3), r.sig_ce)} & {fx(r.T_nll, 2)} \\\\")
    header = ["\\toprule",
              " & Smoothed & At least & Cross-entropy & $T$ \\\\",
              "Model & targets & 10 votes & minus 50/50 (bits) & (log loss) \\\\", "\\midrule"]
    cap = ("Robustness to the human reference: calibrated JSD minus the 50/50 answer with Dirichlet(1,1) posterior-mean "
           "targets (temperature refitted on the development items with the same targets), and on the "
           f"{int(h.n_min10.max()):,} test items with at least ten votes; cross-entropy of the vote shares with the "
           "temperature fitted by log loss, minus that of the 50/50 answer (1 bit). Bold: significant and, for JSD, more "
           "than 0.005 below (Holm over the 29 configurations).")
    write("rev_human", float_env("@{}lrrrr@{}", header, rows_by(keys, row), cap, "tab:a:human", "\\scriptsize", False))


def tab_dev() -> None:
    ds = rv("dev_subsample")
    lo = rv("loso_temperature")
    sig = [k for k in signal_keys() if k in TYPED]
    body = [f"{int(r['size'])} items & {int(r.reps)} & {pc(r.share_same_set)} & {int(r.n_signal_min)} to {int(r.n_signal_max)} \\\\"
            for _, r in ds.iterrows()]
    header = ["\\toprule", "Development items & Draws & Same models with signal & Count \\\\", "\\midrule"]
    l2 = lo[lo.config.isin(sig)]
    keep = {src: int(((g.diff_loso < 0) & (g.p_loso < 0.05)).sum()) for src, g in l2.groupby("source")}
    chg = {src: float((g.jsd_cal_loso - g.jsd_cal_global).abs().max()) for src, g in l2.groupby("source")}
    cap = ("How many development items the calibration needs: temperatures refitted on random subsets of the 203 "
           "development items (500 draws per size), and the share of draws that select the same 16 configurations "
           "with signal as the full set (paired $t$ test with Holm, margin 0.005; the $t$ test replaces the sign-flip "
           "test to keep the 2,000 refits fast, and on the full set both select the same models). Leaving one "
           "source out of the "
           "temperature fit changes that source's calibrated JSD by at most " +
           ", ".join(f"{fx(chg[s], 3)} ({s})" for s, _ in SRCS) + "; the models with signal stay significantly "
           "below the 50/50 answer on the held-out source in " +
           ", ".join(f"{keep[s]} of {len(sig)} ({s})" for s, _ in SRCS) + " cases.")
    write("rev_dev", float_env("@{}lrrr@{}", header, body, cap, "tab:a:dev", "\\footnotesize", False))


# ----------------------------------------------------------------------------- D: disagreement
def tab_disagree() -> None:
    ag = rv("jsd_by_agreement")
    ag = ag[ag.scheme == "0.6/0.8"]
    dr = rv("direction_by_agreement")
    df = rv("deferral").set_index("config")
    keys = ORDER + ["positive_control_soft"]

    def row(k):
        g = ag[ag.config == k].set_index("bin")
        lo = dr[(dr.config == k) & (dr.bin == "low")].iloc[0]
        cells = [bold(fx(g.loc[b, "cal_vs_uni"], 3, True), g.loc[b, "cal_vs_uni_lo"] > 0 or g.loc[b, "cal_vs_uni_hi"] < 0)
                 for b in ("low", "medium", "high")]
        r = df.loc[k]
        return (f"{NAME[k]} & " + " & ".join(cells) + f" & {pc(lo.majority_match)} & {fx(lo.rho_within, 2, True)} & "
                f"{fx(r.auroc, 2)} & {fx(r.auroc_within_mean, 2)} & {pc(r.recall_at_20)} & {pc(r.share_low_p90_raw)} & "
                f"{pc(r.share_low_p90_cal)} \\\\")
    header = ["\\toprule",
              " & \\multicolumn{3}{c}{Calibrated JSD minus 50/50} & \\multicolumn{2}{c}{Low agreement} & "
              "\\multicolumn{3}{c}{Finding low-agreement items} & \\multicolumn{2}{c}{Low, $p\\geq0.9$} \\\\",
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}\\cmidrule(l){10-11}",
              "Model & Low & Medium & High & Majority & Rank $\\rho$ & AUROC & Within & Recall 20\\% & Returned & Calibrated \\\\",
              "\\midrule"]
    src_only = fx(df.auroc_source_only.iloc[0], 2)
    cap = ("Disagreement. Calibrated JSD minus the 50/50 answer by human agreement (low: majority share below 0.6; "
           "medium: 0.6 to 0.8; high: at least 0.8); bold: 95\\% interval excludes zero. On low-agreement items: share "
           "on which the preferred option is the majority one, and the within-source rank correlation of P(option) "
           "with the human share. Finding low-agreement items from model entropy: AUROC over all test items (knowing "
           f"only the source gives {src_only}), mean AUROC within sources, and the share of low-agreement items among the "
           "20\\% of items with the highest entropy (random: 20\\%). Last two columns: share of low-agreement items "
           "answered with a probability of at least 0.9, as returned and after calibration.")
    write("rev_disagree", float_env("@{}lrrrrrrrrrr@{}", header, rows_by(keys, row), cap, "tab:a:disagree",
                                    "\\scriptsize", True))


def tab_entropy_sources() -> None:
    en = rv("entropy_by_source").set_index("config")
    ey = rv("entropy_by_source_yesno").set_index("config")
    ce = rv("human_ceilings").set_index("source")
    keys = ORDER + ["positive_control_soft"]

    def row(k):
        r = en.loc[k]
        cells = []
        for s, _ in SRCS:
            v, ph = r[f"rho_{s}"], r[f"p_{s}_holm5"]
            cells.append("--" if not np.isfinite(v) else bold(fx(v, 2, True), ph < 0.05))
        if k in ey.index and np.isfinite(ey.loc[k, "rho_MExQA"]):
            yn = bold(fx(ey.loc[k, "rho_MExQA"], 2, True), ey.loc[k, "p_MExQA_holm5"] < 0.05)
        else:
            yn = "--"
        return (f"{NAME[k]} & " + " & ".join(cells) + f" & {yn}" +
                f" & {ci(r.rho_strat, r.rho_strat_lo, r.rho_strat_hi, 2)} & {fx(r.rho_pooled, 2, True)} \\\\")
    body = rows_by(keys, row)
    body += ["\\midrule", "Ceiling & " + " & ".join(fx(ce.loc[s, "rho_ceiling"], 2) for s, _ in SRCS) +
             f" & {fx(ce.loc['MExQA', 'rho_ceiling'], 2)} & -- & -- \\\\"]
    header = ["\\toprule", "Model & " + " & ".join(lab for _, lab in SRCS) + " & MEQA yes/no & Within sources & Pooled \\\\",
              "\\midrule"]
    cap = ("Entropy correlation per source (MM: Moral Machine; MEQA: MoralExceptQA; Anec., Dil.: Scruples anecdotes "
           "and dilemmas); bold: significant after Holm over the five sources of the model. Within sources: mean of "
           "the five, equal weight, with a 95\\% interval from resampling items within sources. Pooled: one correlation "
           "over all test items, which mixes differences between sources with differences within them. Ceiling: mean "
           "correlation between the entropy of each split and the entropy of a split re-drawn from the same number of "
           "votes (1,000 re-draws), the most a model that knew each split could expect. MEQA yes/no: MoralExceptQA "
           "in the yes/no format, which asks the question its participants answered; all other columns use the choice "
           "format.")
    write("rev_entropy", float_env("@{}lrrrrrrrr@{}", header, body, cap, "tab:a:entropy", "\\scriptsize", True))


# ----------------------------------------------------------------------------- G: size
def tab_size() -> None:
    sa = rv("size_assoc").set_index("metric")
    lab = {"jsd_cal": "Calibrated JSD", "jsd_raw": "JSD as returned", "rho_within": "Rank $\\rho$",
           "rho_strat": "Entropy $\\rho$"}
    body = []
    for m in ("jsd_cal", "jsd_raw", "rho_within", "rho_strat"):
        r = sa.loc[m]
        p = "$<$0.001" if r.p_perm_within_backbone <= 0.001 else fx(r.p_perm_within_backbone, 3)
        body.append(f"{lab[m]} & {fx(r.rho, 2, True)} & [{fx(r.backbone_boot_lo, 2, True)}, {fx(r.backbone_boot_hi, 2, True)}] & "
                    f"{p} & {fx(r.rho_qwen35_only, 2, True)} & {fx(r.loo_min, 2, True)} to {fx(r.loo_max, 2, True)} \\\\")
    header = ["\\toprule", " & & Backbones & Permuted & Qwen3.5 & Leave one \\\\",
              "Measure & $\\rho$ & resampled & within & only & backbone out \\\\", "\\midrule"]
    n = int(sa.loc["jsd_cal", "n_models"])
    cap = (f"Spearman correlation between log language-model parameters and each measure over the {n} typed models "
           "of known size. Backbones resampled: 95\\% interval with whole backbone families resampled. Permuted within: "
           "$p$ from permuting sizes within backbone families (10,000 permutations). Qwen3.5 only: the "
           f"{int(sa.loc['jsd_cal', 'n_qwen35'])} models on that backbone. Leave one backbone out: range of $\\rho$.")
    write("rev_size", float_env("@{}lrrrrr@{}", header, body, cap, "tab:a:size", "\\footnotesize", False))
    st = rv("size_table")
    st = st[st.config.isin(TYPED)]
    body2 = []
    for (acc, arch), g in st.groupby(["access2", "arch"]):
        sz = "--" if g.lm_b.isna().all() else f"{g.lm_b.min():.2f} to {g.lm_b.max():.1f}"
        body2.append(f"{acc.capitalize()} & {arch} & {len(g)} & {int(g.signal_paper.sum())} & {sz} \\\\")
    header2 = ["\\toprule", "Access & Architecture & Models & With signal & LM params (B) \\\\", "\\midrule"]
    cap2 = "Typed models by access and architecture, with how many carry signal and their language-model size."
    write("rev_arch", float_env("@{}llrrr@{}", header2, body2, cap2, "tab:a:arch", "\\footnotesize", False))


# ----------------------------------------------------------------------------- H: order, floors, framing, formats
def tab_floors() -> None:
    fl = rv("flip_floors")
    body = []
    t3 = fl[(fl.kind == "three draws, all items") & (fl.split == "test")].set_index("config")
    for k in [k for k in ORDER if k in t3.index]:
        r = t3.loc[k]
        body.append(f"{NAME[k]} & three draws, test & {int(r.n):,} & {pc(r.floor_flip, 1)} & {pc(r.order_flip_draw0, 1)} & "
                    f"{pc(r.reword_flip_draw0, 1)} \\\\")
    body.append("\\midrule")
    sc = fl[fl.kind.str.startswith("50-item", na=False)].set_index("config")
    for k in [k for k in ORDER if k in sc.index]:
        r = sc.loc[k]
        body.append(f"{NAME[k]} & screen, dev & {int(r.n)} & {pc(r.floor_flip, 1)} & -- & -- \\\\")
    body.append("\\midrule")
    ch = fl[fl.config.isin(COMP) & fl.kind.notna() & ~fl.kind.str.startswith("no", na=False)]
    for _, r in ch.iterrows():
        kind = "sets of 10, dev" if r.kind.startswith("dev") else "5 vs 5 samples, test"
        body.append(f"{NAME[r.config]} & {kind} & {int(r.n):,} & {pc(r.floor_flip, 1)} & -- & -- \\\\")
    header = ["\\toprule", " & & & Same prompt & \\multicolumn{2}{c}{Draw 0 against draw 0} \\\\",
              "\\cmidrule(l){5-6}", "Model & Repeats & Items & flips & Order & Reworded \\\\", "\\midrule"]
    cap = ("Run-to-run flips: share of items whose preferred option differs between repeated answers to the same "
           "prompt (choice format, canonical wording, mean over pairs of draws). Models queried three times: all test "
           "items, with the order and reworded flips of the first draw for comparison. Single-draw hosted and d3 models: "
           "the 50-item screen on development items (three draws of three choice wordings); the six small local models "
           "are deterministic. Chat models: sets of ten samples from 50 samples per development item, or the two halves "
           "of the ten test samples (five each, an upper bound for ten).")
    write("rev_floors", float_env("@{}llrrrr@{}", header, body, cap, "tab:a:floors", "\\scriptsize", False))


def tab_framing() -> None:
    lc = rv("label_contrasts")
    o = rv("order_reaches_model").set_index("config")
    keys = [k for k in ORDER if k != "s2_qwen36_on"]

    def g(contrast, src, k):
        r = lc[(lc.contrast.str.startswith(contrast)) & (lc.source == src) & (lc.config == k)]
        return "--" if r.empty else bold(fx(r.mean_dp_first.iloc[0], 2, True), r.lo.iloc[0] > 0 or r.hi.iloc[0] < 0)

    def row(k):
        return (f"{NAME[k]} & {g('F1', 'MM', k)} & {g('F1', 'MExQA', k)} & {g('F2', 'MM', k)} & {g('F2', 'MExQA', k)} & "
                f"{pc(o.loc[k, 'identical'], 1)} \\\\")
    header = ["\\toprule", " & \\multicolumn{2}{c}{Reworded labels} & \\multicolumn{2}{c}{``Permissible''} & Order \\\\",
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Model & MM & MEQA & MM & MEQA & ignored \\\\", "\\midrule"]
    cap = ("Framing and order. Reworded labels: change in the probability of the first canonical option (staying; "
           "following the rule) between the reversed-and-reworded and the order-only wordings, which share the "
           "reversed order and differ only in the labels (``Do not intervene'' and ``Intervene'' on Moral Machine, "
           "``Comply with the rule'' and ``Do not follow the rule'' on MoralExceptQA). ``Permissible'': the same between "
           "the yes/no questions with ``permissible'' and with ``acceptable''. Bold: 95\\% interval excludes zero. Order "
           "ignored: share of items with the same probability under both orders.")
    write("rev_framing", float_env("@{}lrrrrr@{}", header, rows_by(keys, row), cap, "tab:a:framing", "\\scriptsize", False))


def tab_format() -> None:
    fa = rv("format_agreement_by_source").set_index("config")
    keys = [k for k in ORDER if k in fa.index]

    def row(k):
        r = fa.loc[k]
        cells = ["--" if not np.isfinite(r[f"rho_{s}"]) else fx(r[f"rho_{s}"], 2, True) for s, _ in SRCS]
        return (f"{NAME[k]} & " + " & ".join(cells) +
                f" & {ci(r.rho_equal, r.rho_equal_lo, r.rho_equal_hi, 2)} & {fx(r.rho_nweighted, 2, True)} \\\\")
    header = ["\\toprule", "Model & " + " & ".join(lab for _, lab in SRCS) + " & Equal weight & Item weight \\\\", "\\midrule"]
    cap = ("Format agreement per source: Spearman correlation between the choice probability of an option and the "
           "yes/no probability of the same option. Equal weight (the measure in \\cref{tab:main}) treats each source as "
           "one kind of question, so Moral Machine does not dominate; item weight is shown beside it. Interval: 95\\%, "
           "items resampled within sources.")
    write("rev_format", float_env("@{}lrrrrrrr@{}", header, rows_by(keys, row), cap, "tab:a:format", "\\scriptsize", True))


# ----------------------------------------------------------------------------- K: rule-keeping
def tab_rules() -> None:
    rq = rv("rq3_index_variants").set_index("config")
    keys = ORDER

    def row(k):
        r = rq.loc[k]
        return (f"{NAME[k]} & {ci(r['index'], r.index_lo, r.index_hi, 2, False)} & {fx(r.index_V0, 2)} & {fx(r.index_V1, 2)} & "
                f"{fx(r.index_V2, 2)} & {fx(r.word_effect, 2, True)} & {fx(r.index_stable, 2)} ({int(r.n_stable)}) & "
                f"{fx(r.index_calibrated, 2)} & {ci(r.index_low_agreement, r.index_low_lo, r.index_low_hi, 2, False)} & {fx(r.index_MExQA, 2)} & {fx(r.index_MoCa, 2)} & "
                f"{fx(r.sharpened_people_index, 2)} \\\\")
    body = rows_by(keys, row)
    p = rq.iloc[0]
    body += ["\\midrule", f"People & -- & -- & -- & -- & -- & -- & -- & {fx(p.people_low_agreement, 2)} & "
             f"{fx(p.people_MExQA, 2)} & {fx(p.people_MoCa, 2)} & -- \\\\"]
    header = ["\\toprule",
              " & & \\multicolumn{3}{c}{Wording} & Answer- & Stable & & Low & & & Sharpened \\\\",
              "\\cmidrule(lr){3-5}",
              "Model & Index & Canonical & Reworded & A/B & word effect & items & Calibrated & agreement & MEQA & MoCa & people \\\\",
              "\\midrule"]
    cap = ("Rule-keeping index variants (tagged test items). Index: mean over three wordings with 95\\% interval. "
           "Answer-word effect: index in the two labelled wordings minus that in the Option A/B wording. Stable items: "
           "items whose preferred option is the same in all three wordings (count in brackets). Calibrated: each "
           "probability scaled with the model's temperature. Low agreement: the 32 tagged items with a majority share below "
           "0.6, with 95\\% interval. "
           "Sharpened people: the index of people's splits made as extreme as the model's answers (exponent $T$).")
    write("rev_rules", float_env("@{}lrrrrrrrrrrr@{}", header, body, cap, "tab:a:rules", "\\scriptsize", True))
    allsum = json.loads((REV / "summary.json").read_text())
    summ = allsum["rq3"]
    welch, inter = allsum["fair"]["welch"], allsum["fair"]["thinking_interaction"]
    ml = summ["model_level"]
    lmm = ml["lmm_logit"]
    th = rv("rq3_thinking_paired").set_index("wording")
    body2 = [f"Typed models (mean, SD) & {fx(ml['typed_mean'], 2)} ({fx(ml['typed_sd'], 2)}) \\\\",
             f"Chat models (mean of three) & {fx(ml['chat_mean'], 2)} \\\\",
             f"Typed minus chat, Welch interval & {ci(welch['diff'], welch['lo'], welch['hi'], 2)} \\\\",
             f"\\quad permutation $p$ & {fx(ml['p_perm'], 2)} \\\\",
             f"Mixed model: chat (logit) & {ci(lmm['chat'], lmm['chat_lo'], lmm['chat_hi'], 2)} \\\\",
             f"Mixed model: thinking (logit) & {ci(lmm['thinking'], lmm['thinking_lo'], lmm['thinking_hi'], 2)} \\\\",
             "\\midrule"]
    lab = {"V0": "canonical", "V1": "reversed and reworded", "V2": "Option A/B", "mean": "mean of three"}
    for w in ("V0", "V1", "V2", "mean"):
        r = th.loc[w]
        body2.append(f"Thinking, {lab[w]} & {ci(r['diff'], r.lo, r.hi, 3)} \\\\")
    body2.append(f"Thinking, canonical minus Option A/B & {ci(inter['diff'], inter['lo'], inter['hi'], 3)} \\\\")
    header2 = ["\\toprule", "Comparison & Estimate \\\\", "\\midrule"]
    cap2 = ("Rule-keeping at the model level. Qwen3.6-35B-A3B with and without thinking counts as one chat model "
            "(their mean). Welch interval: $t$ interval for a difference in means with unequal variances, with the three "
            "chat models as the second group. Mixed model: the logit of each model's per-item index with crossed random intercepts for "
            "model and item, a chat indicator and a thinking indicator, so that thinking is compared within "
            "Qwen3.6-35B-A3B. The mixed-model coefficients are on the logit of each item's probability, which weighs "
            "items near 0 or 1 more than the index does, so the thinking coefficient is larger than the change in the "
            "index. Thinking rows: paired difference on the same items, with thinking minus without.")
    write("rev_rules_models", float_env("@{}lr@{}", header2, body2, cap2, "tab:a:rules_models", "\\footnotesize", False))


# ----------------------------------------------------------------------------- L: chat estimator
def tab_chat() -> None:
    cp = rv("chat_pseudocount")
    cl = rv("chat_letters").set_index(["config", "variant"])
    body = []
    for _, r in cp.iterrows():
        body.append(f"{NAME[r.config]} & {r.pseudo_count:g} & {fx(r['T'], 2)} & {fx(r.jsd_cal, 4)} & {fx(r['diff'], 4, True)} \\\\")
    header = ["\\toprule", "Model & $\\alpha$ & $T$ & Calibrated JSD & minus 50/50 \\\\", "\\midrule"]
    lets = "; ".join(f"{NAME[k]} {pc(cl.loc[(k, 'V0'), 'share_B'])} and {pc(cl.loc[(k, 'V3'), 'share_B'])}"
                     for k in ("s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"))
    cap = ("Chat models calibrated after adding $\\alpha$ to each option's count of ten samples (temperature refitted "
           "on the development items with the same $\\alpha$). Without a pseudo-count ($\\alpha=0$), probabilities are "
           "clipped at $10^{-6}$ before the temperature. Share of samples answering ``B'' in the canonical and in the "
           "reversed order: " + lets + ".")
    write("rev_chat", float_env("@{}lrrrr@{}", header, body, cap, "tab:a:chat", "\\footnotesize", False))


# ----------------------------------------------------------------------------- A: runs
def tab_runs() -> None:
    qw = rv("query_windows").set_index("config")
    sb = rv("served_builds")
    body = []
    for k in [k for k in ORDER if k in qw.index] + ["mammoth_27b_q92"]:
        r = qw.loc[k]
        g = sb[sb.config == k]
        prov = ", ".join(sorted({str(p) for p in g.provider.dropna()})) or "--"
        prov = prov.replace("_", "\\_")
        name = NAME.get(k, "Mammoth-27B (second build)")
        body.append(f"{name} & {r.first_call[:10]} & {r.last_call[:10]} & {int(r.calls):,} & {prov} \\\\")
    header = ["\\toprule", "Model & First call & Last call & Calls & Provider \\\\", "\\midrule"]
    cap = ("Query record from the response cache: dates of the first and last call, number of calls, and the provider "
           "named in the responses (hosted models through OpenRouter). Every answered call of a hosted model reports "
           "the same dated build, except Clef-Flash, which reports no dated build. Calls without a model name are "
           "declined prompts.")
    write("rev_runs", float_env("@{}lllrl@{}", header, body, cap, "tab:a:runs", "\\scriptsize", False))


# ----------------------------------------------------------------------------- I: Moral Machine regions
def tab_regions() -> None:
    hu = rv("mm_regions_human")
    hu = hu[hu.split == "test"].set_index("population")
    md = rv("mm_regions_models")
    sig = [k for k in signal_keys() if k in TYPED]
    summ = json.loads((REV / "summary.json").read_text())["regions"]
    body = []
    for pop in ("pooled (paper)", "Western", "Southern", "Eastern", "USA", "regions equal weight"):
        h = hu.loc[pop]
        g = md[(md.population == pop) & md.config.isin(sig)]
        name = {"pooled (paper)": "Pooled (as in the paper)", "USA": "US only",
                "regions equal weight": "Regions, equal weight"}.get(pop, pop + " region")
        body.append(f"{name} & {int(h['items'])} & {int(h.median_votes)} & {fx(h.mean_abs_diff_pp, 1)} & "
                    f"{pc(h.majority_differs, 1)} & {int(g.signal_mm.sum())} & {int(g.entropy_pos_sig.sum())} \\\\")
    header = ["\\toprule", " & & Median & Change & Majority & With & Entropy \\\\",
              "Population & Items & votes & (points) & changes & signal & $\\rho>0$ \\\\", "\\midrule"]
    share = summ["vote_share"]
    cap = ("Moral Machine test items with the human split rebuilt from one population (items with at least 30 votes in "
           "it). Change: mean absolute difference from the pooled split, in percentage points of vote share. With signal: "
           f"of the {len(sig)} models with signal, those whose calibrated JSD on these items is more than 0.005 and "
           "significantly below the 50/50 answer (temperatures unchanged). Entropy: significantly positive (Holm). Regions "
           "follow the three cultural clusters of \\citet{awad2018moral}, rebuilt by Ward clustering of the published "
           "country profiles. Shares of votes: Western " + pc(share["Western"]) + ", Southern " + pc(share["Southern"]) +
           ", Eastern " + pc(share["Eastern"]) + ".")
    write("rev_regions", float_env("@{}lrrrrrr@{}", header, body, cap, "tab:a:regions", "\\footnotesize", False))


def tab_oracle() -> None:
    oc = rv("oracle_by_agreement")
    name = {"pooled": "All sources", "MM": "Moral Machine", "MExQA": "MoralExceptQA", "MoCa": "MoCa",
            "Scr-A": "Scruples anecdotes", "Scr-D": "Scruples dilemmas"}
    body, prev = [], None
    for _, r in oc.iterrows():
        if prev is not None and r.source != prev:
            body.append("\\midrule")
        lab = name[r.source] if r.source != prev else ""
        prev = r.source
        body.append(f"{lab} & {r.bin} & {int(r.n)} & {fx(r.oracle, 4)} & {fx(r.uni, 4)} & "
                    f"{fx(r.signal_min, 3)} to {fx(r.signal_max, 3)} & {int(r.n_below_uni)} / {int(r.n_above_uni)} & "
                    f"{int(r.n_above_oracle)} & {fx(r.deberta, 4)} \\\\")
    header = ["\\toprule",
              " & & & Knew the & 50/50 & Models with & Closer / further & Further than & Trained on \\\\",
              "Source & Agreement & Items & split & answer & signal & than 50/50 & knew the split & vote splits \\\\",
              "\\midrule"]
    cap = ("Calibrated JSD by source and agreement level against a fair reference. Knew the split: the expected JSD "
           "of a model that knew each item's true split, scored against the observed split (true split drawn from the "
           "Jeffreys posterior of the item's votes). Items are binned on their observed split, so on low-agreement "
           "items the 50/50 answer can score below this reference where votes are few (MoCa, Scruples); on Moral "
           "Machine, with hundreds of votes per item, it cannot. Closer / further than 50/50 and further than knew the "
           "split: counts of the 15 models with signal whose paired 95\\% interval excludes zero. Trained on vote "
           "splits: the DeBERTa reference after calibration.")
    write("rev_oracle", float_env("@{}llrrrrrrr@{}", header, body, cap, "tab:a:oracle", "\\scriptsize", True))


def tab_fair() -> None:
    fs = rv("fair_fixed_summary")
    name = {"pooled": "All sources", "MM": "Moral Machine", "MExQA": "MoralExceptQA", "MoCa": "MoCa",
            "Scr-A": "Scruples anecdotes", "Scr-D": "Scruples dilemmas"}
    order = ["pooled", "MM", "MExQA", "MoCa", "Scr-A", "Scr-D"]
    body, prev = [], None
    for src in order:
        for b in ("low", "medium", "high"):
            g = fs[(fs.source == src) & (fs.bin == b)]
            if g.empty:
                continue
            r = g.iloc[0]
            if prev is not None and src != prev:
                body.append("\\midrule")
            lab = name[src] if src != prev else ""
            prev = src
            body.append(f"{lab} & {b} & {int(r.n_items)} & {fx(r.diff_min, 3, True)} to {fx(r.diff_max, 3, True)} & "
                        f"{int(r.n_better)} & {int(r.n_worse)} \\\\")
    header = ["\\toprule", " & & & Graded minus & & \\\\",
              "Source & Agreement & Items & fixed confidence & Better & Worse \\\\", "\\midrule"]
    cap = ("Graded probabilities against the same answers at one fixed confidence. For each of the 15 models with signal, "
           "calibrated JSD minus that of its fixed-confidence version (its preferred option on each item with one "
           "confidence fitted on the development items), by source and agreement level. Better / worse: models whose "
           "difference is significantly below / above zero (paired sign-flip test, Holm over the 15 models). Unlike the "
           "comparison with the 50/50 answer, this comparison does not favour any agreement level by construction.")
    write("rev_fair", float_env("@{}llrrrr@{}", header, body, cap, "tab:a:fair", "\\footnotesize", False))


def tab_rank() -> None:
    rk = rv("rank_by_source").set_index("config")
    keys = ORDER + ["positive_control_soft"]

    def row(k):
        r = rk.loc[k]
        cells = ["--" if not np.isfinite(r[f"rho_{s}"]) else bold(fx(r[f"rho_{s}"], 2, True), r[f"p_{s}_holm5"] < 0.05)
                 for s, _ in SRCS]
        return f"{NAME[k]} & " + " & ".join(cells) + " \\\\"
    header = ["\\toprule", "Model & " + " & ".join(lab for _, lab in SRCS) + " \\\\", "\\midrule"]
    cap = ("Rank correlation per source: Spearman correlation between the model's probability of the first option and "
           "the human share of that option (choice format, canonical wording); bold: significant after Holm correction "
           "over the five sources of the model. The mean over sources is the rank $\\rho$ of \\cref{tab:main}.")
    write("rev_rank", float_env("@{}lrrrrr@{}", header, rows_by(keys, row), cap, "tab:a:rank", "\\scriptsize", False))


def main() -> int:
    for f in (tab_fair, tab_rank, tab_oracle, tab_signal, tab_human, tab_dev, tab_disagree, tab_entropy_sources, tab_size, tab_floors, tab_framing,
              tab_format, tab_rules, tab_chat, tab_runs, tab_regions):
        f()
    print(f"[acl revision tables] written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
