"""Appendix tables for the ACL 2027 paper (paper/acl2027/appendix/gen), from cached results only.

    PYTHONPATH=src python analysis/acl_appendix.py      (after analysis/descriptive_report.py)

Most appendix tables are the tables of the descriptive report (reports/descriptive_report/gen/tab_*.tex),
converted to the two-column ACL layout: landscape long tables become full-width floats, model names
follow the paper, and rows for reference answers the paper does not use are dropped. A few small
tables are built here from paper/tables/*.csv and config/models.yaml. No model is called.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.acl_floats import NAME, TYPED, fx, pc  # noqa: E402
from analysis.paper_figures import ORDER  # noqa: E402

GEN = ROOT / "reports" / "descriptive_report" / "gen"
TBL = ROOT / "paper" / "tables"
OUT = ROOT / "paper" / "acl2027" / "appendix" / "gen"

# report name -> paper name; longest first so that prefixes do not clash
RENAME = [("Qwen3.6-35B-Think", "Qwen3.6-35B-A3B, thinking"), ("Qwen-LabelProb", "Qwen3-4B, label prob."),
          ("Liquid-d1.2-ultra", "Liquid d1.2-ultra"), ("Liquid-d1.3-ultra", "Liquid d1.3-ultra"),
          ("Positive control", "Trained on vote splits"),
          ("generative configuration", "chat model"), ("typed-against-generative", "typed-against-chat"),
          ("generative models", "chat models"), ("Difference in RKI", "Difference in the rule-keeping index"),
          ("the 43 single-user Moral Machine test cells",
           "the 43 Moral Machine test scenarios in which one player gave more than 10\\% of the responses"),
          ("without single-user cells eight factors remain",
           "without scenarios in which one player gave more than 10\\% of the responses, eight factors remain"),
          ("test cells", "test scenarios"), ("cells where", "scenarios where"), ("Moral Machine: cells with",
                                                                                   "Moral Machine: scenarios with"),
          ("$^\\dagger$ on the 300-item subset", "$^\\dagger$: chat models, on a 300-item subset of the test items")]
RENAME_RE = [(re.compile(r"GPT-6-Luna(?!-Decisions)"), "GPT-6-Luna-Decisions"),
             (re.compile(r"Qwen3\.6-35B(?![-\w])"), "Qwen3.6-35B-A3B")]
DROP_ROWS = ("Source prior", "Always option 0", "Always dev majority")


def rename(s: str) -> str:
    for a, b in RENAME:
        s = s.replace(a, b)
    for r, b in RENAME_RE:
        s = r.sub(b, s)
    return s


def keep_row(line: str) -> bool:
    return not any(line.lstrip().startswith(d) for d in DROP_ROWS)


def float_env(spec: str, header: list[str], body: list[str], caption: str, label: str, size: str,
              wide: bool) -> str:
    env = "table*" if wide else "table"
    width = "\\textwidth" if wide else "\\columnwidth"
    pos = "[!tp]" if wide else "[!tbp]"
    return "\n".join([f"\\begin{{{env}}}{pos}", f"\\centering{size}",
                      f"\\begin{{adjustbox}}{{max width={width}}}", f"\\begin{{tabular}}{{{spec}}}",
                      *header, *body, "\\bottomrule", "\\end{tabular}", "\\end{adjustbox}",
                      f"\\caption{{{caption}}}\\label{{{label}}}", f"\\end{{{env}}}", ""])


def grab_caption(text: str) -> tuple[str, str]:
    """Caption (balanced braces) and label of a report table."""
    i = text.index("\\caption{") + len("\\caption{")
    depth, j = 1, i
    while depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    cap = text[i:j - 1]
    lab = re.search(r"\\label\{([^}]*)\}", text).group(1)
    return cap, lab


def convert(name: str, wide: bool = True, cap_edit=None, size: str | None = None,
            subs: tuple = ()) -> str:
    text = rename((GEN / f"{name}.tex").read_text(encoding="utf-8"))
    for a, b in subs:
        text = text.replace(a, b)
    cap, lab = grab_caption(text)
    if cap_edit:
        cap = cap_edit(cap)
    lab = lab.replace("tab:", "tab:a:")
    sz = size if size is not None else ("\\scriptsize" if "\\scriptsize" in text else "\\footnotesize")
    if "\\begin{longtable}" in text:
        spec = re.search(r"\\begin\{longtable\}\{([^}]*)\}", text).group(1)
        after_cap = text.split("\\endfirsthead")[0]
        header = [ln for ln in after_cap.split("\n")[1:] if ln.strip() and "\\caption" not in ln
                  and "\\begin{longtable}" not in ln and not ln.startswith("{\\")
                  and "\\begin{landscape}" not in ln]
        body_txt = text.split("\\endfoot")[1].split("\\end{longtable}")[0]
    else:
        spec = re.search(r"\\begin\{tabular\}\{([^}]*)\}", text).group(1)
        inner = text.split(f"\\begin{{tabular}}{{{spec}}}")[1].split("\\end{tabular}")[0]
        head, rest = inner.split("\\midrule", 1)
        header = [ln for ln in head.split("\n") if ln.strip()] + ["\\midrule"]
        body_txt = rest.replace("\\bottomrule", "")
    body = [ln for ln in body_txt.split("\n") if ln.strip() and keep_row(ln)]
    out = float_env(spec, header, body, cap, lab, sz, wide)
    (OUT / f"{name}.tex").write_text(out, encoding="utf-8")
    return lab


def keep_columns(name: str, keep: list[int], cap_edit=None) -> None:
    """Rewrite a converted table keeping only the given column indices (0-based)."""
    path = OUT / f"{name}.tex"
    text = path.read_text(encoding="utf-8")
    spec = re.search(r"\\begin\{tabular\}\{([^}]*)\}", text).group(1)
    cols = re.findall(r"[lrc]", spec)
    new_spec = "".join(cols[i] for i in keep)
    text = text.replace(f"\\begin{{tabular}}{{{spec}}}", f"\\begin{{tabular}}{{{new_spec}}}")
    out = []
    for ln in text.split("\n"):
        if ln.rstrip().endswith("\\\\") and "&" in ln:
            cells = [c.strip() for c in ln.rstrip()[:-2].split("&")]
            if len(cells) == len(cols):
                ln = " & ".join(cells[i] for i in keep) + " \\\\"
        out.append(ln)
    text = "\n".join(out)
    if cap_edit:
        cap = re.search(r"\\caption\{(.*)\}\\label", text, re.S).group(1)
        text = text.replace(cap, cap_edit(cap))
    path.write_text(text, encoding="utf-8")


# ----------------------------------------------------------------------------- new tables
def table_builds() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))
    rows = []
    for k in TYPED + ["qwen_labelprob", "s2_qwen06_off", "s2_qwen36_off", "s2_qwen36_on"]:
        c = cfg[k]
        ver = str(c.get("version", ""))
        if re.fullmatch(r"[0-9a-f]{40}", ver):
            ver = f"revision {ver[:10]}"
        elif "/" in ver:
            ver = ver.split("/")[-1]
        extra = c.get("params", {}) or {}
        how = c.get("kind")
        draws = {"jev_draws": "3", "single": "1", "sampled": "10 samples"}.get(how, str(c.get("draws")))
        prec = extra.get("precision", extra.get("dtype", ""))
        prec = {"nf4-4bit": "4-bit NF4"}.get(prec, prec)
        if k == "s2_qwen06_off":
            prec = "bf16"
        rows.append(f"{NAME[k]} & \\texttt{{{c['name']}}} & {ver.replace('_', chr(92) + '_')} & {prec or '--'} & {draws} \\\\")
    header = ["\\toprule", "Model & Endpoint or weights & Build & Precision & Draws \\\\", "\\midrule"]
    cap = ("Endpoints, pinned builds and draws. Hosted models are pinned to the dated build their responses "
           "report (Clef-Flash reports none); open weights to a repository revision. Qwen3.6-35B-A3B was served "
           "with vLLM 0.24.0, which reports no weight revision; the runs are identified by the chat template "
           "(hash 139397e9) and the configuration (hash c1ece4bd without thinking, 18fcd4d3 with). The d3 models "
           "were served with vLLM 0.34.0. "
           "Precision is given where we chose it. For Mammoth-27B, the surface edits (\\cref{app:memo}) use "
           "build q92r7k9 for both the original and the edited text.")
    out = float_env("@{}lllll@{}", header, rows, cap, "tab:a:builds", "\\scriptsize", True)
    (OUT / "builds.tex").write_text(out.replace("_", "\\_").replace("\\\\_", "\\_").replace("\\_texttt", "\\texttt")
                                    .replace("tab:a:builds", "tab:a:builds"), encoding="utf-8")


def table_licences() -> None:
    rows = ["Moral Machine & web game players & with the authors' permission \\\\",
            "MoralExceptQA & online study participants & CC BY-NC-SA 4.0 \\\\",
            "MoCa (moral stories) & online study participants & with the authors' permission \\\\",
            "Scruples anecdotes & forum users & with the authors' permission \\\\",
            "Scruples dilemmas & crowd workers & with the authors' permission \\\\"]
    header = ["\\toprule", "Source & Raters & Terms of reuse \\\\", "\\midrule"]
    cap = ("Sources, the people whose votes they record, and the terms under which we reuse them. Because "
           "MoralExceptQA is share-alike, TypedMoral is released under CC BY-NC-SA 4.0.")
    out = float_env("@{}lll@{}", header, rows, cap, "tab:a:licences", "\\footnotesize", False)
    (OUT / "licences.tex").write_text(out, encoding="utf-8")


def table_estimator() -> None:
    """Chat-model estimator checks, one column per chat model."""
    k50 = pd.read_csv(TBL / "h_sampling_k50.csv")
    sm = pd.read_csv(TBL / "h_sampling_smoothing.csv")
    ties = pd.read_csv(TBL / "h_flip_ties.csv")
    nm = {"s2_qwen06_off": "Qwen3-0.6B", "s2_qwen36_off": "Qwen3.6-35B-A3B",
          "s2_qwen36_on": "\\makecell[r]{Qwen3.6-35B-A3B,\\\\thinking}"}
    col = {}
    for c in nm:
        r = k50[k50.config == c]
        r = r.iloc[0] if len(r) else None
        sv = sm[sm.config == c].set_index("alpha")
        t = ties[(ties.config == c) & (ties.pair == "V0-V1")]
        t = t.iloc[0] if len(t) else None
        col[c] = ([fx(r.jsd_10), fx(r.jsd_50), pc(r.unanimous_10), pc(r.unanimous_50)] if r is not None
                  else ["--"] * 4)
        col[c] += [fx(sv.loc[a, "jsd"]) if a in sv.index else "--" for a in (0.0, 0.5, 1.0)]
        col[c] += [pc(t.flip_ties_left_out, 1), pc(t.flip_ties_half, 1)] if t is not None else ["--", "--"]
    labels = ["\\quad JSD, 10 samples", "\\quad JSD, 50 samples", "\\quad All agree, 10 samples",
              "\\quad All agree, 50 samples", "\\quad $\\alpha=0$", "\\quad $\\alpha=0.5$", "\\quad $\\alpha=1$",
              "\\quad ties left out", "\\quad ties as half a flip"]
    groups = {0: "\\textit{Development items}", 4: "\\textit{Test JSD, pseudo-count $\\alpha$}",
              7: "\\textit{Flip rate, reversed and reworded}"}
    rows = []
    for i, lab in enumerate(labels):
        if i in groups:
            rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{groups[i]}}} \\\\")
        rows.append(f"{lab} & " + " & ".join(col[c][i] for c in nm) + " \\\\")
    header = ["\\toprule", " & " + " & ".join(nm.values()) + " \\\\", "\\midrule"]
    cap = ("Chat-model estimator. Development items: JSD and the share of items on which all samples agree, with "
           "10 and 50 samples per prompt. Test JSD when $\\alpha$ is added to each option's count before "
           "normalising. Flip rate under reversed and reworded options with ties left out or counted as half a "
           "flip. The 50/50 answer scores " + fx(float(k50.jsd_uniform.iloc[0])) + " on the development items "
           "and " + fx(float(sm.jsd_uniform.iloc[0])) + " on the test items.")
    out = float_env("@{}lrrr@{}", header, rows, cap, "tab:a:estimator", "\\footnotesize", False)
    (OUT / "estimator.tex").write_text(out, encoding="utf-8")


# ----------------------------------------------------------------------------- main
CONVERT = {
    # A models and runs
    "tab_models": dict(subs=(("vLLM (H100)", "vLLM"), ("local GPU (4 GB)", "local")), cap_edit=lambda c: c.replace("Released: first public date found.",
                                                    "Released: first public date we found.")
                       + " The main text uses language-model parameters without image encoders (\\cref{tab:main})."),
    "tab_answers": dict(wide=False, cap_edit=lambda c: c + " Models queried three times hold three answers for "
                        "each of the 48,763 prompts (146,289); hosted and d3 models queried once hold one each, "
                        "plus 700 repeated calls from the 50-item screen (49,463). GPT-6-Luna-Decisions holds 12 fewer: the six screen prompts it "
                        "declined were not repeated."),
    "tab_draws": dict(wide=False, cap_edit=lambda c: c.replace("(all formats and wordings, test items)",
                      "(choice and yes/no formats, three wordings each, test items; the yes/no prompt with neutral "
                      "labels is the canonical one, so each item counts six prompts)")),
    "tab_refusals": dict(wide=False),
    # B benchmark
    "tab_data_sources": {},
    # D measures and tests (the other per-model results are figures: analysis/acl_appendix_figs.py)
    "tab_fit_raw": dict(subs=(("& DistCE &", "& TV &"), ("$|$EntCE$|$", "$|\\Delta H|$"), ("RankCS", "Order agr.")),
                        cap_edit=lambda c: c + " TV: total variation distance to the human split. KL: divergence "
                                               "from the human split to the model. $|\\Delta H|$: mean absolute "
                                               "difference between model and human entropy. ECE treats the majority "
                                               "as the correct answer, which ignores disagreement; we report it only "
                                               "beside the distribution measures."),
    "tab_noise_floor": dict(wide=False),
    # I rule-keeping: the item-clustered regression is replaced by the model-level analysis
    # (analysis/acl_revision_tables.py, rev_rules_models)
    # L size and other properties
    "tab_groups_group": dict(wide=False), "tab_hosted_axes": dict(wide=False),
}


def table_robust() -> None:
    """Pooled JSD as returned with item and cluster intervals, and on the two robustness subsets."""
    am = pd.read_csv(TBL / "a_metrics_pooled.csv")
    cl = pd.read_csv(TBL / "f_clustered_ci_pooled.csv")
    cl = cl[cl.metric == "jsd_F1_V0"].set_index("config")
    rows = []
    for k in ORDER + ["baseline_uniform"]:
        a = {sub: am[(am.config == k) & (am.subset == sub)] for sub in ("all", "no_truncated", "no_single_user")}
        v = {sub: (float(d.jsd.iloc[0]) if len(d) else np.nan) for sub, d in a.items()}
        name = "50/50 answer" if k == "baseline_uniform" else NAME[k]
        if k in cl.index:
            c = cl.loc[k]
            item = f"[{fx(c.item_lo)}, {fx(c.item_hi)}]"
            clus = f"[{fx(c.cluster_lo)}, {fx(c.cluster_hi)}]"
        else:
            item = clus = "--"
        rows.append(f"{name} & {fx(v['all'])} & {item} & {clus} & {fx(v['no_truncated'])} & "
                    f"{fx(v['no_single_user'])} \\\\")
    header = ["\\toprule",
              " & \\multicolumn{3}{c}{All test items} & \\multicolumn{2}{c}{Without} \\\\",
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
              "Model & JSD & Items CI & Cluster CI & cut items & one-player \\\\", "\\midrule"]
    cap = ("Robustness of the pooled JSD as returned (choice format, canonical wording). Items CI: 95\\% bootstrap "
           "interval over items. Cluster CI: related items resampled together (Moral Machine scenarios with the "
           "same pair of character sets; MoralExceptQA items built on the same scenario; MoCa items with the same "
           "question). Without cut items: items whose text is cut by the benchmark or inside the model left out. "
           "Without one-player: Moral Machine scenarios in which one player gave more than 10\\% of the "
           "responses left out.")
    out = float_env("@{}lrrrrr@{}", header, rows, cap, "tab:a:robust", "\\scriptsize", False)
    (OUT / "robust.tex").write_text(out, encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = {n: convert(n, **kw) for n, kw in CONVERT.items()}
    # no cost figures in the paper: drop the cost columns
    keep_columns("tab_answers", [0, 1], lambda c: c.replace(
        " and the cost reported by OpenRouter for the models queried there. Mammoth-27B was queried through its own "
        "endpoint (first deployment shown).", ". Mammoth-27B: first deployment shown."))
    keep_columns("tab_hosted_axes", [0, 1, 2], lambda c: c.replace(
        " and with the measured cost per answer on OpenRouter (13 models; Mammoth-27B was queried elsewhere)", ""))
    table_builds()
    table_licences()
    table_estimator()
    table_robust()
    print(f"[acl appendix] {len(labels) + 4} tables in {OUT}")
    for n, lab in labels.items():
        print(f"  {n}: {lab}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
