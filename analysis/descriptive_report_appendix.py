"""Appendices of the descriptive report: every paper float, every analysis figure, every analysis table.

Called by analysis/descriptive_report.py. Writes reports/descriptive_report/gen/app_*.tex and
gen/paper/*.tex. Nothing is recomputed here: the paper floats are copied from paper/tmlr_v2 (their
labels prefixed with "p:" so they do not clash with the report's own), and the analysis tables are
printed in full from paper/tables/*.csv with their captions from paper/tables/CAPTIONS.md.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TBL = ROOT / "paper" / "tables"
PAPER = ROOT / "paper" / "tmlr_v2"
MKFIG = ROOT / "paper" / "figures"
OUT = ROOT / "reports" / "descriptive_report"
GEN = OUT / "gen"

GROUPS = {"a": "Per-model fit and uncertainty", "b": "People against models", "c": "Models against each other",
          "d": "Rule keeping and refusals", "e": "Order, wording and formats", "f": "Calibration and controls",
          "g": "Variants and memorisation", "h": "Further checks"}
CONFIG_COLS = {"config", "config_a", "config_b", "best_config", "best_config_V0", "target"}
EXTRA_NAMES = {"jev_1130": "Jev-1.13 (earlier run)", "mammoth_27b_q92": "Mammoth-27B (second deployment)",
               "s2_qwen06_on": "Qwen3-0.6B-Think (dev pilot only)", "human_all_cells": "People (all cells)",
               "s2_qwen36_off_k50": "Qwen3.6-35B (50 samples)", "s2_qwen36_on_k50": "Qwen3.6-35B-Think (50 samples)",
               "s2_qwen36_off_k50_first10": "Qwen3.6-35B (first 10 of 50)",
               "s2_qwen36_on_k50_first10": "Qwen3.6-35B-Think (first 10 of 50)",
               "mean_all_models": "Mean of all models", "mean_S1": "Mean of typed models"}
FIG_CAPTIONS = {
    "a_amce_radar": "Factor effects (AMCE) of every configuration and of people on the nine Moral Machine dimensions, radar view.",
    "a_jsd_by_agreement": "Mean JSD (choice format, canonical wording) by level of human agreement, per configuration.",
    "b_profile_distance": "Distance between each configuration's and people's factor-effect profiles, with intervals; the line marks the human noise floor.",
    "c_dendrogram": "Average-linkage clustering of the configurations by the mean JSD between their answers.",
    "c_jsd_heatmap": "Mean JSD between the answers of each pair of configurations.",
    "d_di_forest": "Rule-keeping index relative to people (model minus human), with 95\\% intervals.",
    "e_flip_rates": "Flip rates in the choice format for the reversed and reworded wording (V0 to V1) and the Option A/B wording (V0 to V2).",
    "f_accuracy_bins": "Agreement with the human majority by human agreement bin, pooled and per source, one line per configuration.",
    "f_item_features": "Spearman correlation between item features and per-item JSD, per source.",
    "f_mm_label_prior": "Moral Machine: share of cells where stay is preferred, against the human share (left), and the change in P(stay) when the pets swap sides (right).",
    "f_temperature": "Test JSD before and after temperature scaling, per configuration, with the 50/50 and source-prior references.",
    "g_mm_labels": "Moral Machine: mean P(swerve) under the canonical labels, the order-only variant and the two label variants.",
    "g_order_paraphrase": "Flip rates for order only (V3), the mean of the five paraphrases, and order plus paraphrase (V1), choice format.",
    "g_paraphrase_jsd": "JSD to people under the canonical wording and each paraphrase, per configuration, with the reference answers.",
}


def tex(s) -> str:
    s = str(s)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"),
                 ("$", "\\$"), ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")):
        s = s.replace(a, b)
    return s


# ----------------------------------------------------------------------------- paper floats
def paper_float_order() -> list[str]:
    """Float files in the order the paper includes them (main.tex, then each section)."""
    order = []
    main = (PAPER / "main.tex").read_text(encoding="utf-8")
    for sec in re.findall(r"\\input\{sections/([^}]+)\}", main):
        txt = (PAPER / "sections" / f"{sec}.tex").read_text(encoding="utf-8")
        for kind, name in re.findall(r"\\input\{(figures|tables)/([^}]+)\}", txt):
            order.append(f"{kind}/{name}")
    seen = set()
    for p in sorted((PAPER / "figures").glob("*.tex")) + sorted((PAPER / "tables").glob("*.tex")):
        key = f"{p.parent.name}/{p.stem}"
        if key not in order:
            order.append(key)
    return [k for k in order if not (k in seen or seen.add(k))]


def paper_floats(name_of) -> None:
    order = paper_float_order()
    texts = {k: (PAPER / f"{k}.tex").read_text(encoding="utf-8") for k in order}
    labels = set()
    for t in texts.values():
        labels |= set(re.findall(r"\\label\{([^}]+)\}", t))

    def fix_ref(m):
        cmd, keys = m.group(1), [k.strip() for k in m.group(2).split(",")]
        if all(k in labels for k in keys):
            return f"\\{cmd}{{{','.join('p:' + k for k in keys)}}}"
        return "the paper"
    (GEN / "paper").mkdir(parents=True, exist_ok=True)
    lines = []
    for k in order:
        t = texts[k]
        t = re.sub(r"\\label\{([^}]+)\}", r"\\label{p:\1}", t)
        t = re.sub(r"\\(cref|Cref|ref|autoref)\{([^}]+)\}", fix_ref, t)
        t = t.replace("\\begin{figure*}", "\\begin{figure}").replace("\\end{figure*}", "\\end{figure}")
        t = t.replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}")
        t = re.sub(r"\\begin\{(figure|table)\}\[[^\]]*\]", r"\\begin{\1}[H]", t)
        t = re.sub(r"\\begin\{(figure|table)\}(?!\[)", r"\\begin{\1}[H]", t)
        out = GEN / "paper" / f"{k.replace('/', '_')}.tex"
        out.write_text(t, encoding="utf-8")
        lines.append(f"\\input{{gen/paper/{out.stem}}}\n\\FloatBarrier")
    (GEN / "app_paper.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analysis_figures() -> None:
    lines = []
    for p in sorted(MKFIG.glob("*.pdf")):
        cap = FIG_CAPTIONS.get(p.stem, tex(p.stem))
        lines.append(f"\\begin{{figure}}[H]\n\\centering\n\\includegraphics[width=0.92\\textwidth,height=0.42\\textheight,"
                     f"keepaspectratio]{{../../paper/figures/{p.name}}}\n\\caption{{{cap} (File \\texttt{{{tex(p.name)}}}.)}}\n"
                     f"\\end{{figure}}")
    (GEN / "app_mkfigs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- full tables
def captions() -> dict[str, str]:
    txt = (TBL / "CAPTIONS.md").read_text(encoding="utf-8")
    out = {}
    for block in re.split(r"^## ", txt, flags=re.M)[1:]:
        name, _, body = block.partition("\n")
        out[name.strip()] = " ".join(body.split())
    return out


def num(v, col: str) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    v = float(v)
    if col == "p" or col.startswith("p_") or col.endswith("_p"):
        s = "0" if v == 0 else (f"{v:.2e}" if v < 1e-3 else f"{v:.4f}")
    elif v == int(v) and abs(v) < 1e7 and (col.startswith("n") or col in ("rank", "rows", "human_n", "alpha") or abs(v) >= 100):
        s = f"{int(v):,}"
    elif v == 0:
        s = "0"
    elif abs(v) >= 1000:
        s = f"{v:,.0f}"
    elif abs(v) >= 0.01:
        s = f"{v:.3f}"
    elif abs(v) >= 1e-4:
        s = f"{v:.3g}"
    else:
        s = f"{v:.2e}"
    return s


def prep(df: pd.DataFrame, name_of) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Display frame (strings), list of key columns, notes (dropped constants and empty rows)."""
    notes = []
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    if numeric:
        empty = df[numeric].isna().all(axis=1)
        if empty.any():
            notes.append(f"{int(empty.sum())} rows without any value (configurations or subsets not run) are left out.")
            df = df[~empty]
    if len(df) > 1:
        const = [c for c in df.columns if df[c].nunique(dropna=False) == 1]
        if const:
            vals = []
            for c in const:
                v = df[c].iloc[0]
                vals.append(f"{tex(c)} = {tex(num(v, c) if c in numeric else ('--' if pd.isna(v) else v))}")
            notes.append("Same in every row: " + "; ".join(vals) + ".")
            df = df.drop(columns=const)
    cols, out, used = list(df.columns), {}, set()
    keys = []
    for c in cols:
        if c in used:
            continue
        lo, hi = f"{c}_lo", f"{c}_hi"
        if lo in cols and hi in cols:
            out[c] = [f"{num(a, c)} [{num(b, c)}, {num(d, c)}]" if np.isfinite(a) else "--"
                      for a, b, d in zip(df[c], df[lo], df[hi])]
            used |= {c, lo, hi}
            continue
        if c.endswith("_lo") and c[:-3] + "_hi" in cols and c[:-3] not in cols:
            base = c[:-3]
            out[base + " CI"] = [f"[{num(a, c)}, {num(b, c)}]" if np.isfinite(a) else "--"
                                 for a, b in zip(df[c], df[base + "_hi"])]
            used |= {c, base + "_hi"}
            continue
        if c.endswith("_hi") and c[:-3] + "_lo" in cols:
            continue
        used.add(c)
        if c in numeric:
            out[c] = [num(v, c) for v in df[c]]
        else:
            if c in CONFIG_COLS:
                out[c] = [tex(name_of(v)) if isinstance(v, str) else "--" for v in df[c]]
            else:
                out[c] = ["--" if (not isinstance(v, str) and pd.isna(v)) else tex(re.sub(r",(?=\S)", ", ", str(v)))
                          for v in df[c]]
            keys.append(c)
    return pd.DataFrame(out), keys, notes


CHAR_CM, SEP_CM, PORTRAIT, LANDSCAPE = 0.125, 0.2, 16.8, 25.4


def plain_len(s: str) -> int:
    return len(re.sub(r"\\[a-zA-Z]+\{\}|\\", "", s))


def head(c: str) -> str:
    lines = head_lines(c)
    txt = "\\\\{}".join(tex(x) for x in lines)
    return txt if len(lines) == 1 else f"\\makecell[b]{{{txt}}}"


def head_lines(c: str) -> list[str]:
    words = c.replace("_", " ").split(" ")
    lines, cur = [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > 10:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    return lines


def widths(d: pd.DataFrame) -> dict[str, float]:
    return {c: min(max([plain_len(str(v)) for v in d[c]] + [max(len(x) for x in head_lines(c))]), 48) * CHAR_CM + SEP_CM
            for c in d.columns}


MINUS = re.compile(r"(^|[\s\[(])-(?=\d)")


def breakable(v: str) -> str:
    """Allow line breaks inside long strings without spaces (ids, structured descriptions)."""
    v = v.replace("\\_", "\\_\\allowbreak{}")
    v = re.sub(r"([,:;|/=+-])", r"\1\\allowbreak{}", v)
    return re.sub(r"([A-Za-z0-9]{12})(?=[A-Za-z0-9]{4})", r"\1\\allowbreak{}", v)


def cell(v: str, is_key: bool) -> str:
    return v if is_key else MINUS.sub(r"\1$-$", v)


def render(name: str, d: pd.DataFrame, keys: list[str], caption: str) -> str:
    w = widths(d)
    vals = [c for c in d.columns if c not in keys]
    kw = sum(w[c] for c in keys)
    chunks, cur, cw = [], [], kw
    for c in vals:
        if cur and cw + w[c] > LANDSCAPE:
            chunks.append(cur)
            cur, cw = [], kw
        cur.append(c)
        cw += w[c]
    chunks.append(cur)
    parts = []
    for i, ch in enumerate(chunks):
        cols = keys + ch
        total = sum(w[c] for c in cols)
        land = total > PORTRAIT
        wrapcols = {c for c in keys if w[c] > 4.6}
        align = "".join((">{\\raggedright\\arraybackslash}p{4.2cm}" if c in wrapcols else ("l" if c in keys else "r"))
                        for c in cols)
        hdr = " & ".join(head(c) for c in cols) + " \\\\"
        body = "\n".join(" & ".join(breakable(str(r[c])) if c in wrapcols else cell(str(r[c]), c in keys) for c in cols)
                         + " \\\\" for _, r in d[cols].iterrows())
        cap = caption if i == 0 else f"{tex(name)}, continued (columns part {i + 1} of {len(chunks)})."
        lab = f"\\label{{app:{name}}}" if i == 0 else ""
        tbl = (f"{{\\tiny\\setlength{{\\tabcolsep}}{{2.5pt}}\n\\begin{{longtable}}{{{align}}}\n\\caption{{{cap}}}{lab}\\\\\n"
               f"\\toprule\n{hdr}\n\\midrule\n\\endfirsthead\n\\toprule\n{hdr}\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n"
               f"{body}\n\\end{{longtable}}}}")
        parts.append(f"\\begin{{landscape}}\n{tbl}\n\\end{{landscape}}" if land else tbl)
    return "\n".join(parts)


def country_pivot(df: pd.DataFrame, name_of) -> tuple[pd.DataFrame, list[str], list[str]]:
    per = df.groupby("country")[["n_dimensions", "country_median_se", "low_n_flag"]].first()
    piv = df.pivot_table(index="country", columns="config", values="distance", aggfunc="first")
    order = [c for c in df.config.drop_duplicates() if c in piv.columns and piv[c].notna().any()]
    piv = piv[order]
    out = pd.DataFrame({"country": [tex(c) for c in piv.index],
                        "dims": [num(v, "n") for v in per.loc[piv.index, "n_dimensions"]],
                        "median SE": [num(v, "se") for v in per.loc[piv.index, "country_median_se"]],
                        "low n": ["yes" if v else "no" for v in per.loc[piv.index, "low_n_flag"]]})
    for c in order:
        out[tex(name_of(c))] = [num(v, "distance") for v in piv[c]]
    notes = ["Shown as one row per country and one column per configuration (the distance); the rank column of "
             "the file is the order of these distances within each configuration."]
    return out, ["country"], notes


def full_tables(name_of) -> None:
    caps = captions()
    names = list(caps) + sorted(p.stem for p in TBL.glob("*.csv") if p.stem not in caps)
    lines, group = [], None
    for name in names:
        p = TBL / f"{name}.csv"
        if not p.exists():
            continue
        g = name[0]
        if g != group:
            group = g
            lines.append(f"\\subsection{{{GROUPS.get(g, g)}}}")
        df = pd.read_csv(p)
        if name == "b_country_distance":
            d, keys, notes = country_pivot(df, name_of)
        else:
            if name == "c_jsd_matrix":
                df = df.rename(columns={c: name_of(c) for c in df.columns if c not in ("config", "model_class")})
            d, keys, notes = prep(df, name_of)
        cap = tex(caps.get(name, name))
        if notes:
            cap += " " + " ".join(notes)
        cap = f"\\texttt{{{tex(name)}}} ({len(d):,} rows). {cap}"
        lines.append(f"\\subsubsection{{\\texttt{{{tex(name)}}}}}")
        lines.append(render(name, d, keys, cap))
        lines.append("\\clearpage")
    (GEN / "app_tables.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(name_map: dict[str, str]) -> None:
    def name_of(k):
        return name_map.get(k, EXTRA_NAMES.get(k, k))
    GEN.mkdir(parents=True, exist_ok=True)
    print("[appendix] paper floats", flush=True)
    paper_floats(name_of)
    print("[appendix] analysis figures", flush=True)
    analysis_figures()
    print("[appendix] full tables", flush=True)
    full_tables(name_of)
