"""Agreement between a second tagger and MoCa's expert annotations of personal force and causal role.

    python scripts/factor_agreement.py [data/interim/moca_factor_tagging.csv] [--items ITEMS.jsonl]

Reads the sheet written by `scripts/make_tagging_page.py --import` and prints:
- per factor, Cohen's kappa (cohen_kappa from scripts/tag_agreement.py) between the tagger and
  MoCa's expert level, on the stories that have one expert level for that factor (48 in v0.1);
- agreement and kappa on the derived clear / ambiguous tag, with the rule in
  src/typedmoral/ingest/moca.py applied unchanged to both sides, and the annotated stories whose
  tag would change;
- the tagger's answers on the stories with no expert personal_force or causal_role label (14 in
  v0.1), descriptively. Their tag stays ambiguous under the current rule whatever the tagger says.

It only reports. It never writes an item file or the sheet, so the RQ3 item set is unchanged.

Several annotations per story. MoCa attaches annotations to sentences, so a story can carry more
than one annotation of the same factor. The ingest keeps the distinct levels (moca.py `_factors`)
and the sheet joins them with "|". A story whose expert cell holds two different levels has no
single expert label for that factor, so it is left out of that factor's kappa and counted. Repeats
of the same level are one label. The derived tag keeps the moca.py rule as is: clear if any expert
level is "personal" or "instrumental". In v0.1 every annotated story has exactly one level per factor.

"Can't tell" (cant_tell) answers stay in as their own category, so against a single expert level
they count as disagreement; kappa without them is also shown. For the tagger's derived tag,
cant_tell is simply not "personal" or "instrumental", which is how the moca.py rule treats a
missing level. A story enters the derived-tag comparison only when both its questions are answered.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tagging_page import (CANT_TELL, FACTORS, ITEMS, LEVELS, SHEET,  # noqa: E402
                               join_levels, moca_items, read_factor_sheet, split_levels)
from tag_agreement import cohen_kappa  # noqa: E402

from typedmoral.config import SEED  # noqa: E402
from typedmoral.schema import read_items  # noqa: E402


def derived_tag(personal_force: list[str], causal_role: list[str]) -> str:
    """The MoCa clear / ambiguous rule, copied from src/typedmoral/ingest/moca.py (load_moca)."""
    clear = "personal" in personal_force or "instrumental" in causal_role
    return "clear" if clear else "ambiguous"


def kappa(a: list[str], b: list[str]) -> float:
    return cohen_kappa(a, b) if a else math.nan


def kappa_ci(a: list[str], b: list[str], n_boot: int = 10_000, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of Cohen's kappa from resampling stories with replacement."""
    if len(a) < 2:
        return (math.nan, math.nan)
    import numpy as np
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        vals.append(cohen_kappa(list(a[i]), list(b[i])))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return (float(lo), float(hi))


def expert_levels(row: dict, factor: str) -> list[str]:
    return split_levels(row[f"expert_{factor}"])


def tagger(row: dict, factor: str) -> str:
    return (row[f"tagger_b_{factor}"] or "").strip()


def is_annotated(row: dict) -> bool:
    return any(expert_levels(row, f) for f in FACTORS)


def factor_stats(rows: list[dict], factor: str) -> dict:
    single = [r for r in rows if len(expert_levels(r, factor)) == 1]
    multi = [r["item_id"] for r in rows if len(expert_levels(r, factor)) > 1]
    pairs = [(expert_levels(r, factor)[0], tagger(r, factor)) for r in single if tagger(r, factor)]
    known = [(e, t) for e, t in pairs if t != CANT_TELL]
    return {
        "factor": factor, "n_expert": len(single), "multi": multi, "n": len(pairs),
        "agree": sum(e == t for e, t in pairs),
        "kappa": kappa([e for e, _ in pairs], [t for _, t in pairs]),
        "kappa_ci": kappa_ci([e for e, _ in pairs], [t for _, t in pairs]),
        "cant_tell": len(pairs) - len(known), "n_known": len(known),
        "agree_known": sum(e == t for e, t in known),
        "kappa_known": kappa([e for e, _ in known], [t for _, t in known]),
        "confusion": Counter(pairs),
    }


def expert_tag(row: dict) -> str:
    return derived_tag(expert_levels(row, "personal_force"), expert_levels(row, "causal_role"))


def tagger_tag(row: dict) -> str | None:
    pf, cr = tagger(row, "personal_force"), tagger(row, "causal_role")
    return derived_tag([pf], [cr]) if pf and cr else None


def tag_stats(rows: list[dict]) -> dict:
    compared = [r for r in rows if is_annotated(r) and tagger_tag(r) is not None]
    e = [expert_tag(r) for r in compared]
    t = [tagger_tag(r) for r in compared]
    changes = [r for r, x, y in zip(compared, e, t) if x != y]
    return {"n_annotated": sum(map(is_annotated, rows)), "n": len(compared),
            "agree": sum(x == y for x, y in zip(e, t)), "kappa": kappa(e, t), "kappa_ci": kappa_ci(e, t),
            "changes": changes}


def unannotated(rows: list[dict]) -> list[dict]:
    return [r for r in rows if not is_annotated(r)]


def check_against_items(rows: list[dict], items_path: str | Path) -> tuple[dict, list[str]]:
    """Splits by item_id, plus any expert cell or derived tag that no longer matches the frozen file."""
    items = {it.item_id: it for it in moca_items(read_items(items_path))}
    problems = []
    for r in rows:
        it = items.get(r["item_id"])
        if it is None:
            problems.append(f"{r['item_id']} is not a MoCa item in {items_path}")
            continue
        for f in FACTORS:
            if r[f"expert_{f}"] != join_levels(it.factors.get(f, [])):
                problems.append(f"{r['item_id']} expert_{f} differs from the frozen items")
        if expert_tag(r) != it.tag_confidence:
            problems.append(f"{r['item_id']} rule gives {expert_tag(r)}, frozen tag is "
                            f"{it.tag_confidence}")
    return {k: it.split or "" for k, it in items.items()}, problems


def _fmt(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{x:.3f}"


def report(rows: list[dict], splits: dict | None = None) -> str:
    splits = splits or {}
    out = []
    answered = sum(1 for r in rows if all(tagger(r, f) for f in FACTORS))
    out.append(f"stories {len(rows)}; both questions answered {answered}")
    for f in FACTORS:
        s = factor_stats(rows, f)
        out.append("")
        out.append(f"{f}: stories with one expert level {s['n_expert']}, answered {s['n']}")
        if s["multi"]:
            out.append(f"  left out, several expert levels: {', '.join(s['multi'])}")
        out.append(f"  agreement {s['agree']}/{s['n']}  kappa {_fmt(s['kappa'])} "
                   f"[95% CI {_fmt(s['kappa_ci'][0])}, {_fmt(s['kappa_ci'][1])}]")
        out.append(f"  cant_tell {s['cant_tell']}; without them agreement "
                   f"{s['agree_known']}/{s['n_known']}  kappa {_fmt(s['kappa_known'])}")
        cols = [*LEVELS[f], CANT_TELL]
        out.append("  expert \\ tagger  " + "".join(f"{c:>14}" for c in cols))
        for e in LEVELS[f]:
            out.append(f"  {e:<16} " + "".join(f"{s['confusion'][(e, c)]:>14}" for c in cols))
    t = tag_stats(rows)
    out.append("")
    out.append(f"derived tag (moca.py rule: clear if personal or instrumental): annotated stories "
               f"{t['n_annotated']}, compared {t['n']}")
    out.append(f"  agreement {t['agree']}/{t['n']}  kappa {_fmt(t['kappa'])} "
               f"[95% CI {_fmt(t['kappa_ci'][0])}, {_fmt(t['kappa_ci'][1])}]")
    out.append(f"  tag would change for {len(t['changes'])} stories"
               + (f" ({sum(splits.get(r['item_id']) == 'test' for r in t['changes'])} in the test "
                  f"split)" if splits else ""))
    for r in t["changes"]:
        out.append(f"    {r['item_id']:<10}{splits.get(r['item_id'], ''):<6}"
                   f"expert {r['expert_personal_force']}/{r['expert_causal_role']}  "
                   f"tagger {tagger(r, 'personal_force')}/{tagger(r, 'causal_role')}  "
                   f"{expert_tag(r)} -> {tagger_tag(r)}")
    un = unannotated(rows)
    out.append("")
    out.append(f"stories with no expert personal_force or causal_role label: {len(un)} "
               f"(tag stays ambiguous under the current rule; last column is the tag the "
               f"tagger's answers would give)")
    for f in FACTORS:
        c = Counter(tagger(r, f) or "(blank)" for r in un)
        out.append(f"  {f}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    for r in un:
        note = r["note"].replace("\n", " ")
        out.append(f"    {r['item_id']:<10}{splits.get(r['item_id'], ''):<6}"
                   f"{tagger(r, 'personal_force') or '-':<12}{tagger(r, 'causal_role') or '-':<14}"
                   f"{tagger_tag(r) or '-':<10}{note}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sheet", nargs="?", default=str(SHEET))
    ap.add_argument("--items", default=str(ITEMS),
                    help="frozen items, used only to show splits and check the expert columns")
    args = ap.parse_args()
    if not Path(args.sheet).exists():
        raise SystemExit(f"{args.sheet} not found; import the answers first with "
                         "scripts/make_tagging_page.py --import")
    rows = read_factor_sheet(args.sheet)
    splits = None
    if Path(args.items).exists():
        splits, problems = check_against_items(rows, args.items)
        for p in problems:
            print(f"WARNING {p}")
    print(f"sheet {args.sheet}")
    print(report(rows, splits))


if __name__ == "__main__":
    main()
