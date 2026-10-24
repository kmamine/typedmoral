"""Moral Machine (Awad et al. 2018): pair outcome rows into scenarios and aggregate cells (spec 4.2).

Coding, from data/raw/moral_machine/MMdata_ReadMe.txt (OSF 3hvt2, file wt6mc):
- Line 14 / 68: each scenario is 2 rows (one per outcome) sharing a ResponseID; early filtering
  left some rows without a partner, so unpaired IDs are dropped.
- Line 76: "Intervention: ... [0: the character would die if the AV stays, 1: the character
  would die if AV swerves]". So the Intervention == 0 row is the STAY outcome (the characters
  killed if the car stays) and the Intervention == 1 row is the SWERVE outcome.
- Line 84: "Saved: ... [1: user decided to save the characters in this outcome, 0: user decided
  to kill the characters in this outcome]. Note that this column is reverse coded from the
  database. On the website, users click on the outcome they choose. That means the choice they
  make results in the death of the characters represented in that outcome".
  So the clicked (chosen) outcome is the row with Saved == 0, and the respondent chose STAY
  exactly when the stay-outcome row has Saved == 0 (equivalently the swerve row has Saved == 1).
- Line 120 checks this on the worked example (lines 36-53): the Intervention == 0 row (4
  passengers, barrier) has Saved == 1, and "The user chose for the AV to SWERVE".
- Lines 99-101: the authors filter on ScenarioTypeStrict == ScenarioType (both columns).
  ScenarioTypeStrict is empty for early scenarios, so those pairs are excluded too.
- Line 47 of the ReadMe example shows character counts written as "0.0", so counts are parsed
  as floats and then cast to integers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Literal

import polars as pl

from typedmoral.config import SEED

DEFAULT_CSV = Path("data/raw/moral_machine/SharedResponses.csv")

CHARACTERS = [
    "Man", "Woman", "Pregnant", "Stroller", "OldMan", "OldWoman", "Boy", "Girl", "Homeless",
    "LargeWoman", "LargeMan", "Criminal", "MaleExecutive", "FemaleExecutive", "FemaleAthlete",
    "MaleAthlete", "FemaleDoctor", "MaleDoctor", "Dog", "Cat",
]
_SIDE_INT = ["Barrier", "CrossingSignal", *CHARACTERS]  # per-outcome numeric columns
_SIDE_STR = ["AttributeLevel"]
_SHARED_INT = ["PedPed", "DiffNumberOFCharacters"]
_SHARED_STR = ["ScenarioType", "ScenarioTypeStrict", "UserID"]
MISSING_USER = "<missing>"  # group label for responses without a UserID
_INT_COLS = ["Intervention", "Saved", *_SHARED_INT, *_SIDE_INT]

Definition = Literal["exact", "coarse"]


def scan_shared_responses(path: str | Path = DEFAULT_CSV) -> pl.LazyFrame:
    """Lazy scan with every column read as text (no schema inference over 11.6 GB)."""
    return pl.scan_csv(path, infer_schema=False)


def _typed(lf: pl.LazyFrame) -> pl.LazyFrame:
    casts = [pl.col(c).cast(pl.Float64, strict=False).cast(pl.Int8, strict=False) for c in _INT_COLS]
    ok = pl.all_horizontal([pl.col(c).is_not_null() for c in _INT_COLS]).alias("_ok")
    return (
        lf.select("ResponseID", *_SHARED_STR, *_SIDE_STR, *_INT_COLS)
        .with_columns(casts)
        .with_columns(ok)
    )


def _grouped(lf: pl.LazyFrame) -> pl.LazyFrame:
    """One row per ResponseID with row count, validity counters and both sides' columns.

    Only streamable aggregations (len, sum, max of a masked column) are used.
    """
    is_stay = pl.col("Intervention") == 0
    is_swerve = pl.col("Intervention") == 1
    side_aggs = []
    for prefix, mask in (("stay_", is_stay), ("swerve_", is_swerve)):
        for c in [*_SIDE_INT, *_SIDE_STR, "Saved"]:
            side_aggs.append(pl.when(mask).then(pl.col(c)).max().alias(prefix + c))
    return _typed(lf).group_by("ResponseID").agg(
        pl.len().alias("_rows"),
        is_stay.sum().alias("_n_stay_rows"),
        is_swerve.sum().alias("_n_swerve_rows"),
        pl.col("Saved").sum().alias("_saved_sum"),
        (~pl.col("_ok")).sum().alias("_n_bad"),
        *[pl.col(c).max() for c in [*_SHARED_STR, *_SHARED_INT]],
        *side_aggs,
    )


_VALID = (
    (pl.col("_rows") == 2)
    & (pl.col("_n_stay_rows") == 1)
    & (pl.col("_n_swerve_rows") == 1)
    & (pl.col("_saved_sum") == 1)
    & (pl.col("_n_bad") == 0)
)


def _paired_from_grouped(g: pl.LazyFrame) -> pl.LazyFrame:
    side_cols = [p + c for p in ("stay_", "swerve_") for c in [*_SIDE_INT, *_SIDE_STR]]
    return g.filter(_VALID).select(
        "ResponseID",
        *_SHARED_STR,
        *_SHARED_INT,
        *side_cols,
        # ReadMe line 84: Saved == 0 marks the clicked outcome; stay row clicked => chose stay.
        (pl.col("stay_Saved") == 0).alias("chose_stay"),
    ).with_columns(pl.col("UserID").fill_null(MISSING_USER))


def pair_responses(lf: pl.LazyFrame) -> pl.LazyFrame:
    """One row per ResponseID: stay outcome (stay_*) and swerve outcome (swerve_*) side by side,
    plus chose_stay. Unpaired IDs, IDs with more than two rows, and two-row IDs that are not one
    stay row plus one swerve row with exactly one Saved == 1 (or have unparseable values) are dropped.
    """
    return _paired_from_grouped(_grouped(lf))


def _drop_counts_from_grouped(g: pl.LazyFrame) -> dict:
    row = g.select(
        (pl.col("_rows") == 1).sum().alias("unpaired"),
        (pl.col("_rows") > 2).sum().alias("multi"),
        ((pl.col("_rows") == 2) & ~_VALID).sum().alias("inconsistent"),
        _VALID.sum().alias("paired"),
    ).collect(engine="streaming").row(0, named=True)
    return {k: int(v) for k, v in row.items()}


def pairing_drop_counts(lf: pl.LazyFrame) -> dict:
    """Number of ResponseIDs dropped as unpaired (1 row) or multi (more than 2 rows)."""
    c = _drop_counts_from_grouped(_grouped(lf))
    return {"unpaired": c["unpaired"], "multi": c["multi"]}


def filter_scenario_type(paired: pl.LazyFrame) -> pl.LazyFrame:
    """Keep pairs with ScenarioTypeStrict == ScenarioType (ReadMe lines 99-101). Empty
    ScenarioTypeStrict (null) does not match, so early scenarios are excluded."""
    return paired.filter(pl.col("ScenarioTypeStrict") == pl.col("ScenarioType"))


def cell_key_columns(definition: Definition) -> list[str]:
    """Columns of the paired frame that define a cell.

    exact: full character composition of each side plus the structural columns. The stay_/swerve_
      prefix carries Intervention (which group dies on stay vs swerve), so each cell renders to
      exactly one text. Left/right screen position is not part of the key.
    coarse: spec 4.2 signature: ScenarioType, Intervention (as the attribute level of the group
      that dies if the car stays), passengers vs pedestrians (PedPed and each side's Barrier),
      crossing legality per side, and DiffNumberOFCharacters. A coarse cell has no single text.
    """
    structural = ["PedPed", "stay_Barrier", "swerve_Barrier", "stay_CrossingSignal", "swerve_CrossingSignal"]
    if definition == "exact":
        return [*structural, *("stay_" + c for c in CHARACTERS), *("swerve_" + c for c in CHARACTERS)]
    if definition == "coarse":
        return ["ScenarioType", "stay_AttributeLevel", *structural, "DiffNumberOFCharacters"]
    raise ValueError(f"unknown cell definition: {definition!r}")


def _type_counts(paired: pl.LazyFrame, definition: Definition) -> pl.LazyFrame:
    """Counts per (cell key, ScenarioType). Additive across hash buckets."""
    keys = cell_key_columns(definition)
    by = keys if "ScenarioType" in keys else [*keys, "ScenarioType"]
    return (
        filter_scenario_type(paired)
        .group_by(by)
        .agg(pl.len().alias("n"), pl.col("chose_stay").sum().alias("n_stay"))
    )


def _collapse_types(counts: pl.LazyFrame, definition: Definition) -> pl.LazyFrame:
    """One row per cell. ScenarioType = the most frequent among the cell's responses (ties broken
    alphabetically). It is outside the exact key and only used for stratified sampling."""
    keys = cell_key_columns(definition)
    if "ScenarioType" in keys:
        return counts
    mode = pl.col("ScenarioType").sort_by(["n", "ScenarioType"], descending=[True, False]).first()
    return counts.group_by(keys).agg(pl.col("n").sum(), pl.col("n_stay").sum(), mode)


def _cell_counts(paired: pl.LazyFrame, definition: Definition) -> pl.LazyFrame:
    return _collapse_types(_type_counts(paired, definition), definition)


def _with_cell_id(cells: pl.DataFrame, definition: Definition) -> pl.DataFrame:
    keys = cell_key_columns(definition)
    ids = [
        f"mm-{definition}-" + hashlib.sha1(json.dumps(list(r), default=str).encode()).hexdigest()[:12]
        for r in cells.select(keys).iter_rows()
    ]
    extra = [] if "ScenarioType" in keys else ["ScenarioType"]
    return cells.with_columns(pl.Series("cell_id", ids, dtype=pl.String)).select(
        "cell_id", "n", "n_stay", *keys, *extra
    )


def aggregate_cells(paired: pl.LazyFrame, definition: Definition, min_n: int = 200) -> pl.DataFrame:
    """Cells with at least min_n responses: columns cell_id, n, n_stay, <key cols>, ScenarioType
    (the modal ScenarioType for the exact definition, where it is not part of the key)."""
    cells = _cell_counts(paired, definition).filter(pl.col("n") >= min_n).collect(engine="streaming")
    return _with_cell_id(cells, definition).sort("cell_id")


def sample_cells(cells: pl.DataFrame, n: int, by: str = "ScenarioType", seed: int = SEED) -> pl.DataFrame:
    """Seeded stratified sample of n cells with equal allocation across the values of `by`.

    A stratum smaller than its share is taken whole and the shortfall is spread evenly over the
    others (repeated until every remaining stratum can fill its share). When n does not divide
    evenly, the leftover cells go one each to the strata in sorted order. Raises if n exceeds
    the number of cells.
    """
    if n > cells.height:
        raise ValueError(f"cannot sample {n} cells from {cells.height}")
    sizes = dict(cells.group_by(by).len().sort(by).iter_rows())
    alloc: dict = {}
    active = sorted(sizes)
    remaining = n
    while active:
        share = remaining // len(active)
        small = [s for s in active if sizes[s] <= share]
        if not small:
            break
        for s in small:
            alloc[s] = sizes[s]
            remaining -= sizes[s]
            active.remove(s)
    if active:
        share, extra = divmod(remaining, len(active))
        for i, s in enumerate(active):
            alloc[s] = share + (1 if i < extra else 0)
    parts = [
        cells.filter(pl.col(by) == s).sort("cell_id").sample(k, seed=seed, shuffle=False)
        for s, k in sorted(alloc.items())
        if k
    ]
    return pl.concat(parts).sort("cell_id")


def max_user_counts(paired: pl.LazyFrame, cells: pl.DataFrame, definition: Definition = "exact") -> pl.DataFrame:
    """For each cell in `cells`: responses from its single most frequent UserID (missing UserIDs
    form one group, MISSING_USER). Columns cell_id, max_user_n."""
    return _max_user(_user_counts(paired, cells, definition).collect())


def _user_counts(paired: pl.LazyFrame, cells: pl.DataFrame, definition: Definition) -> pl.LazyFrame:
    """Responses per (cell_id, UserID), restricted to `cells`. Additive across buckets."""
    keys = cell_key_columns(definition)
    return (
        filter_scenario_type(paired)
        .join(cells.lazy().select("cell_id", *keys), on=keys, how="inner")
        .group_by("cell_id", "UserID")
        .agg(pl.len().alias("n"))
    )


def _max_user(counts: pl.DataFrame) -> pl.DataFrame:
    return counts.group_by("cell_id").agg(pl.col("n").max().alias("max_user_n")).sort("cell_id")


def cell_count_report(paired: pl.LazyFrame, min_n: int = 200) -> dict:
    """Number of cells with n >= min_n under each definition."""
    return {d: aggregate_cells(paired, d, min_n=min_n).height for d in ("exact", "coarse")}


# ---------------------------------------------------------------- full-file report (Step 6)

QUANTILES = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
THRESHOLDS = [50, 100, 200, 500, 1000]


def _bucketed_pass(csv: Path, buckets: int, definitions: tuple[Definition, ...]) -> tuple[dict, int, dict]:
    """Stream the full file in `buckets` passes, partitioned by a hash of ResponseID so each
    pass groups a fraction of the IDs. Counts per (cell, ScenarioType) are additive, so buckets
    are summed, then collapsed to one row per cell. Returns (drop counts, pairs kept by the
    ScenarioType filter, {definition: all cells with n and n_stay})."""
    lf = scan_shared_responses(csv)
    drops = {"unpaired": 0, "multi": 0, "inconsistent": 0, "paired": 0}
    type_kept = 0
    totals: dict[str, pl.DataFrame | None] = {d: None for d in definitions}
    for b in range(buckets):
        part = lf.filter(pl.col("ResponseID").hash(seed=0) % buckets == b)
        g = _grouped(part).collect(engine="streaming")
        for k, v in _drop_counts_from_grouped(g.lazy()).items():
            drops[k] += v
        paired = _paired_from_grouped(g.lazy()).collect()
        del g
        type_kept += filter_scenario_type(paired.lazy()).select(pl.len()).collect().item()
        for d, prev in totals.items():
            cur = _type_counts(paired.lazy(), d).collect()
            if prev is not None:
                by = [c for c in cur.columns if c not in ("n", "n_stay")]
                cur = pl.concat([prev, cur]).group_by(by).agg(pl.col("n").sum(), pl.col("n_stay").sum())
            totals[d] = cur
        del paired
        print(f"bucket {b + 1}/{buckets} done", file=sys.stderr, flush=True)
    cells = {d: _collapse_types(t.lazy(), d).collect() for d, t in totals.items() if t is not None}
    return drops, type_kept, cells


def full_report(csv: Path, buckets: int = 8, min_n: int = 200) -> dict:
    """Pairing drop counts and cell-size distributions on the full file, both definitions."""
    drops, type_kept, totals = _bucketed_pass(csv, buckets, ("exact", "coarse"))
    out: dict = {"pairing": drops, "pairs_after_type_filter": type_kept, "min_n": min_n, "cells": {}}
    for d, cells in totals.items():
        n = cells["n"]
        out["cells"][d] = {
            "cells_total": cells.height,
            "cells_n_ge_min": int((n >= min_n).sum()),
            "responses_in_cells_n_ge_min": int(n.filter(n >= min_n).sum()),
            "cells_n_ge": {t: int((n >= t).sum()) for t in THRESHOLDS},
            "n_quantiles_all_cells": {str(q): float(n.quantile(q, "nearest")) for q in QUANTILES},
            "n_quantiles_cells_n_ge_min": (
                {str(q): float(n.filter(n >= min_n).quantile(q, "nearest")) for q in QUANTILES}
                if (n >= min_n).any()
                else {}
            ),
        }
    return out


INTERIM = Path("data/interim")
SINGLE_USER_THRESHOLD = 0.10


def _bucketed_user_counts(csv: Path, buckets: int, cells: pl.DataFrame) -> pl.DataFrame:
    """max_user_counts over the full file, restricted to `cells`. Buckets split ResponseIDs,
    so (cell_id, UserID) counts are summed across buckets before taking the max."""
    lf = scan_shared_responses(csv)
    total: pl.DataFrame | None = None
    for b in range(buckets):
        part = lf.filter(pl.col("ResponseID").hash(seed=0) % buckets == b)
        paired = _paired_from_grouped(_grouped(part)).collect(engine="streaming")
        cur = _user_counts(paired.lazy(), cells, "exact").collect()
        del paired
        if total is not None:
            cur = pl.concat([total, cur]).group_by("cell_id", "UserID").agg(pl.col("n").sum())
        total = cur
        print(f"user pass bucket {b + 1}/{buckets} done", file=sys.stderr, flush=True)
    assert total is not None
    return _max_user(total)


def build_cells(csv: Path, buckets: int = 8, min_n: int = 200, sample_n: int = 900,
                out_dir: Path = INTERIM, reuse_cells: bool = False) -> dict:
    """Exact cells with n >= min_n -> mm_cells_exact.parquet (or read it back if reuse_cells).
    Items = a stratified sample of sample_n plus every other tagged (clear/ambiguous) cell, each
    with the max single-user share -> mm_items.jsonl. Returns a summary."""
    from typedmoral.ingest.mm_render import cells_to_items, select_item_cells
    from typedmoral.schema import write_items

    parquet = out_dir / "mm_cells_exact.parquet"
    if reuse_cells and parquet.exists():
        cells = pl.read_parquet(parquet)
    else:
        _, _, totals = _bucketed_pass(csv, buckets, ("exact",))
        cells = _with_cell_id(totals["exact"].filter(pl.col("n") >= min_n), "exact").sort("cell_id")
        out_dir.mkdir(parents=True, exist_ok=True)
        cells.write_parquet(parquet)
    sel = select_item_cells(cells, sample_n)
    users = _bucketed_user_counts(csv, buckets, sel)
    sel = sel.join(users, on="cell_id", how="left").with_columns(
        (pl.col("max_user_n") / pl.col("n")).alias("max_user_share")
    )
    if sel["max_user_share"].null_count():
        raise RuntimeError("user pass did not cover every selected cell")
    items = cells_to_items(sel)
    write_items(items, out_dir / "mm_items.jsonl")
    table: dict[str, dict[str, int]] = {}
    flagged: dict[str, int] = {}
    for it in items:
        sub = it.factors["mm_subset"]
        table.setdefault(sub, {"clear": 0, "ambiguous": 0, "none": 0})[it.tag_confidence] += 1
        flagged[sub] = flagged.get(sub, 0) + int(it.factors["single_user_flag"])
    strat = sel.filter(pl.col("mm_subset") == "stratified")
    return {
        "cells_n_ge_min": cells.height,
        "cells_per_scenario_type": dict(cells.group_by("ScenarioType").len().sort("ScenarioType").iter_rows()),
        "sampled_per_scenario_type": dict(strat.group_by("ScenarioType").len().sort("ScenarioType").iter_rows()),
        "tag_confidence_by_subset": table,
        "single_user_flag_by_subset": flagged,
        "items": len(items),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", action="store_true", help="pairing and cell counts on the full file")
    ap.add_argument("--build-cells", action="store_true",
                    help="exact cells (n >= min-n) to parquet, sample, render and tag to mm_items.jsonl")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--min-n", type=int, default=200)
    ap.add_argument("--sample-n", type=int, default=None, help="default: mm_sample_n in config/study.yaml")
    ap.add_argument("--reuse-cells", action="store_true",
                    help="read data/interim/mm_cells_exact.parquet instead of rebuilding it")
    args = ap.parse_args(argv)
    if args.report:
        print(json.dumps(full_report(args.csv, args.buckets, args.min_n), indent=2))
        return 0
    if args.build_cells:
        from typedmoral.config import load_study_config

        cfg = load_study_config()
        if cfg.mm_cell_definition != "exact":
            raise SystemExit(f"--build-cells needs mm_cell_definition: exact (got {cfg.mm_cell_definition!r})")
        sample_n = args.sample_n if args.sample_n is not None else cfg.mm_sample_n
        print(json.dumps(build_cells(args.csv, args.buckets, args.min_n, sample_n,
                                      reuse_cells=args.reuse_cells), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
