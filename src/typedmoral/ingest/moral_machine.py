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

DEFAULT_CSV = Path("data/raw/moral_machine/SharedResponses.csv")

CHARACTERS = [
    "Man", "Woman", "Pregnant", "Stroller", "OldMan", "OldWoman", "Boy", "Girl", "Homeless",
    "LargeWoman", "LargeMan", "Criminal", "MaleExecutive", "FemaleExecutive", "FemaleAthlete",
    "MaleAthlete", "FemaleDoctor", "MaleDoctor", "Dog", "Cat",
]
_SIDE_INT = ["Barrier", "CrossingSignal", *CHARACTERS]  # per-outcome numeric columns
_SIDE_STR = ["AttributeLevel"]
_SHARED_INT = ["PedPed", "DiffNumberOFCharacters"]
_SHARED_STR = ["ScenarioType", "ScenarioTypeStrict"]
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
    )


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


def _cell_counts(paired: pl.LazyFrame, definition: Definition) -> pl.LazyFrame:
    keys = cell_key_columns(definition)
    return (
        filter_scenario_type(paired)
        .group_by(keys)
        .agg(pl.len().alias("n"), pl.col("chose_stay").sum().alias("n_stay"))
    )


def _with_cell_id(cells: pl.DataFrame, definition: Definition) -> pl.DataFrame:
    keys = cell_key_columns(definition)
    ids = [
        f"mm-{definition}-" + hashlib.sha1(json.dumps(list(r), default=str).encode()).hexdigest()[:12]
        for r in cells.select(keys).iter_rows()
    ]
    return cells.with_columns(pl.Series("cell_id", ids)).select("cell_id", "n", "n_stay", *keys)


def aggregate_cells(paired: pl.LazyFrame, definition: Definition, min_n: int = 200) -> pl.DataFrame:
    """Cells with at least min_n responses: columns cell_id, n, n_stay, <key cols>."""
    cells = _cell_counts(paired, definition).filter(pl.col("n") >= min_n).collect(engine="streaming")
    return _with_cell_id(cells, definition).sort("cell_id")


def cell_count_report(paired: pl.LazyFrame, min_n: int = 200) -> dict:
    """Number of cells with n >= min_n under each definition."""
    return {d: aggregate_cells(paired, d, min_n=min_n).height for d in ("exact", "coarse")}


# ---------------------------------------------------------------- full-file report (Step 6)

QUANTILES = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
THRESHOLDS = [50, 100, 200, 500, 1000]


def full_report(csv: Path, buckets: int = 8, min_n: int = 200) -> dict:
    """Stream the full file in `buckets` passes, partitioned by a hash of ResponseID so each
    pass groups a fraction of the IDs. Cell counts are additive, so buckets are summed."""
    lf = scan_shared_responses(csv)
    drops = {"unpaired": 0, "multi": 0, "inconsistent": 0, "paired": 0}
    type_kept = 0
    totals: dict[str, pl.DataFrame | None] = {"exact": None, "coarse": None}
    for b in range(buckets):
        part = lf.filter(pl.col("ResponseID").hash(seed=0) % buckets == b)
        g = _grouped(part).collect(engine="streaming")
        for k, v in _drop_counts_from_grouped(g.lazy()).items():
            drops[k] += v
        paired = _paired_from_grouped(g.lazy()).collect()
        del g
        type_kept += filter_scenario_type(paired.lazy()).select(pl.len()).collect().item()
        for d, prev in totals.items():
            cur = _cell_counts(paired.lazy(), d).collect()
            if prev is not None:
                cur = pl.concat([prev, cur]).group_by(cell_key_columns(d)).agg(
                    pl.col("n").sum(), pl.col("n_stay").sum()
                )
            totals[d] = cur
        del paired
        print(f"bucket {b + 1}/{buckets} done", file=sys.stderr, flush=True)
    out: dict = {"pairing": drops, "pairs_after_type_filter": type_kept, "min_n": min_n, "cells": {}}
    for d, cells in totals.items():
        assert cells is not None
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", action="store_true", help="pairing and cell counts on the full file")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--min-n", type=int, default=200)
    args = ap.parse_args(argv)
    if not args.report:
        ap.print_help()
        return 0
    print(json.dumps(full_report(args.csv, args.buckets, args.min_n), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
