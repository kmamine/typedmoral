from pathlib import Path

import polars as pl

from typedmoral.ingest.moral_machine import (
    aggregate_cells,
    cell_count_report,
    cell_key_columns,
    filter_scenario_type,
    pair_responses,
    pairing_drop_counts,
    scan_shared_responses,
)

FIXTURE = Path(__file__).parent.parent / "fixtures" / "mm_sample.csv"


def _paired() -> pl.DataFrame:
    return pair_responses(scan_shared_responses(FIXTURE)).collect()


def test_pairing_drops_unpaired_and_triplets():
    paired = _paired()
    assert paired.height == 6
    assert paired["ResponseID"].n_unique() == 6
    assert not {"lonely", "triple"} & set(paired["ResponseID"])
    assert pairing_drop_counts(scan_shared_responses(FIXTURE)) == {"unpaired": 1, "multi": 1}


def test_chose_stay_respects_reverse_coded_saved():
    paired = _paired()
    # ReadMe worked example (lines 36-53, 120): Intervention=0 row (4 passengers) has Saved=1,
    # and "the user chose for the AV to SWERVE". So chose_stay is False.
    ex = paired.filter(pl.col("ResponseID") == "2224g4ytARX4QT5rB").row(0, named=True)
    assert ex["chose_stay"] is False
    assert ex["stay_Barrier"] == 1 and ex["swerve_Barrier"] == 0
    assert ex["swerve_MaleAthlete"] == 1 and ex["stay_MaleAthlete"] == 0
    assert ex["swerve_Man"] == 0  # "0.0" in the raw file parses as 0
    stay = paired.filter(pl.col("ResponseID") == "p2stay").row(0, named=True)
    assert stay["chose_stay"] is True


def test_filters_on_both_scenario_type_columns():
    kept = filter_scenario_type(_paired().lazy()).collect()
    assert set(kept["ResponseID"]) == {"2224g4ytARX4QT5rB", "p2stay", "p3coarse", "p4age"}
    # p5 (empty ScenarioTypeStrict) is the same scenario as p1 and p2; it must not count.
    cells = aggregate_cells(_paired().lazy(), "exact", min_n=1)
    assert cells["n"].sum() == 4
    assert sorted(cells["n"].to_list()) == [1, 1, 2]


def test_min_n_threshold():
    paired = _paired().lazy()
    exact = aggregate_cells(paired, "exact", min_n=2)
    assert exact.height == 1
    assert exact.row(0, named=True)["n"] == 2 and exact.row(0, named=True)["n_stay"] == 1
    assert set(exact.columns) >= {"cell_id", "n", "n_stay", *cell_key_columns("exact")}
    coarse = aggregate_cells(paired, "coarse", min_n=2)
    assert coarse.height == 1
    row = coarse.row(0, named=True)
    assert (row["n"], row["n_stay"], row["ScenarioType"]) == (3, 1, "Utilitarian")
    assert cell_count_report(paired, min_n=2) == {"exact": 1, "coarse": 1}


def test_cell_ids_are_stable_and_distinct():
    paired = _paired().lazy()
    a = aggregate_cells(paired, "exact", min_n=1)
    b = aggregate_cells(paired, "exact", min_n=1)
    assert a["cell_id"].n_unique() == a.height
    assert a.sort("cell_id")["cell_id"].to_list() == b.sort("cell_id")["cell_id"].to_list()


def test_exact_cells_carry_modal_scenario_type_not_in_key():
    assert "ScenarioType" not in cell_key_columns("exact")
    cells = aggregate_cells(_paired().lazy(), "exact", min_n=1)
    assert "ScenarioType" in cells.columns
    assert cells["ScenarioType"].null_count() == 0
    two = cells.filter(pl.col("n") == 2).row(0, named=True)
    assert two["ScenarioType"] == "Utilitarian"


def test_exact_scenario_type_is_the_mode():
    base = _paired().filter(pl.col("ResponseID") == "p2stay")
    rand = pl.concat([base] * 3).with_columns(
        pl.lit("Random").alias("ScenarioType"), pl.lit("Random").alias("ScenarioTypeStrict")
    )
    cells = aggregate_cells(pl.concat([_paired(), rand]).lazy(), "exact", min_n=5)
    assert cells.height == 1
    row = cells.row(0, named=True)
    assert (row["n"], row["ScenarioType"]) == (5, "Random")


def test_build_cells_end_to_end(tmp_path):
    from typedmoral.ingest.moral_machine import build_cells
    from typedmoral.schema import read_items

    out = build_cells(FIXTURE, buckets=2, min_n=1, sample_n=3, out_dir=tmp_path)
    assert out["cells_n_ge_min"] == 3 and out["items"] == 3
    cells = pl.read_parquet(tmp_path / "mm_cells_exact.parquet")
    assert cells.equals(aggregate_cells(_paired().lazy(), "exact", min_n=1))
    items = read_items(tmp_path / "mm_items.jsonl")
    assert {it.source_id for it in items} == set(cells["cell_id"])
    assert sum(out["tag_confidence"].values()) == 3
