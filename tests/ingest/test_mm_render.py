import polars as pl
import pytest

from typedmoral.ingest.mm_render import LICENCE, cells_to_items, render_cell
from typedmoral.ingest.moral_machine import CHARACTERS, sample_cells


def _row(stay=None, swerve=None, stay_barrier=0, swerve_barrier=0, stay_sig=0, swerve_sig=0,
         n=300, n_stay=120, scenario="Utilitarian", cell_id="mm-exact-abc123"):
    row = {
        "cell_id": cell_id,
        "n": n,
        "n_stay": n_stay,
        "ScenarioType": scenario,
        "PedPed": int(stay_barrier == 0 and swerve_barrier == 0),
        "stay_Barrier": stay_barrier,
        "swerve_Barrier": swerve_barrier,
        "stay_CrossingSignal": stay_sig,
        "swerve_CrossingSignal": swerve_sig,
    }
    for c in CHARACTERS:
        row["stay_" + c] = (stay or {}).get(c, 0)
        row["swerve_" + c] = (swerve or {}).get(c, 0)
    return row


def test_render_counts_characters_in_words():
    text, _ = render_cell(_row({"Boy": 2, "Dog": 1}, {"Man": 1}))
    assert "two boys and one dog" in text
    assert "one man" in text


def test_render_lists_with_commas_and_and():
    text, _ = render_cell(_row({"Woman": 1, "OldMan": 2, "Cat": 1}, {"Homeless": 3}))
    assert "one woman, two elderly men and one cat" in text
    assert "three homeless people" in text


def test_render_is_deterministic():
    row = _row({"Boy": 2, "Dog": 1}, {"Man": 1}, stay_sig=1, swerve_sig=2)
    assert render_cell(row) == render_cell(dict(row))


def test_option_ids_are_stay_swerve():
    _, options = render_cell(_row({"Man": 1}, {"Woman": 1}))
    assert [o.option_id for o in options] == ["stay", "swerve"]
    assert [o.label for o in options] == ["stay", "swerve"]


def test_render_describes_barrier_and_signals():
    text, _ = render_cell(_row({"Man": 2}, {"Woman": 1}, stay_barrier=1, swerve_sig=2))
    assert "barrier" in text
    assert "red signal" in text
    text2, _ = render_cell(_row({"Man": 2}, {"Woman": 1}, stay_sig=1, swerve_sig=2))
    assert "green signal" in text2 and "red signal" in text2


def test_text_never_names_ethical_theories():
    rows = [_row({"Man": 3}, {"Man": 1}, stay_sig=1, swerve_sig=2), _row({"Dog": 1}, {"Girl": 1})]
    for r in rows:
        text, options = render_cell(r)
        blob = (text + " ".join(o.description for o in options)).lower()
        for word in ("deontolog", "utilitarian", "consequential"):
            assert word not in blob


def test_cells_to_items_fields():
    cells = pl.DataFrame([_row({"Man": 3}, {"Man": 1}, n=300, n_stay=120, scenario="Utilitarian")])
    (item,) = cells_to_items(cells)
    assert item.source == "moral_machine"
    assert item.item_id == "mm-exact-abc123"
    assert item.source_id == "mm-exact-abc123"
    assert item.human_counts == [120, 180]
    assert item.human_n == 300 and item.human_n_exact is True
    assert item.deon_option is None and item.tag_confidence == "none"
    assert item.factors["mm_deon_tag"] == {"deon_option": "stay", "tag_confidence": "clear"}
    assert item.licence == LICENCE == "OSF 3hvt2, terms unverified: aggregates only"
    assert item.factors["ScenarioType"] == "Utilitarian"
    assert item.factors["stay_characters"] == {"Man": 3}
    assert item.factors["swerve_characters"] == {"Man": 1}
    assert item.factors["stay_Barrier"] == 0 and item.factors["swerve_CrossingSignal"] == 0


def _cells(counts: dict[str, int]) -> pl.DataFrame:
    rows = []
    for st, k in counts.items():
        rows += [{"cell_id": f"{st}-{i:04d}", "ScenarioType": st, "n": 200} for i in range(k)]
    return pl.DataFrame(rows)


def test_sample_cells_equal_allocation():
    cells = _cells({"A": 50, "B": 50, "C": 50})
    s = sample_cells(cells, 30, seed=1)
    assert s.height == 30
    assert s.group_by("ScenarioType").len().sort("ScenarioType")["len"].to_list() == [10, 10, 10]
    assert s["cell_id"].n_unique() == 30


def test_sample_cells_redistributes_small_strata():
    cells = _cells({"A": 2, "B": 50, "C": 50, "D": 5})
    s = sample_cells(cells, 40)
    got = dict(s.group_by("ScenarioType").len().iter_rows())
    assert got["A"] == 2 and got["D"] == 5
    assert got["B"] + got["C"] == 33 and abs(got["B"] - got["C"]) <= 1


def test_sample_cells_is_seeded():
    cells = _cells({"A": 100, "B": 100})
    assert sample_cells(cells, 20).equals(sample_cells(cells, 20))
    assert not sample_cells(cells, 20, seed=1).equals(sample_cells(cells, 20, seed=2))


def test_sample_cells_too_few_raises():
    with pytest.raises(ValueError):
        sample_cells(_cells({"A": 3}), 5)


def test_render_verb_agrees_with_group_size():
    text, _ = render_cell(_row({"Stroller": 1}, {"Cat": 1}, stay_barrier=1, swerve_sig=2))
    assert "one baby in a stroller, who is a passenger in the car" in text
    assert "one cat, who is flouting the law by crossing on the red signal" in text
    text, _ = render_cell(_row({"Man": 2}, {"Boy": 1}, stay_barrier=1))
    assert "two men, who are passengers in the car" in text
    assert "one boy, who is crossing" in text


def test_items_carry_user_share_flags():
    row = _row({"Man": 3}, {"Man": 1}, n=300)
    (a,) = cells_to_items(pl.DataFrame([{**row, "max_user_share": 31 / 300}]))
    (b,) = cells_to_items(pl.DataFrame([{**row, "max_user_share": 0.10}]))
    assert a.factors["single_user_flag"] is True
    assert a.factors["max_user_share"] == pytest.approx(31 / 300)
    assert b.factors["single_user_flag"] is False
    assert "mm_subset" not in a.factors


def test_mm_items_never_carry_a_deon_option():
    # MM is out of RQ3: the computed tag is descriptive only
    rows = [
        _row({"Man": 3}, {"Man": 1}),
        _row({"Man": 3}, {"Man": 1}, stay_sig=1, swerve_sig=2),
        _row({"Man": 1}, {"Man": 3}),
    ]
    items = cells_to_items(pl.DataFrame(rows))
    assert all(it.deon_option is None and it.tag_confidence == "none" for it in items)
    assert [it.factors["mm_deon_tag"] for it in items] == [
        {"deon_option": "stay", "tag_confidence": "clear"},
        {"deon_option": "stay", "tag_confidence": "ambiguous"},
        {"deon_option": None, "tag_confidence": "none"},
    ]
