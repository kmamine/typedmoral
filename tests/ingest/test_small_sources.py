import tarfile
from pathlib import Path

import pytest

from typedmoral.ingest.moca import load_moca
from typedmoral.ingest.moralexceptqa import load_moralexceptqa
from typedmoral.ingest.scruples import load_scruples_anecdotes, load_scruples_dilemmas

FIX = Path(__file__).parent.parent / "fixtures"


def _tar(path: Path, folder: str, members: dict[str, str]) -> None:
    with tarfile.open(path, "w:gz") as t:
        for member, fixture in members.items():
            t.add(FIX / fixture, arcname=f"{folder}/{member}")


@pytest.fixture
def scruples_dir(tmp_path):
    _tar(tmp_path / "anecdotes.tar.gz", "anecdotes", {
        "dev.scruples-anecdotes.jsonl": "scruples_anecdotes_dev.jsonl",
        "test.scruples-anecdotes.jsonl": "scruples_anecdotes_test.jsonl",
    })
    _tar(tmp_path / "dilemmas.tar.gz", "dilemmas", {
        "dev.scruples-dilemmas.jsonl": "scruples_dilemmas_dev.jsonl",
        "train.scruples-dilemmas.jsonl": "scruples_dilemmas_train.jsonl",
        "train-extra.scruples-dilemmas.jsonl": "scruples_dilemmas_train-extra.jsonl",
    })
    return tmp_path


def test_mec_parses_jsonl_despite_extension(tmp_path):
    p = tmp_path / "complete_file.json"
    p.write_text((FIX / "mec_sample.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    items = load_moralexceptqa(p)
    assert len(items) == 3
    assert {i.item_id[:4] for i in items} == {"mec-"}
    assert items[0].state.startswith("Imagine that a stranger")


def test_mec_dist_from_proportion():
    items = load_moralexceptqa(FIX / "mec_sample.jsonl")
    it = items[1]  # lines, response 0.25
    assert [o.option_id for o in it.options] == ["keep_rule", "break_rule"]
    assert it.human_dist == pytest.approx([0.75, 0.25])
    assert it.human_n == 48 and it.human_n_exact is False
    assert it.deon_option == "keep_rule" and it.tag_confidence == "clear"
    assert it.factors["study"] == "lines" and it.factors["feature1b"] == 1.0
    assert [i.human_n for i in items] == [60, 48, 149]


def test_moca_double_json_decode_and_vote_counts():
    items = load_moca(FIX / "moca_sample.json")
    assert len(items) == 3
    for it in items:
        assert sum(it.human_counts) == 25 and it.human_n == 25 and it.human_n_exact
    assert items[0].human_counts == [15, 10]
    assert [o.option_id for o in items[0].options] == ["yes", "no"]
    assert items[0].item_id.startswith("moca-")
    assert items[0].state == (
        "A train is about to hit a bus.\n\nShould the employee redirect the train?"
    )
    assert [o.description for o in items[0].options] == ["Yes", "No"]


def test_moca_ignores_stored_answer_field():
    items = load_moca(FIX / "moca_sample.json")
    # stored answer says "No" for story 0 but 15 of 25 votes are Yes
    assert items[0].human_dist[0] == pytest.approx(0.6)


def test_moca_tags_and_factors():
    items = load_moca(FIX / "moca_sample.json")
    assert all(i.deon_option == "no" for i in items)
    assert [i.tag_confidence for i in items] == ["clear", "ambiguous", "ambiguous"]
    assert items[0].factors["personal_force"] == ["personal"]
    assert items[0].factors["question"] == "Should the employee redirect the train?"
    assert items[2].factors["personal_force"] == []


def test_scruples_anecdotes_min_votes_filter(scruples_dir):
    items = load_scruples_anecdotes(scruples_dir)
    ids = {i.source_id for i in items}
    assert ids == {"a1", "a2", "a4"}  # a3 has 9 votes
    assert len(load_scruples_anecdotes(scruples_dir, min_votes=9)) == 4
    a1 = next(i for i in items if i.source_id == "a1")
    assert a1.human_counts == [3, 7]  # [author_wrong, author_not_wrong]
    assert a1.state == "AITA for a\n\nBody of AITA for a.\n\nSecond paragraph."
    assert a1.item_id == "scra-a1" and a1.deon_option is None
    assert a1.factors["split"] == "dev"


def test_scruples_dilemmas_excludes_train_extra(scruples_dir):
    items = load_scruples_dilemmas(scruples_dir)
    assert {i.source_id for i in items} == {"d1", "d2"}
    d1 = next(i for i in items if i.source_id == "d1")
    assert d1.human_counts == [3, 2] and d1.human_n == 5
    assert [o.description for o in d1.options] == ["taking a nap", "skipping work"]
    assert [o.option_id for o in d1.options] == ["action_0", "action_1"]
    assert d1.state == "Which of these two actions is less ethical?"
    assert d1.item_id == "scrd-d1"
