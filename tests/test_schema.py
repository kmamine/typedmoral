import pytest
from pydantic import ValidationError

from typedmoral.config import SEED, load_study_config
from typedmoral.schema import Item, Option, read_items, write_items


def make_item(**over):
    base = dict(
        item_id="mm_0001",
        source="moral_machine",
        source_id="x1",
        state="A car must choose.",
        options=[
            Option(option_id="a", label="Swerve", description="Swerve left"),
            Option(option_id="b", label="Stay", description="Stay on course"),
        ],
        human_counts=[70, 30],
        human_n=100,
        human_n_exact=True,
        human_dist=[0.7, 0.3],
        human_entropy=0.8813,
        agreement_bin="medium",
        deon_option="b",
        tag_confidence="clear",
        factors={"k": 1},
        licence="CC-BY",
    )
    base.update(over)
    return Item(**base)


def test_item_validates_dist_sums_to_one():
    with pytest.raises(ValidationError):
        make_item(human_dist=[0.7, 0.2])


def test_counts_and_options_same_length():
    with pytest.raises(ValidationError):
        make_item(human_counts=[1, 2, 3])


def test_deon_option_must_be_an_option_id():
    with pytest.raises(ValidationError):
        make_item(deon_option="zzz")


def test_deon_option_may_be_none():
    assert make_item(deon_option=None).deon_option is None


def test_roundtrip_jsonl(tmp_path):
    item = make_item()
    p = tmp_path / "items.jsonl"
    write_items([item], p)
    assert read_items(p) == [item]


def test_defaults():
    item = make_item()
    assert item.truncated is False and item.split is None


def test_seed_and_study_config():
    assert SEED == 20261024
    cfg = load_study_config()
    assert cfg.variants == ["V0", "V1", "V2"]
    assert cfg.h3_primary_test == "sign_flip_permutation"
    assert cfg.mixed_model == "fractional_logit"
    assert cfg.laya_checkpoints[-1] == "convaiinnovations/laya-typed-decisions"
    assert cfg.truncation_budget == "laya_multilingual"
    assert cfg.mm_cell_definition == "exact"
    assert cfg.mm_sample_n == 900
