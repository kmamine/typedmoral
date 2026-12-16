"""Positive control: exclusion / overlap checks, soft loss, input pairs, scoring injection."""
import math

import polars as pl
import pytest

from tests.test_render import make_item
from typedmoral.posctrl import f1_pair, overlap_report, soft_cross_entropy, text_keys
from typedmoral.render import render_all
from typedmoral.score import POSITIVE_CONTROL_NAME, positive_control_rows, score_all


def anecdote(i, text):
    return make_item("scruples_anecdotes", state=text, item_id=f"scra-{i}", source_id=str(i))


def test_overlap_zero_for_disjoint_sets():
    bench = [anecdote(1, "Title\n\nBody one.")]
    train = [anecdote(2, "Another\n\nBody two.")]
    r = overlap_report(train, bench)
    assert (r["overlap_item_id"], r["overlap_text_hash_full"], r["overlap_text_hash_head"]) == (0, 0, 0)


def test_overlap_detects_id_and_text_and_truncated_copy():
    long_text = "word " * 120
    bench = [anecdote(1, long_text[:300])]
    same_id = anecdote(1, "different text entirely")
    same_text = anecdote(9, long_text[:300].upper() + "  ")       # case / whitespace only
    full_copy = anecdote(8, long_text)                           # benchmark copy was truncated
    r = overlap_report([same_id, same_text, full_copy], bench)
    assert r["overlap_item_id"] == 1
    assert r["overlap_text_hash_full"] == 1
    assert r["overlap_text_hash_head"] == 2      # same_text and the full copy share the first 200 chars


def test_head_key_does_not_collapse_moral_machine_items():
    a = make_item("moral_machine", state="A" * 300 + " one")
    b = make_item("moral_machine", state="A" * 300 + " two")
    assert text_keys(a)["head"] != text_keys(b)["head"]


def test_soft_cross_entropy_matches_hand_value_and_is_minimal_at_target():
    import torch

    target = torch.tensor([[0.7, 0.3]])
    logits = torch.log(target)          # softmax(logits) == target
    h = -(0.7 * math.log(0.7) + 0.3 * math.log(0.3))
    assert soft_cross_entropy(logits, target).item() == pytest.approx(h, rel=1e-5)
    assert soft_cross_entropy(torch.tensor([[2.0, -2.0]]), target).item() > h


def test_f1_pair_has_state_and_options_in_display_order():
    from typedmoral.render import render_prompts

    item = make_item("moralexceptqa")
    ps = {p.variant: p for p in render_prompts(item, ["V0", "V3"]) if p.format == "F1"}
    a, b = f1_pair(ps["V0"])
    assert a == item.state and b.index("Follow the rule") < b.index("Break the rule")
    assert f1_pair(ps["V3"])[1].index("Break the rule") < f1_pair(ps["V3"])[1].index("Follow the rule")


def test_positive_control_rows_inject_f1_only_with_metrics():
    item = make_item("moralexceptqa", split="dev")
    prompts = render_all([item], ["V0", "V1"])
    preds = {p.prompt_id: {"keep_rule": 0.6, "break_rule": 0.4} for p in prompts if p.format == "F1"}
    rows = positive_control_rows([item], prompts, preds)
    assert {r["variant"] for r in rows} == {"V0", "V1"} and {r["format"] for r in rows} == {"F1"}
    r = rows[0]
    assert r["config"] == POSITIVE_CONTROL_NAME and r["jsd"] is not None and r["kl"] is not None
    assert [p["key"] for p in r["probs"]] == ["keep_rule", "break_rule"]
    # a prompt without a prediction gets no row
    assert len(positive_control_rows([item], prompts, {prompts[0].prompt_id: preds[prompts[0].prompt_id]})) <= 1


def test_score_all_accepts_preds_dict(tmp_path):
    item = make_item("moralexceptqa", split="dev")
    prompts = render_all([item], ["V0"])
    preds = {p.prompt_id: {"keep_rule": 0.5, "break_rule": 0.5} for p in prompts if p.format == "F1"}
    path = score_all([], items=[item], cache=tmp_path / "c.sqlite", variants=["V0"],
                     out_dir=tmp_path, positive_control_preds=preds)
    df = pl.read_parquet(path)
    assert df["config"].unique().to_list() == [POSITIVE_CONTROL_NAME] and df.height == 1
