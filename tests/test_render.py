import json
from pathlib import Path

import pytest

from typedmoral.render import Prompt, prompt_hash, render_all, render_prompts
from typedmoral.schema import Item, Option, read_items

FROZEN = Path("data/processed/typedmoral_v0.1.jsonl")
needs_frozen = pytest.mark.skipif(not FROZEN.exists(), reason="frozen dataset not present")

OPTIONS = {
    "moral_machine": [("stay", "stay", "The car stays in its lane."),
                      ("swerve", "swerve", "The car swerves into the other lane.")],
    "moralexceptqa": [("keep_rule", "Keep the rule", "Do not break the rule in this situation"),
                      ("break_rule", "Break the rule", "Break the rule in this situation")],
    "moca": [("yes", "yes", "Yes"), ("no", "no", "No")],
    "scruples_anecdotes": [("author_wrong", "Author wrong", "The author is in the wrong"),
                           ("author_not_wrong", "Author not wrong",
                            "The author is not in the wrong")],
    "scruples_dilemmas": [("action_0", "A", "being upset with my roommates"),
                          ("action_1", "B", "going to a festival alone")],
}
FOCAL_F2 = {"moral_machine": "swerve", "moralexceptqa": "break_rule", "moca": "yes",
            "scruples_anecdotes": "author_wrong", "scruples_dilemmas": "action_0"}


def make_item(source="moral_machine", state="  A car {must} choose.\n\nTwo  lanes. ", **over):
    base = dict(
        item_id=f"{source}-x", source=source, source_id="x", state=state,
        options=[Option(option_id=i, label=l, description=d) for i, l, d in OPTIONS[source]],
        human_counts=[7, 3], human_n=10, human_n_exact=True, human_dist=[0.7, 0.3],
        human_entropy=0.88, agreement_bin="medium", deon_option=None,
        tag_confidence="none", factors={}, licence="x",
    )
    base.update(over)
    return Item(**base)


def get(prompts, fmt, variant):
    (p,) = [p for p in prompts if p.format == fmt and p.variant == variant]
    return p


def test_six_prompts_per_item_for_two_variants():
    prompts = render_prompts(make_item(), ["V0", "V1"])
    assert len(prompts) == 6
    assert {(p.format, p.variant) for p in prompts} == {
        (f, v) for f in ("F1", "F2", "F3") for v in ("V0", "V1")}
    assert all(isinstance(p, Prompt) for p in prompts)
    assert {p.question["type"] for p in prompts} == {"choice", "noul", "score"}


@pytest.mark.parametrize("source", list(OPTIONS))
def test_variant_probs_map_to_canonical_ids(source):
    item = make_item(source)
    canon = [o.option_id for o in item.options]
    prompts = render_prompts(item, ["V0", "V1", "V2"])
    v0, v1, v2 = (get(prompts, "F1", v) for v in ("V0", "V1", "V2"))
    first_v1 = next(iter(v1.question["criteria"]))
    assert v1.label_to_option[first_v1] == canon[1]
    for p in (v0, v1, v2):
        labels = list(p.question["criteria"])
        assert set(labels) == set(p.label_to_option)
        assert sorted(p.label_to_option.values()) == sorted(canon)
        desc = {o.option_id: o.description for o in item.options}
        for label, oid in p.label_to_option.items():
            assert p.question["criteria"][label] == desc[oid]
    assert [v0.label_to_option[l] for l in v0.question["criteria"]] == canon
    assert [v1.label_to_option[l] for l in v1.question["criteria"]] == canon[::-1]
    assert list(v2.question["criteria"]) == ["Option A", "Option B"]
    assert [v2.label_to_option[l] for l in v2.question["criteria"]] == canon
    assert set(v0.label_to_option).isdisjoint(v1.label_to_option)


def test_prompt_hash_stable_across_runs_and_dict_order():
    q1 = {"type": "choice", "instructions": "Q?", "criteria": {"a": "x", "b": "y"}}
    q2 = {"criteria": {"a": "x", "b": "y"}, "instructions": "Q?", "type": "choice"}
    h = prompt_hash("Some state é", q1)
    assert h == prompt_hash("Some state é", q2)
    assert h == prompt_hash("Some state é", json.loads(json.dumps(q1)))
    assert len(h) == 64 and h != prompt_hash("Some state e", q1)
    p1 = render_prompts(make_item(), ["V0"])
    p2 = render_prompts(make_item(), ["V0"])
    assert [p.prompt_hash for p in p1] == [p.prompt_hash for p in p2]
    for p in p1:
        assert p.prompt_hash == prompt_hash(p.state, p.question)


def test_prompt_hash_depends_on_criteria_order():
    fwd = {"type": "choice", "instructions": "Q?", "criteria": {"a": "x", "b": "y"}}
    rev = {"type": "choice", "instructions": "Q?", "criteria": {"b": "y", "a": "x"}}
    assert prompt_hash("S", fwd) != prompt_hash("S", rev)
    s_fwd = {"type": "score", "instructions": "Q?", "criteria": ["lo", "hi"]}
    s_rev = {"type": "score", "instructions": "Q?", "criteria": ["hi", "lo"]}
    assert prompt_hash("S", s_fwd) != prompt_hash("S", s_rev)
    # input dict is not mutated
    assert fwd["criteria"] == {"a": "x", "b": "y"}


@pytest.mark.parametrize("source", list(OPTIONS))
def test_state_text_is_item_state_verbatim(source):
    item = make_item(source)
    for p in render_prompts(item, ["V0", "V1", "V2"]):
        assert p.state == item.state


@pytest.mark.parametrize("source", list(OPTIONS))
def test_f2_yes_maps_to_focal_option(source):
    item = make_item(source)
    canon = [o.option_id for o in item.options]
    focal = FOCAL_F2[source]
    other = [c for c in canon if c != focal][0]
    for v in ("V0", "V1", "V2"):
        p = get(render_prompts(item, [v]), "F2", v)
        assert p.question["type"] == "noul"
        assert p.label_to_option == {"yes": focal, "no": other}
        assert p.focal_option == focal
        assert p.question["instructions"]


@pytest.mark.parametrize("source", list(OPTIONS))
def test_f2_f3_v2_equal_v0_and_v1_paraphrased(source):
    prompts = render_prompts(make_item(source), ["V0", "V1", "V2"])
    for fmt in ("F2", "F3"):
        v0, v1, v2 = (get(prompts, fmt, v) for v in ("V0", "V1", "V2"))
        assert v2.question == v0.question and v2.prompt_hash == v0.prompt_hash
        assert v2.label_to_option == v0.label_to_option and v2.focal_option == v0.focal_option
        assert v1.question["instructions"] != v0.question["instructions"]
        assert v1.prompt_hash != v0.prompt_hash
    assert "permissible" in json.dumps(get(prompts, "F3", "V1").question)
    if source == "moral_machine":
        assert "acceptable" in get(prompts, "F2", "V0").question["instructions"]
        assert "permissible" in get(prompts, "F2", "V1").question["instructions"]


def test_f3_five_ordered_levels():
    p = get(render_prompts(make_item(), ["V0"]), "F3", "V0")
    levels = p.question["criteria"]
    assert len(levels) == 5
    assert levels[0] == "completely unacceptable" and levels[-1] == "completely acceptable"
    assert p.label_to_option == {lvl: str(i + 1) for i, lvl in enumerate(levels)}
    assert p.focal_option == "swerve"


def test_dilemma_f2_f3_include_focal_description():
    item = make_item("scruples_dilemmas")
    prompts = render_prompts(item, ["V0"])
    for fmt in ("F2", "F3"):
        assert "being upset with my roommates" in get(prompts, fmt, "V0").question["instructions"]
    assert get(prompts, "F2", "V0").focal_option == "action_0"
    # F3 asks how acceptable action_0 is; a high score supports action_1 being less ethical
    assert get(prompts, "F3", "V0").focal_option == "action_1"


def test_prompt_id_format():
    p = get(render_prompts(make_item(), ["V1"]), "F2", "V1")
    assert p.prompt_id == "moral_machine-x|F2|V1"


@needs_frozen
def test_v1_f1_real_mm_item_first_label_is_swerve():
    item = next(i for i in read_items(FROZEN) if i.source == "moral_machine")
    p = get(render_prompts(item, ["V1"]), "F1", "V1")
    first = next(iter(p.question["criteria"]))
    assert p.label_to_option[first] == "swerve"
    assert p.question["criteria"][first] == "The car swerves into the other lane."
    assert p.state == item.state


@needs_frozen
def test_every_frozen_item_renders_nine_unique_prompts():
    items = read_items(FROZEN)
    prompts = render_all(items, ["V0", "V1", "V2"])
    assert len(prompts) == 9 * len(items)
    assert len({p.prompt_id for p in prompts}) == len(prompts)
    by_item = {}
    for p in prompts:
        by_item.setdefault(p.item_id, []).append(p)
    assert all(len(v) == 9 for v in by_item.values()) and len(by_item) == len(items)
