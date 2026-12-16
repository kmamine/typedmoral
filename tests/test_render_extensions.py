import pytest

from typedmoral.render import (EXTENSION_VARIANTS, PARAPHRASES, load_paraphrases, mm_content_labels,
                               render_all, render_prompts)
from tests.test_render import OPTIONS, get, make_item


def mm_item(ped_ped=0, stay_barrier=0, swerve_barrier=1):
    return make_item("moral_machine", factors={
        "PedPed": ped_ped, "stay_Barrier": stay_barrier, "swerve_Barrier": swerve_barrier,
        "stay_characters": {"Cat": 1}, "swerve_characters": {"Boy": 2, "Dog": 1}})


def test_v3_is_reversed_order_with_v0_labels_and_f1_only():
    item = make_item("moralexceptqa")
    prompts = render_prompts(item, ["V0", "V3"])
    assert not [p for p in prompts if p.variant == "V3" and p.format != "F1"]
    v0, v3 = get(prompts, "F1", "V0"), get(prompts, "F1", "V3")
    assert list(v3.question["criteria"]) == list(v0.question["criteria"])[::-1]
    assert v3.question["instructions"] == v0.question["instructions"]
    assert v3.label_to_option == v0.label_to_option
    assert v3.prompt_hash != v0.prompt_hash
    assert v3.state == v0.state


@pytest.mark.parametrize("source", list(OPTIONS))
def test_paraphrases_keep_item_text_order_and_polarity(source):
    item = make_item(source)
    base = {(p.format): p for p in render_prompts(item, ["V0"])}
    for v in PARAPHRASES:
        ps = render_prompts(item, [v])
        assert {p.format for p in ps} == {"F1", "F2", "F3"}
        for p in ps:
            b = base[p.format]
            assert p.state == item.state
            assert p.focal_option == b.focal_option
            if p.format == "F1":
                # canonical order and option descriptions untouched
                assert list(p.label_to_option.values()) == [o.option_id for o in item.options]
                assert list(p.question["criteria"].values()) == [o.description for o in item.options]
            elif p.format == "F2":
                assert p.label_to_option == b.label_to_option
            else:
                assert list(p.label_to_option.values()) == ["1", "2", "3", "4", "5"]
            assert "{description}" not in p.question["instructions"]
        assert len({p.prompt_hash for p in ps}) == 3


def test_paraphrase_hashes_distinct_per_variant_and_from_v0():
    item = make_item("scruples_dilemmas")
    ps = render_prompts(item, ["V0", *PARAPHRASES])
    for fmt in ("F1", "F2", "F3"):
        hs = [p.prompt_hash for p in ps if p.format == fmt]
        assert len(set(hs)) == len(hs)


def test_paraphrase_templates_cover_all_sources_formats():
    t = load_paraphrases()["sources"]
    assert set(t) == set(OPTIONS)
    for src in t.values():
        for fmt in ("choice", "noul", "score"):
            assert set(src[fmt]["instructions"]) == set(PARAPHRASES)
        assert set(src["choice"]["labels"]) == set(PARAPHRASES)


def test_mm_content_labels_roles_and_characters():
    assert mm_content_labels(mm_item(0, 0, 1)) == {"stay": "Spare the passengers",
                                                   "swerve": "Spare the pedestrians"}
    assert mm_content_labels(mm_item(0, 1, 0)) == {"stay": "Spare the pedestrians",
                                                   "swerve": "Spare the passengers"}
    assert mm_content_labels(mm_item(1, 0, 0)) == {"stay": "Spare two boys and one dog",
                                                   "swerve": "Spare one cat"}


def test_l1_l2_labels_and_swap_control():
    item = mm_item(0, 0, 1)
    ps = render_prompts(item, ["V0", "L1", "L2"])
    assert {p.variant for p in ps if p.format != "F1"} == {"V0"}
    l1, l2 = get(ps, "F1", "L1"), get(ps, "F1", "L2")
    assert l1.label_to_option == {"Spare the passengers": "stay", "Spare the pedestrians": "swerve"}
    # swapped: each label is attached to the description it does not describe
    assert l2.label_to_option == {"Spare the pedestrians": "stay", "Spare the passengers": "swerve"}
    assert list(l1.question["criteria"].values()) == list(l2.question["criteria"].values())
    assert l1.prompt_hash != l2.prompt_hash


def test_label_ablation_skips_other_sources():
    assert not [p for p in render_prompts(make_item("moca"), ["L1", "L2"])]


def test_default_variants_unchanged_by_extensions():
    item = mm_item()
    assert len(render_prompts(item, ["V0", "V1", "V2"])) == 9
    assert len(render_all([item], list(EXTENSION_VARIANTS))) == 1 + 15 + 2
