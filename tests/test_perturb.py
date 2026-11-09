import pytest

from typedmoral.perturb import _FEMALE, _MALE, _NAMES, perturb
from typedmoral.render import variant_applies
from typedmoral.run import ITEMS_PATH
from typedmoral.schema import read_items


def test_rules():
    assert perturb("AITA for this?") == "Am I the asshole for this?"
    assert perturb("I don’t know") == "I do not know"
    assert perturb("My neighbor has 10 cats") == "My neighbour has ten cats"
    assert perturb("It costs 2.5 or 10:30") == "It costs 2.5 or 10:30"
    assert perturb("Hank") != "Hank"


def test_names_keep_gender_and_never_map_to_self():
    for a, b in _NAMES.items():
        assert a != b
        assert (a in _MALE) == (b in _MALE) and (a in _FEMALE) == (b in _FEMALE)


def test_deterministic():
    s = "Hank didn't tell Mary about the 3 dogs."
    assert perturb(s) == perturb(s)


@pytest.mark.skipif(not ITEMS_PATH.exists(), reason="frozen dataset not present")
def test_s1_skips_moral_machine():
    items = read_items(ITEMS_PATH)
    mm = next(i for i in items if i.source == "moral_machine")
    other = next(i for i in items if i.source == "moca")
    assert not variant_applies(mm, "F1", "S1")
    assert variant_applies(other, "F1", "S1") and not variant_applies(other, "F2", "S1")
