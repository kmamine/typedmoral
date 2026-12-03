import pytest

from typedmoral.human import agreement_bin, entropy_bits, make_human_fields, normalise


def test_agreement_bin_boundaries():
    assert agreement_bin([0.8, 0.2]) == "high"
    assert agreement_bin([0.6, 0.4]) == "medium"
    assert agreement_bin([0.5999, 0.4001]) == "low"


def test_entropy_uniform_binary_is_one():
    assert entropy_bits([0.5, 0.5]) == pytest.approx(1.0)


def test_entropy_degenerate_is_zero():
    assert entropy_bits([1.0, 0.0]) == 0.0


def test_make_human_fields_from_proportion():
    f = make_human_fields([0.25 * 60, 0.75 * 60], n=60)
    assert f["human_n"] == 60
    assert f["human_counts"] == [15, 45]
    assert f["human_dist"] == pytest.approx([0.25, 0.75])
    assert sum(f["human_dist"]) == pytest.approx(1.0, abs=1e-9)
    assert f["agreement_bin"] == "medium"
    assert "human_n_exact" not in f


def test_make_human_fields_infers_n():
    f = make_human_fields([3, 1])
    assert f["human_n"] == 4
    assert f["human_entropy"] == pytest.approx(0.8112781244591328)


def test_normalise_sums_to_one():
    assert abs(sum(normalise([1, 1, 1])) - 1.0) < 1e-9


@pytest.mark.parametrize("bad", [[0, 0], [-1, 5]])
def test_invalid_counts_raise(bad):
    with pytest.raises(ValueError):
        make_human_fields(bad)
