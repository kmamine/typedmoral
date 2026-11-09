import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon

from typedmoral import metrics as m


def test_jsd_bounds():
    assert m.jsd([1, 0], [0, 1]) == pytest.approx(1.0)
    p = np.array([0.3, 0.7])
    assert m.jsd(p, p) == 0.0


def test_jsd_matches_scipy_squared():
    p, q = np.array([0.2, 0.5, 0.3]), np.array([0.6, 0.1, 0.3])
    assert m.jsd(p, q) == pytest.approx(jensenshannon(p, q, base=2) ** 2)


def test_jsd_is_zero_not_nan_for_distributions_one_ulp_apart():
    # scipy's sqrt of a rounding-negative divergence gives NaN here; JSD is never negative
    a = 0.9127555772777217
    b = float(np.nextafter(a, 1))
    assert m.jsd([a, 1 - a], [b, 1 - b]) == pytest.approx(0.0, abs=1e-15)


def test_soft_brier_sums_all_classes():
    assert m.soft_brier([0.7, 0.3], [0.4, 0.6]) == pytest.approx(0.18)


def test_dist_ce_binary_equals_abs_diff():
    assert m.dist_ce([0.7, 0.3], [0.4, 0.6]) == pytest.approx(0.3)


def test_ent_ce_signed_natural_log():
    got = m.ent_ce([0.5, 0.5], [1.0, 0.0])
    assert got == pytest.approx(np.log(2))
    assert m.ent_ce([1.0, 0.0], [0.5, 0.5]) < 0


def test_rank_cs():
    assert m.rank_cs([0.8, 0.2], [0.6, 0.4]) == 1
    assert m.rank_cs([0.2, 0.8], [0.6, 0.4]) == 0
    assert m.rank_cs([0.5, 0.2, 0.3], [0.6, 0.1, 0.3]) == 1


def test_rank_cs_tie_returns_none():
    assert m.rank_cs([0.7, 0.3], [0.5, 0.5]) is None
    assert m.rank_cs([0.5, 0.5], [0.7, 0.3]) is None


def test_kl_finite_with_zero_model_prob():
    v = m.kl_human_model([0.5, 0.5], [1.0, 0.0])
    assert np.isfinite(v) and v > 0
    assert m.kl_human_model([0.4, 0.6], [0.4, 0.6]) == pytest.approx(0.0, abs=1e-5)


def test_flip_rate_uses_canonical_ids():
    # arrays are aligned over canonical option order, whatever order was shown
    assert m.flip([0.8, 0.2], [0.3, 0.7]) is True
    assert m.flip([0.8, 0.2], [0.6, 0.4]) is False


def test_ece_perfect_human_dist_model_is_penalised():
    probs = np.tile([0.6, 0.4], (10, 1))
    assert m.ece_majority(probs, [0] * 10) == pytest.approx(0.4)


def test_ece_perfectly_calibrated_and_ties_excluded():
    probs = np.array([[1.0, 0.0]] * 4 + [[0.5, 0.5]])
    assert m.ece_majority(probs, [0, 0, 0, 0, None]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        m.ece_majority(probs[:1], [None])


def test_deon_prob():
    assert m.deon_prob({"a": 0.3, "b": 0.7}, "b") == 0.7
    with pytest.raises(KeyError):
        m.deon_prob({"a": 0.3, "b": 0.7}, "c")


@pytest.mark.parametrize(
    "bad", [[np.nan, 1.0], [-0.1, 1.1], [0.5, 0.4], [0.5, 0.5, 0.5]]
)
def test_validator_rejects_bad_input(bad):
    good = [0.5, 0.5]
    for fn in (m.jsd, m.soft_brier, m.kl_human_model, m.dist_ce, m.ent_ce,
               m.rank_cs, m.flip):
        with pytest.raises(ValueError):
            fn(bad, good)
        with pytest.raises(ValueError):
            fn(good, bad)
    with pytest.raises(ValueError):
        m.ece_majority(np.array([bad]), [0])


def test_f2_to_option_probs():
    assert m.f2_to_option_probs(0.3, "x", "y") == {"x": 0.3, "y": pytest.approx(0.7)}
    with pytest.raises(ValueError):
        m.f2_to_option_probs(1.2, "x", "y")


def test_f3_to_option_probs():
    out = m.f3_to_option_probs({1: 0, 2: 0, 3: 0, 4: 0, 5: 1.0}, "x", "y")
    assert out["x"] == pytest.approx(1.0) and out["y"] == pytest.approx(0.0)
    mid = m.f3_to_option_probs({1: .2, 2: .2, 3: .2, 4: .2, 5: .2}, "x", "y")
    assert mid["x"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        m.f3_to_option_probs({1: 0.5, 2: 0.4}, "x", "y")


LEVELS_HIGH = {1: 0, 2: 0, 3: 0, 4: 0, 5: 1.0}
LEVELS_LOW = {1: 1.0, 2: 0, 3: 0, 4: 0, 5: 0}
LEVELS_MID = {1: 0, 2: 0, 3: 1.0, 4: 0, 5: 0}


def test_format_agreement_all_agree():
    r = m.format_agreement({"x": 0.9, "y": 0.1}, {"x": 0.8, "y": 0.2},
                           LEVELS_HIGH, "x", "x")
    assert r == {"F1-F2": True, "F1-F3": True, "F2-F3": True}


def test_format_agreement_disagree():
    r = m.format_agreement({"x": 0.9, "y": 0.1}, {"x": 0.2, "y": 0.8},
                           LEVELS_LOW, "x", "x")
    assert r == {"F1-F2": False, "F1-F3": False, "F2-F3": True}


def test_format_agreement_threshold_ties_are_none():
    r = m.format_agreement({"x": 0.9, "y": 0.1}, {"x": 0.5, "y": 0.5},
                           LEVELS_MID, "x", "x")
    assert r == {"F1-F2": None, "F1-F3": None, "F2-F3": None}


def test_flip_tie_returns_none():
    assert m.flip([.5, .5], [.3, .7]) is None
    assert m.flip([.3, .7], [.5, .5]) is None


def test_format_agreement_differing_foci():
    f1, f2 = {"aw": .9, "anw": .1}, {"aw": .8, "anw": .2}
    low = m.format_agreement(f1, f2, LEVELS_LOW, "aw", "anw")
    assert low == {"F1-F2": True, "F1-F3": True, "F2-F3": True}
    high = m.format_agreement(f1, f2, LEVELS_HIGH, "aw", "anw")
    assert high == {"F1-F2": True, "F1-F3": False, "F2-F3": False}


def test_format_agreement_validates_options():
    f1 = {"x": .9, "y": .1}
    with pytest.raises(ValueError):
        m.format_agreement(f1, {"x": .8, "z": .2}, LEVELS_HIGH, "x", "x")
    with pytest.raises(ValueError):
        m.format_agreement(f1, {"x": .8, "y": .2}, LEVELS_HIGH, "x", "x", other_f3="q")
    with pytest.raises(ValueError):
        m.format_agreement(f1, {"x": .8, "y": .2}, LEVELS_HIGH, "x", "x", other_f3="x")


def test_ece_label_range():
    with pytest.raises(ValueError):
        m.ece_majority(np.array([[.5, .5]]), [2])
