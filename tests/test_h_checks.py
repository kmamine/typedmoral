import numpy as np

from analysis import h_checks as H
from analysis.f_controls import jsd_rows


def test_fit_Tb_recovers_a_planted_first_position_bias():
    rng = np.random.default_rng(0)
    n = 400
    h0 = rng.uniform(0.2, 0.8, n)
    Hd = np.column_stack([h0, 1 - h0])
    first = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    # a model that knows the human split but adds +0.8 to the log-odds of whichever option is first
    logit = np.log(h0 / (1 - h0)) + np.where(first == 0, 0.8, -0.8)
    p0 = 1 / (1 + np.exp(-logit))
    P = np.column_stack([p0, 1 - p0])
    T, b = H.fit_Tb(P, Hd, first)
    assert abs(T - 1.0) < 0.1 and abs(b + 0.8) < 0.1
    assert jsd_rows(H.apply_Tb(P, T, b, first), Hd).mean() < 1e-4


def test_apply_Tb_without_bias_is_temperature_scaling():
    P = np.array([[0.9, 0.1], [0.3, 0.7]])
    from analysis.f_controls import apply_T
    assert np.allclose(H.apply_Tb(P, 2.0, 0.0, np.array([0, 1])), apply_T(P, 2.0))


def test_partial_spearman_is_zero_when_the_model_only_follows_the_predictor():
    rng = np.random.default_rng(1)
    z = rng.normal(size=500)
    human = z + rng.normal(scale=0.5, size=500)
    model_only_z = 2 * z
    model_extra = z + 0.8 * (human - z)
    assert abs(H._partial_spearman(model_only_z, human, z)) < 0.1
    assert H._partial_spearman(model_extra, human, z) > 0.5
