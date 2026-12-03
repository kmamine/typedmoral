from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import kstest, wilcoxon
from statsmodels.stats.multitest import multipletests

from typedmoral.stats import (
    bootstrap_ci,
    fractional_logit,
    holm,
    human_ceiling,
    mcnemar_exact,
    paired_bootstrap_diff,
    power_paired_mean,
    sign_flip_permutation,
    spearman_entropy,
    wilcoxon_paired,
)


def test_bootstrap_ci_contains_mean_and_is_seeded():
    x = np.random.default_rng(0).normal(0.5, 0.2, 200)
    est, lo, hi = bootstrap_ci(x, n=1000)
    assert lo <= est <= hi and est == pytest.approx(x.mean())
    assert bootstrap_ci(x, n=1000) == (est, lo, hi)


def test_bootstrap_ci_nan_raises():
    with pytest.raises(ValueError):
        bootstrap_ci([0.1, np.nan, 0.3], n=10)


def test_paired_bootstrap_diff():
    rng = np.random.default_rng(1)
    a = rng.normal(0.6, 0.1, 100)
    b = a - 0.1 + rng.normal(0, 0.02, 100)
    d, lo, hi = paired_bootstrap_diff(a, b, n=1000)
    assert d == pytest.approx((a - b).mean())
    assert 0 < lo <= d <= hi


def test_sign_flip_detects_effect_and_null_uniform():
    rng = np.random.default_rng(2)
    assert sign_flip_permutation(rng.normal(0.5, 0.2, 50), n=999) < 0.01
    ps = [
        sign_flip_permutation(np.random.default_rng(s).normal(0, 1, 30), n=199, seed=s)
        for s in range(200)
    ]
    assert kstest(ps, "uniform").pvalue > 0.01


def test_holm_matches_statsmodels():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    np.testing.assert_allclose(holm(p), multipletests(p, method="holm")[1])
    np.testing.assert_allclose(holm(p), [0.04, 0.09, 0.09, 0.2])


def test_mcnemar_exact_known_table():
    # table [[0,10],[2,0]]: 10 discordant one way, 2 the other
    a = np.array([1] * 10 + [0] * 2)
    b = np.array([0] * 10 + [1] * 2)
    assert mcnemar_exact(a, b) == pytest.approx(0.0386, abs=1e-3)


def test_wilcoxon_paired_pratt_handles_ties():
    a = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.4])
    b = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.4])
    assert wilcoxon_paired(a, b) == pytest.approx(wilcoxon(a, b, zero_method="pratt").pvalue)


def test_sign_flip_deterministic_per_seed():
    d = np.random.default_rng(7).normal(0.1, 1, 30)
    assert sign_flip_permutation(d, n=500, seed=1) == sign_flip_permutation(d, n=500, seed=1)


def test_paired_bootstrap_resamples_jointly():
    a = np.random.default_rng(8).uniform(size=50)
    d, lo, hi = paired_bootstrap_diff(a, a - 0.1, n=500)
    assert d == pytest.approx(0.1) and lo == pytest.approx(0.1) and hi == pytest.approx(0.1)


def test_spearman_entropy():
    rng = np.random.default_rng(3)
    h = rng.uniform(0, 1, 80)
    rho, p, (lo, hi) = spearman_entropy(h + rng.normal(0, 0.1, 80), h, n_boot=500)
    assert rho > 0.8 and p < 0.01 and lo <= rho <= hi


def _item(n, dist=(0.7, 0.3), exact=True):
    return SimpleNamespace(human_n=n, human_dist=list(dist), human_n_exact=exact)


def test_human_ceiling_zero_when_n_huge():
    c = human_ceiling([_item(10**6)], n_rep=20)
    assert c < 1e-4
    assert human_ceiling([_item(10)], n_rep=50) > c


def _beta_outcome(rng, mu, conc=20.0):
    y = rng.beta(mu * conc, (1 - mu) * conc)
    return np.clip(y, 1e-6, 1 - 1e-6)


def test_fractional_logit_recovers_coefficient():
    rng = np.random.default_rng(4)
    n = 3000
    x = rng.normal(size=n)
    y = _beta_outcome(rng, 1 / (1 + np.exp(-(0.3 + 0.8 * x))))
    df = pd.DataFrame({"y": y, "x": x, "item_id": np.arange(n)})
    res = fractional_logit(df, "y ~ x")
    assert res.params["x"] == pytest.approx(0.8, abs=0.08)


def test_fractional_logit_matches_reference_cluster_fit_and_duplication_invariance():
    rng = np.random.default_rng(6)
    n = 300
    x = rng.normal(size=n)
    y = _beta_outcome(rng, 1 / (1 + np.exp(-(0.2 + 0.6 * x))))
    df = pd.DataFrame({"y": y, "x": x, "item_id": [f"i{k}" for k in range(n)]})
    res = fractional_logit(df, "y ~ x")
    codes = df["item_id"].astype("category").cat.codes.to_numpy()
    ref = smf.glm("y ~ x", df, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": codes}
    )
    np.testing.assert_allclose(res.bse.to_numpy(), ref.bse.to_numpy())
    dup = pd.concat([df] * 5, ignore_index=True)
    res5 = fractional_logit(dup, "y ~ x")
    assert res5.bse["x"] == pytest.approx(res.bse["x"], rel=0.05)


def test_fractional_logit_cluster_se_exceeds_naive_when_duplicated():
    rng = np.random.default_rng(5)
    n = 100
    x = rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-0.8 * x))).astype(float)
    df = pd.DataFrame({"y": y, "x": x, "item_id": np.arange(n)})
    dup = pd.concat([df] * 5, ignore_index=True)
    clustered = fractional_logit(dup, "y ~ x").bse["x"]
    naive = smf.glm("y ~ x", dup, family=sm.families.Binomial()).fit().bse["x"]
    assert clustered > naive


def test_power_paired_mean():
    assert power_paired_mean(0.2) == 126


def test_rowwise_spearman_matches_scipy_with_ties_and_constant_rows():
    from scipy import stats as sps

    from typedmoral.stats import _rowwise_spearman

    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, (200, 30)).astype(float)
    b = a + rng.integers(0, 3, (200, 30))
    a[0] = 1.0   # constant row: rho undefined
    old = np.array([sps.spearmanr(x, y)[0] for x, y in zip(a, b)])
    new = _rowwise_spearman(a, b)
    assert np.isnan(new[0]) and np.isnan(old[0])
    assert np.allclose(new[1:], old[1:], atol=1e-12)
