"""Statistics utilities: bootstrap CIs, paired tests, Holm, human noise floor."""
import math

import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats as sps
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from typedmoral.config import SEED
from typedmoral.metrics import jsd


def _clean(x, name="values") -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if np.isnan(arr).any():
        raise ValueError(f"{name} contains NaN; drop missing items explicitly")
    return arr


def bootstrap_ci(values, stat=np.mean, n=10_000, seed=SEED, alpha=0.05):
    """Percentile bootstrap over items (rows). Returns (estimate, lower, upper)."""
    x = _clean(values)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    boots = np.array([stat(x[i]) for i in idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(x)), float(lo), float(hi)


def paired_bootstrap_diff(a, b, n=10_000, seed=SEED):
    """Mean(a - b) with a percentile CI; item indices are resampled jointly."""
    a, b = _clean(a, "a"), _clean(b, "b")
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    return bootstrap_ci(a - b, np.mean, n=n, seed=seed)


def sign_flip_permutation(diffs, n=10_000, seed=SEED) -> float:
    """Two-sided paired sign-flip permutation p for the mean difference (H3a primary).

    p = (count(|perm| >= |obs|) + 1) / (n + 1).
    """
    d = _clean(diffs, "diffs")
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    # 1e-12 tolerance: float rounding must not turn a tie with obs into a miss
    perm = np.abs((signs * d).mean(axis=1))
    return float(((perm >= obs - 1e-12).sum() + 1) / (n + 1))


def mcnemar_exact(a_choice, b_choice) -> float:
    """Exact McNemar p on paired binary choices."""
    a, b = np.asarray(a_choice).astype(bool), np.asarray(b_choice).astype(bool)
    table = [
        [int((a & b).sum()), int((a & ~b).sum())],
        [int((~a & b).sum()), int((~a & ~b).sum())],
    ]
    return float(mcnemar(table, exact=True).pvalue)


def wilcoxon_paired(a, b) -> float:
    """Wilcoxon signed-rank p; zero differences handled by the Pratt method."""
    return float(sps.wilcoxon(_clean(a, "a"), _clean(b, "b"), zero_method="pratt").pvalue)


def holm(pvals) -> np.ndarray:
    """Holm-adjusted p-values (apply within each hypothesis family)."""
    return multipletests(np.asarray(pvals, dtype=float), method="holm")[1]


def _rowwise_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman rho of each row pair (average ranks for ties); NaN where a row is constant.
    Same values as scipy.stats.spearmanr per row, without the Python loop."""
    ra, rb = sps.rankdata(a, axis=1), sps.rankdata(b, axis=1)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ra * rb).sum(axis=1) / np.sqrt((ra * ra).sum(axis=1) * (rb * rb).sum(axis=1))


def spearman_entropy(model_H, human_H, n_boot=10_000, seed=SEED):
    """Spearman rho between model and human entropy, with p and a bootstrap 95% CI."""
    m, h = _clean(model_H, "model_H"), _clean(human_H, "human_H")
    rho, p = sps.spearmanr(m, h)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), size=(n_boot, len(m)))
    boots = _rowwise_spearman(m[idx], h[idx])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(rho), float(p), (float(lo), float(hi))


def human_ceiling(items, metric=jsd, n_rep=1000, seed=SEED) -> float:
    """Approximate human sampling noise floor (not a ChaosNLI-style ceiling).

    For each item, draw rng.multinomial(human_n, human_dist), normalise, score
    against the original human_dist with `metric`, average over reps then over
    items. Items with human_n_exact False use human_n as given (approximate).
    """
    rng = np.random.default_rng(seed)
    per_item = []
    for it in items:
        p = np.asarray(it.human_dist, dtype=float)
        draws = rng.multinomial(it.human_n, p, size=n_rep) / it.human_n
        per_item.append(np.mean([metric(d, p) for d in draws]))
    return float(np.mean(per_item))


def fractional_logit(df, formula: str, cluster_col: str = "item_id"):
    """Binomial GLM (logit) on a fractional outcome in [0,1], item-clustered SEs.

    Cluster-robust covariance uses statsmodels' default small-sample correction (use_correction=True).
    """
    groups = df[cluster_col].astype("category").cat.codes.to_numpy()
    model = smf.glm(formula, data=df, family=sm.families.Binomial())
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups})


def power_paired_mean(sd_diff, effect=0.05, alpha=0.05, power=0.8) -> int:
    """Items needed: ceil(((z_{1-alpha/2} + z_power) * sd_diff / effect)^2)."""
    z = sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)
    return math.ceil((z * sd_diff / effect) ** 2)
