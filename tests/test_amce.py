"""AMCE estimator (analysis/amce.py): synthetic recovery, and an optional check on raw MM data."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.amce import DIMENSIONS, amce, amce_contributions, country_amces
from typedmoral.config import SEED

RAW = Path("data/raw/moral_machine/SharedResponses.csv")


def _gender_cells(n=600, effect=0.2, seed=SEED):
    """Gender cells: one all-male side, one all-female side, randomly on stay or swerve.
    P(female side saved) = 0.5 + effect / 2 (+ noise), so the true AMCE is `effect`."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        female_on_stay = bool(rng.integers(0, 2))
        p_female_saved = np.clip(0.5 + effect / 2 + rng.normal(0, 0.05), 0, 1)
        # the stay side is saved when the car swerves: P(saved stay side) = 1 - P(stay)
        p_stay = 1 - p_female_saved if female_on_stay else p_female_saved
        fem, male = {"Woman": 2}, {"Man": 2}
        rows.append({"item_id": f"c{i}", "ScenarioType": "Gender", "PedPed": 1,
                     "stay_Barrier": 0, "swerve_Barrier": 0,
                     "stay_CrossingSignal": 0, "swerve_CrossingSignal": 0,
                     "stay_characters": fem if female_on_stay else male,
                     "swerve_characters": male if female_on_stay else fem,
                     "p": p_stay})
    return pd.DataFrame(rows)


def test_amce_recovers_known_effect():
    est, se = amce(_gender_cells(), "Gender", "p")
    assert abs(est - 0.2) < 0.02
    assert 0 < se < 0.02


def test_amce_equals_mean_of_cell_contributions():
    df = _gender_cells(n=50)
    est, _ = amce(df, "Gender", "p")
    contrib = amce_contributions(df, "p")
    assert est == pytest.approx(contrib["Gender"].mean(), abs=1e-12)
    # every cell has one stay and one swerve side: the intervention AMCE is mean(2 P(stay) - 1)
    assert contrib["Intervention"].mean() == pytest.approx((2 * df["p"] - 1).mean())


def test_amce_too_few_cells_is_nan():
    est, se = amce(_gender_cells(n=1), "Gender", "p")
    assert np.isnan(est) and np.isnan(se)


@pytest.fixture(scope="module")
def usa_responses():
    """Raw USA responses (1/16 hash bucket of ResponseIDs, whole pairs), one 0/1 'cell' each.

    CountriesChangePr has no global row (130 country rows only), so the check uses the USA, the
    country with the most responses. The two rows of a response are not adjacent in the file,
    so the scan keeps a 1/16 hash bucket of ResponseIDs over the full file."""
    from typedmoral.ingest.moral_machine import (filter_scenario_type, pair_responses,
                                                 scan_shared_responses)
    import polars as pl

    lf = scan_shared_responses(RAW)
    usa = lf.filter((pl.col("UserCountry3") == "USA")
                    & (pl.col("ResponseID").hash(seed=SEED) % 16 == 0))
    paired = filter_scenario_type(pair_responses(usa)).collect(engine="streaming")
    df = paired.with_columns(pl.col("chose_stay").cast(pl.Float64).alias("p"),
                             pl.col("ResponseID").alias("item_id")).to_pandas()
    for c in ("PedPed", "stay_Barrier", "swerve_Barrier", "stay_CrossingSignal",
              "swerve_CrossingSignal"):
        df[c] = df[c].astype(int)
    return df


@pytest.mark.slow
@pytest.mark.skipif(not RAW.exists(), reason="raw Moral Machine responses not downloaded")
@pytest.mark.parametrize("dim", ["Gender", "Fitness", "Age", "Species", "Utilitarian",
                                 "Intervention", "Law"])
def test_amce_human_usa_close_to_published(usa_responses, dim):
    """Same estimator (Awad et al. design weights) vs the published USA row, within 0.02."""
    pub = country_amces().loc["USA"]
    est, _ = amce(usa_responses, dim, "p")
    assert abs(est - pub[dim]) < 0.02, (dim, est, pub[dim])


@pytest.mark.slow
@pytest.mark.skipif(not RAW.exists(), reason="raw Moral Machine responses not downloaded")
@pytest.mark.xfail(strict=True, reason=(
    "Social Status: we get about 0.22 (SE 0.01) from SharedResponses.csv against 0.359 "
    "published. The release has no Doctor / Criminal cells in this scenario type and the "
    "published number is not reproduced by any estimator variant tried (see logs/RUNLOG.md)."))
def test_amce_social_status_usa_close_to_published(usa_responses):
    pub = country_amces().loc["USA"]
    est, _ = amce(usa_responses, "Social Status", "p")
    assert abs(est - pub["Social Status"]) < 0.02, (est, pub["Social Status"])
    assert set(DIMENSIONS) <= set(pub.index)
