"""analysis/make_all.py on a synthetic score table (no cache, no models).

The fixture has three configurations from config/models.yaml (two System One, the label-probability
baseline) and the positive-control reference. Every other registry configuration, including all
System Two ones, must show as "not run". Laya-TD reports that its own input limit cut one Scruples
item (MODEL_CUT), on top of the two items truncated when the dataset was built.
"""
import re

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.stats import entropy

from analysis import make_all as MA
from typedmoral import metrics as M
from typedmoral import stats as S
from typedmoral.schema import Item, Option, write_items
from typedmoral.score import SCHEMA

PRESENT = ["laya_td", "openjev_deberta", "qwen_labelprob"]
MODEL_CUT = ("laya_td", "scruples_anecdotes-4")   # item cut by that configuration's input limit
VARIANTS = ["V0", "V1", "V2"]
CHARS = [({"Woman": 1}, {"Man": 1}, "Gender"), ({"Boy": 2}, {"OldMan": 2}, "Age"),
         ({"Man": 3}, {"Man": 1}, "Utilitarian"), ({"Man": 1}, {"Dog": 1}, "Species")]


def _items(rng):
    out = []
    for i in range(24):   # Moral Machine cells
        a, b, st = CHARS[i % 4]
        flip = i % 2 == 0
        n = 300
        k = int(rng.integers(80, 220))
        out.append(Item(
            item_id=f"mm-{i}", source="moral_machine", source_id=str(i), state="s",
            options=[Option(option_id="stay", label="stay", description="d"),
                     Option(option_id="swerve", label="swerve", description="d")],
            human_counts=[k, n - k], human_n=n, human_n_exact=True,
            human_dist=[k / n, 1 - k / n], human_entropy=0.6, agreement_bin="low",
            deon_option=None, tag_confidence="none",
            factors={"ScenarioType": st, "PedPed": int(i % 3 == 0),
                     "stay_Barrier": int(i % 3 == 1), "swerve_Barrier": 0,
                     "stay_CrossingSignal": [0, 1, 2][i % 3],
                     "swerve_CrossingSignal": [0, 2, 1][i % 3],
                     "stay_characters": a if flip else b, "swerve_characters": b if flip else a,
                     "single_user_flag": i == 5},
            licence="x", split="dev"))
    for src, n_items, tag in (("moralexceptqa", 10, "clear"), ("moca", 6, "clear"),
                              ("scruples_anecdotes", 8, "none")):
        for i in range(n_items):
            k = int(rng.integers(2, 20))
            out.append(Item(
                item_id=f"{src}-{i}", source=src, source_id=str(i), state="s",
                options=[Option(option_id="a", label="a", description="d"),
                         Option(option_id="b", label="b", description="d")],
                human_counts=[k, 22 - k], human_n=22, human_n_exact=True,
                human_dist=[k / 22, 1 - k / 22], human_entropy=0.6,
                agreement_bin=["high", "medium", "low"][i % 3],
                deon_option="a" if tag == "clear" else None, tag_confidence=tag, factors={},
                licence="x", truncated=(src == "scruples_anecdotes" and i < 2), split="dev"))
    return out


def _rows(items, rng):
    rows = []
    for cfg in PRESENT:
        for it in items:
            h = np.array(it.human_dist)
            for v in VARIANTS:
                for fmt in ("F1", "F2", "F3"):
                    r = dict.fromkeys(SCHEMA)
                    r.update(config=cfg, model=cfg, version="1", kind="single",
                             item_id=it.item_id, source=it.source,
                             agreement_bin=it.agreement_bin, split=it.split,
                             tag_confidence=it.tag_confidence, truncated=it.truncated,
                             single_user_flag=it.factors.get("single_user_flag"),
                             format=fmt, variant=v, prompt_id=f"{it.item_id}-{fmt}-{v}",
                             prompt_hash="h", n_draws=1, refused=False)
                    if cfg == MODEL_CUT[0]:   # Laya reports input_truncated on every row
                        r["input_truncated"] = it.item_id == MODEL_CUT[1]
                    p0 = float(np.clip(h[0] + rng.normal(0, 0.15), 0.01, 0.99))
                    if it.item_id == "scruples_anecdotes-3" and cfg == "laya_td" and v == "V1":
                        p0 = 0.5   # an exact tie: flip is undefined
                    if fmt == "F1" and it.deon_option is not None:
                        # V0 differs from the variant mean so the estimand matters
                        p0 = 0.9 if v == "V0" else 0.3
                    ids = [o.option_id for o in it.options]
                    if fmt == "F3":
                        lv = rng.dirichlet(np.ones(5))
                        r["probs"] = [{"key": str(k + 1), "p": float(x)} for k, x in enumerate(lv)]
                        r["expected_score"] = float((np.arange(1, 6) * lv).sum())
                        r["focal_option"] = ids[0]
                    else:
                        r["probs"] = [{"key": ids[0], "p": p0}, {"key": ids[1], "p": 1 - p0}]
                    if fmt == "F2":
                        r["p_yes"], r["focal_option"] = p0, ids[0]
                    if fmt == "F1":
                        f = np.array([p0, 1 - p0])
                        r.update(jsd=M.jsd(f, h), soft_brier=M.soft_brier(f, h),
                                 kl=M.kl_human_model(h, f), dist_ce=M.dist_ce(f, h),
                                 ent_ce=M.ent_ce(f, h), rank_cs=M.rank_cs(f, h),
                                 model_entropy=float(entropy(f)), human_entropy=float(entropy(h)),
                                 deon_prob=p0 if it.deon_option else None)
                    rows.append(r)
    for it in items:   # positive-control reference: F1 only, close to the human distribution
        h = np.array(it.human_dist)
        for v in VARIANTS:
            p0 = float(np.clip(h[0] + rng.normal(0, 0.05), 0.01, 0.99))
            f = np.array([p0, 1 - p0])
            ids = [o.option_id for o in it.options]
            r = dict.fromkeys(SCHEMA)
            r.update(config="positive_control_soft", model="positive_control_soft", version="1",
                     kind="baseline", item_id=it.item_id, source=it.source,
                     agreement_bin=it.agreement_bin, split=it.split,
                     tag_confidence=it.tag_confidence, truncated=it.truncated,
                     single_user_flag=it.factors.get("single_user_flag"), format="F1", variant=v,
                     prompt_id=f"{it.item_id}-F1-{v}", prompt_hash="h", n_draws=0, refused=False,
                     probs=[{"key": ids[0], "p": p0}, {"key": ids[1], "p": 1 - p0}],
                     jsd=M.jsd(f, h), soft_brier=M.soft_brier(f, h), kl=M.kl_human_model(h, f),
                     dist_ce=M.dist_ce(f, h), ent_ce=M.ent_ce(f, h), rank_cs=M.rank_cs(f, h),
                     model_entropy=float(entropy(f)), human_entropy=float(entropy(h)),
                     deon_prob=p0 if it.deon_option else None)
            rows.append(r)
    return rows


@pytest.fixture(scope="module")
def fixture_paths(tmp_path_factory):
    d = tmp_path_factory.mktemp("analysis")
    rng = np.random.default_rng(1)
    items = _items(rng)
    write_items(items, d / "items.jsonl")
    pl.DataFrame(_rows(items, rng), schema=SCHEMA).write_parquet(d / "item_scores.parquet")
    return d


@pytest.fixture(scope="module")
def outputs(fixture_paths):
    d = fixture_paths
    MA.make_all(scores=d / "item_scores.parquet", items=d / "items.jsonl", out_root=d / "paper",
                rescore=False, n_boot=200)
    return d / "paper" / "tables" / "pilot", d / "paper" / "figures" / "pilot"


def test_make_all_runs_on_fixture_scores(outputs):
    tables, figures = outputs
    for name in MA.EXPECTED_TABLES:
        assert (tables / f"{name}.csv").exists(), name
    for name in MA.EXPECTED_FIGURES:
        assert (figures / f"{name}.pdf").exists(), name
    assert (tables / "CAPTIONS.md").exists() and (figures / "CAPTIONS.md").exists()
    text = (tables / "CAPTIONS.md").read_text(encoding="utf-8")
    assert "—" not in text   # no em-dashes in captions


def test_missing_configs_are_not_run(outputs):
    tables, _ = outputs
    for name in ("a_metrics_pooled", "d_h3_di_pooled", "e_flip_rates_pooled"):
        t = pd.read_csv(tables / f"{name}.csv")
        st = t.groupby("config")["status"].first()
        for key in PRESENT:
            assert st[key] == "ok", (name, key)
        for key in ("jev_1130", "s2_qwen06_off", "s2_qwen06_on", "laya_en"):
            assert st[key] == "not run", (name, key)
    h3a = pd.read_csv(tables / "d_h3a_tests_pooled.csv")
    h3a = h3a[h3a["family"] == "H3a"]
    assert len(h3a) > 0 and (h3a["status"] == "not run").all()   # no System Two config ran


def test_h3_uses_configured_estimand(fixture_paths, tmp_path):
    d = fixture_paths
    for estimand, expected in (("v0", 0.9), ("variant_mean", 0.5)):
        out = tmp_path / estimand
        MA.make_all(scores=d / "item_scores.parquet", items=d / "items.jsonl", out_root=out,
                    rescore=False, n_boot=50, di_estimand=estimand, only=["d"])
        t = pd.read_csv(out / "tables" / "pilot" / "d_h3_di_pooled.csv")
        t = t[(t.config == "laya_td") & (t.subset == "all")]
        assert set(t.estimand) == {"v0", "variant_mean"}   # both reported
        prim = t[t.primary]
        assert list(prim.estimand) == [estimand]
        assert prim.di.iloc[0] == pytest.approx(expected)


def test_flip_ties_excluded_and_reported(outputs):
    tables, _ = outputs
    t = pd.read_csv(tables / "e_flip_rates_by_source.csv")
    r = t[(t.config == "laya_td") & (t.source == "scruples_anecdotes") & (t.format == "F1")
          & (t.pair == "V0-V1") & (t.subset == "all")].iloc[0]
    assert r.n_ties == 1
    assert r.denominator == r.n_pairs - r.n_ties
    for col in ("n_ties", "denominator"):
        assert col in pd.read_csv(tables / "e_flip_rates_pooled.csv").columns


def test_test_split_refused_without_final(fixture_paths, tmp_path):
    d = fixture_paths
    with pytest.raises(MA.TestSplitRefused):
        MA.make_all(scores=d / "item_scores.parquet", items=d / "items.jsonl",
                    out_root=tmp_path, rescore=False, split="test")
    with pytest.raises(SystemExit):
        MA.main(["--split", "test", "--no-rescore"])


def test_no_truncated_subset_drops_items_any_configuration_cut(outputs):
    # 2 items truncated at build time + 1 item cut only by Laya-TD's own input limit: every
    # configuration loses all 3, so the subset compares them on the same fully read items
    tables, _ = outputs
    a = pd.read_csv(tables / "a_metrics_pooled.csv")
    n = a[a.status == "ok"].set_index(["config", "subset"])["n"]
    for cfg in PRESENT:
        assert n[(cfg, "all")] - n[(cfg, "no_truncated")] == 3, cfg
    b = pd.read_csv(tables / "b_human_relative_pooled.csv")
    floor = b[b.config == "human_floor"].set_index("subset")["n"]
    assert floor["all"] - floor["no_truncated"] == 3
    e = pd.read_csv(tables / "e_flip_rates_pooled.csv")
    e = e[(e.config == "openjev_deberta") & (e.format == "F1") & (e.pair == "V0-V1")]
    pairs = e.set_index("subset")["n_pairs"]
    assert pairs["all"] - pairs["no_truncated"] == 3


def test_h2_reports_positive_control_outside_the_holm_family(outputs):
    tables, _ = outputs
    t = pd.read_csv(tables / "a_h2_entropy_pooled.csv")
    t = t[t.subset == "all"]
    pc = t[t.config == "positive_control_soft"].iloc[0]
    assert np.isfinite(pc.rho)   # trained on human distributions: not a constant reference
    fam = t[t.family == "H2"]
    assert set(fam.config) == set(PRESENT)
    assert np.allclose(fam.p_holm, S.holm(fam.p.to_numpy()))   # Holm over the family only


def test_captions_have_no_unformatted_placeholders(outputs):
    for folder in outputs:
        text = (folder / "CAPTIONS.md").read_text(encoding="utf-8")
        assert not re.search(r"\{[A-Z_]+\}", text), folder


def test_level_f_controls_run_on_fixture(outputs):
    tables, figures = outputs
    for name in MA.F_TABLES:
        assert (tables / f"{name}.csv").exists(), name
    for name in MA.F_FIGURES:
        assert (figures / f"{name}.pdf").exists(), name
