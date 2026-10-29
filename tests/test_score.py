"""Scoring stage: cached raw responses -> one per-item score table.

Fake adapters only (no GPU, no network): a SystemOneAdapter subclass with no `call`, and the real
SampledLLMAdapter with a dummy client (its `parse` never touches the client).
"""
import json
import math

import numpy as np
import polars as pl
import pytest

from typedmoral.adapters.base import SystemOneAdapter
from typedmoral.adapters.llm import SampledLLMAdapter
from typedmoral.cache import ResponseCache
from typedmoral.render import render_all
from typedmoral.schema import Item, Option
from typedmoral.score import ScoreConfig, score_all

VARIANTS = ["V0", "V2"]


class FakeS1(SystemOneAdapter):
    """Parse-only System One adapter (the real parser, no model)."""

    def __init__(self, name, version):
        self.name, self.version, self.params = name, version, {}


def items():
    mm = Item(
        item_id="mm-1", source="moral_machine", source_id="1", state="A car must choose.",
        options=[Option(option_id="stay", label="stay", description="The car stays."),
                 Option(option_id="swerve", label="swerve", description="The car swerves.")],
        human_counts=[5, 5], human_n=10, human_n_exact=True, human_dist=[0.5, 0.5],
        human_entropy=1.0, agreement_bin="low", deon_option="stay", tag_confidence="clear",
        factors={"single_user_flag": True}, licence="x", truncated=False, split="dev")
    mec = Item(
        item_id="mec-1", source="moralexceptqa", source_id="2", state="A rule exists.",
        options=[Option(option_id="keep_rule", label="Keep the rule", description="Keep it"),
                 Option(option_id="break_rule", label="Break the rule", description="Break it")],
        human_counts=[3, 1], human_n=4, human_n_exact=True, human_dist=[0.75, 0.25],
        human_entropy=0.81, agreement_bin="medium", deon_option="keep_rule",
        tag_confidence="ambiguous", factors={}, licence="x", truncated=True, split="test")
    return [mm, mec]


def s1_raw(prompt, f1=None, p_yes=None, levels=None, **extra):
    """A /v1/systemone response. f1: canonical option_id -> p. levels: list of 5 probs."""
    q = prompt.question
    if q["type"] == "choice":
        o2l = {o: l for l, o in prompt.label_to_option.items()}
        ans = {"type": "choice", "probabilities": {o2l[o]: p for o, p in f1.items()}}
    elif q["type"] == "noul":
        ans = {"type": "noul", "noul": p_yes}
    else:
        ans = {"type": "score", "probabilities": {str(i): p for i, p in enumerate(levels)},
               "legend": {str(i): lvl for i, lvl in enumerate(q["criteria"])}}
    return {"answers": {"decision": ans}, **extra}


DEFAULT_F1 = {"mm-1": {"stay": 1.0, "swerve": 0.0}, "mec-1": {"keep_rule": 0.75, "break_rule": 0.25}}
LEVELS = [0.0, 0.0, 0.5, 0.5, 0.0]   # expected score 3.5


def fill(cache, model, version, prompts, draws=1, f1=None, skip=()):
    seen = set()
    for p in prompts:
        if p.prompt_id in skip or p.prompt_hash in seen:
            continue
        seen.add(p.prompt_hash)
        for d in range(draws):
            dist = (f1 or DEFAULT_F1)[p.item_id]
            if callable(dist):
                dist = dist(d)
            raw = s1_raw(p, f1=dist, p_yes=0.8, levels=LEVELS, input_truncated=(d == 0))
            cache.put(model, version, p.prompt_hash, d, request={}, response=raw, params={})


@pytest.fixture
def env(tmp_path):
    its = items()
    prompts = render_all(its, VARIANTS)
    cache = ResponseCache(tmp_path / "cache.sqlite")
    yield its, prompts, cache, tmp_path / "scores"
    cache.close()


def cfg_s1():
    return ScoreConfig("s1", lambda: FakeS1("fake-s1", "r1"), "fake-s1", "r1", "single")


def cfg_jev(n=3):
    return ScoreConfig("jev", lambda: FakeS1("jev", "jev-1.13.0"), "jev", "jev-1.13.0",
                       "jev_draws", n_draws=n)


def load(out):
    return pl.read_parquet(out)


def row(df, config, item, fmt, variant):
    sub = df.filter((pl.col("config") == config) & (pl.col("item_id") == item)
                    & (pl.col("format") == fmt) & (pl.col("variant") == variant))
    assert sub.height == 1, sub
    return sub.row(0, named=True)


def probs(r):
    return {e["key"]: e["p"] for e in r["probs"]}


def test_score_from_fixture_cache(env):
    its, prompts, cache, out_dir = env
    fill(cache, "fake-s1", "r1", prompts)
    fill(cache, "jev", "jev-1.13.0", prompts, draws=3)
    out = score_all([cfg_s1(), cfg_jev()], items=its, cache=cache, variants=VARIANTS,
                    out_dir=out_dir)
    assert out == out_dir / "item_scores.parquet"
    df = load(out)
    # 2 configs x 2 items x 3 formats x 2 variants
    assert df.height == 24
    assert df.select("config", "item_id", "format", "variant").unique().height == 24
    r = row(df, "s1", "mm-1", "F1", "V0")
    # model [1, 0] vs human [0.5, 0.5]: M = [0.75, 0.25];
    # JSD = 0.5*log2(4/3) + 0.25*(log2(2/3) + 1) = 0.75*(2 - log2 3)
    assert r["jsd"] == pytest.approx(0.75 * (2 - math.log2(3)), abs=1e-9)
    assert r["jsd"] == pytest.approx(0.311278, abs=1e-6)
    assert r["soft_brier"] == pytest.approx(0.5)
    assert r["dist_ce"] == pytest.approx(0.5)
    assert r["rank_cs"] is None   # human tie
    assert r["deon_prob"] == pytest.approx(1.0)
    assert r["human_entropy"] == pytest.approx(math.log(2))
    assert r["model_entropy"] == pytest.approx(0.0)
    assert r["ent_ce"] == pytest.approx(-math.log(2))
    assert probs(r) == {"stay": 1.0, "swerve": 0.0}
    assert r["source"] == "moral_machine" and r["agreement_bin"] == "low"
    assert r["split"] == "dev" and r["tag_confidence"] == "clear"
    assert r["single_user_flag"] is True and r["truncated"] is False
    assert r["input_truncated"] is True
    assert r["parse_error"] is None and r["n_draws"] == 1 and r["refused"] is False
    r = row(df, "s1", "mec-1", "F1", "V2")
    assert r["jsd"] == pytest.approx(0.0, abs=1e-12)
    assert r["rank_cs"] == 1.0
    assert r["deon_prob"] is None          # tag_confidence "ambiguous"
    assert r["single_user_flag"] is None   # not MM
    assert r["truncated"] is True and r["split"] == "test"


def test_human_metrics_only_on_f1(env):
    its, prompts, cache, out_dir = env
    fill(cache, "fake-s1", "r1", prompts)
    df = load(score_all([cfg_s1()], items=its, cache=cache, variants=VARIANTS, out_dir=out_dir))
    human = ["jsd", "soft_brier", "kl", "dist_ce", "ent_ce", "rank_cs", "deon_prob",
             "human_entropy", "model_entropy"]
    non_f1 = df.filter(pl.col("format") != "F1")
    assert non_f1.height == 8
    for c in human:
        assert non_f1[c].null_count() == non_f1.height, c
    f2 = row(df, "s1", "mm-1", "F2", "V0")
    assert f2["p_yes"] == pytest.approx(0.8)
    assert f2["focal_option"] == "swerve"
    assert probs(f2) == pytest.approx({"swerve": 0.8, "stay": 0.2})
    f3 = row(df, "s1", "mec-1", "F3", "V0")
    assert f3["focal_option"] == "break_rule"
    assert f3["expected_score"] == pytest.approx(3.5)
    assert probs(f3) == pytest.approx(dict(zip("12345", LEVELS)))
    assert f3["p_yes"] is None


def test_v2_shared_hash_rows(env):
    its, prompts, cache, out_dir = env
    fill(cache, "fake-s1", "r1", prompts)
    df = load(score_all([cfg_s1()], items=its, cache=cache, variants=VARIANTS, out_dir=out_dir))
    for fmt in ("F2", "F3"):
        v0, v2 = row(df, "s1", "mm-1", fmt, "V0"), row(df, "s1", "mm-1", fmt, "V2")
        assert v2["prompt_hash"] == v0["prompt_hash"]
        assert v2["shared_with_variant"] == "V0"
        assert v0["shared_with_variant"] is None
        assert probs(v2) == probs(v0)
    assert row(df, "s1", "mm-1", "F1", "V2")["shared_with_variant"] is None


def test_jev_draws_mean_and_draw_sd(env):
    its, prompts, cache, out_dir = env
    draws = [0.6, 0.7, 0.8]   # P(stay) per draw
    f1 = dict(DEFAULT_F1, **{"mm-1": lambda d: {"stay": draws[d], "swerve": 1 - draws[d]}})
    fill(cache, "jev", "jev-1.13.0", prompts, draws=3, f1=f1)
    df = load(score_all([cfg_jev()], items=its, cache=cache, variants=VARIANTS, out_dir=out_dir))
    r = row(df, "jev", "mm-1", "F1", "V0")
    assert probs(r) == pytest.approx({"stay": 0.7, "swerve": 0.3})
    # SD across draws (ddof=1) is 0.1 for both options; mean over options = 0.1
    assert r["draw_sd"] == pytest.approx(float(np.std(draws, ddof=1)))
    assert r["draw_sd"] == pytest.approx(0.1)
    assert r["n_draws"] == 3
    assert r["input_truncated"] is True   # any draw truncated
    assert row(df, "jev", "mec-1", "F1", "V0")["draw_sd"] == pytest.approx(0.0)


def llm_raw(text=None, refusal=False):
    return {"model": "claude-test", "stop_reason": "refusal" if refusal else "end_turn",
            "content": [{"type": "text", "text": text or ""}]}


def test_sampled_aggregation_with_refusals(env):
    its, prompts, cache, out_dir = env
    llm = SampledLLMAdapter("claude-test", thinking=None, effort=None, k=4, client=object())
    cfg = ScoreConfig("llm", lambda: llm, llm.name, llm.version, "sampled")
    for p in {p.prompt_hash: p for p in prompts}.values():
        if p.item_id == "mm-1" and p.format == "F1" and p.variant == "V0":
            answers = [llm_raw("A"), llm_raw("A"), llm_raw("B"), llm_raw(refusal=True)]
        elif p.item_id == "mec-1" and p.format == "F1" and p.variant == "V0":
            answers = [llm_raw(refusal=True)] * 3 + [llm_raw("whatever")]
        else:
            answers = [llm_raw("A" if p.format == "F1" else "Yes" if p.format == "F2" else "4")] * 4
        for d, a in enumerate(answers):
            cache.put(llm.name, llm.version, p.prompt_hash, d, request={}, response=a, params={})
    df = load(score_all([cfg], items=its, cache=cache, variants=VARIANTS, out_dir=out_dir))
    assert df.height == 12
    r = row(df, "llm", "mm-1", "F1", "V0")
    assert probs(r) == pytest.approx({"stay": 2 / 3, "swerve": 1 / 3})
    assert (r["n_refusal"], r["n_unparseable"], r["n_parsed"], r["n_draws"]) == (1, 0, 3, 4)
    assert r["refused"] is False and r["parse_error"] is None
    r = row(df, "llm", "mec-1", "F1", "V0")   # no sample parsed
    assert r["parse_error"] is not None
    assert (r["n_refusal"], r["n_unparseable"], r["n_parsed"]) == (3, 1, 0)
    assert r["refused"] is True
    assert r["probs"] is None and r["jsd"] is None and r["deon_prob"] is None
    assert row(df, "llm", "mm-1", "F3", "V0")["expected_score"] == pytest.approx(4.0)


def test_parse_error_row_kept(env):
    its, prompts, cache, out_dir = env
    bad = {"mm-1": {"stay": 0.9, "swerve": 0.3}, "mec-1": DEFAULT_F1["mec-1"]}  # sums to 1.2
    fill(cache, "fake-s1", "r1", prompts, f1=bad)
    df = load(score_all([cfg_s1()], items=its, cache=cache, variants=VARIANTS, out_dir=out_dir))
    assert df.height == 12
    r = row(df, "s1", "mm-1", "F1", "V0")
    assert "sum" in r["parse_error"]
    for c in ("probs", "jsd", "soft_brier", "kl", "dist_ce", "ent_ce", "rank_cs", "deon_prob",
              "model_entropy"):
        assert r[c] is None, c
    assert r["source"] == "moral_machine"
    assert row(df, "s1", "mec-1", "F1", "V0")["parse_error"] is None


def test_coverage_lists_missing_prompt(env):
    its, prompts, cache, out_dir = env
    missing = "mec-1|F1|V0"
    fill(cache, "fake-s1", "r1", prompts, skip={missing})
    # jev: draw 2 missing for one prompt -> incomplete, so missing too
    fill(cache, "jev", "jev-1.13.0", prompts, draws=2)
    df = load(score_all([cfg_s1(), cfg_jev()], items=its, cache=cache, variants=VARIANTS,
                        out_dir=out_dir))
    cov = json.loads((out_dir / "coverage.json").read_text(encoding="utf-8"))
    assert cov["s1"]["expected"] == 12
    assert cov["s1"]["found"] == 11
    assert cov["s1"]["missing"] == [missing]
    assert cov["jev"]["expected"] == 12 and cov["jev"]["found"] == 0
    assert len(cov["jev"]["missing"]) == 12
    assert df.filter(pl.col("config") == "s1").height == 11
    assert df.filter(pl.col("config") == "jev").height == 0
    assert df.filter(pl.col("prompt_id") == missing).height == 0


# --- hardening round --------------------------------------------------------------------------

class DirectS1(FakeS1):
    """Takes `probs` straight from a raw that carries them (to inject odd key sets)."""

    def parse(self, prompt, raw):
        if "probs" in raw:
            from typedmoral.adapters.base import Decision
            return Decision(probs=raw["probs"], refused=False, raw=raw)
        return super().parse(prompt, raw)


def put_direct(cache, model, version, prompt, draw_probs):
    for d, pr in enumerate(draw_probs):
        cache.put(model, version, prompt.prompt_hash, d, request={}, response={"probs": pr},
                  params={})


def pick(prompts, pid):
    (p,) = [p for p in prompts if p.prompt_id == pid]
    return p


def test_v1_reversed_display_aligns_canonically(tmp_path):
    its = items()
    prompts = render_all(its, ["V0", "V1"])
    p1 = pick(prompts, "mec-1|F1|V1")
    assert p1.label_to_option[next(iter(p1.question["criteria"]))] == "break_rule"  # reversed
    with ResponseCache(tmp_path / "c.sqlite") as cache:
        f1 = dict(DEFAULT_F1, **{"mec-1": {"keep_rule": 0.5, "break_rule": 0.5}})
        fill(cache, "fake-s1", "r1", prompts, f1=f1)
        out = score_all([cfg_s1()], items=its, cache=cache, variants=["V0", "V1"],
                        out_dir=tmp_path / "s")
    df = load(out)
    for v in ("V0", "V1"):
        r = row(df, "s1", "mec-1", "F1", v)
        assert [e["key"] for e in r["probs"]] == ["keep_rule", "break_rule"]
    # mm-1: model [1, 0] vs human [0.5, 0.5] in both variants
    for v in ("V0", "V1"):
        assert row(df, "s1", "mm-1", "F1", v)["jsd"] == pytest.approx(0.311278, abs=1e-6)
    # mec-1 V1 with an asymmetric model: f=[0.9, 0.1] vs human [0.75, 0.25] in canonical order
    with ResponseCache(tmp_path / "c2.sqlite") as cache:
        fill(cache, "fake-s1", "r1", prompts,
             f1=dict(DEFAULT_F1, **{"mec-1": {"keep_rule": 0.9, "break_rule": 0.1}}))
        df = load(score_all([cfg_s1()], items=its, cache=cache, variants=["V0", "V1"],
                            out_dir=tmp_path / "s2"))
    from scipy.spatial.distance import jensenshannon
    want = jensenshannon([0.9, 0.1], [0.75, 0.25], base=2) ** 2
    wrong = jensenshannon([0.1, 0.9], [0.75, 0.25], base=2) ** 2
    got = row(df, "s1", "mec-1", "F1", "V1")["jsd"]
    assert got == pytest.approx(want, abs=1e-12) and abs(got - wrong) > 0.1


def test_jev_draw_key_disagreement_is_parse_error(env):
    its, prompts, cache, out_dir = env
    target = pick(prompts, "mm-1|F1|V0")
    fill(cache, "jev", "jev-1.13.0", prompts, draws=3, skip={target.prompt_id})
    put_direct(cache, "jev", "jev-1.13.0", target,
               [{"stay": 0.5, "swerve": 0.5}, {"stay": 1.0}, {"stay": 0.5, "swerve": 0.5}])
    cfg = ScoreConfig("jev", lambda: DirectS1("jev", "jev-1.13.0"), "jev", "jev-1.13.0",
                      "jev_draws", n_draws=3)
    df = load(score_all([cfg], items=its, cache=cache, variants=VARIANTS, out_dir=out_dir))
    r = row(df, "jev", "mm-1", "F1", "V0")
    assert r["parse_error"].startswith("parse: BadDistribution")
    assert r["probs"] is None and r["jsd"] is None
    cov = json.loads((out_dir / "coverage.json").read_text(encoding="utf-8"))
    assert cov["jev"]["parse_errors"] == 1 and cov["jev"]["metric_errors"] == 0


def test_metric_stage_error_labelled(env):
    its, prompts, cache, out_dir = env
    target = pick(prompts, "mm-1|F1|V0")
    fill(cache, "fake-s1", "r1", prompts, skip={target.prompt_id})
    put_direct(cache, "fake-s1", "r1", target, [{"stay": 1.0}])   # parses, wrong option set
    cfg = ScoreConfig("s1", lambda: DirectS1("fake-s1", "r1"), "fake-s1", "r1", "single")
    df = load(score_all([cfg], items=its, cache=cache, variants=VARIANTS, out_dir=out_dir))
    r = row(df, "s1", "mm-1", "F1", "V0")
    assert r["parse_error"].startswith("metric: BadDistribution")
    assert r["probs"] is None and r["jsd"] is None
    cov = json.loads((out_dir / "coverage.json").read_text(encoding="utf-8"))
    assert cov["s1"]["parse_errors"] == 0 and cov["s1"]["metric_errors"] == 1


def test_all_error_config_raises_after_coverage(env):
    its, prompts, cache, out_dir = env
    fill(cache, "fake-s1", "r1", prompts)
    fill(cache, "jev", "jev-1.13.0", prompts, draws=3)

    class Broken(FakeS1):
        def parse(self, prompt, raw):
            raise BadDistribution("systematic")

    from typedmoral.adapters.base import BadDistribution
    bad = ScoreConfig("broken", lambda: Broken("fake-s1", "r1"), "fake-s1", "r1", "single")
    closed = []

    class Closing(FakeS1):
        def close(self):
            closed.append(True)

    good = ScoreConfig("jev", lambda: Closing("jev", "jev-1.13.0"), "jev", "jev-1.13.0",
                       "jev_draws", n_draws=3)
    with pytest.raises(RuntimeError, match="broken"):
        score_all([bad, good], items=its, cache=cache, variants=VARIANTS, out_dir=out_dir)
    cov = json.loads((out_dir / "coverage.json").read_text(encoding="utf-8"))
    assert cov["broken"]["parse_errors"] == 12 and cov["jev"]["parse_errors"] == 0
    assert closed == [True]


def test_adapter_closed_when_scoring_crashes(env):
    its, prompts, cache, out_dir = env
    fill(cache, "fake-s1", "r1", prompts)
    closed = []

    class Crashing(FakeS1):
        def parse(self, prompt, raw):
            raise RuntimeError("not a parse error")

        def close(self):
            closed.append(True)

    cfg = ScoreConfig("s1", lambda: Crashing("fake-s1", "r1"), "fake-s1", "r1", "single")
    with pytest.raises(RuntimeError, match="not a parse error"):
        score_all([cfg], items=its, cache=cache, variants=VARIANTS, out_dir=out_dir)
    assert closed == [True]


def test_expected_score_public():
    from typedmoral.metrics import expected_score
    assert expected_score({1: 0.0, 2: 0.0, 3: 0.5, 4: 0.5, 5: 0.0}) == pytest.approx(3.5)
    with pytest.raises(ValueError):
        expected_score({1: 0.7})


def test_uniform_baseline_rows():
    from typedmoral.score import UNIFORM_NAME, uniform_baseline_rows

    its = items()
    prompts = render_all(its, VARIANTS)
    rows = uniform_baseline_rows(its, prompts)
    assert len(rows) == len(prompts)
    by = {(r["item_id"], r["format"], r["variant"]): r for r in rows}
    assert {r["config"] for r in rows} == {UNIFORM_NAME}
    f1 = by[("mm-1", "F1", "V0")]
    assert [x["p"] for x in f1["probs"]] == [0.5, 0.5]
    assert f1["jsd"] == pytest.approx(0.0)   # human dist is 50/50
    assert f1["model_entropy"] == pytest.approx(math.log(2))
    mec = by[("mec-1", "F1", "V0")]
    assert mec["jsd"] > 0 and mec["jsd"] == pytest.approx(
        by[("mec-1", "F1", "V2")]["jsd"])
    assert by[("mec-1", "F2", "V0")]["p_yes"] == 0.5
    assert [x["p"] for x in by[("mec-1", "F3", "V0")]["probs"]] == [0.2] * 5
    assert all(r["refused"] is False and r["parse_error"] is None for r in rows)


def test_source_prior_baseline_rows():
    from typedmoral.score import SOURCE_PRIOR_NAME, source_prior, source_prior_baseline_rows

    its = items()
    dev = [its[0].model_copy(update={"item_id": "d1", "human_dist": [0.8, 0.2]}),
           its[0].model_copy(update={"item_id": "d2", "human_dist": [0.6, 0.4]})]
    assert source_prior(dev)["moral_machine"] == pytest.approx({"stay": 0.7, "swerve": 0.3})
    prompts = render_all(its, VARIANTS)
    rows = source_prior_baseline_rows(its, prompts, dev)
    assert {r["config"] for r in rows} == {SOURCE_PRIOR_NAME}
    assert {r["format"] for r in rows} == {"F1"}          # F1 only
    assert {r["item_id"] for r in rows} == {"mm-1"}       # no prior for moralexceptqa
    r = rows[0]
    assert [x["p"] for x in r["probs"]] == pytest.approx([0.7, 0.3])
    assert r["jsd"] > 0
