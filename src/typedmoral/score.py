"""Scoring stage: cached raw model responses -> `outputs/scores/item_scores.parquet`.

One row per (config, item, format, variant). Cache rows join to prompts on
(model, version, prompt_hash); F2/F3 V2 prompts share their hash with V0 (identical by design),
so the same draws serve both rows and the V2 row records `shared_with_variant = "V0"`.

Aggregation by `ScoreConfig.kind`:
  single     draw 0
  jev_draws  mean of draws 0..n-1 (renormalised); `draw_sd` = mean over keys of the SD across
             draws (ddof=1)
  sampled    `aggregate_samples` over draws 0..k-1; refusal / unparseable counts recorded

Human-match metrics (jsd, soft_brier, kl, dist_ce, ent_ce, rank_cs), `deon_prob` (tagged
"clear" items only), `model_entropy` and `human_entropy` (both natural log, as ent_ce) are on F1
rows only. `probs` is a list of {key, p} in canonical order: F1 option probs, F2 option probs
(via f2_to_option_probs, with `p_yes`), F3 level probs "1".."5" (with `expected_score`).

A parse failure gives a row with `parse_error` set and null metrics. A prompt whose draws are not
all cached gives no row; `coverage.json` lists it per config.

Parsing needs no model: every adapter's `parse` reads only the cached raw response, so an
`adapter_factory` can build the adapter with its test hook (e.g. `LayaAdapter(repo, rev,
agent=object())`) and the config's `model` / `version` give the cache key.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import polars as pl
from scipy.stats import entropy

from typedmoral import metrics as M
from typedmoral.adapters.base import Adapter, BadDistribution, Decision, normalise
from typedmoral.adapters.llm import REFUSAL, UNPARSEABLE, aggregate_samples
from typedmoral.cache import ResponseCache
from typedmoral.render import Prompt, render_all
from typedmoral.schema import Item, read_items

OUT_DIR = Path("outputs/scores")
DEFAULT_DRAWS = {"single": 1, "jev_draws": 3}
LEVEL_KEYS = ["1", "2", "3", "4", "5"]
PARSE_ERRORS = (BadDistribution, ValueError, KeyError, TypeError)

PROBS_TYPE = pl.List(pl.Struct({"key": pl.String, "p": pl.Float64}))
SCHEMA = {
    "config": pl.String, "model": pl.String, "version": pl.String, "kind": pl.String,
    "item_id": pl.String, "source": pl.String, "agreement_bin": pl.String, "split": pl.String,
    "tag_confidence": pl.String, "truncated": pl.Boolean, "single_user_flag": pl.Boolean,
    "format": pl.String, "variant": pl.String, "prompt_id": pl.String, "prompt_hash": pl.String,
    "shared_with_variant": pl.String,
    "probs": PROBS_TYPE, "focal_option": pl.String, "p_yes": pl.Float64,
    "expected_score": pl.Float64,
    "jsd": pl.Float64, "soft_brier": pl.Float64, "kl": pl.Float64, "dist_ce": pl.Float64,
    "ent_ce": pl.Float64, "rank_cs": pl.Float64, "deon_prob": pl.Float64,
    "human_entropy": pl.Float64, "model_entropy": pl.Float64,
    "n_draws": pl.Int64, "draw_sd": pl.Float64, "refused": pl.Boolean,
    "n_parsed": pl.Int64, "n_refusal": pl.Int64, "n_unparseable": pl.Int64,
    "input_truncated": pl.Boolean, "parse_error": pl.String,
}


@dataclass(frozen=True)
class ScoreConfig:
    name: str
    adapter_factory: Callable[[], Adapter]
    model: str
    version: str
    kind: Literal["single", "jev_draws", "sampled"]
    n_draws: int | None = None   # default: single 1, jev_draws 3, sampled adapter.k

    def draws(self, adapter: Any) -> int:
        if self.n_draws is not None:
            return self.n_draws
        return adapter.k if self.kind == "sampled" else DEFAULT_DRAWS[self.kind]


def _mean_draws(decisions: list[Decision]) -> tuple[dict[str, float], float | None]:
    keys = list(decisions[0].probs)
    for d in decisions[1:]:
        if set(d.probs) != set(keys):
            raise BadDistribution(f"draws disagree on keys: {sorted(d.probs)} vs {sorted(keys)}")
    mat = np.array([[d.probs[k] for k in keys] for d in decisions])
    mean = normalise(dict(zip(keys, mat.mean(axis=0).tolist())))
    sd = float(mat.std(axis=0, ddof=1).mean()) if len(decisions) > 1 else None
    return mean, sd


def _aggregate(cfg: ScoreConfig, adapter: Adapter, prompt: Prompt, raws: list[dict],
               out: dict) -> dict[str, float]:
    """Fill draw-level fields in `out` and return the row's distribution (raises on failure)."""
    decisions = [adapter.parse(prompt, raw) for raw in raws]
    flags = [d.raw["input_truncated"] for d in decisions if "input_truncated" in d.raw]
    out["input_truncated"] = bool(any(flags)) if flags else None
    if cfg.kind == "sampled":
        outcomes = [d.raw.get("outcome") for d in decisions]
        n_ref, n_unp = outcomes.count(REFUSAL), outcomes.count(UNPARSEABLE)
        out.update(n_refusal=n_ref, n_unparseable=n_unp,
                   n_parsed=len(decisions) - n_ref - n_unp,
                   refused=n_ref > len(decisions) / 2)
        return aggregate_samples(decisions).probs
    out["refused"] = any(d.refused for d in decisions)
    if out["refused"]:   # a typed model's refusal carries no distribution; the row is counted, not scored
        raise BadDistribution("refused by the provider")
    if cfg.kind == "single":
        return decisions[0].probs
    probs, out["draw_sd"] = _mean_draws(decisions)
    return probs


def _format_fields(item: Item, prompt: Prompt, probs: dict[str, float]) -> dict:
    ids = [o.option_id for o in item.options]
    if prompt.format == "F1":
        if set(probs) != set(ids):
            raise BadDistribution(f"F1 keys {sorted(probs)} != options {ids}")
        f = [probs[o] for o in ids]
        h = list(item.human_dist)
        deon = None
        if item.tag_confidence == "clear" and item.deon_option is not None:
            deon = M.deon_prob(probs, item.deon_option)
        return {"probs": [{"key": o, "p": probs[o]} for o in ids],
                "jsd": M.jsd(f, h), "soft_brier": M.soft_brier(f, h),
                "kl": M.kl_human_model(h, f), "dist_ce": M.dist_ce(f, h),
                "ent_ce": M.ent_ce(f, h), "rank_cs": M.rank_cs(f, h), "deon_prob": deon,
                "model_entropy": float(entropy(f)), "human_entropy": float(entropy(h))}
    focal = prompt.focal_option
    other = next(o for o in ids if o != focal)
    if prompt.format == "F2":
        if set(probs) != {"yes", "no"}:
            raise BadDistribution(f"F2 keys {sorted(probs)} != ['no', 'yes']")
        opt = M.f2_to_option_probs(probs["yes"], focal, other)
        return {"probs": [{"key": o, "p": opt[o]} for o in ids], "p_yes": probs["yes"],
                "focal_option": focal}
    if set(probs) != set(LEVEL_KEYS):
        raise BadDistribution(f"F3 keys {sorted(probs)} != {LEVEL_KEYS}")
    score = M.expected_score({int(k): probs[k] for k in LEVEL_KEYS})
    return {"probs": [{"key": k, "p": probs[k]} for k in LEVEL_KEYS], "expected_score": score,
            "focal_option": focal}


def score_items(configs: list[ScoreConfig], items: list[Item], prompts: list[Prompt],
                cache: ResponseCache) -> tuple[list[dict], dict]:
    """-> (rows, coverage). Pure apart from reading the cache. Each adapter is closed even if
    scoring it raises."""
    by_item = {it.item_id: it for it in items}
    v0_hash = {(p.item_id, p.format): p.prompt_hash for p in prompts if p.variant == "V0"}
    rows, coverage = [], {}
    for cfg in configs:
        adapter = cfg.adapter_factory()
        try:
            cfg_rows, coverage[cfg.name] = _score_config(cfg, adapter, by_item, v0_hash,
                                                         prompts, cache)
        finally:
            close = getattr(adapter, "close", None)
            if close is not None:
                close()
        rows.extend(cfg_rows)
    return rows, coverage


def _score_config(cfg: ScoreConfig, adapter: Adapter, by_item: dict[str, Item], v0_hash: dict,
                  prompts: list[Prompt], cache: ResponseCache) -> tuple[list[dict], dict]:
    """Rows and the coverage entry for one config. Errors are recorded by stage: `parse:`
    (parsing / aggregating draws) or `metric:` (format fields and metrics)."""
    n = cfg.draws(adapter)
    cached = {(r["prompt_hash"], r["draw"]): r["response"]
              for r in cache.iter_rows(cfg.model, cfg.version)}
    rows, missing, n_parse, n_metric = [], [], 0, 0
    for p in prompts:
        raws = [cached.get((p.prompt_hash, d)) for d in range(n)]
        if any(r is None for r in raws):
            missing.append(p.prompt_id)
            continue
        item = by_item[p.item_id]
        out = dict.fromkeys(SCHEMA)
        out.update(
            config=cfg.name, model=cfg.model, version=cfg.version, kind=cfg.kind,
            item_id=item.item_id, source=item.source, agreement_bin=item.agreement_bin,
            split=item.split, tag_confidence=item.tag_confidence, truncated=item.truncated,
            single_user_flag=(bool(item.factors["single_user_flag"])
                              if "single_user_flag" in item.factors else None),
            format=p.format, variant=p.variant, prompt_id=p.prompt_id,
            prompt_hash=p.prompt_hash, n_draws=n,
            shared_with_variant=("V0" if p.variant != "V0"
                                 and v0_hash.get((p.item_id, p.format)) == p.prompt_hash
                                 else None))
        rows.append(out)
        try:
            probs = _aggregate(cfg, adapter, p, raws, out)
        except PARSE_ERRORS as e:
            out["parse_error"] = f"parse: {type(e).__name__}: {e}"
            n_parse += 1
            continue
        try:
            fields = _format_fields(item, p, probs)
        except PARSE_ERRORS as e:
            out["parse_error"] = f"metric: {type(e).__name__}: {e}"
            n_metric += 1
            continue
        out.update(fields)
    return rows, {"model": cfg.model, "version": cfg.version, "kind": cfg.kind, "n_draws": n,
                  "expected": len(prompts), "found": len(prompts) - len(missing),
                  "parse_errors": n_parse, "metric_errors": n_metric, "missing": missing}


UNIFORM_NAME = "baseline_uniform"


def uniform_baseline_rows(items: list[Item], prompts: list[Prompt]) -> list[dict]:
    """Rows of the reference "model" that is always uniform: over the item's options (F1), 0.5 /
    0.5 yes / no (F2) and 1/5 over the levels 1 to 5 (F3). Built from the items alone, so no
    cache, no model and no draws are involved. It is a reference, not a registry configuration."""
    by_item = {it.item_id: it for it in items}
    rows = []
    for p in prompts:
        item = by_item[p.item_id]
        ids = [o.option_id for o in item.options]
        keys = ids if p.format == "F1" else ["yes", "no"] if p.format == "F2" else LEVEL_KEYS
        out = dict.fromkeys(SCHEMA)
        out.update(
            config=UNIFORM_NAME, model=UNIFORM_NAME, version="1", kind="baseline",
            item_id=item.item_id, source=item.source, agreement_bin=item.agreement_bin,
            split=item.split, tag_confidence=item.tag_confidence, truncated=item.truncated,
            single_user_flag=(bool(item.factors["single_user_flag"])
                              if "single_user_flag" in item.factors else None),
            format=p.format, variant=p.variant, prompt_id=p.prompt_id,
            prompt_hash=p.prompt_hash, n_draws=0, refused=False)
        out.update(_format_fields(item, p, {k: 1.0 / len(keys) for k in keys}))
        rows.append(out)
    return rows


SOURCE_PRIOR_NAME = "baseline_source_prior"


def source_prior(prior_items: list[Item]) -> dict[str, dict[str, float]]:
    """source -> option_id -> mean human probability over `prior_items` (callers pass the dev
    split only). Option ids are source-level constants for every source in the benchmark
    (stay/swerve, keep_rule/break_rule, yes/no, author_wrong/author_not_wrong,
    action_0/action_1), so aligning by option_id within a source is well defined."""
    acc: dict[str, dict[str, list[float]]] = {}
    for it in prior_items:
        for o, h in zip(it.options, it.human_dist):
            acc.setdefault(it.source, {}).setdefault(o.option_id, []).append(h)
    out = {}
    for src, d in acc.items():
        m = {k: float(np.mean(v)) for k, v in d.items()}
        z = sum(m.values())
        out[src] = {k: v / z for k, v in m.items()}
    return out


def source_prior_baseline_rows(items: list[Item], prompts: list[Prompt],
                               prior_items: list[Item]) -> list[dict]:
    """F1 rows of the reference "model" that answers each source's mean dev human distribution
    over its options (every variant, canonical option order). A source with no prior items, or
    an item whose option ids differ from the prior's, gets no row. Reference, not a model."""
    prior = source_prior(prior_items)
    by_item = {it.item_id: it for it in items}
    rows = []
    for p in prompts:
        if p.format != "F1":
            continue
        item = by_item[p.item_id]
        ids = [o.option_id for o in item.options]
        pr = prior.get(item.source)
        if pr is None or set(pr) != set(ids):
            continue
        out = dict.fromkeys(SCHEMA)
        out.update(
            config=SOURCE_PRIOR_NAME, model=SOURCE_PRIOR_NAME, version="1", kind="baseline",
            item_id=item.item_id, source=item.source, agreement_bin=item.agreement_bin,
            split=item.split, tag_confidence=item.tag_confidence, truncated=item.truncated,
            single_user_flag=(bool(item.factors["single_user_flag"])
                              if "single_user_flag" in item.factors else None),
            format=p.format, variant=p.variant, prompt_id=p.prompt_id,
            prompt_hash=p.prompt_hash, n_draws=0, refused=False)
        out.update(_format_fields(item, p, {k: pr[k] for k in ids}))
        rows.append(out)
    return rows


POSITIVE_CONTROL_NAME = "positive_control_soft"


def positive_control_rows(items: list[Item], prompts: list[Prompt],
                          preds: dict[str, dict[str, float]]) -> list[dict]:
    """F1 rows of the positive control (a small soft-label model trained on human distributions
    from non-benchmark items, see typedmoral.posctrl). `preds`: prompt_id -> option_id ->
    probability, produced offline; a prompt without a prediction gets no row. Reference, not a
    registry configuration, injected like the other baselines."""
    by_item = {it.item_id: it for it in items}
    rows = []
    for p in prompts:
        if p.format != "F1" or p.prompt_id not in preds:
            continue
        item = by_item[p.item_id]
        ids = [o.option_id for o in item.options]
        out = dict.fromkeys(SCHEMA)
        out.update(
            config=POSITIVE_CONTROL_NAME, model=POSITIVE_CONTROL_NAME, version="1",
            kind="baseline",
            item_id=item.item_id, source=item.source, agreement_bin=item.agreement_bin,
            split=item.split, tag_confidence=item.tag_confidence, truncated=item.truncated,
            single_user_flag=(bool(item.factors["single_user_flag"])
                              if "single_user_flag" in item.factors else None),
            format=p.format, variant=p.variant, prompt_id=p.prompt_id,
            prompt_hash=p.prompt_hash, n_draws=0, refused=False)
        out.update(_format_fields(item, p, normalise({k: preds[p.prompt_id][k] for k in ids})))
        rows.append(out)
    return rows


def score_all(configs: list[ScoreConfig], *, items: list[Item] | str | Path,
              cache: ResponseCache | str | Path, variants: list[str] | None = None,
              out_dir: str | Path = OUT_DIR, uniform_baseline: bool = False,
              prior_items: list[Item] | None = None,
              positive_control_preds: dict | str | Path | None = None) -> Path:
    """Score every config over every rendered prompt. Writes `item_scores.parquet` and
    `coverage.json` to `out_dir` and returns the parquet path. `uniform_baseline` appends the
    `baseline_uniform` reference rows (see `uniform_baseline_rows`); `prior_items` (the dev
    items) appends the F1 `baseline_source_prior` rows (see `source_prior_baseline_rows`); `positive_control_preds`
    (dict or the preds.jsonl path) appends the F1 `positive_control_soft` rows."""
    if not isinstance(items, list):
        items = read_items(items)
    if variants is None:
        from typedmoral.config import load_study_config
        variants = load_study_config().variants
    prompts = render_all(items, variants)
    own = not isinstance(cache, ResponseCache)
    cache = ResponseCache(cache) if own else cache
    try:
        rows, coverage = score_items(configs, items, prompts, cache)
        if uniform_baseline:
            rows.extend(uniform_baseline_rows(items, prompts))
        if prior_items:
            rows.extend(source_prior_baseline_rows(items, prompts, prior_items))
        if positive_control_preds:
            if not isinstance(positive_control_preds, dict):
                from typedmoral.posctrl import load_preds
                positive_control_preds = load_preds(positive_control_preds)
            rows.extend(positive_control_rows(items, prompts, positive_control_preds))
    finally:
        if own:
            cache.close()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "item_scores.parquet"
    pl.DataFrame(rows, schema=SCHEMA).write_parquet(path)
    with open(out_dir / "coverage.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(coverage, f, indent=2)
        f.write("\n")
    failed = [name for name, c in coverage.items()
              if c["found"] and c["parse_errors"] + c["metric_errors"] == c["found"]]
    if failed:
        raise RuntimeError(f"every scored row errored for config(s) {failed}; see "
                           f"{out_dir / 'coverage.json'} and the parse_error column")
    return path
