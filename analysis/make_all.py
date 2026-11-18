"""Regenerate every table and figure from the response cache and the items.

    uv run python analysis/make_all.py            # dev pilot -> paper/tables/pilot, paper/figures/pilot
    uv run python analysis/make_all.py --final    # test split -> paper/tables, paper/figures

Steps: (1) re-score, from the cache, every registry configuration that has cached responses
(`registry.build(key, load=False)`; parse only, nothing is called) over the target split's items,
writing outputs/scores/item_scores.parquet; (2) run analysis levels A to E on those rows.
The test split is refused unless --final is given: it is never used for any decision, and the
default target is the dev pilot. Configurations without score rows appear as "not run".
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

if __package__ in (None, ""):   # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import a_per_model, b_human_vs_model, c_model_vs_model, d_s1_vs_s2, \
    e_framing_format, f_controls, g_extensions, h_checks
from analysis.common import N_BOOT, Ctx, load_scores
from typedmoral.cache import ResponseCache
from typedmoral.config import load_study_config
from typedmoral.registry import MODELS_PATH, build, identity, load_models
from typedmoral.schema import read_items

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
CACHE = ROOT / "outputs" / "cache" / "responses.sqlite"
SCORES_DIR = ROOT / "outputs" / "scores"
STUDY = ROOT / "config" / "study.yaml"
RUNLOG = ROOT / "logs" / "RUNLOG.md"
LEVELS = {"a": a_per_model, "b": b_human_vs_model, "c": c_model_vs_model, "d": d_s1_vs_s2,
          "e": e_framing_format, "f": f_controls,
          "g": g_extensions, "h": h_checks}

_PS = lambda n: [f"{n}_pooled", f"{n}_by_source"]  # noqa: E731
EXPECTED_TABLES = [
    *_PS("a_metrics"), *_PS("a_metrics_by_agreement"), *_PS("a_h2_entropy"), "a_amce",
    *_PS("b_human_relative"), "b_profile_distance", "b_country_distance",
    "c_jsd_matrix", *_PS("c_jsd_pairs"), *_PS("c_error_correlation"),
    *_PS("d_h3_di"), *_PS("d_h3a_tests"), *_PS("d_h3b_tests"), "d_mixed_model",
    *_PS("d_refusals"),
    *_PS("e_flip_rates"), *_PS("e_flip_by_class"), *_PS("e_h4_tests"), *_PS("e_order_bias"),
    *_PS("e_format_agreement"), *_PS("e_format_by_class"), *_PS("e_format_rank"),
]
F_TABLES = [*_PS("f_temperature"), *_PS("f_accuracy"), "f_mm_stay_rate", "f_pets_vs_humans",
            *_PS("f_clustered_ci"), "f_holm_by_source", "f_noise_floor", "f_noise_floor_ratio",
            "f_item_features", "f_item_extremes"]
F_FIGURES = ["f_temperature", "f_accuracy_bins", "f_mm_label_prior", "f_item_features"]
EXPECTED_FIGURES = ["a_jsd_by_agreement", "a_amce_radar", "b_profile_distance", "c_jsd_heatmap",
                    "c_dendrogram", "d_di_forest", "e_flip_rates"]


class TestSplitRefused(PermissionError):
    """Analysis of the test split was requested without --final."""


def configs_in_cache(cache_path: str | Path = CACHE,
                     models_path: str | Path = MODELS_PATH) -> list[str]:
    """Registry keys whose (model, version) identity has rows in the cache."""
    with ResponseCache(cache_path) as cache:
        have = {(r[0], r[1]) for r in cache._conn.execute(
            "SELECT DISTINCT model, version FROM responses")}
    keys = []
    for key, cfg in load_models(models_path).items():
        try:
            ident = identity(cfg)
        except Exception:   # noqa: BLE001 - e.g. a System Two config whose model is not set
            continue
        if ident in have:
            keys.append(key)
    return keys


POSCTRL_PREDS = ROOT / "outputs" / "positive_control" / "preds.jsonl"


def rescore_cache(split: str, items_path: str | Path = ITEMS, cache_path: str | Path = CACHE,
            out_dir: str | Path = SCORES_DIR, variants: list[str] | None = None) -> Path:
    from typedmoral.score import score_all

    keys = configs_in_cache(cache_path)
    if variants is None:   # extension-only configs are scored in the extension pass only
        models = load_models()
        keys = [k for k in keys if not models[k].extension_only]
    configs = [build(k, load=False)[1] for k in keys]
    items = [i for i in read_items(items_path) if i.split == split]
    print(f"[make_all] re-scoring {len(keys)} configs on {len(items)} {split} items: "
          f"{', '.join(keys)}", flush=True)
    dev = [i for i in read_items(items_path) if i.split == "dev"]   # source prior: dev only
    return score_all(configs, items=items, cache=cache_path, out_dir=out_dir, variants=variants,
                     uniform_baseline=True, prior_items=dev,
                     positive_control_preds=POSCTRL_PREDS if POSCTRL_PREDS.exists() else None)


def make_all(scores: str | Path = SCORES_DIR / "item_scores.parquet",
             items: str | Path = ITEMS, out_root: str | Path = ROOT / "paper",
             split: str | None = None, final: bool = False, rescore: bool = True, cache: str | Path = CACHE, n_boot: int = N_BOOT,
             di_estimand: str | None = None, only: list[str] | None = None,
             study_path: str | Path = STUDY, runlog: str | Path | None = None) -> Ctx:
    split = split or ("test" if final else "dev")
    if split == "test" and not final:
        raise TestSplitRefused("the test split is analysed only with --final (final=True)")
    t0 = time.time()
    dev_path = Path(scores).parent / "dev" / "item_scores.parquet"
    ext_path = Path(scores).parent / "ext" / split / "item_scores.parquet"
    if rescore:
        rescore_cache(split, items, cache, Path(scores).parent)
        if split == "test":   # dev rows for the level F fits (temperature); cache only
            rescore_cache("dev", items, cache, dev_path.parent)
        if only is None or "g" in only:   # extension variants, kept out of levels A to F
            from typedmoral.render import EXTENSION_VARIANTS
            rescore_cache(split, items, cache, ext_path.parent,
                          variants=["V0", "V1", *EXTENSION_VARIANTS])
        if split == "test" and (only is None or "h" in only):   # check-only configs, dev only
            h_checks.rescore_checks(cache, read_items(items), Path(scores).parent / "checks" / "item_scores.parquet")
    study = load_study_config(study_path)
    if di_estimand is not None:
        study = study.model_copy(update={"di_estimand": di_estimand})
    sub = "pilot" if split == "dev" else ""
    out_root = Path(out_root)
    ctx = Ctx(scores=load_scores(scores, split),
              items={i.item_id: i for i in read_items(items)},
              models=load_models(), study=study, tables=out_root / "tables" / sub,
              figures=out_root / "figures" / sub, split=split, n_boot=n_boot,
              dev_scores=(load_scores(dev_path, "dev")
                          if split == "test" and dev_path.exists() else None),
              ext_scores=load_scores(ext_path, split) if ext_path.exists() else None)
    ctx.checks_scores = Path(scores).parent / "checks" / "item_scores.parquet"   # level H
    for name in only or list(LEVELS):
        print(f"[make_all] level {name.upper()} ...", flush=True)
        LEVELS[name].run(ctx)
    if only is None:   # a partial run would drop the other levels' captions
        ctx.write_captions()
    if runlog is not None:
        line = (f"| {date.today().isoformat()} | `analysis/make_all.py` ({split}"
                f"{', final' if final else ''}, levels {','.join(only or LEVELS)}, "
                f"{n_boot} bootstrap resamples{', re-scored from the cache' if rescore else ''}) | configs with score rows: "
                f"{', '.join(ctx.present) or 'none'} | {len(ctx.table_captions)} tables, "
                f"{len(ctx.figure_captions)} figures to {ctx.tables.relative_to(ROOT).as_posix()} and "
                f"{ctx.figures.relative_to(ROOT).as_posix()}, wall {time.time() - t0:.0f} s |\n")
        with open(runlog, "a", encoding="utf-8", newline="\n") as f:
            f.write(line)
    return ctx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--final", action="store_true",
                    help="analyse the test split (never for decisions); default: dev pilot")
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--no-rescore", action="store_true",
                    help="use the existing outputs/scores/item_scores.parquet")
    ap.add_argument("--only", default=None, help="comma-separated levels, e.g. a,d")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    split = a.split or ("test" if a.final else "dev")
    if split == "test" and not a.final:
        ap.error("the test split is analysed only with --final")
    make_all(split=split, final=a.final, rescore=not a.no_rescore,
             only=a.only.split(",") if a.only else None, n_boot=a.n_boot, runlog=RUNLOG)
    return 0


if __name__ == "__main__":
    sys.exit(main())
