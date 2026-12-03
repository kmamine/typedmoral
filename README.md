# TypedMoral: code

Supplementary code for the submission "TypedMoral, Typed Decision Models Track Moral Agreement Better Than Disagreement: An Audit". It builds the benchmark, renders the prompts, queries the models with a response cache, scores the answers, fits the temperatures and runs every analysis in the paper. The data, prompts and model outputs are in the data release: the anonymous data repository linked in the paper, or the data archive of the supplementary material.

## Layout

| Path | What it does |
|---|---|
| `src/typedmoral/ingest/`, `build.py`, `schema.py` | Read the four sources, pool Moral Machine responses into scenarios, sample, split and tag the items. |
| `src/typedmoral/render.py`, `prompts/*.yaml` | Render each item in three formats and every wording variant (templates, paraphrases, Moral Machine labels, surface edits in `perturb.py`). |
| `src/typedmoral/adapters/`, `registry.py`, `run.py`, `cache.py` | Query typed models and chat models; every response is cached by model, build, prompt hash and draw, and never requested twice. Model builds are pinned in `config/models.yaml`. |
| `src/typedmoral/score.py`, `metrics.py`, `stats.py` | Parse answers, compute per-item measures, bootstrap intervals, paired permutation tests, Holm correction. |
| `analysis/` | Analysis scripts. `make_all.py` writes the analysis tables; `acl_revision.py` the re-analysis reported in the paper; `acl_floats.py`, `acl_revision_tables.py`, `acl_appendix.py` and `acl_appendix_figs.py` the paper's numbers, tables and figures. |
| `scripts/download_raw.py` | Download the public source data. |
| `tests/` | Test suite. |

## Setup

Python 3.12 with the locked dependencies:

```bash
uv sync
```

## Reproducing the paper from the released outputs (no model calls)

Put the data release into this folder first (the files of the data repository, or the unzipped data archive; see its README). Then:

```bash
export PYTHONPATH=src:.
python analysis/acl_revision.py params signal disagree size prompts format deberta rq3 chat human checks oracle fair
python analysis/acl_floats.py              # numbers, Table 2, Figures 1 to 3 (paper/acl2027/)
python analysis/acl_revision_tables.py     # appendix tables from the re-analysis
python analysis/acl_appendix.py            # other appendix tables
python analysis/acl_appendix_figs.py       # appendix figures
```

`acl_revision.py` recomputes every result in `reports/acl_revision/gen/` from the score files; the data release also contains its output, so the paper scripts can run without it. The section `params` reads parameter counts from the Hugging Face weight headers and needs network access. Three sections read files that are not in the release: `flips`, `letters` and `repro` read the raw response cache (to be released with the public dataset), and `mm_counts` reads the raw Moral Machine responses (`scripts/download_raw.py --only moral_machine`); `regions` then uses its output.

## Running models

`python -m typedmoral.run --help` lists the options. Hosted models need an API key in the environment (`OPENROUTER_API_KEY`); keys are read from the environment only. A run first checks the cache, so with the released cache no model is called again.

## Tests

```bash
pytest -m "not gpu and not slow"
```
