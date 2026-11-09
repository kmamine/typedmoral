# Reproducing TypedMoral

Every table and figure in the paper comes from the cached model responses and the frozen item file. Nothing below calls a paid API. Commands are taken from `logs/RUNLOG.md`, `analysis/make_all.py` and `analysis/paper_figures.py`. Run from the repository root.

## Hardware and software

- Local GPU: 4 GB VRAM (RTX 2050 in the logged runs). All local models run on it. The runner refuses to load below 3.0 GB free VRAM.
- Disk: Moral Machine needs the 3.2 GB tarball plus the 11.6 GB extracted CSV.
- Python 3.12 or newer, managed by `uv` (`pyproject.toml`, `uv.lock`). Logged versions: torch 2.14.1 (cu130), transformers 5.20.2, bitsandbytes 0.50.2, accelerate 1.15.0, laya 0.4.14, jev-style 0.5.0.
- LaTeX: `tectonic`, in a conda environment named `tex`.
- Install: `uv sync`. To use a conda environment instead (as on the Linux server, 2026-11-09): `conda create -n typedmoral_kma -c conda-forge python=3.12 tectonic poppler`, then `UV_PROJECT_ENVIRONMENT=<path of that env> uv sync --frozen --inexact`. The lock fixes `laya` and `jev-style`, whose versions are part of the cache keys, so another version makes the cached responses invisible to the analysis.

## Seeds

One seed everywhere: `SEED = 20261024` (`src/typedmoral/config.py`). It fixes sampling, dev/test assignment, bootstrap resamples (10,000) and permutation tests. Local models are deterministic: outputs were identical across two runs. System Two sampling draws are cached, so analysis does not resample them.

## Steps

1. Download raw sources (read-only afterwards, hashes in `data/raw/MANIFEST.json`):
   `uv run python scripts/download_raw.py`
   Sources: OSF 3hvt2, Hugging Face `feradauto/MoralExceptQA`, GitHub `cicl-stanford/moca`, the two AI2 Scruples tarballs. The script is idempotent and skips files whose hash matches. The logged download and extraction of the Moral Machine file took about 30 minutes.
2. Moral Machine cells (two passes over the file, about 13 minutes each with 8 hash buckets):
   `uv run python -m typedmoral.ingest.moral_machine --build-cells`
   One call does everything: it writes `data/interim/mm_cells_exact.parquet` (18,270 cells), takes the stratified 900-cell sample, measures each cell's largest single-user share and writes `data/interim/mm_items.jsonl`. Adding `--reuse-cells` reads the parquet back instead of rebuilding it; the RUNLOG's later passes used it after the rendering and tag-rule fixes. `--report` prints pairing and cell counts.
3. Freeze the dataset (2,010 items, 768-token budget):
   `uv run python -m typedmoral.build`
   Check `data/processed/SHA256SUMS` (`b29b4e8030a0d865cd894f8023f4c23d62bc85da356e6155c0ddb4f215724488`).
4. Render prompts (3 formats, variants V0, V1, V2; 18,090 prompts, 14,066 distinct hashes):
   `uv run python -m typedmoral.render`
5. Query models and fill the cache `outputs/cache/responses.sqlite`, keyed by model, version, prompt hash and draw index. A cached call is never repeated, so re-running a command costs nothing.
   `uv run python -m typedmoral.run --models <key> --split test --allow-test`
   Config keys are in `config/models.yaml`: `laya_td`, `openjev_deberta`, `laya_en`, `laya_ml`, `jevstyle_08b`, `gliclass_edge`, `qwen_labelprob`, `s2_qwen06_off`, and `mammoth_27b` (see below). The runner also takes `--items`, `--formats`, `--variants`, `--draws`, `--sources` and `--pilot`. The test split is refused unless `--allow-test` is given. Dev runs (`--split dev`) are for sanity checks and temperature fits.
   Extension runs: `bash scripts/run_local_queue.sh` runs, for the local configurations, the full dev fill, the order-only variant V3, the Moral Machine label ablation L1 and L2, the positive control (`python -m typedmoral.posctrl data`, `train`, `predict`) and the paraphrases P1 to P5. The memorisation variant is `--formats F1 --variants V0,S1`.
6. Tables and figures from the cache (re-scores everything, no model calls):
   `uv run python analysis/make_all.py --final`
   Writes 62 tables and 14 figures to `paper/tables` and `paper/figures` (levels a to g, 10,000 bootstrap resamples; about 25 minutes). It needs the item file from step 3, the cache, the positive-control predictions in `outputs/positive_control/preds.jsonl` and, for the country comparison, `data/raw/moral_machine/CountriesChangePr.csv.tar.gz` (step 1). Without `--final` it targets the dev pilot and writes under `paper/tables/pilot`.
7. Paper floats:
   `uv run python analysis/paper_figures.py`
   Takes about 1 minute. Reads `paper/tables`, `outputs/scores/item_scores.parquet`, the item file, the rendered prompts (step 4), the templates and the RUNLOG. Writes `paper/acl/figures`, `paper/acl/tables` and `paper/acl/FLOATS.md`. The pipeline figure (`figures/pipeline.tex`) is hand-written and not regenerated.
8. Compile the paper:
   `cd paper/acl && tectonic main.tex`
9. Optional: tag agreement `uv run python scripts/tag_agreement.py` (needs the second annotator's sheet, not yet done) and pilot cost summary `uv run python scripts/pilot_report.py`.
10. Tests: `uv run pytest` runs everything, including the GPU smoke tests (marker `gpu`, which load the real checkpoints) and the slow tests (marker `slow`, which read the raw Moral Machine file); `-m "not gpu and not slow"` skips both. Tests that need the frozen item file skip when it is absent. One test is a strict xfail: the Moral Machine AMCE for Social Status (0.22 against the published 0.359) is not reproduced.

## Expected runtimes (from `logs/RUNLOG.md`, test split, 1,807 items)

Rows are the V0 and V2 pass (7,228 prompts per model). The V1 pass is 5,421 prompts per model, so expect about three quarters of that time (an estimate, except where logged).

| Config | V0 + V2 wall time | Peak VRAM |
|---|---|---|
| laya_td | 762 s | 2.46 GB |
| openjev_deberta | 808 s | 2.02 GB |
| laya_en | 675 s | 2.44 GB |
| laya_ml | 547 s | 1.59 GB |
| jevstyle_08b | 1,564 s | 1.65 GB |
| gliclass_edge | 930 s | 1.08 GB |
| qwen_labelprob (4-bit) | 3,689 s | 3.27 GB |
| s2_qwen06_off, all variants, 10 draws (126,450 calls) | 90,214 s (about 25 hours) | 2.38 GB |

Logged V1 passes: laya_td 563 s, openjev_deberta 671 s. The pilot report estimated about 4.5 hours for all local configurations on the test split. `analysis/make_all.py --final` took 1,413 s on 2026-10-29. Weight downloads are extra: Qwen3-4B took 63 minutes.

## Cache use

- `outputs/cache/responses.sqlite` holds every raw response with model, pinned version, prompt hash, draw index and call parameters. `make_all.py` re-scores from it, so the paper's numbers do not need a GPU.
- With the cache present, steps 6 to 8 need no GPU and no network.
- Scores land in `outputs/scores`. Dev rows are in `outputs/scores/dev`.
- `outputs/` is not tracked in git. The cache, score tables and positive-control predictions are in the private Hugging Face dataset `Amine-CV/TypedMoral` under `model_outputs/`. Download `model_outputs/responses.sqlite` to `outputs/cache/responses.sqlite` to regenerate everything without model calls.

## What needs an API (not run)

- **Jev (`jev_1130`, version `jev-1.13.0`)**: hosted TypeSafe API, needs `TYPESAFE_API_KEY` in the environment, 3 draws per prompt. Not run: no key and no paid calls (owner decision). The adapter was tested on hand-written fixtures only. The runner refuses paid configurations unless `--allow-paid` is passed.
- **Frontier System Two models**: the planned small and large model pairs, with reasoning on and off, are not run. The only System Two configuration run is local Qwen3-0.6B with thinking off. `s2_qwen06_on` was dropped on 2026-10-25 (about 348 s per prompt, an extrapolated 520 hours for the test F1 prompts), so H3b is reported as not run.
- **Mammoth-27B** (`mammoth_27b`, `mammoth_27b_q92`): Baseten's hosted `/v1/systemone`, needs `BASETEN_API_KEY`. The `-latest` endpoint moves between deployments; the runner pins the deployment id and refuses responses from any other. Both deployments' responses are in the cache. It is a limited-access private model and the pinned deployment `w55k2yr` is retired, so its numbers can be recomputed only from the cache.
- API keys come from environment variables only. Never write them to files or logs.
