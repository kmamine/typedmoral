# Handoff: hosted typed models through OpenRouter

Written 2026-11-26 for continuing the work on another machine. Read `CLAUDE.md` first; its rules apply (pilot before any full run, cache every call, keys only from the environment, no test-split tuning).

## Goal

Add five hosted typed models to the audit, asked exactly like Mammoth-27B, so the paper rests on more than one hosted model. Prices from the owner's table (not yet checked against OpenRouter's pages):

| Model | OpenRouter id | Input price per 1M tokens |
|---|---|---|
| Jev 1.14 | `typesafe/jev-1.14` | $0.042 |
| Liquid AI d1-ultra | `liquid/d1-ultra` | $0.042 |
| Microsoft-Decision-1.1 | `microsoft/microsoft-decision-1.1` | $0.042 |
| Gemini Decision 1 | `google/gemini-decision-1` | $0.10 |
| GPT-6 Luna Decisions | `openai/gpt-6-luna-decisions` | $0.10 |

Output is free. Measured on Mammoth-27B's cache (same request format): 14,066 core prompts (F1/F2/F3 x V0/V1/V2, dev and test) and 33,950 extension prompts (V3, P1 to P5, S1 memorisation, Moral Machine L1/L2), 277 input tokens on average. Estimated cost for everything: about $5.40 (Jev with 3 draws, the others with 1), $12.90 if every model needs 3 draws; allow 30% for tokenizer differences.

## Open decision

The project pins Jev at `jev-1.13.0` (`config/models.yaml`, `jev_1130`, and `CLAUDE.md`); OpenRouter offers 1.14. The owner decides whether to switch, and the pin must then change in both places.

## Set up the new machine

1. `git clone https://github.com/kmamine/typedmoral` and `git checkout paper-v2`.
2. Environment: `uv sync` (or a conda env plus `UV_PROJECT_ENVIRONMENT=<env> uv sync --frozen --inexact`, see `release/REPRODUCE.md`). The lock fixes package versions that are part of cache keys.
3. Restore the files git leaves out from the private dataset (needs a Hugging Face token with access):
   `hf download Amine-CV/TypedMoral --repo-type dataset --local-dir hf_backup --include "backup/*"`, then copy each `hf_backup/backup/<path>` to `<path>` in the repository. `backup/SHA256SUMS` lists the expected checksums; the frozen item file must hash to `b29b4e80...4724488`.
4. Put `OPENROUTER_API_KEY` in `.env` (never in a tracked file). `scripts/run_with_env.py .env <typedmoral.run arguments>` loads `.env` into the process without printing it.

## What to build

1. **Adapter.** OpenRouter exposes the System One format at `POST https://openrouter.ai/api/v1/systemone` (per `reports/System One model candidates.md`). `BasetenAdapter` in `src/typedmoral/adapters/jev.py` already speaks this format to Baseten; an OpenRouter adapter is the same with OpenRouter's URL, `OPENROUTER_API_KEY` and the model id. Record the date and any version the response reports, since hosted models are not frozen.
2. **Response semantics.** Vendors differ (see the candidates report): some return the expected level for scores and others the top level; confidence formulas differ. The pilot must show that every model returns a probability per option for F1 and per level for F3, and P(yes) for F2. If one does not, its F2 or F3 results cannot be used; say so.
3. **Registry.** One entry per model in `config/models.yaml`, `model_class: S1`, `paid: true`, formats F1, F2, F3. Draws: Jev 3 (project rule); the others 1 if a determinism pilot (3 repeats of 50 dev prompts, as done for Mammoth-27B) shows identical answers, else 3.
4. **Tests** with recorded fixture responses, as for the other adapters (`tests/adapters/`).
5. **Concurrency** (optional): the runner sends requests in parallel only for adapters with `sample_all` and `max_concurrency`; without it, expect about 4 to 7 hours per model and answer round at Mammoth-27B's 0.3 s per call.

## Order of work

1. 50-item pilot per model (`python -m typedmoral.run --models <key> --pilot --items 50 --allow-paid ...`), plus the determinism check. Report cost and time to the owner and wait for the go-ahead.
2. Full runs: core grid first, then the extension variants (the run queue in `scripts/run_local_queue.sh` shows the variant lists).
3. `python analysis/make_all.py --final`, then `python analysis/paper_figures.py`. Add the new keys to `ORDER`, `NAME` and `COL` in `analysis/paper_figures.py` (and `analysis/plain_figures.py`).
4. Paper (`paper/tmlr/` is the master copy): title ("Seven" becomes the new count), setup (model list, query dates), every results paragraph that names the typed models, limitations (Jev now tested), the appendix tables, and the plain-language version in `paper/plain/`.
5. Rebuild the supplement (`scripts/make_supplement.py`) and back up the new cache (`scripts/backup_hf.py`, private repository only).

## Still open, independent of this

- Second reader for MoCa: 5 of 62 stories answered so far (`release/tagging/answers/` on the original server; not in the backup). See `paper/tmlr/SUBMISSION_CHECKLIST.md`.
- Before any public data release: build it with `scripts/export_hf.py` (masked) into a NEW public repository. Never make `Amine-CV/TypedMoral` public: its history holds unmasked text.
