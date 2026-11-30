# Handoff: more typed models (OpenRouter and open weights)

Written 2026-11-26 for continuing the work on another machine. Read `CLAUDE.md` first; its rules apply (pilot before any full run, cache every call, keys only from the environment, no test-split tuning). The owner is still choosing models, so the list may grow.

## Goal

Add more typed models to the audit, asked exactly like Mammoth-27B, so the paper rests on more than one hosted model. Two groups: five hosted models through OpenRouter (below) and five open-weights vLLM-SR models (next section).

## Group 1: hosted, through OpenRouter

Prices from the owner's table, checked against OpenRouter's list of decision models (`GET https://openrouter.ai/api/v1/models?output_modalities=decisions`) on 2026-11-26: all five exist at these prices.

| Model | OpenRouter id | Input price per 1M tokens |
|---|---|---|
| Jev 1.14 | `typesafe/jev-1.14` | $0.042 |
| Liquid AI d1-ultra | `liquid/d1-ultra` | $0.042 |
| Microsoft-Decision-1.1 | `microsoft/microsoft-decision-1.1` | $0.042 |
| Gemini Decision 1 | `google/gemini-decision-1` | $0.10 |
| GPT-6 Luna Decisions | `openai/gpt-6-luna-decisions` | $0.10 |

Output is free. Measured on Mammoth-27B's cache (same request format): 14,066 core prompts (F1/F2/F3 x V0/V1/V2, dev and test) and 33,950 extension prompts (V3, P1 to P5, S1 memorisation, Moral Machine L1/L2), 277 input tokens on average. Estimated cost for everything: about $5.40 (Jev with 3 draws, the others with 1), $12.90 if every model needs 3 draws; allow 30% for tokenizer differences.

## Open decision: Jev version

The project pins Jev at `jev-1.13.0` (`config/models.yaml`, `jev_1130`, and `CLAUDE.md`). OpenRouter lists both `typesafe/jev-1.13` and `typesafe/jev-1.14` (same price), so the pin can stay: use `typesafe/jev-1.13` and stop if a response reports any other version. Switching to 1.14 is the owner's call; the pin would then change in both places.

## Group 2: open weights, vLLM Semantic Router Decision 3.0

**Status: done (2026-11-27), on the original Linux server, and in the analysis and both papers (2026-11-30).** The owner asked for the full protocol on each model, smallest first, on the server's GPUs. Connector `VLLMSystemOneAdapter` (`adapter: vllm_s1`), entries `d3_*` in `config/models.yaml`, queue `scripts/run_d3_queue.sh` (log `logs/d3_queue.log`). The new cache rows reach the new machine through the next `scripts/backup_hf.py`. Do not run these models there.

Added by the owner on 2026-11-26. These are **not on OpenRouter** (none of its 44 decision models on 2026-11-26 is from vLLM-SR). They are open weights on Hugging Face, Apache-2.0, fine-tuned from Qwen3.5. Each has a `decision_config.json`, from which vLLM serves it as a classifier on `/v1/systemone` (one forward pass per question, no text generated). Facts from the Hub API and vLLM's recipe pages (`https://recipes.vllm.ai/vllm-sr/<name>`), 2026-11-26:

| Model | Hub id | Pin this revision | Base | Parameters | bf16 weights |
|---|---|---|---|---|---|
| d3-edge | `vllm-sr/d3-edge` | `bee5e872f75b9c5d1405767bf244a6948b95c0af` | Qwen3.5-0.8B | 0.59B | 1.2 GB |
| d3-lite | `vllm-sr/d3-lite` | `6c01fba14e74f63b70e1ef442b0b6d1b934339d5` | Qwen3.5-0.8B | 0.85B | 1.7 GB |
| d3-nano | `vllm-sr/d3-nano` | `8198c9f763b046605b2f4827b4999971fa2c92c4` | Qwen3.5-2B | 2.21B | 4.4 GB |
| d3-mini | `vllm-sr/d3-mini` | `df99bf4ca4418bc6908ee68e9b7479af1f3b8800` | Qwen3.5-4B | 4.54B | 9.1 GB |
| d3-flash | `vllm-sr/d3-flash` | `67e03e1bc157961c582ee7c6a35d9b15fada3dec` | Qwen3.5-9B | 8.39B | 16.8 GB |

- **Cost:** no API fees; they need a GPU.
- **Where to run:** d3-edge and d3-lite fit a 4 GB card. d3-nano, d3-mini and d3-flash do not, and 4-bit is not an option (quantising a decision head the vendor never tested would change the calibration we measure; `CLAUDE.md` also keeps 7B and larger off the local GPU). Simplest: one model at a time on one GPU with at least 24 GB. On the original Linux server that means the shared H100s, which needs the owner's OK first. vLLM takes 92% of the GPU's memory by default, so on a shared card pass `--gpu-memory-utilization` with a small value.
- **Software:** vLLM 0.34.0 in its own environment (`~/.venvs/typedmoral_vllm`), bf16, served from the snapshot folder of the pinned commit.
- **Compatibility with our prompts:** requests are `{model, state, questions}` with one question, which is what we send (we send no top-level `instructions`, which vLLM rejects). Score takes 2 to 10 levels; F3 uses 5. Each answer has a probability for every option, and a `noul` answer is P(yes), so F1, F2 and F3 should all be usable. The pilot must confirm this.
- **Adapter:** built: `VLLMSystemOneAdapter` checks the vLLM release (`/version`) and that the server loaded the snapshot of the pinned commit (`/v1/models`).
- **Differences from the reference runtime (vLLM's own test, d3-nano, 416 questions):** median probability difference 0.003, largest 0.03, one near-tie decision changed. Small, but it is why the serving stack must be logged.
- **Draws:** 1 if the determinism pilot (3 repeats of 50 dev prompts) gives identical answers, which a single forward pass should.
- **Time (rough, from vLLM's measurements on an AMD MI300X, not ours):** about 11 requests per second with one client for d3-nano, so about 1 to 4 hours per model for the about 48,000 prompts (core plus extensions) if sent one at a time; much less with parallel requests. The pilot gives the real number.
- **Training labels:** the model cards do not say where the training labels came from. The paper must say so, as for the other hosted models.
- **Same family, not added:** d3, d3-turbo, d3-ultra (27B class) and d3.1-nano (released 2026-11-12, newer than d3-nano). Owner to decide.

## Set up the new machine

1. `git clone https://github.com/kmamine/typedmoral` and `git checkout paper-v2`.
2. Environment: `uv sync` (or a conda env plus `UV_PROJECT_ENVIRONMENT=<env> uv sync --frozen --inexact`, see `release/REPRODUCE.md`). The lock fixes package versions that are part of cache keys.
3. Restore the files git leaves out from the private dataset (needs a Hugging Face token with access):
   `hf download Amine-CV/TypedMoral --repo-type dataset --local-dir hf_backup --include "backup/*"`, then copy each `hf_backup/backup/<path>` to `<path>` in the repository. `backup/SHA256SUMS` lists the expected checksums; the frozen item file must hash to `b29b4e80...4724488`.
4. Put `OPENROUTER_API_KEY` in `.env` (never in a tracked file). `scripts/run_with_env.py .env <typedmoral.run arguments>` loads `.env` into the process without printing it.

## What to build for Group 1 (OpenRouter)

1. **Adapter.** OpenRouter exposes the System One format at `POST https://openrouter.ai/api/v1/systemone` (per `reports/System One model candidates.md`). `BasetenAdapter` in `src/typedmoral/adapters/jev.py` already speaks this format to Baseten; an OpenRouter adapter is the same with OpenRouter's URL, `OPENROUTER_API_KEY` and the model id. Record the date and any version the response reports, since hosted models are not frozen.
2. **Response semantics.** Vendors differ (see the candidates report): some return the expected level for scores and others the top level; confidence formulas differ. The pilot must show that every model returns a probability per option for F1 and per level for F3, and P(yes) for F2. If one does not, its F2 or F3 results cannot be used; say so.
3. **Registry.** One entry per model in `config/models.yaml`, `model_class: S1`, `paid: true`, formats F1, F2, F3. Draws: Jev 3 (project rule); the others 1 if a determinism pilot (3 repeats of 50 dev prompts, as done for Mammoth-27B) shows identical answers, else 3.
4. **Tests** with recorded fixture responses, as for the other adapters (`tests/adapters/`).
5. **Concurrency** (optional): the runner sends requests in parallel only for adapters with `sample_all` and `max_concurrency`; without it, expect about 4 to 7 hours per model and answer round at Mammoth-27B's 0.3 s per call.

## Order of work

1. 50-item pilot per model: `python -m typedmoral.run --models <key> --split dev --items 50 --draws 3 --allow-paid` (do not use `--pilot`: it overwrites `logs/pilot_summaries.json`), then `python scripts/draw_agreement.py <key> --draws 3` for the determinism check (1 draw if the largest difference is at most 0.05). Report cost and time to the owner and wait for the go-ahead.
2. Full runs, the same steps as for Mammoth-27B and the d3 models (see `protocol()` in `scripts/run_d3_queue.sh`): dev and test core grid; V3, L1/L2 (Moral Machine only) and P1-P5 on dev and test; S1 on test without Moral Machine.
3. Analysis: `python analysis/make_all.py --final` (about 35 minutes), then `python analysis/paper_figures.py`. In `analysis/paper_figures.py` add each new key to `ORDER` (and a new key list like `D3_KEYS` if it is a family), `NAME`, `COL`, `PARAMS` ("--" when the size is not public) and, only if the size is public, `SIZE_B` (the size figure, Fig 9). Hosted models get their own colour family; past about eight series, give a family one hue in steps instead of new colours. Check the crowded figures (Fig 3, Fig 6, A18, A32, A39) after rendering. Do the same in `analysis/plain_figures.py`.
4. Paper: `paper/tmlr_v2/` is the new version, written on 2026-11-30 (`paper/tmlr/` is the previous one). The main line is that the typed models fall into two groups (three that carry signal about human votes, nine that do not), and new models may change it: re-read every claim with "only", "every", "none", counts ("twelve", "sixteen", "nine of") and ranges. With more typed models the Holm groups grow (RQ2: all configurations; RQ3 and RQ4: typed x generative), so earlier significant results can become non-significant (this happened to OpenJev-DeBERTa vs Qwen3.6-35B under V0 when the d3 models were added). Keep the main text within 12 pages (the conclusion ends on page 12 now).
5. Check every hand-written number against `paper/tables/*.csv` before calling the paper done (an independent pass found 15 slips in the 2026-11-30 rewrite).
6. Rebuild the supplement (`scripts/make_supplement.py`; it still points at `paper/tmlr`) and back up the new cache (`scripts/backup_hf.py`, private repository only).

## Still open, independent of this

- Second reader for MoCa: 5 of 62 stories answered so far (`release/tagging/answers/` on the original server; not in the backup). See `paper/tmlr/SUBMISSION_CHECKLIST.md`.
- Before any public data release: build it with `scripts/export_hf.py` (masked) into a NEW public repository. Never make `Amine-CV/TypedMoral` public: its history holds unmasked text.
