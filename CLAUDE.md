# CLAUDE.md

Guidance for Claude when working in this repository.

## Project

**TypedMoral**: an audit of the moral priors of System One (typed decision) models such as TypeSafe's Jev and Convai's Laya, measured against real human judgment distributions on moral dilemmas, and compared with System Two (generative) LLMs.

The full study design lives in `specs.md`. It is the source of truth. If anything here conflicts with `specs.md`, follow `specs.md` and flag the conflict.

Owner: Mohamed Amine Kerkouri. Goal: arXiv preprint plus a public Hugging Face dataset in about 4 weeks.

## Core research questions (short form)

1. Do model probabilities match human vote distributions?
2. Are models uncertain where humans disagree?
3. Do System One models lean more deontological than System Two LLMs? Does reasoning reduce that lean?
4. How much do wording and option order change decisions?
5. Are answers consistent across Choice, Noul (yes/no) and Score formats?

## Working rules

### Scope
- Only implement what the owner explicitly asks for in the current task. Do not add features, scripts, analyses or refactors that were not requested.
- If a task seems to need something outside its scope, stop and ask before doing it.
- Do not change the study design (hypotheses, metrics, splits, thresholds) without the owner's explicit approval. Propose changes in a short note instead.

### Data integrity
- Raw downloaded data is read-only. Never modify files in the raw data folder.
- The test split is never used for prompt tuning, temperature fitting or any decision. Only the dev split may be used for that.
- Never summarise, paraphrase or rewrite dilemma text with an LLM. Truncation rules are defined in `specs.md` section 4.6.
- Record licence information for every item. Do not publish any text whose licence has not been checked (see `specs.md` section 3.2).

### Model calls
- Cache every model response, keyed by model, version, prompt hash and draw index. Never re-query a cached call.
- Before any full run, do a 50-item pilot and report the estimated cost and time. Wait for the owner's go-ahead.
- Pin model versions (for Jev: `jev-1.13.0`). Log model name, version, date and parameters for every call.
- Jev is non-deterministic: 3 draws per prompt unless the pilot shows more are needed.
- API keys come from environment variables only. Never write keys into files, logs or notebooks.

### Hardware
- Local GPU has 4 GB VRAM.
- Laya checkpoints (421M and 322M) run locally in fp16.
- The open LLM baseline (Qwen 3B or 4B class) runs locally in 4-bit only.
- Anything 7B or larger goes through an API or Colab, never the local GPU.
- Use small batch sizes and check memory before long local runs.

### Reproducibility
- Fixed seeds everywhere.
- Every table and figure in the paper must be reproducible from cached outputs by a notebook or script in the repository.
- Keep a short run log (date, what ran, on what, any issues) in `logs/RUNLOG.md`.

### Statistics
- Report 95% bootstrap confidence intervals (10,000 resamples over items) for headline numbers.
- Use paired tests on the same items and Holm correction within each hypothesis family, as defined in `specs.md` section 7.3.
- Report ECE against majority labels only alongside distribution-aware metrics, and always note its limitation on disagreement data.
- Report results per source as well as pooled. Moral Machine must not silently drive pooled conclusions.

## Suggested repository layout

```
data/
  raw/            # downloaded sources, read-only
  interim/        # unified schema, before prompt rendering
  processed/      # final benchmark items with splits
prompts/          # rendered prompts per format and framing variant
outputs/
  cache/          # raw model responses
  scores/         # per-item metrics
analysis/         # notebooks for every table and figure
paper/            # draft, figures, bibliography
logs/
  RUNLOG.md
specs.md
CLAUDE.md
```

## Writing style (paper, dataset card, README)

- Direct and plain. No hype.
- No em-dashes. Use commas, colons or separate sentences.
- Avoid AI-sounding phrasing (for example "delve", "crucial", "landscape", "it is worth noting").
- Present this as an audit of deployed decision layers, not as a claim that classifiers should make moral decisions.
- State limitations clearly (see `specs.md` section 9).

## Communication with the owner

- Lead with the result or the problem, then details.
- Critique first: flag weaknesses, risks and threats to validity before strengths.
- When something fails or a number looks suspicious, say so plainly rather than working around it silently.
