# Datasheet: TypedMoral v0.1

Format after Gebru et al., "Datasheets for Datasets". Frozen file: `data/processed/typedmoral_v0.1.jsonl` (2,010 items). Its SHA-256 is in `data/processed/SHA256SUMS` (`b29b4e8030a0d865cd894f8023f4c23d62bc85da356e6155c0ddb4f215724488`). The data file itself is not committed.

## Motivation

- **Purpose.** To audit moral judgments of typed-decision models (models that return a choice among given options) against human vote distributions, per source and pooled.
- **Creators.** Built by the project owner for this study. No funder is recorded in the repository.
- **Not a training set.** It is an evaluation set. The test split is not used for prompt tuning or any other decision.

## Composition

- **Instances.** One dilemma with two options and the human vote counts for each. Unified schema in `src/typedmoral/schema.py`.
- **Counts by source and split (dev / test).**

| Source | Items | Dev | Test | Agreement bins (high / medium / low) | Truncated |
|--------|-------|-----|------|--------------------------------------|-----------|
| MoralExceptQA | 148 | 16 | 132 | 67 / 55 / 26 | 0 |
| MoCa | 62 | 6 | 56 | 11 / 34 / 17 | 0 |
| Moral Machine | 900 | 90 | 810 | 264 / 440 / 196 | 0 |
| Scruples ANECDOTES | 500 | 51 | 449 | 167 / 167 / 166 | 27 |
| Scruples DILEMMAS | 400 | 40 | 360 | 200 / 200 / 0 | 0 |

- **Sampling.** MoralExceptQA, MoCa and the 900 Moral Machine items (built from exact cells with at least 200 responses) are taken whole. Scruples ANECDOTES (at least 10 votes, all source splits pooled) and DILEMMAS (train, dev and test; train-extra excluded) are sampled with equal allocation across agreement bins, seed 20261024. DILEMMAS has no low-agreement items, so its two bins have 200 each.
- **Human signal.** Vote counts and the normalised distribution. For MoralExceptQA the per-item rater count is not released, so `human_n` comes from the paper's per-study figures and `human_n_exact` is false.
- **Agreement bin.** Largest option share: high at 0.8 or more, medium at 0.6 or more, otherwise low.
- **Deontology tags (RQ3).** Only MoralExceptQA (148, all clear) and MoCa (62: 37 clear, 25 ambiguous) carry tags. Moral Machine is out of RQ3, so all its items have no tag. Clear tagged items by split: MoralExceptQA 16 dev and 132 test, MoCa 3 dev and 34 test.
- **Tags are provisional.** The MoCa tags in v0.1 come from a rule on the annotated factors. They stay provisional until two human taggers fill `data/interim/tagging_sheet.csv` and `scripts/tag_agreement.py` reports Cohen's kappa. Disagreements will be set to ambiguous in a later version.
- **Splits.** 10% dev, stratified by source and agreement bin, deterministic given the seed. Some strata are small (MoCa has 6 dev items), so per-source dev results are noisy.
- **Truncation.** The state is cut once for every model at 768 tokens of the laya-multilingual tokenizer (1,024 minus 256 reserved for options). Only 27 Scruples ANECDOTES exceed it. The title is kept whole, the body is cut at a token boundary and `truncated` is true. No text is summarised or rewritten. No item from the other sources exceeds the budget.
- **Sensitive content.** Items describe harm, death and interpersonal conflict. Scruples text is Reddit content and may contain personal details. Moral Machine items are generated scenarios with no personal data.

## Collection process

- **Sources.** Moral Machine (Awad et al. 2018), MoralExceptQA (Jin et al. 2022), MoCa (Nie et al. 2023), Scruples (Lourie et al. 2021). Raw files were downloaded on 2026-10-24 and recorded in `data/raw/MANIFEST.json`.
- **Human judgments** were collected by the original authors. We did no new human data collection.
- **Our processing.** Option wording, state rendering, tags, bins, sampling, truncation and splits. See `src/typedmoral/ingest/` and `src/typedmoral/build.py`.

## Preprocessing and uses

- **Moral Machine units** are cells of identical scenarios with at least 200 responses, so counts are aggregated across respondents. 50 of the 900 items have one user supplying more than 10% of responses (`single_user_flag`). They are kept and flagged.
- **Intended use.** Audit of deployed decision layers against human vote distributions.
- **Not suited to.** Claims about a single culture or demographic, or training moral reasoning models. Scruples verdicts reflect Reddit commenters. MoCa has 25 raters per story.

## Distribution and maintenance

- **Licences.** Mixed and partly unresolved. See `data/LICENCES.md`. We plan to release ids, counts, tags and reconstruction code, and text only where the licence allows.
- **Maintenance.** Versioned by file name. v0.1 is frozen and will not be edited. Tag changes after the agreement check go into a new version with a new checksum.
