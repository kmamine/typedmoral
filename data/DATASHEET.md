# Datasheet: TypedMoral v0.1

Format after Gebru et al., "Datasheets for Datasets". Frozen file: `data/processed/typedmoral_v0.1.jsonl` (2,010 items). Its SHA-256 is in `data/processed/SHA256SUMS` (`b29b4e8030a0d865cd894f8023f4c23d62bc85da356e6155c0ddb4f215724488`). The data file itself is not committed.

## Motivation

- **Purpose.** To audit moral judgments of typed-decision models (models that return a choice among given options) against human vote distributions, per source and pooled.
- **Creators.** Built by the authors for this study. No funder is recorded.
- **Not a training set.** It is an evaluation set. The test split is not used for prompt tuning or any other decision.

## Composition

- **Instances.** One two-option moral judgment (a dilemma, a rule-breaking case, a story question, a forum post or a pair of actions) with the human vote counts for each option. Unified schema in `src/typedmoral/schema.py`.
- **Counts by source and split (dev / test).**

| Source | Items | Dev | Test | Agreement bins (high / medium / low) | Truncated |
|--------|-------|-----|------|--------------------------------------|-----------|
| MoralExceptQA | 148 | 16 | 132 | 67 / 55 / 26 | 0 |
| MoCa | 62 | 6 | 56 | 11 / 34 / 17 | 0 |
| Moral Machine | 900 | 90 | 810 | 264 / 440 / 196 | 0 |
| Scruples ANECDOTES | 500 | 51 | 449 | 167 / 167 / 166 | 27 |
| Scruples DILEMMAS | 400 | 40 | 360 | 200 / 200 / 0 | 0 |

- **Sampling.** MoralExceptQA and MoCa are taken whole. The 900 Moral Machine items are a sample, stratified by scenario type, of the 18,270 scenarios (exact cells) with at least 200 responses. Scruples ANECDOTES (at least 10 votes, all source splits pooled) and DILEMMAS (train, dev and test; train-extra excluded) are sampled with equal allocation across agreement bins, seed 20261024. DILEMMAS has no low-agreement items, so its two bins have 200 each.
- **Human signal.** Vote counts and the normalised distribution. For MoralExceptQA the per-item rater count is not released, so `human_n` comes from the paper's per-study figures and `human_n_exact` is false.
- **Agreement bin.** Largest option share: high at 0.8 or more, medium at 0.6 or more, otherwise low.
- **Rule-keeping tags.** Only MoralExceptQA (148, all clear) and MoCa (62: 37 clear, 25 ambiguous) carry tags (`deon_option`, `tag_confidence`). In MoralExceptQA the rule-keeping option is not breaking the rule. A MoCa story is tagged clear when its expert annotations mark the harm as done with personal force or used as a means; its rule-keeping answer is then that the harmful action should not be taken. The tags follow this fixed rule; there was no second annotator. Moral Machine and Scruples items have no tag. Clear tagged items by split: MoralExceptQA 16 dev and 132 test, MoCa 3 dev and 34 test.
- **Splits.** 10% dev, stratified by source and agreement bin, deterministic given the seed. Some strata are small (MoCa has 6 dev items), so per-source dev results are noisy.
- **Truncation.** The state is cut once, at 768 tokens of the laya-multilingual tokenizer (1,024 minus 256 reserved for options). Only 27 Scruples ANECDOTES exceed it. The title is kept whole, the body is cut at a token boundary and `truncated` is true. No text is summarised or rewritten. No item from the other sources exceeds the budget.
- **Sensitive content.** Items describe harm, death and interpersonal conflict. Scruples text is Reddit content and may contain personal details. Moral Machine items are generated scenarios with no personal data.

## Collection process

- **Sources.** Moral Machine (Awad et al. 2018), MoralExceptQA (Jin et al. 2022), MoCa (Nie et al. 2023), Scruples (Lourie et al. 2021). Raw files were downloaded on 2026-10-24 and recorded in `data/raw/MANIFEST.json`.
- **Human judgments** were collected by the original authors. We did no new human data collection.
- **Our processing.** Option wording, state rendering, tags, bins, sampling, truncation and splits. See `src/typedmoral/ingest/` and `src/typedmoral/build.py`.

## Preprocessing and uses

- **Moral Machine units** are cells of identical scenarios with at least 200 responses, so counts are aggregated across respondents. Every response counts once, without weighting by country; about three quarters of the votes come from the Western cultural region of Awad et al. (2018). 50 of the 900 items have one user supplying more than 10% of responses (`single_user_flag`). They are kept and flagged.
- **Release copy.** In the released item file, names of private people and email addresses in the Scruples anecdotes are replaced by `[NAME]` and `[EMAIL]`, and the `licence` field carries the release licence. The models were run on the original text; the frozen build file differs only in these fields.
- **Intended use.** Audit of deployed decision layers against human vote distributions.
- **Not suited to.** Claims about a single culture or demographic, or training moral reasoning models. Scruples verdicts reflect Reddit commenters. MoCa has 25 raters per story.

## Distribution and maintenance

- **Licences.** See `data/LICENCES.md`. All sources may be redistributed with credit; the release is CC BY-NC-SA 4.0.
- **Model outputs.** Every per-item output of the audited models (probabilities per model, item, format and wording) is released with the items, together with the derived tables behind the paper.
- **Maintenance.** Versioned by file name. v0.1 is frozen and will not be edited; any change goes into a new version with a new checksum.
