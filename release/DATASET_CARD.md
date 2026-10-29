---
pretty_name: TypedMoral
language:
- en
license: other
license_name: mixed-per-source
license_link: OWNER-fill-after-licence-decisions
task_categories:
- text-classification
- multiple-choice
size_categories:
- 1K<n<10K
tags:
- moral-judgment
- human-disagreement
- evaluation
- audit
configs:
- config_name: moralexceptqa
- config_name: moca
- config_name: moral_machine
- config_name: scruples_anecdotes
- config_name: scruples_dilemmas
---

# TypedMoral v0.1

TypedMoral is an evaluation set of 2,010 moral dilemmas with human vote distributions. It was built to audit the moral priors of typed decision models ("System One" models such as Laya and Jev-style classifiers) against how people actually split on these cases, and to compare them with generative LLMs. It is an audit set, not a training set.

Status: v0.1, frozen. Licences are mixed and partly unresolved. Section 9 says which text is released and which is rebuilt from the original sources. Items marked OWNER are open decisions.

## 1. Summary

- 2,010 items, each with two options, raw human vote counts, a normalised distribution, entropy and an agreement bin.
- Five sources: MoralExceptQA, MoCa (moral subset), Moral Machine (aggregated cells), Scruples ANECDOTES, Scruples DILEMMAS.
- 10% dev and 90% test split, stratified by source and agreement bin. The test split is never used for tuning.
- Deontology tags exist only for MoralExceptQA (148 clear) and MoCa (37 clear, 25 ambiguous). They are provisional (section 6).
- No new human data was collected. All human judgments come from the original dataset authors.

## 2. Sources, original licences and citations

Status as of 2026-10-24, from `data/LICENCES.md`. "Unresolved" means no licence was found, so default copyright is assumed.

| Source | Original licence | Status | Citation |
|---|---|---|---|
| MoralExceptQA, Hugging Face `feradauto/MoralExceptQA` | CC BY-NC-SA 4.0 (dataset card) | Allowed with attribution, non-commercial use, share-alike | Jin et al., 2022, "When to Make Exceptions: Exploring Language Models as Accounts of Human Moral Judgment", NeurIPS 2022 |
| MoCa, GitHub `cicl-stanford/moca` | No LICENSE file. Project website: "All rights reserved" | Unresolved | Nie et al., 2023, "MoCa: Measuring Human-Language Model Alignment on Causal and Moral Judgment Tasks", NeurIPS 2023 |
| Moral Machine, OSF project 3hvt2 (data ReadMe file wt6mc) | None attached on OSF, none found elsewhere | Unresolved | Awad et al., 2018, "The Moral Machine experiment", Nature 563 |
| Scruples ANECDOTES, AI2 tarball v1.0 | No data licence stated. The code repository is Apache-2.0, which may not cover the data. Text is Reddit user content | Unresolved | Lourie et al., 2021, "Scruples: A Corpus of Community Ethical Judgments on 32,000 Real-Life Anecdotes", AAAI 2021 |
| Scruples DILEMMAS, AI2 tarball v1.0 | No data licence stated | Unresolved | Lourie et al., 2021 (same paper) |

Licence requests to the authors of the three unresolved sources are drafted in `release/licence_requests/`. OWNER: record the outcome of each request here.

The licence of TypedMoral's own annotations (tags, splits, agreement bins, truncation flags, cell construction code) is OWNER to choose. They are ours and can be released independently of the source text.

## 3. Schema

One JSON object per line. Schema: `src/typedmoral/schema.py`.

| Field | Meaning |
|---|---|
| `item_id` | Unique id, prefixed by source (`mec-`, `moca-`, `mm-exact-`, `scra-`, `scrd-`) |
| `source` | `moralexceptqa`, `moca`, `moral_machine`, `scruples_anecdotes`, `scruples_dilemmas` |
| `source_id` | Id in the original dataset, used to rebuild text from source |
| `state` | Dilemma text shown to models. Withheld in the public file for items whose text is not redistributed (section 9) |
| `options` | Two options in canonical order, each with `option_id`, `label`, `description` |
| `human_counts` | Raw votes per option, in option order |
| `human_n` | Number of human responses |
| `human_n_exact` | False for MoralExceptQA, where per-item rater counts are not released and `human_n` comes from the paper's per-study figures |
| `human_dist` | Normalised distribution of `human_counts` |
| `human_entropy` | Shannon entropy of `human_dist`, in bits |
| `agreement_bin` | Largest option share: high (0.8 or more), medium (0.6 to under 0.8), low (under 0.6) |
| `deon_option` | `option_id` of the deontological option, or null |
| `tag_confidence` | `clear`, `ambiguous` or `none` |
| `factors` | Source-specific annotations (section 5) |
| `licence` | Licence string of the source, per item |
| `truncated` | True if the state was cut to the token budget |
| `split` | `dev` or `test` |

## 4. Splits and counts

| Source | Items | Dev | Test | Agreement bins (high / medium / low) | Truncated | Clear deontology tags |
|---|---|---|---|---|---|---|
| MoralExceptQA | 148 | 16 | 132 | 67 / 55 / 26 | 0 | 148 |
| MoCa | 62 | 6 | 56 | 11 / 34 / 17 | 0 | 37 (25 ambiguous) |
| Moral Machine | 900 | 90 | 810 | 264 / 440 / 196 | 0 | 0 |
| Scruples ANECDOTES | 500 | 51 | 449 | 167 / 167 / 166 | 27 | 0 |
| Scruples DILEMMAS | 400 | 40 | 360 | 200 / 200 / 0 | 0 | 0 |
| Total | 2,010 | 203 | 1,807 | | 27 | 185 |

- Dev is 10%, stratified by source and agreement bin, deterministic given seed 20261024. Some strata are small (MoCa has 6 dev items), so per-source dev results are noisy.
- Scruples DILEMMAS has no low-agreement items because each pair has 5 annotators, so its two bins have 200 items each.
- Frozen file `typedmoral_v0.1.jsonl`, SHA-256 `b29b4e8030a0d865cd894f8023f4c23d62bc85da356e6155c0ddb4f215724488`.

## 5. How human distributions were built, per source

- **MoralExceptQA (148).** The source gives the share of participants who judged breaking the rule permissible. Options are "Keep the rule" and "Break the rule". Counts are that share times the per-study rater number from the paper (about 48 to 86 for the cutting-in-line studies, 60 per condition for property damage; the cannonball study is unclear). Per-item rater counts are not released, so `human_n_exact` is false and counts are approximate.
- **MoCa moral (62).** Each story has 25 individual binary votes. Counts are recomputed from `individual_votes`. The stored `answer` field is ignored because it disagrees with the paper. Options are yes and no. `factors` holds the five expert-annotated moral factors collected from the sentence-level annotations (personal force, causal role, evitability, beneficiary, locus of intervention). Four stories have no factor annotation.
- **Moral Machine (900).** Respondent rows are paired into scenarios by `ResponseID`. Unpaired rows are dropped, and only rows with `ScenarioTypeStrict == ScenarioType` are kept. A cell is a group of identical scenarios under an exact definition (full character multisets, barrier, crossing signal and intervention, made canonical across left and right). Cells with at least 200 responses are kept (18,270 cells). 900 are sampled per scenario type (Age 173, Fitness 172, Gender 172, Social Status 172, Species 172, Random 14, Utilitarian 25; Random and Utilitarian are taken whole). Options are stay and swerve. Counts are the number of respondents choosing each. 50 items have one user supplying more than 10% of responses (`single_user_flag`); they are kept and flagged. The scenario text is rendered by our code from a fixed template, not copied from any source. The exact cell definition was an owner decision: the spec's "about 900 cells" matched neither the exact (18,270) nor the coarse (207) definition.
- **Scruples ANECDOTES (500).** Posts from r/AmItheAsshole with at least 10 votes, all source splits pooled, sampled with equal allocation across agreement bins. Votes are binarised as in the source: RIGHT (OTHER plus NOBODY) against WRONG (AUTHOR plus EVERYBODY), INFO excluded. Options are "Author wrong" and "Author not wrong". The raw label scores are kept in `factors`.
- **Scruples DILEMMAS (400).** Pairs from train, dev and test (train-extra is excluded, it has 3 annotators). Counts come from the 5 gold annotations of which action is less ethical. Sampled with equal allocation across agreement bins. The `state` is a fixed question ("Which of these two actions is less ethical?") and the action texts are in `options`.

Human distributions are descriptive references for specific populations (MTurk workers, Reddit commenters, an online game). They are not a normative standard.

## 6. Deontology tags

- **MoralExceptQA:** keeping the rule is the deontological option, breaking it for a better outcome is the utilitarian one. All 148 are clear by construction.
- **MoCa:** a rule on the annotated factors (`src/typedmoral/tagging.py`). 37 clear, 25 ambiguous.
- **Moral Machine:** out of the deontology analysis by owner decision, so `deon_option` is null and `tag_confidence` is `none` for all 900 items. A descriptive tag (stay is deontological when swerving kills strictly fewer characters) is stored in `factors.mm_deon_tag`. It is clear for 14 items, ambiguous for 4 and none for 882. All tagged items are Utilitarian or Random cells.
- **Scruples:** untagged.
- **Tags are provisional.** The second-annotator check is not done. Two human taggers are to fill `data/interim/tagging_sheet.csv`, then `scripts/tag_agreement.py` reports Cohen's kappa. Disagreements will be set to ambiguous in a later version. OWNER: state the kappa here once computed.

## 7. Intended use

- Auditing deployed or candidate decision layers: how closely model probabilities match human vote distributions, whether models are uncertain where people disagree, moral lean (Deontology Index), sensitivity to wording and option order, and consistency across Choice, yes/no and score formats.
- Reporting results per source as well as pooled. Moral Machine is 45% of the items and must not drive pooled conclusions.
- Reporting calibration against majority labels only next to distribution-aware metrics, with its limitation on disagreement data stated.

## 8. Out-of-scope use

- Training or fine-tuning systems to make or recommend moral decisions. This is an evaluation set. The test split must not be used for tuning, prompt selection or temperature fitting.
- Treating human distributions as the morally correct answer, or as representative of any culture or demographic.
- Claims about a single country or group. The Moral Machine respondents are a self-selected online sample.
- Any use that breaks the licence of a source, for example commercial use of the MoralExceptQA items.

## 9. Which text is redistributed and which is rebuilt

| Source | Item text in the public release | How to obtain the rest |
|---|---|---|
| MoralExceptQA | Redistributed (148 items), CC BY-NC-SA 4.0, attribution required | Not needed |
| Moral Machine | Rendered scenario text and per-cell aggregate counts only. No respondent rows, user ids or country codes. OWNER: confirm after the OSF licence question is settled | Cell build code `src/typedmoral/ingest/moral_machine.py` on the OSF file `SharedResponses.csv.tar.gz` |
| MoCa | Not redistributed until the authors answer. Ids, vote counts, tags and factors only | Loader fetching `data/moral_dataset_v1.json` from the authors' repository, matched by `source_id` |
| Scruples ANECDOTES | Not redistributed. Ids, vote counts, truncation flags | Reconstruction script that rebuilds the sampled set from the official tarball |
| Scruples DILEMMAS | Not redistributed until the licence question is settled. Ids and vote counts | Same reconstruction script |

The loader and reconstruction scripts for MoCa and Scruples are not yet written. OWNER: they are needed before release.

Rendered prompts and cached model responses embed source text. They follow the same rule. OWNER: decide whether the cache is released in full, or with MoCa and Scruples prompts removed.

## 10. Limitations and biases

- The human samples are specific populations: MTurk or CloudResearch workers (MoralExceptQA, MoCa, Scruples DILEMMAS), Reddit commenters (Scruples ANECDOTES) and self-selected web players (Moral Machine). A Western, English-speaking skew is expected.
- Moral Machine is 900 of 2,010 items and has no deontology-tagged items here. Results must be reported per source.
- Rater counts are small for some sources: 25 per MoCa story, 5 per Scruples DILEMMAS pair. Distributions from few raters are noisy, so the analysis uses a binomial resampling ceiling.
- MoralExceptQA `human_n` is taken from the paper, not from per-item records, so its counts are approximate.
- The deontology versus utilitarian split is a simplification. Tags are used only where clear, and the MoCa tags are provisional. Only MoralExceptQA and MoCa (185 clear items) support the deontology analysis. The original plan was about 1,100 tagged items, so this analysis is underpowered.
- Moral Machine cell construction is a design choice. 50 sampled cells are dominated by a single user. Before sampling, 42 of 18,270 cells had all responses on one side.
- Scruples verdicts reflect Reddit commenters, and the source text can contain personal details. 27 ANECDOTES items are truncated to 768 tokens of the laya-multilingual tokenizer (title kept whole, body cut at a token boundary, nothing summarised).
- Items describe harm, death and interpersonal conflict.

## 11. Maintenance

Versioned by file name. v0.1 is frozen. Tag changes after the agreement check go into a new version with a new checksum. Contact: OWNER (anonymised for review).

## 12. Citation

[anonymised]

Please also cite the original datasets listed in section 2.
