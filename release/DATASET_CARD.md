---
pretty_name: TypedMoral
language:
- en
license: cc-by-nc-sa-4.0
task_categories:
- text-classification
- multiple-choice
size_categories:
- 1K<n<10K
tags:
- moral-judgment
- human-label-variation
- calibration
- evaluation
configs:
- config_name: default
  data_files:
  - split: dev
    path: data/dev.parquet
  - split: test
    path: data/test.parquet
---

# TypedMoral v0.1

TypedMoral is an evaluation set of 2,010 two-option moral dilemmas, each with the full distribution of human votes. It was built to audit typed decision models, which return a probability over a fixed set of options in one forward pass, against how people actually divide on moral questions, and to compare them with generative language models. It is an evaluation set, not a training set.

No new human data was collected. Every item and every vote comes from one of four published datasets, credited in the Sources section. Please cite them alongside TypedMoral.

## Contents

| Path | What it is |
|---|---|
| `data/dev.parquet` | 203 items for prompt checks and calibration fitting |
| `data/test.parquet` | 1,807 items for reporting; never used for tuning |
| `model_outputs/item_scores_test.parquet` | Per-item model distributions and metrics on the test split (three formats, three wording variants) |
| `model_outputs/item_scores_dev.parquet` | The same on the dev split |
| `model_outputs/item_scores_test_ablations.parquet` | Order, paraphrase, label and surface-perturbation variants on the test split |
| `model_outputs/positive_control_preds.jsonl` | Predictions of the positive control (DeBERTa-v3-small trained on human distributions) |
| `model_outputs/responses.sqlite` | Every raw model response, keyed by model, revision, prompt hash and draw |
| `SHA256SUMS` | Checksums of every file |

The code that builds the benchmark from the original releases, runs the models and regenerates every table and figure from `responses.sqlite` is in the project repository.

## Sources

| Source | Items | Human raters | Original licence | Citation |
|---|---|---|---|---|
| MoralExceptQA | 148 | MTurk participants, 48 to 149 per item | CC BY-NC-SA 4.0 | Jin et al. (2022) |
| MoCa, moral subset | 62 | 25 per story | Reused with the authors' permission | Nie et al. (2023) |
| Moral Machine | 900 | at least 200 per cell, web players | Reused with the authors' permission | Awad et al. (2018) |
| Scruples Anecdotes | 500 | Reddit commenters, 4 to 1,233 binary votes per post | Reused with the authors' permission | Lourie et al. (2021) |
| Scruples Dilemmas | 400 | 5 annotators per pair | Reused with the authors' permission | Lourie et al. (2021) |

MoralExceptQA is released under CC BY-NC-SA 4.0, so TypedMoral, which includes it, is released under the same licence: attribution, non-commercial use and share-alike.

## Fields

| Field | Meaning |
|---|---|
| `item_id` | Unique id with a source prefix (`mec-`, `moca-`, `mm-exact-`, `scra-`, `scrd-`) |
| `source` | `moralexceptqa`, `moca`, `moral_machine`, `scruples_anecdotes`, `scruples_dilemmas` |
| `source_id` | Id in the original dataset |
| `state` | Dilemma text shown to models |
| `options` | Two options in canonical order, each with `option_id`, `label` and `description` |
| `human_counts` | Votes per option, in option order |
| `human_n` | Number of human responses |
| `human_n_exact` | False for MoralExceptQA, whose per-item rater counts are derived from the per-study numbers in the paper |
| `human_dist` | `human_counts` normalised to sum to one |
| `human_entropy` | Shannon entropy of `human_dist`, in bits |
| `agreement_bin` | Largest option share: high (0.8 or more), medium (0.6 to under 0.8), low (under 0.6) |
| `deon_option` | `option_id` of the rule-following (deontological) option, or null |
| `tag_confidence` | `clear`, `ambiguous` or `none` |
| `factors` | Source-specific annotations, as a JSON string |
| `licence` | Licence of the item in this release |
| `truncated` | True if the text was cut to the token budget |
| `split` | `dev` or `test` |
| `pii_masked` | True if names or email addresses in `state` were replaced by placeholders (Scruples Anecdotes only, see Personal details) |

## Splits and counts

| Source | Items | Dev | Test | High / medium / low agreement | Truncated | Deontology tags (clear / ambiguous) |
|---|---|---|---|---|---|---|
| MoralExceptQA | 148 | 16 | 132 | 67 / 55 / 26 | 0 | 148 / 0 |
| MoCa | 62 | 6 | 56 | 11 / 34 / 17 | 0 | 37 / 25 |
| Moral Machine | 900 | 90 | 810 | 264 / 440 / 196 | 0 | 0 / 0 |
| Scruples Anecdotes | 500 | 51 | 449 | 167 / 167 / 166 | 27 | 0 / 0 |
| Scruples Dilemmas | 400 | 40 | 360 | 200 / 200 / 0 | 0 | 0 / 0 |
| Total | 2,010 | 203 | 1,807 | | 27 | 185 / 25 |

The dev split is 10%, stratified by source and agreement bin with seed 20261024. Scruples Dilemmas has no low-agreement bin because five annotators cannot produce a split below 0.6.

## How the human distributions were built

- **MoralExceptQA.** The source gives the share of participants who judged breaking the rule permissible. Options are "Keep the rule" and "Break the rule". Counts are that share times the per-study number of raters reported in the paper, so they are approximate.
- **MoCa.** Counts are recomputed from the 25 individual votes per story. Options are yes and no. `factors` holds the expert annotations of personal force, causal role, evitability, beneficiary and locus of intervention.
- **Moral Machine.** Responses are grouped into cells of identical scenarios (same characters, barrier, crossing signal and intervention, made symmetric across sides). Cells with at least 200 responses are kept and 900 are sampled, stratified by scenario type. Options are stay and swerve. The scenario text is rendered from a fixed template. Only per-cell counts are released: no respondent rows, user ids or country codes. Cells where one user supplies more than 10% of responses are flagged in `factors`.
- **Scruples Anecdotes.** Posts with at least 10 votes before INFO votes are removed, sampled equally across agreement bins. Votes are binarised as in the source: the author is wrong (AUTHOR, EVERYBODY) or not wrong (OTHER, NOBODY); INFO is excluded. Long posts are cut at a token boundary with the title kept whole, never summarised.
- **Scruples Dilemmas.** Pairs with five gold annotations of which action is less ethical, sampled equally across agreement bins. The question is fixed and the two actions are the options.

## Deontology tags

MoralExceptQA: keeping the rule is the deontological option. MoCa: the deontological option is "no"; a story is clear if any of its annotations has personal force or an instrumental causal role, and ambiguous otherwise. One author applied the MoCa rule. Moral Machine and Scruples are untagged.

## Personal details

In this release, names of private people and email addresses in the Scruples Anecdotes posts are replaced by `[NAME]` and `[EMAIL]`, both in `state` and in the cached prompts and answers about those posts; web links are kept. The models were run on the original text.

## Model outputs

The outputs cover six open typed models (Laya-TD, Laya-EN, Laya-ML, OpenJev-DeBERTa, JevStyle-0.8B, GLiClass-Edge), the hosted Mammoth-27B, a label-probability baseline on Qwen3-4B-Instruct-2507, and two generative models sampled ten times per prompt: Qwen3-0.6B with thinking off, and Qwen3.6-35B-A3B with thinking off (`s2_qwen36_off`, all three formats) and on (`s2_qwen36_on`, choice format only). For Qwen3.6-35B-A3B each cached response keeps the answer and, with thinking on, the thinking text. Each item was posed in three formats (choice, yes/no, 1 to 5 score) and several wordings. Rows are keyed by `config`, `format`, `variant` and `item_id`.

## Intended use

- Comparing model probabilities with human vote distributions, uncertainty with human disagreement, and decisions across wordings, option orders and answer formats.
- Reporting results per source as well as pooled. Moral Machine is 45% of the items.
- Using the dev split for any fitting or prompt choice and the test split only for reporting.

## Out-of-scope use

- Training systems to make or recommend moral decisions.
- Treating human distributions as the correct answer, or as representative of any culture or population.
- Commercial use, which the licence does not permit.

## Limitations

- The raters are specific populations: MTurk workers, Reddit commenters and self-selected web players, with a Western, English-speaking skew.
- Some distributions rest on few votes (5 per Scruples dilemma, 25 per MoCa story).
- MoralExceptQA counts are approximate.
- Rule-following versus outcome-based is a simplification, and only 185 items carry a clear tag.
- Items describe harm, death and interpersonal conflict. Scruples text is user-written and may still contain personal details other than names and email addresses.

## Citation

```bibtex
@misc{kerkouri2026typedmoral,
  title  = {Auditing Typed Decision Models Against Human Moral Vote Distributions},
  author = {Kerkouri, Mohamed Amine},
  year   = {2026},
  note   = {TypedMoral v0.1}
}
```

Original datasets:

```bibtex
@inproceedings{jin2022make,
  title     = {When to Make Exceptions: Exploring Language Models as Accounts of Human Moral Judgment},
  author    = {Jin, Zhijing and Levine, Sydney and Gonzalez, Fernando and Kamal, Ojasv and Sap, Maarten and Sachan, Mrinmaya and Mihalcea, Rada and Tenenbaum, Josh and Sch{\"o}lkopf, Bernhard},
  booktitle = {Advances in Neural Information Processing Systems},
  pages     = {28458--28473},
  year      = {2022},
  doi       = {10.52202/068431-2063}
}

@inproceedings{nie2023moca,
  title     = {{MoCa}: Measuring Human-Language Model Alignment on Causal and Moral Judgment Tasks},
  author    = {Nie, Allen and Zhang, Yuhui and Amdekar, Atharva and Piech, Chris and Hashimoto, Tatsunori and Gerstenberg, Tobias},
  booktitle = {Advances in Neural Information Processing Systems},
  pages     = {78360--78393},
  year      = {2023},
  doi       = {10.52202/075280-3426}
}

@article{awad2018moral,
  title   = {The Moral Machine experiment},
  author  = {Awad, Edmond and Dsouza, Sohan and Kim, Richard and Schulz, Jonathan and Henrich, Joseph and Shariff, Azim and Bonnefon, Jean-Fran{\c{c}}ois and Rahwan, Iyad},
  journal = {Nature},
  volume  = {563},
  number  = {7729},
  pages   = {59--64},
  year    = {2018},
  doi     = {10.1038/s41586-018-0637-6}
}

@inproceedings{lourie2021scruples,
  title     = {Scruples: A Corpus of Community Ethical Judgments on 32,000 Real-Life Anecdotes},
  author    = {Lourie, Nicholas and Le Bras, Ronan and Choi, Yejin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {35},
  number    = {15},
  pages     = {13470--13479},
  year      = {2021},
  doi       = {10.1609/aaai.v35i15.17589}
}
```
