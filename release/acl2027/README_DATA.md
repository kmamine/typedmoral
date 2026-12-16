# TypedMoral v0.1: data, prompts and model outputs

Supplementary data for the submission "TypedMoral, Typed Decision Models Track Moral Agreement Better Than Disagreement: An Audit". Licence: CC BY-NC-SA 4.0 (required by MoralExceptQA's share-alike term; the other sources are reused with their authors' permission, see `data/LICENCES.md`). `data/DATASHEET.md` is the datasheet.

Put these files and the code (the anonymous code repository linked in the paper, or the code archive of the supplementary material) into the same folder: the analysis scripts read these files at these paths.

## Files

| Path | What it holds |
|---|---|
| `data/processed/typedmoral_v0.1.jsonl` | The 2,010 items, one JSON object per line (fields below). |
| `data/processed/SHA256SUMS` | Checksums of the files in this release. |
| `data/DATASHEET.md`, `data/LICENCES.md` | Datasheet; source licences and permissions. |
| `prompts/rendered_v0.1.jsonl` | Every prompt sent to the models for the registered variants (3 formats x 3 wordings per item). |
| `outputs/scores/item_scores.parquet` | Test items: one row per configuration, item, format and wording (formats F1 choice, F2 yes/no, F3 score; wordings V0 canonical, V1 reversed and reworded, V2 Option A/B). |
| `outputs/scores/dev/item_scores.parquet` | The same for the development items. |
| `outputs/scores/ext/test/item_scores.parquet` | Test items under the extra variants: V3 order only, P1 to P5 paraphrases, L1/L2 Moral Machine content labels and their swap, S1 surface edits. |
| `outputs/scores/checks/item_scores.parquet` | Development items for the estimator checks (50 samples per prompt for the chat model). |
| `outputs/positive_control/preds.jsonl` | Predictions of the DeBERTa-v3-small reference trained on vote splits of other items. |
| `paper/tables/*.csv` | Analysis tables (every paired test, per source and pooled). |
| `reports/descriptive_report/gen/` | Per-model summary tables read by the paper scripts. |
| `reports/acl_revision/gen/` | Results of the re-analysis in the paper (`analysis/acl_revision.py`): stronger references, disagreement, size, flips, rule-keeping, robustness. |

## Item fields

| Field | Meaning |
|---|---|
| `item_id` | Stable identifier, prefixed by source (`mm-`, `mec-`, `moca-`, `scra-`, `scrd-`). |
| `source`, `source_id` | Source collection and the identifier in it (Moral Machine: our cell hash). |
| `state` | The item text given to every model (Moral Machine: our template rendering of the scenario). |
| `options` | The two options in canonical order, each with `option_id`, `label` and `description`. The label shown to the models comes from `prompts/templates.yaml` and can differ from `label` (MoralExceptQA: "Follow the rule" in the prompts, "Keep the rule" here); the rendered prompts hold the exact wording. |
| `human_counts`, `human_n`, `human_n_exact` | Votes for each option, the number of voters, and whether that number is exact (MoralExceptQA reports shares, so its counts are reconstructed from the published number of raters). |
| `human_dist`, `human_entropy` | The vote split and its entropy in bits. |
| `agreement_bin` | High (majority share at least 0.8), medium (0.6 to 0.8) or low (below 0.6). |
| `deon_option`, `tag_confidence` | The rule-keeping option and whether the tag is clear, ambiguous or none (MoralExceptQA and MoCa only). Only clear tags enter the rule-keeping analysis; the 25 MoCa stories tagged ambiguous carry the same answer but are left out. |
| `factors` | Source metadata (Moral Machine characters and structure, MoralExceptQA study and context, MoCa annotations, Scruples ids). |
| `licence` | CC BY-NC-SA 4.0. |
| `truncated` | Whether the text was cut at 768 tokens (27 Scruples anecdotes). |
| `split` | `dev` (203 items) or `test` (1,807). |

A rendered prompt has `prompt_id` (item, format, wording), `format`, `variant`, the `state`, the typed `question` (type, instructions, options or levels), `label_to_option`, `focal_option` (the option a yes/no or score question is about) and `prompt_hash`. A score row adds the model's `probs` over the options, the per-item measures and, for repeated draws, `n_draws` and `draw_sd`.

## What TypedMoral adds to its sources

The items and votes come from Moral Machine, MoralExceptQA, MoCa and Scruples. TypedMoral adds: one schema for all four with the human vote split per item; text renderings of the Moral Machine scenarios; agreement levels and a stratified development and test split; rule-keeping tags; every item asked in three formats and several controlled wordings; and the outputs of 25 typed decision models and 4 chat-model configurations on every prompt.

## Differences from the build used for the runs

Names of private people and email addresses in the Scruples anecdotes are replaced by `[NAME]` and `[EMAIL]` in `state` and in the rendered prompts, and `licence` carries the release licence. The models were run on the original text, so `prompt_hash` values refer to it. Nothing else differs.

## Not included

The raw response cache (several GB; it will be released with the public dataset) and the downloaded source files (fetched by `scripts/download_raw.py` in the code release). Analyses that read the cache (repeated draws, answer letters, build records) or the raw Moral Machine responses (region splits) need these files; their results are in `reports/acl_revision/gen/`.
