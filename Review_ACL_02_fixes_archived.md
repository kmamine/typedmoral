# Archived fixes from mock review round 2

Dec 2, 2026. These requests from `Review_ACL_02.md` need a human study, new runs on paid models (every hosted typed model is paid) or runs on the shared GPU, so they are out of scope for this submission. They are kept here for a later version or a follow-up paper. Numbers match `Review_ACL_02_fixes.md`.

## Whole items moved here

| # | Fix | Raised by | Needs | What covers it in the main list |
|---|---|---|---|---|
| 30 | Cross the Moral Machine label swap with order reversal for all models, to split P(option) into position, label and content effects | R3, R4, AC | New runs on all models, including the 14 paid hosted models | Item 28 narrows the claim to what the existing label swap shows |
| 32 | Re-query a few hundred prompts for the single-draw hosted models to measure their run-to-run flip floor | R6, R8, AC | New paid hosted runs | Item 31 gives the floor for models with repeated draws and says single-draw models have none |
| 39 | Let the Qwen chat models answer with the option label instead of a letter, to remove letter bias from their order flips | R4 | Open-model runs on the shared GPU | Item 67 qualifies the chat comparisons |
| 60 | Backbone-matched controls: open Qwen3.5 and Gemma 4 checkpoints read by label probability | R7 | Open-model runs on the shared GPU | Items 46, 56: RQ3 worded descriptively, which the AC says makes controls unnecessary |
| 61 | Check with human annotators that the rule-keeping tags capture rule-keeping | R5 | Human study | Items 50, 51 and 56 narrow how the index is read |
| 65 | Read Qwen3.6-35B-A3B through label log-probabilities over both option orders | R1, R4, R5, R6, AC | Open-model runs on the shared GPU | Items 63, 64, 67: state the clipping, calibrate after a pseudo-count, qualify the chat comparisons |
| 82 | Run one hosted model's public weights locally on the development items and compare with the cached API outputs | R8 | Open-model runs on the shared GPU | Items 79, 80, 81: build record and the measured Mammoth-27B drift |
| 103 | Two or three alternative Moral Machine renderings on a subset, scored by all models | R5 | New runs on all models, including paid hosted models | Item 102 gives the original questions next to the prompts; the Limitations already name the drawing-to-text gap |

## Options moved here (the rest of the item stays in the main list)

| # | Archived option | Needs | What stays in the main list |
|---|---|---|---|
| 35 | Cross each paraphrase with both option orders to test "order and wording act separately" | New runs on all models, including paid hosted models | Drop the sentence |
| 36 | Write new framing-neutral option labels and score them | New runs on all models, including paid hosted models | Reclassify the existing variants into neutral and framing-relevant |
| 48 | Rerun Qwen3.6-35B-A3B with and without thinking at matched sampler settings | Open-model runs on the shared GPU | State the sampler-setting confound in the abstract and Section 5.6 |
| 52 | Polarity-reversed questions on the rule-keeping items | New runs on all models, including paid hosted models | Subtract each model's answer-word bias from cached outputs |
| 75 | Measure order, wording and format effects in people | Human study | Cite work showing that people show them too |
| 84 | Re-query declined prompts to see whether declines repeat | New paid hosted runs | Break declines down and score them as 50/50 |

## If this work is picked up later

- Items 30, 35, 36, 52 and 103 could run on the open models only (d3 family, small open models, Qwen) if the shared GPU becomes available. That covers 9 of the 10 models without signal but only 2 of the 15 with signal, so it would not support a comparison between the two groups.
- Items 61 and 75 would need annotators or participants, with consent and ethics approval.
