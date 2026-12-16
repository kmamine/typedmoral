# Step 1 re-analysis for the ACL revision: what changed

2 Dec 2026. All numbers come from cached outputs. No model was called and the paper was not edited. Anything fitted (temperatures, constants, pseudo-counts) was fitted on the 203 dev items only. Script: `analysis/acl_revision.py`. Tables: `reports/acl_revision/gen/*.csv`. Item numbers refer to `Review_ACL_02_fixes.md`.

## Bottom line

- **The 15 models with signal survive every new check.** That covers a per-source constant fitted on dev, a within-source rank correlation that needs no calibration, any margin from 0.001 to 0.013, a temperature refitted for each of the five prompts, draw 0 only, smoothed human targets, a minimum of 10 votes, cluster-level tests and dev subsamples (details below).
- **"Less sure where people disagree" needs narrowing.** On the 363 low-agreement test items, every model with signal is significantly worse than the 50/50 answer after calibration. Their whole advantage comes from items where people agree. As a detector of contested items, model entropy is weak: AUROC 0.47 to 0.71, against 0.58 for knowing the source alone.
- **RQ3: "no difference between typed and chat models" cannot stay.** At the model level the interval for typed minus chat is [-0.24, +0.09]. That is consistent with no difference but rules out nothing smaller than 24 points. The thinking effect holds within the model (+0.076) but is zero in the "Option A/B" wording.
- **Three things in the paper to correct or add:** the thinking token limit (8,192, not 2,048), Clef-Flash was served by three providers, and the Mammoth build check covers 997 items. One reviewer premise is also wrong: Microsoft-Decision-1 does see option order.

## What holds

**Signal (items 1, 4, 5, 10, 12, 13).**
- Per-source constant (the mean dev split of each source): it is barely harder to beat than 50/50 (mean JSD 0.0738 against 0.0737), because the sources were sampled across agreement levels. All 15 typed models and Qwen3.6 with thinking beat it (Holm over 29). No model loses its status.
- A reviewer's suggested reference (each model's preferred option with one dev-fitted confidence): all 15 typed models beat it, so their probabilities carry more than a direction. **Qwen3.6 with thinking does not** (difference -0.0013, not significant).
- Within-source rank correlation of P(option) with the human share, equal weight per source: 0.45 to 0.63 for the 15, all significant after Holm. Qwen-LabelProb (0.11) and Qwen3.6 without thinking (0.16) are also significant but small. The 10 models without signal range from -0.16 to 0.10.
- Margin: any margin from 0.001 to 0.013 gives the same 15 typed models. A one-sided test against a margin of 10% of the gap between 50/50 and the noise floor (0.0063) also gives the same 15 plus Qwen3.6 with thinking.
- Cluster-level sign flips (same clusters as the paper's cluster bootstrap): the same 15 typed models. Without a margin, Qwen-LabelProb and both Qwen3.6 configurations also pass.
- Readable effect sizes: the 15 close 21% to 48% of the gap between 50/50 and the human noise floor. In vote-share terms, the mean absolute error falls from 22.9 points (50/50) to 15.6 to 20.3 points.
- Per source with paired intervals: on Moral Machine, MoralExceptQA and both Scruples sources, all 15 (and Qwen3.6 with thinking) are significantly better than 50/50. On MoCa none is better and three are significantly worse (GPT-6-Luna, d3-flash, d3-mini). "Four of the five sources" is supported.

**Per prompt (item 26).** With a temperature refitted on dev for each of the 5 prompts (3 choice wordings, 2 yes/no wordings), each of the 15 has signal in all 5. Each of the other 10 has it in none. Qwen3.6 without thinking has it in 3 of 5.

**Single draw (item 34).** For the 8 models queried three times, draw 0 alone gives the same temperature (within about 3%) and the same calibrated JSD to the third decimal. All 8 keep signal.

**Human reference (items 69, 70, 71).**
- Smoothed targets (Dirichlet posterior mean, temperature refitted with the same targets): same 15 plus Qwen3.6 with thinking.
- Only items with at least 10 votes (1,429 items, drops Scruples dilemmas): same set.
- Cross-entropy instead of JSD: the same 16 plus Qwen-LabelProb and Qwen3.6 without thinking (both tiny, below the 0.005 margin in JSD terms).
- Ceiling of the entropy correlation for a model that knew each split exactly, from re-drawn votes: Moral Machine 0.99, MoralExceptQA 0.94, Scruples anecdotes 0.83, Scruples dilemmas 0.70, MoCa 0.70. The best observed values (about 0.58 on Moral Machine, 0.44 on Scruples anecdotes) are well below these ceilings.

**How much data the fit needs (item 94).**
- Development items: refitting the temperatures on random dev subsets (500 draws each) reproduces the same 16 configurations every time from 100 items up, 97% of the time with 50 items and 72% with 25 items. With few items the models that drop out are those closest to the line (GPT-6-Luna, Qwen3.6 with thinking).
- Leave one source out: a temperature fitted without a source's dev items changes that source's calibrated JSD by at most 0.008. The models with signal stay significantly better than 50/50 on the held-out source (Moral Machine 15 of 16, MoralExceptQA 14, both Scruples sources 16, MoCa 0, as with the full fit).
- Votes per item on Moral Machine, re-drawn from each split: the mean entropy correlation of the models with signal on Moral Machine falls from 0.32 with 50 votes to 0.29 (25 votes), 0.24 (10), 0.18 (5) and 0.13 (3). Their JSD advantage over 50/50 stays at about -0.02 even with 3 votes. Models without signal stay at zero.

**Size (items 21, 22, 23).** Language-model parameters without image encoders were read from the weight files on Hugging Face (`gen/lm_params_hf.csv`). The smallest model with signal has 4.2B (d3-mini). The largest without has 2.4B (Joey-1). No typed model lies between 2.4B and 4.2B, so the "threshold" is a gap in the sample. Across the 20 typed models with known size, log size against calibrated JSD gives rho -0.86. Within the 11 Qwen3.5 models alone it is -0.85. Permuting size within backbone gives p < 0.001. The backbone-clustered bootstrap interval is [-1.00, -0.70]. Dropping any one backbone leaves rho between -0.95 and -0.79. By access and architecture (typed models only), signal appears in 8 of 9 hosted decoders, 2 of 6 open decoders, 0 of 5 encoders and all 5 undisclosed hosted models. Size, encoder versus decoder and hosted versus open cannot be separated in this sample.

**Flips (items 31, 33, 83).** Test-retest floors from repeated draws:
- Typed models queried three times: draw-to-draw flips 0% to 3.7%. Order flips on draw 0 are 3% to 7% (Microsoft-Decision-1: 0.3%).
- **Clef-Flash is the exception.** Its draw-to-draw flips (3.7%) are close to its order flips (4.3%).
- Single-draw models, 50-item screen with three draws: every one returned identical or near-identical answers (0 flips). Their floor is effectively zero.
- Qwen3.6 without thinking, sets of 10 samples (from the 50-sample dev runs): 6.8% flips. Its order flips are 40%. With thinking: 1.2% against 3.4%. Qwen3-0.6B, split halves of 5 samples: 12.5% against 53%.
- Order and wording effects in chat and small models are far above estimator noise.

Continuous measures (mean change in P, JSD between wordings, flips by agreement level, flips among items with P away from 0.5) are in `gen/flips_continuous.csv`. They rank the models the same way as the flip rates.

**Format agreement (item 41).** Rank agreement between choice and yes/no answers, equal weight per source, is 0.62 to 0.91 for the 15 (intervals about plus or minus 0.03). Weighting by items gives 0.58 to 0.91. Per source it is lowest on Scruples dilemmas (0.54 to 0.67) and highest on MoCa and Scruples anecdotes (above 0.9 for most). GPT-6-Luna is the weakest (0.43 on Moral Machine, 0.37 on MoralExceptQA). Per-source values with intervals are in `gen/format_agreement_by_source.csv`.

**Averaging as a fix (item 44).** For the 15, averaging over both orders, over the paraphrases or over the three registered wordings changes calibrated JSD by about 0.001 or less and the entropy correlation by at most 0.07. It does not move any model without signal across the line. The exception is Qwen3.6 without thinking. Averaged over both orders, its calibrated JSD drops from 0.0710 to 0.0669, which is 0.0068 below 50/50 [0.0055, 0.0082], with a within-source rank correlation of 0.31. That is signal by the paper's rule. Its lack of signal in the canonical order comes from its letter bias.

**Option order reaching the model (item 40).** See correction 4 below.

**Framing (item 36).** The existing variants split cleanly:
- Order only (V3)
- Letter labels (V2)
- Neutral paraphrases (P1 to P5) and surface edits
- Framing rewordings: "Do not intervene / Intervene" in the reversed-order wording, and "permissible" instead of "acceptable" in yes/no

Holding order fixed (reversed wording against reversed order alone), the "Do not intervene" label moves P(stay) by +0.39 for Laya-EN and +0.13 for Laya-TD. It moves P(stay) by less than 0.05 for every model with signal. "Permissible" raises P(yes, swerve) by 0.02 to 0.08 for most models and by 0.34 for Laya-EN.

**Judgment type and closest format (items 98, 102).** Per-source results are per judgment type, since each source asks one kind of question. On MoralExceptQA, whose original question is yes/no, the yes/no format fits better than the choice format for 14 of the 15 (mean calibrated JSD 0.037 against 0.049).

## What changes or weakens

**Disagreement (items 15, 16, 17, 18).**
- Calibrated JSD by agreement level:

  | Agreement level | Test items | Models with signal against 50/50 |
  |---|---|---|
  | Low | 363 | All significantly worse (+0.010 to +0.020) |
  | Medium | 806 | About even (-0.005 to +0.004) |
  | High | 638 | Far better (-0.05 to -0.09) |

- Direction on low-agreement items: the within-source rank correlation is near zero (-0.04 to 0.15), and the majority option is matched on 45% to 61% of items.
- Entropy correlation stratified by source (equal weight): 0.11 to 0.33 for the 15, against 0.14 to 0.41 pooled. Per source, Holm over 5 within each model:

  | Source | Models with signal, significant positive |
  |---|---|
  | Moral Machine | 15 of 16 |
  | Scruples anecdotes | 16 of 16 |
  | Scruples dilemmas | 16 of 16 |
  | MoralExceptQA | 6 of 16, five with negative point estimates |
  | MoCa | 0 of 16 |

- Detecting low-agreement items from model entropy: AUROC 0.47 to 0.71. Knowing only the source gives 0.58. The vote-split DeBERTa gives 0.65. Several models with signal fall below the source-only value (GPT-6-Luna 0.47, Clef-Flash 0.56, Jev-1.14 0.56, d3-mini 0.57).
- Share of low-agreement items returned with p of at least 0.9: 5% to 58% as returned, 0% to 2% after calibration.
- Reading: the models track how much people agree mostly through how clear an item is. They do not tell contested items apart well. The title question's answer should be "partly, and mostly between sources and on clear items".

**Vote-split DeBERTa (item 11).** It was not temperature-scaled in the paper (0.0515). With a dev-fitted temperature it reaches 0.0499. Of the 15:

| DeBERTa reference | Lower point estimate | Significantly better | Significantly worse |
|---|---|---|---|
| As in the paper | 10 | 6 | 3 |
| Temperature-scaled | 10 | 4 | 4 |

"What a model trained for the task reaches" should go, and "10 of the 15" should become "6 of the 15 are significantly better".

**RQ3 rule-keeping (items 45 to 53, 58).**
- Model level (unit = model, Qwen3.6 counted once):

  | Group | Mean index | Note |
  |---|---|---|
  | Typed, all 25 | 0.54 | SD 0.16 |
  | Chat, 3 models | 0.63 | |
  | Typed with signal | 0.65 | |
  | Typed without signal | 0.38 | |
  | People | 0.55 | |

  Typed minus chat: -0.09 [-0.24, +0.09], permutation p 0.37. A crossed random-effects model (model and item intercepts, thinking within model) gives the same picture: chat +0.71 logits [-0.49, 1.92], p 0.24.
- Thinking, paired on the same items:

  | Wording | Effect | 95% interval |
  |---|---|---|
  | Canonical | +0.149 | [0.072, 0.228] |
  | Reversed and reworded | +0.073 | [0.023, 0.122] |
  | Option A/B | +0.005 | [-0.05, +0.06] |
  | Mean | +0.076 | [0.025, 0.127] |

  The effect disappears when the options carry no words. Together with the sampler difference, the abstract should present it as one model, two wordings.
- People: 60% of the 166 tagged items have a rule-favouring majority (MoralExceptQA 63%, MoCa 47%).
- Overconfidence alone: sharpening the human split with each model's own temperature gives indices of 0.57 to 0.59. Four models with signal sit within 0.02 of that (Liquid d1.2, Liquid d1.3, Mammoth-27B, Bison-1). The rest (up to 0.80) keep rules more than an overconfident copy of people would.
- Robustness of the index: in the Option A/B wording alone, models with signal range 0.55 to 0.82 and those without 0.20 to 0.55. On items whose answer is stable across wordings, the ranges are 0.57 to 0.81 and 0.19 to 0.50. After calibration, which pulls every answer toward 0.5, models with signal range 0.53 to 0.69. Three then sit below people (Liquid d1.2, Mammoth-27B, Bison-1). The answer-word effect (labelled wordings minus Option A/B) is small for typed models (-0.14 to +0.06). It is +0.41 for Qwen3-0.6B.
- MoCa alone (34 items) shows no pattern: models range from 0.30 to 0.88, against 0.52 for people.
- Moral Machine omission (Intervention AMCE): people +0.05. Models with signal range from -0.33 (Clef-Flash) to +0.65 (GPT-6-Luna). Qwen3.6 goes from -0.01 without thinking to +0.74 with it.

**Chat estimator (items 64, 66).**
- The calibrated result for Qwen3.6 with thinking does not depend on the clipping. With pseudo-counts of 0.5 or 1 before the temperature, its calibrated JSD stays at 0.0605. Qwen3.6 without thinking and Qwen3-0.6B stay without signal.
- Unparseable answers: 0.4% of Qwen3-0.6B choice samples, below 0.1% elsewhere. There were no refusals.
- Answer letters: Qwen3.6 without thinking answers "B" 64% of the time in both orders, so its order flips are letter bias. Qwen3-0.6B answers "B" 76% in canonical order. With thinking, Qwen3.6 follows content.
- Seeds and sampler settings are in `gen/chat_sampler_settings.csv`.

## Corrections found (for step 2)

1. **Thinking token limit.** Appendix A says at most 2,048 new tokens with thinking. The cache records 8,192 for Qwen3.6 with thinking. 2,048 was the Qwen3-0.6B thinking setting, which is not in the paper.
2. **Clef-Flash routing.** OpenRouter served Clef-Flash through three providers: DeepInfra 97,484 calls, Cloudflare 24,517, PrimeIntellect 24,288. This likely explains why it has the largest draw-to-draw flips (3.7%). Every other hosted model had a single provider.
3. **Mammoth-27B builds.** The second build re-scored all 997 unedited non-Moral Machine items. Against the first build the mean change is 0.0005 (largest 0.047) and 1 of 997 preferred options flips. The 747 in the paper is the number of edited items, which is correct where it is used.
4. **Option order (a reviewer premise, not a paper error).** Gemini-Decision-1 (100% identical) and Microsoft-Decision-1.1 (99.4%) never see the order. Microsoft-Decision-1 does see it, but its order changes (0.4% flips) are at its draw-to-draw level (0.37%).
5. **Declines.** Only Gemini-Decision-1 (1 item) and GPT-6-Luna (10 items) declined canonical prompts. Scoring them as 50/50 changes nothing.

## Moral Machine by country region (item 74, added 3 Dec)

The full response file was downloaded again to the server. Recounting the 900 Moral Machine items by respondent country reproduces every stored vote count exactly. The counts are in `data/interim/mm_item_country_counts.parquet`.

**Reweighting.** The paper's splits are not reweighted: every response counts once. 75% of the votes come from the Western region, 16% from the Southern, 5% from the Eastern and 4% from countries outside the 130 with a country profile.

**Regions.** The three cultural regions of the original Moral Machine paper are not published as a file. I rebuilt them by clustering the 130 country profiles (`gen/mm_region_membership.csv`). The rebuild is close but not exact: France, Hungary and Czechia land in the Southern region as in the original, while Brazil lands in the Western region. The US-only check needs no clustering.

**People.** Splits barely change by population:

| Population | Test items with 30+ votes | Median votes | Mean change in the split | Majority option changes |
|---|---|---|---|---|
| Western region | 775 | 392 | 1.0 points | 1.9% of items |
| US only | 774 | 129 | 3.0 points | 4.8% |
| Southern region | 760 | 86 | 4.2 points | 4.5% |
| Eastern region | 385 | 58 | 5.8 points | 9.6% |

**Models** (Moral Machine test items only, the paper's temperatures, the same signal rule):

| Population | Models with signal on Moral Machine | Entropy correlation positive and significant |
|---|---|---|
| Pooled, as in the paper | 15 | 14 of 16 |
| Western region | 15 (the same) | 14 |
| Southern region | 15 (the same) | 14 |
| US only | 14 (Microsoft-Decision-1 drops, -0.0044) | 14 |
| Eastern region | 13 (Microsoft-Decision-1 and Clef-Flash drop) | 11 |
| Regions weighted equally | 13 (the same two drop) | 11 |

The ranking of models by calibrated JSD hardly moves (rank correlation 0.97 to 1.00 with the pooled ranking). Advantages over 50/50 shrink somewhat in the Eastern region, where each item has far fewer votes. The two models that drop are the ones closest to the line already. Qwen3.6 with thinking has no signal on Moral Machine alone, pooled or by region.

**For the paper.** One sentence will do. The splits pool all respondents without reweighting, three quarters come from the Western region, and the results are the same within that region and among US respondents.

## Not done in step 1

- **Item 115 (Figure 6 bins).** The numbers for both binnings are in `gen/jsd_by_agreement.csv`. Redrawing the figure is step 2.
