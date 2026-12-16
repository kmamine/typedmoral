# Fix list from mock review round 2 (Review_ACL_02.md)

Every fix requested by the nine reviewers (R1 to R9), the Area Chair (AC) and the Senior Area Chair (SAC). Duplicates are merged and the people who raised each fix are listed.

Updated Dec 2, 2026: no human studies, no new runs on paid models (every hosted typed model is paid) and no runs on the shared GPU. Items or options that need any of these are moved to `Review_ACL_02_fixes_archived.md`. Numbers are kept from the first version, so the gaps (30, 32, 39, 60, 61, 65, 82, 103) are archived items.

Difficulty: **Easy** = under a day: text, or a short script on cached outputs. **Medium** = one to a few days of analysis or writing, or cheap new runs that need a pilot. **Hard** = new GPU runs, new prompt designs sent to all models, or human data.

Type: **Text** = rewrite or add a description, nothing else changes. **Claim** = the claim is not well supported and must be reworded or narrowed. **Re-analysis** = new analysis of data and outputs already cached. **New runs** = more automated experiments; only one small run on the local 4 GB GPU remains (item 92). **Human study** = new human data.

## SAC's minimum set for a main-conference case

1. Make the abstract, Section 5.2, Discussion and Conclusion match the evidence: items 20, 28, 29, 14.
2. Correct the RQ3 inference: items 45 to 48.
3. Test "signal" against a stronger reference: items 1, 2, 4, 5.
4. Document the chat calibration step: item 63.
5. Make the resource inspectable: items 76 to 78.

## A. "Signal" and the RQ1 claims

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 1 | Define "signal" in Section 4, not only in the Figure 1 caption. Justify the 0.005 margin (for example relative to the noise floor) and show that any margin from about 0.001 to 0.013 gives the same 15 models | R3, R4, R5, R7, R8, R9, AC, SAC | Easy | Text + Re-analysis |
| 2 | Mark signal separately from significance in Table 2 (bold covers 16 typed models, signal 15; d3-nano bold at 0.074) | R3, R9, AC, SAC | Easy | Text |
| 3 | State whether each test is one- or two-sided; Figure 5 marks near-zero differences as significant while Table 2 does not | AC, R3 | Easy | Text |
| 4 | Add a per-source constant fitted on the development items as a reference in Table 2 and Figures 1a, 5 and 9b, and define signal against it. Optionally also R7's version: each model's preferred option with one constant confidence | R1, R3, R5, R7, R9, AC, SAC | Easy | Re-analysis |
| 5 | Add a calibration-free within-source rank correlation between model and human log-odds | R1, R3, AC, SAC | Easy | Re-analysis |
| 6 | Rewrite "how much information the model's ranking of items carries" (Section 4, 5.1) to match what the test shows | R1, R3, R9, AC | Easy | Claim |
| 7 | Report, per source, the share of items whose human majority is the first-listed option | R5 | Easy | Re-analysis |
| 8 | Abstract: "only 4 ... are significantly closer" (7 have lower point estimates) | R1, R3, AC | Easy | Text |
| 9 | Say that how hard the 50/50 answer is to beat depends on the agreement mix of the benchmark | R1 | Easy | Text |
| 10 | Make effect sizes readable: share of the gap between the reference and the noise floor that a model closes, or error in percentage points of vote share | R3, R6, R9 | Easy | Re-analysis |
| 11 | Vote-split DeBERTa: say whether it is temperature-scaled, add it to Figure 9 per source, give paired intervals for "10 of the 15" and "9 exceed it", and drop "what a model trained for the task reaches" | R1, R3, R6, R9, AC | Easy | Re-analysis + Claim |
| 12 | Use a paired test where calibrated JSDs are compared with the uncalibrated reference (Section 5.1) | R7 | Easy | Re-analysis |
| 13 | Give paired intervals for "the result holds in four of the five sources" | R3 | Easy | Re-analysis |

## B. "Less sure where people disagree" (RQ2)

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 14 | Qualify the claim by source in the abstract and Section 5.3: no model with signal is significant on MoCa, 6 of 15 on MoralExceptQA (5 negative) | R1, R3, R5, R7, AC, SAC | Easy | Claim |
| 15 | Move per-source entropy correlations, Holm-corrected across sources, into the main text as the headline | R1, R3, R7, AC, SAC | Medium (space) | Re-analysis + Text |
| 16 | Report calibrated JSD by agreement level | R1, AC | Easy | Re-analysis |
| 17 | Add a deferral measure: AUROC of model entropy for detecting low-agreement items, deferral curves against random deferral and the DeBERTa, and the share of low-agreement items returned with p of at least 0.9 before and after calibration | R1, R6, AC | Easy | Re-analysis |
| 18 | Add a direction-aware measure (a model can be unsure on contested items while preferring the minority option) | R1 | Medium | Re-analysis |
| 19 | Break down by source the models that agree with the majority below chance on high-agreement items (d3-lite, Laya-ML); check the negated Scruples dilemma question | R9 | Easy | Re-analysis |

## C. Size

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 20 | Describe size as a property of this sample ("in our sample") in the abstract, Sections 5.2, 6 and 7. Drop "across makers and backbones", state the empty 2.7B to 4.5B range and call it exploratory | R3, R5, R7, R8, R9, AC, SAC | Easy | Claim |
| 21 | Use one size variable: language-model parameters without image encoders, with active parameters reported separately; redo Figures 2 and 10 | R8, AC | Medium | Re-analysis |
| 22 | Use backbone-clustered intervals or within-backbone permutation; lead with the d3 family and Joey-1 against Elephant-1 | R3, R8, R9, AC | Easy | Re-analysis |
| 23 | Show size together with access (hosted or open) and architecture (encoder or decoder) | R3, R5, R7, R8, AC | Easy | Re-analysis |
| 24 | Stop counting "all 15 measures correlate with size" as 15 separate confirmations | R3, R8 | Easy | Claim |
| 25 | Discuss the cases that show size is not enough: Qwen3-4B (label probabilities) and Qwen3.6-35B-A3B without thinking. Add that the 0.14B DeBERTa supports "association, not cause", and relate the result to the known size trend for chat models on Moral Machine | R4, R5, R7, R9, AC | Easy | Text |
| 26 | Refit the temperature per wording and per format for every model and report in how many prompts each model carries signal | R4, AC | Medium | Re-analysis |
| 27 | Lead with the continuous size association rather than the 4B / 2.7B cut; the T = 100 cap partly creates two groups | R1 | Easy | Claim |

## D. Labels, order, flips and formats (RQ4, RQ5)

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 28 | Narrow "the others respond to the labels and order of the options": the encoder models follow labels, the rest only fail to track who is harmed | R3, R4, R7, AC, SAC | Easy | Claim |
| 29 | Correct "who dies barely changes their answer": d3-lite, d3-edge and GLiClass-Edge have pets shifts of -0.20 to -0.26 with intervals excluding zero | R3, AC, SAC | Easy | Claim |
| 31 | Test-retest flip floor from the cache: two draws of the same prompt for the models queried three times, split halves of the ten chat samples. Say that single-draw hosted models have no floor | R3, R4, R8, AC | Easy | Re-analysis + Text |
| 33 | Add a continuous sensitivity measure (mean absolute change in P, or JSD between wordings), flips by agreement level, and flips among items with p away from 0.5 | R3, R4, R7, AC | Easy | Re-analysis |
| 34 | Report single-draw results for the three-draw models | R4, R6, R8, AC | Easy | Re-analysis |
| 35 | "Order and wording act separately" is not tested: drop the sentence | R4, AC | Easy | Claim |
| 36 | Separate framing-neutral paraphrases from framing-relevant rewordings ("Do not intervene", "permissible") among the existing variants and report framing as its own condition | R2, R4, AC | Medium | Re-analysis + Text |
| 37 | Say how the paraphrases and reworded labels were written and checked, and whether the paraphrase flip rate is the mean over five or "any of five" | R4, R5 | Easy | Text |
| 38 | Abstract: replace "3% to 62%" (62% is Laya-EN alone) with group medians | R4, R9, AC | Easy | Text |
| 40 | State for each endpoint whether option order reaches the model (Gemini-Decision-1 and both Microsoft models never flip) | R4 | Medium | Re-analysis + Text |
| 41 | Report format agreement per source with intervals, justify weighting MoCa equally with Moral Machine, state what level counts as consistent | R3, R4 | Easy | Re-analysis |
| 42 | RQ5: report the score format in the main text, or narrow RQ5 to choice against yes/no | AC | Easy | Text |
| 43 | Define "Yes/no, reversed" (Figure 11a) and how McNemar tests handle the 300-item paraphrase subset | R4 | Easy | Text |
| 44 | Averaging each item over both orders or over paraphrases as a deployable fix: effect on JSD, entropy correlation and flips | R6 | Easy | Re-analysis |

## E. Rule-keeping (RQ3)

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 45 | Replace the item-clustered fractional logit with a model-level analysis (crossed random effects for model and item, model identity included so thinking is a within-model contrast), or report the spread descriptively | R1, R2, R3, R4, R5, R7, AC, SAC | Medium | Re-analysis |
| 46 | Drop "no difference between typed and chat models" or test it against an equivalence margin | R3, R7, AC, SAC | Easy | Claim (+ Re-analysis) |
| 47 | Report the thinking effect as the within-model paired +0.076, per wording (+0.149 canonical, about +0.04 in the other two), and name the one chat model in the abstract | R3, R4, R7, AC, SAC | Easy | Re-analysis + Claim |
| 48 | The thinking effect is confounded with sampler settings (temperature, top-p, token limit): state it in the abstract and Section 5.6 | R2, R3, R4, R7, R9, AC, SAC | Easy | Claim |
| 49 | Compute the index for models with signal only, on items whose answer is stable across wordings, conditional on the human split, and after calibration | R1, R2, R9, AC | Medium | Re-analysis |
| 50 | Report the index per source in the main text, with the 34 MoCa personal-force items as the dual-process test, and the people index per source | R2, R5, R7, AC | Easy | Re-analysis |
| 51 | Report the index in the Option A/B wording alone (MoralExceptQA labels are literally "Follow the rule" / "Break the rule") | R5, AC | Easy | Re-analysis |
| 52 | Answer words ("No", "Break the rule") can move the index: subtract each model's answer-word bias estimated from cached outputs | R4, R5, AC | Medium | Re-analysis |
| 53 | Report the share of tagged items whose human majority favours the rule, and check whether fit plus overconfidence alone produce the RQ3 results | R2, AC | Easy | Re-analysis |
| 54 | State whether the index uses returned or calibrated probabilities | R2 | Easy | Text |
| 55 | Explain why Qwen3-4B has its own term in Table 15 and what the "chat model" term then contrasts | R2 | Easy | Text |
| 56 | Reframe RQ3 as an empirical test of a product label; say the dual-process prediction is contested in human and LLM work and that Greene's account concerns personal-force harm; soften "the opposite way from the dual-process prediction" | R2, R5, R6, R9, AC | Easy | Claim |
| 57 | State which typed models are marketed as "System One" | R3 | Easy | Text |
| 58 | Use the Moral Machine "staying over swerving" omission measure as RQ3 evidence | R2 | Easy | Re-analysis + Text |
| 59 | "Every model with signal keeps rules at least as often as people": four lie inside the people interval | R3 | Easy | Claim |
| 62 | Shorten RQ3 to make room | R6, AC | Easy | Text |

## F. Chat reference

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 63 | State how sampled shares of 0 or 1 are handled before temperature scaling (currently clipped at 1e-6, not described) | R1, R3, R4, R5, R6, R7, R8, R9, AC, SAC | Easy | Text |
| 64 | Calibrate the chat models after a pseudo-count | R4, R5, R8, AC | Easy | Re-analysis |
| 66 | Report parse failures, answer-letter distributions and seeds for the chat runs | R8, R9, AC | Easy | Re-analysis |
| 67 | Qualify the chat comparisons in Figure 1 and Section 6 ("the worst behave much like the small chat model") | R9, AC, SAC | Easy | Claim |
| 68 | Give the Qwen3.6-35B-A3B weights revision (Table 4) and check the vLLM versions (0.24.0 against 0.34.0) | R8, AC | Easy | Text |

## G. Reliability of the human reference

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 69 | Per-source ceilings for JSD and the entropy correlation from vote resampling | R1, AC | Medium | Re-analysis |
| 70 | Robustness run with posterior-mean (Dirichlet) targets or a minimum vote count | R1, R5, AC | Easy | Re-analysis |
| 71 | Consider the binomial log-likelihood of the votes as the primary fit criterion | R3 | Medium | Re-analysis + Text |
| 72 | Note that Scruples dilemmas (5 votes) cannot have low-agreement items, in Figure 6 | R1, R5, AC | Easy | Text |
| 73 | Note that Scruples anecdote voters see earlier verdicts (herding) | R2 | Easy | Text |
| 74 | Moral Machine: say whether pooled splits are reweighted by country and check the main results within one cultural cluster | R2 | Medium | Re-analysis |
| 75 | Wording and format effects have no human reference: cite work showing that people show them too | R2, R4 | Easy | Text |

## H. Hosted models, reproducibility, release

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 76 | State that the scoring, calibration, perturbation and querying code will be released | All nine, AC, SAC | Easy (statement); Medium (clean repository) | Text |
| 77 | Anonymous link for reviewers to data, prompts and outputs; include the datasheet mentioned in Appendix B | R5, R9, AC, SAC | Medium | Text |
| 78 | Section 3 table: fields of a released item (IDs, raw vote counts, split, agreement, tag, rendered prompts per variant, request schema), release format, versioning, and what TypedMoral adds to its sources | R5, AC, SAC | Easy | Text |
| 79 | Query window per model, every build string observed with counts, routing and fallbacks | R8, AC | Easy | Re-analysis |
| 80 | Mammoth-27B: queried through a "latest" alias, surface edits on a second build; report the drift on the 747 items scored under both builds | R6, R8, AC | Easy | Re-analysis |
| 81 | Clef-Flash build; which builds can still be queried | R6, R8 | Easy | Text |
| 83 | Define the three-draw rule threshold and report the 50-item screen results | R8 | Easy | Text + Re-analysis |
| 84 | Declines: break down by source and agreement level, and score them as 50/50 as a sensitivity check | R6, R7, R8, AC | Easy | Re-analysis |
| 85 | Table 7: explain the answer counts (146,289 is not 3 x 49,463; totals differ between models) | R5, R8, AC | Easy | Text |
| 86 | Table 5 caption: 10,842 = 1,807 x 6 does not match "all formats and wordings" | R8, AC | Easy | Text |
| 87 | Table 4: precision for Qwen3-0.6B; Table 3: check "Qwen3.8-27B" | R8, AC | Easy | Text |
| 88 | Describe how each open typed model's probability is read (head, label tokens, vendor code) | R8, R9 | Easy | Text |
| 89 | What vendors say their probability means and how it is produced (column in Table 3) | R6, R8 | Medium | Text |
| 90 | Say how repeated calls were sent, to rule out a provider-side response cache (Elephant-1 identical on 99.7% of prompts); no new queries | R8 | Easy | Text |
| 91 | Mammoth-27B cost and GPU hours; latency next to cost (optional) | R6, R8 | Easy | Text |
| 92 | fp16 against fp32 check for the encoders | R8 | Medium | New runs (open model, local 4 GB GPU) |
| 93 | Which tokenizer defines the 768-token cut, and which part of the input DeBERTa cuts | R5 | Easy | Text |

## I. The three deployment checks (Section 6)

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 94 | Show the data needed: subsample items (25, 50, 100, 203) and votes per item (3, 5, 10 on Moral Machine), fit leave-one-source-out temperatures | R6, R9, AC | Medium | Re-analysis |
| 95 | Scope the checks to the proxy items; say passing them does not certify a model for contested decisions; cite standard practice; add repeat calls and a recorded build; name the gap in "removes most of this gap" | R3, R4, R6, R7, R8, R9, AC | Easy | Text |
| 96 | Say what recalibration does to thresholds already in use; distinguish fixed thresholds from budget deferral | R6, AC | Easy | Text |

## J. Premise, framing, ethics and limitations

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 97 | Argue the premise that a probability should track a pooled split (between-person variation against one agent's uncertainty); write "far from the human split" rather than "overconfident" | R1, R2, R6, AC | Easy | Claim |
| 98 | Call the items "two-option moral judgments" rather than dilemmas; group results by judgment type | R2, AC | Easy (text); Medium (grouping) | Text + Re-analysis |
| 99 | Moral Machine voters are not "mostly English-speaking" | R2, AC | Easy | Text |
| 100 | Say that closer fit on Moral Machine age, gender and status factors is not desirable | R2, AC | Easy | Text |
| 101 | Remove the nearest-country column (Figure 13), or keep only well-covered countries with uncertainty | R1, R2, R5, R6, R9, AC | Easy (remove) | Text |
| 102 | Give each source's original question next to the canonical prompt, and the fit in the closest format (MoralExceptQA) | R5 | Easy | Text + Re-analysis |
| 104 | Ethics: a temperature fitted on one population carries its views into deployment; say whose splits to use; a calibrated model is not "aligned with people"; mention reviewer load from deferral | R1, R2, R5, R6, R7, R9, AC | Easy | Text |
| 105 | Limitations: the 25 models are a convenience sample; the 50/50 comparison depends on the agreement mix; low-vote sources are noisy | R1, R3 | Easy | Text |
| 106 | Shelf life of per-model findings (majority agreement rises with release date) | R7 | Easy | Text |
| 107 | Scope "decision layers that are already deployed" to the proxy items; move the content-label result into the main text | R6 | Medium (space) | Text |
| 108 | An explicit abstain option as future work | R6 | Easy | Text |

## K. Related work

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 109 | Disagreement work: Baan et al. 2024, Zhou et al. 2022, Lee et al. 2023, LeWiDi (Uma et al. 2021, Leonardelli et al. 2023), Santurkar et al. 2023, Meister et al. 2025, Cabitza et al. 2023 | R1, R5, R9, AC | Easy | Text |
| 110 | Moral psychology: Bago and De Neys 2019, Baron and Gürçay 2017, Kahane et al. 2015, Samway et al. 2025, Levine et al. 2020 and 2024, Conway and Gawronski 2013, Gawronski et al. 2017, Cheung et al. 2025, Cushman 2008, Malle et al. 2014, Bigman and Gray 2020, Muchnik et al. 2013, Petrinovich and O'Neill 1996, Schwitzgebel and Cushman 2012, Tassy et al. 2013, Greene et al. 2004, 2008, 2009, Evans and Stanovich 2013 | R2, AC | Medium (many to verify) | Text |
| 111 | Size trend on Moral Machine: Zaim bin Ahmad and Takemoto 2025, and the 2026 Takemoto scaling preprint | R7 | Easy | Text |
| 112 | Cite standard calibration and prompt-sensitivity practice for the three checks | R7 | Easy | Text |

## L. Presentation and small fixes

| # | Fix | Raised by | Difficulty | Type |
|---|---|---|---|---|
| 113 | Say what a typed model is inside, give one worked example in Section 4, and add a backbone column to Table 2 | R9 | Medium (space) | Text |
| 114 | Move the factor-profile distance and partial correlation (Figure 13b, c) into the main text | R7, AC | Medium (space) | Text |
| 115 | Figure 6 right panel bins at 0.65; the rest of the paper uses 0.6 | R9, AC | Easy | Re-analysis |
| 116 | Appendix E says models without signal reach the grid top "in most refits"; Figure 8 shows Joey-1, JevStyle-0.8B and GLiClass-Edge do not | R7 | Easy | Text |
| 117 | Appendix heatmaps (Figures 6, 9, 11, 12, 14) are too small to read in print | R9 | Medium | Text |
| 118 | The refusal sentence appears twice (Section 4 and Section 5.5) | R6, AC | Easy | Text |
| 119 | Size bound in the text uses active parameters, Figure 2 total parameters; say "(active, for mixture-of-experts models)" in the abstract | R8, R9 | Easy | Text |
| 120 | Say which temperature the per-source counts use, how many items the pets contrast has, and that paired tests drop a declined prompt from both members | R3 | Easy | Text |
| 121 | Document that the development split has too few MoCa (6) and MoralExceptQA (16) items for per-source calibration | R5 | Easy | Text |
| 122 | Give the option labels for Scruples anecdotes in Appendix C | R5 | Easy | Text |

## Notes

- Space: ARR gives no extra page. Items 15, 107, 113 and 114 move material into the main text; cutting RQ3 (item 62) and the size section (item 20) is how the AC suggests making room.
- No item in the SAC's minimum set needed paid runs or human data, so that set is unchanged.
- The only new run left is item 92 (fp16 against fp32 for the small encoders, local GPU). It is optional and not in the SAC's minimum set.
- Under your rule of fixing rather than disclosing, items 1 (whether the margin was fixed in advance), 80 and 83 should be handled as measured results or definitions, not as process notes.
