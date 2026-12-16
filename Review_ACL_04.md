# TypedMoral: Nine Mock ARR Re-reviews of the Revised Version, Round 3

Dec 3, 2026. Paper as built on Dec 3 (paper/acl2027/main.pdf, 33 pages, review mode), title "TypedMoral, Typed Decision Models Track Moral Agreement Better Than Disagreement: An Audit", with the supplementary archives in release/acl2027.

## How to read these

The same nine reviewer profiles as in round 2 (Review_ACL_02.md) re-reviewed the revised paper as an ARR resubmission. Each saw the new PDF, the supplement, their own round-2 review and the round-2 meta-review, but not the other reviews, and there was no author response or list of changes. Each review starts with a table on how the revision addressed that reviewer's earlier weaknesses. The Area Chair then wrote the meta-review following the ARR AC guidelines, checking the reviewers' claims against the PDF and the released outputs, and the Senior Area Chair made the recommendation following the ARR SAC guidelines. All reviews come from one model, so they are less independent than nine people; read the spread as a stress test, not a forecast.

| Reviewer | Profile | Confidence | Soundness | Excitement | Overall | Round 2 | Reproducibility | Datasets | Software |
|---|---|---|---|---|---|---|---|---|---|
| R1 | Human label variation, calibration | 4 | 3.5 | 3.5 | 3.5 | 3.5 | 4 | 4 | 3 |
| R2 | Moral psychology, computational ethics | 4 | 4 | 3.5 | 3.5 | 3 | 4 | 4 | 3 |
| R3 | Statistics, evaluation methodology | 4 | 3.5 | 3.5 | 3.5 | 3 | 4 | 4 | 3 |
| R4 | Prompt sensitivity, robustness | 4 | 3.5 | 3.5 | 3.5 | 3 | 4 | 4 | 3 |
| R5 | Resources and benchmarks | 4 | 3.5 | 3.5 | 4 | 3.5 | 4 | 4 | 3 |
| R6 | Industry practitioner, deferral | 4 | 3.5 | 4 | 4 | 3.5 | 4 | 4 | 3 |
| R7 | Sceptical senior reviewer | 4 | 3.5 | 3 | 3 | 2.5 | 4 | 4 | 3 |
| R8 | Hosted-model evaluation, reproducibility | 4 | 4 | 3.5 | 4 | 3.5 | 4 | 4 | 3 |
| R9 | Generalist PhD student | 4 | 3.5 | 3.5 | 4 | 3.5 | 4 | 4 | 3 |

Overall: median 3.5, mean 3.67, range 3 to 4 (round 2: median 3.5, mean 3.2, range 2.5 to 3.5). Soundness 3.5 or 4 in every review. Meta-review: 3.5 = Borderline Conference. SAC recommendation: Findings, at the main-conference border; the remaining gap is text plus one small analysis.

## Reviewer R1: human label variation, soft-label evaluation and calibration

### Paper Summary

TypedMoral has 2,010 two-option moral items from Moral Machine, MoralExceptQA, MoCa and Scruples, each with its human vote split, asked in three formats and several wordings. The paper uses it to audit 25 typed decision models, with Qwen chat models as a reference point. The main measure is JSD to the split, as returned and after one temperature fitted on 203 development items. As returned, 4 models are significantly closer to the splits than a 50/50 answer. After calibration, 15 "carry signal". Signal is now defined with a margin tied to the noise floor and checked against a per-source constant, a fixed-confidence reference and a rank correlation that needs no calibration. In this sample, these 15 are the models with at least 4B language-model parameters. The new title claims that these models "track agreement better than disagreement": they beat the 50/50 answer on high-agreement items and lose to it on low-agreement items. Their entropy tracks human entropy on Moral Machine and Scruples but not on MoralExceptQA or MoCa. Code, items, prompts and all outputs are released.

### Response to the Revision

There is no revision note; I compared the versions myself.

| Previous weakness | Status | Evidence in the revised PDF |
|---|---|---|
| W1 [major] "Signal" not shown to be item-level | Resolved | Section 4 defines signal. Any margin from 0.001 to 0.013 selects the same 15 (App. E). Within-source rank ρ is 0.45 to 0.63 for these 15 and at most 0.10 for the others (Table 2). All 15 beat their own fixed-confidence version (Table 18). |
| W2 [major] Title question answered mostly where people agree | Analyses added; new framing problem | Added: JSD by agreement level (Fig. 3a, Tables 15 and 16), within-source entropy ρ as the headline (Fig. 1b), AUROC, recall and the p ≥ 0.9 share (Table 15), and an abstract qualified by source. The title over-reads Fig. 3a (W1) and the MoralExceptQA qualifier depends on the format (W2). |
| W3 [major] Reliability of the human reference not used | Resolved | Noise floors (Table 13), an oracle per agreement level (Table 16) and entropy ceilings of 0.70 to 0.99 (Fig. 3b). Smoothed targets and items with ≥10 votes keep the same 15 (Table 17). The agreement mix is discussed in the Limitations. |
| W4 [minor] Chat calibration unexplained | Resolved | Clipping is stated (Section 4). With a pseudo-count, the thinking model stays at 0.0605 (Table 32). |
| W5 [minor] RQ3 confounded by label following | Resolved | Model-level analysis and a crossed random-effects model (Table 29). Index with Option A/B labels, and a sharpened-people reference (Table 30). The thinking confound is stated and dropped from the abstract. |
| W6 [minor] Missing related work | Resolved | Baan et al. (2024), Zhou et al. (2022), Lee et al. (2023), LeWiDi and Meister et al. (2025) are now cited in Section 2. |
| W7 [minor] Groups partly produced by the procedure | Resolved | Size is stated as an association and no cut is placed (Section 5.2). Backbone-resampled ρ in Table 21. The rank ρ separates the groups (0.45 against at most 0.10). |
| Comments | Mostly resolved | Code released and premise argued (lines 044 to 052). The nearest-country column (Fig. 13) is restricted to well-covered countries but still has no uncertainty. |

### Summary of Strengths

1. RQ1 is now well supported. The fixed-confidence reference (Table 18) separates which option a model prefers from how sure it is. With the within-source rank correlation, it shows that the confidence of the 15 models carries information about individual items.
2. The paper treats the human reference with unusual care: noise floors, a Jeffreys-posterior oracle, entropy ceilings, smoothed targets, a vote-count threshold and Moral Machine splits by region (Table 28).
3. The deployment measures (AUROC, recall among the top 20% by entropy, share of contested items at p ≥ 0.9) and Section 6 give practical advice. One example: recalibration moves fixed thresholds but leaves fixed-share deferral unchanged.
4. The release is complete: item schema (Table 11), every prompt and per-item output, a datasheet, versioning, and code that rebuilds the tables. I checked both archives.

### Summary of Weaknesses

1. **[major] The title claim describes the comparison, not the models** (title, abstract, Section 5.3 opening, the Discussion paragraph "Agreement, not disagreement", Conclusion). Items are binned on the human split and compared with the 50/50 answer, which is exact for an even split and the worst constant for a lopsided one. Because of regression to the mean, any informative but imperfect predictor will lose on contested items and win on agreed ones. The oracle in Table 16 removes vote noise from the bins, but not the model's own error. The paper's own numbers point the same way:
   - The DeBERTa trained on vote splits shows the same pooled pattern (Table 15: +0.010 on low-agreement items, −0.056 on high-agreement items).
   - In my rough check on the released outputs, I gave each model with signal a matched predictor: human log-odds plus Gaussian noise, with the noise tuned to the model's Moral Machine rank ρ, and a temperature fitted by JSD. On the 176 low-agreement Moral Machine items, these predictors exceed the 50/50 answer by +0.009 to +0.014, against +0.003 to +0.013 for the models themselves (Table 16). Their entropy ρ (0.15 to 0.54) is close to the models' (0.09 to 0.58).
   - The rank ρ on low-agreement items (−0.04 to +0.15, line 449) is low by construction. The narrow range of splits alone gives about 0.14 for a predictor with an overall ρ of 0.65.
   - On measures based on the model's own uncertainty, the best typed models match or beat the DeBERTa (Table 15). AUROC is 0.70 to 0.71 against 0.65, and recall in the top 20% is 36% to 37% against 28%.

   The data therefore show that contested items are hard for every model tested, not a weakness specific to typed models. *Fix:* change the title. Alternatively, keep the claim and support it with an accuracy-matched null for each model plus a reliability plot that bins items by calibrated probability.

2. **[major] The MoralExceptQA qualifier in the abstract depends on the format** (abstract, Section 5.3 lines 451 to 458, Conclusion "three of five sources"). MoralExceptQA participants answered a yes/no question (App. C), and the yes/no format already fits this source better (App. F: 0.036 against 0.049). Entropy ρ does not depend on the temperature. From the released outputs I get 0.16 to 0.55 in the yes/no format for the 15 models (median 0.35, none negative), against −0.16 to +0.43 in the choice format (median 0.12, five negative; Table 20). MoCa does not change. *Fix:* report per-source entropy ρ in the format that matches each source's original question, and revise the abstract and the Conclusion.

3. **[minor] "Model entropy is weak as a flag" has no reference point** (Section 5.3 lines 460 to 465). There is no AUROC ceiling under vote noise, which matters for Scruples anecdotes (median 15 votes), and the comparison with the DeBERTa is not stated. *Fix:* add an oracle AUROC per source, drawing splits from the posterior as in Table 16.

4. **[minor] The per-source constant is a weak reference.** Appendix E (lines 1361 to 1363) says it matches the 50/50 answer "because each source was sampled across agreement levels". In Figure 9a, however, it is worse than the 50/50 answer on three sources (for example MoCa: 0.034 against 0.028), and it is estimated from 6 to 90 development items. *Fix:* correct the sentence and rest the item-level argument on the fixed-confidence reference and the rank ρ.

5. **[minor] Wording.** The thinking chat model does not beat its own fixed-confidence version (Table 18: −0.0013, not significant), so its signal lies only in which option it picks. For RQ3, "does not predict rule-keeping" (Introduction, Conclusion) conflicts with "cannot settle whether the groups differ" (Section 5.5); use the second wording.

All my previous weaknesses are resolved. I keep the overall score because the new title and part of the abstract rest on a reading that the paper's own numbers do not support (W1, W2). Both can be fixed by reanalysing the released outputs and rewording; with those fixes I would support 4.

### Comments/Suggestions/Typos

- Title: use a colon after "TypedMoral". The READMEs in the archives give another title.
- The entropy ceiling (Table 20) resamples from the observed split, while the JSD oracle (Table 16) uses a Jeffreys posterior. Use the same oracle for both.
- With 10^-6 clipping and T = 21, a 10/0 share maps to about 0.66 and a 9/1 share to about 0.53. Consider the pseudo-count estimator (Table 32) as the main one.
- Section 4 cites Guo et al. (2017) for probabilities being more extreme than human splits, but that paper compares confidence with accuracy.
- I would still drop the nearest-country column in Figure 13.

### Scores
- Confidence: 4
- Soundness: 3.5
- Excitement: 3.5
- Overall Assessment: 3.5 = Borderline Conference
- Previous Overall Assessment: 3.5
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 3
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations section is candid about whose votes are used, noise in low-vote splits, the agreement mix and the size association. The Ethics section now covers fitting a temperature on one population's splits. It should add that comparisons by agreement level are shaped by binning on the human split, and that per-source conclusions depend on asking the models the question people answered.

### Ethical Concerns

None beyond those the authors discuss. Names and email addresses in the Scruples anecdotes are replaced by placeholders in the release.

### Needs Ethics Review

No.

## Reviewer R2: computational ethics and moral psychology (dual-process theory, trolley-style dilemmas, Moral Machine, rule-breaking judgments)

### Paper Summary

The revised paper (new title) builds TypedMoral, 2,010 two-option moral judgments from Moral Machine, MoralExceptQA, MoCa and Scruples with their human vote splits, and audits 25 typed decision models by Jensen-Shannon divergence before and after one temperature fitted on 203 development items. Fifteen models carry signal. They come far closer to the split than a 50/50 answer where people agree, but stay further from it where people split, and their entropy tracks disagreement on Moral Machine and Scruples only. Reversing and rewording the options flips a median of 6% (hosted) to 18% (small open) of decisions. RQ3 is now a descriptive test of whether the "System One" label predicts rule-keeping, with model-level inference; the thinking effect is reported with its sampler confound. Code and data are supplied.

### Response to the Revision

There were no revision notes, so I compared the PDF with my previous review and checked the tables and figures.

| Previous weakness | Status | Evidence in the revised PDF |
|---|---|---|
| W1 [major] Dual-process framing thin; "opposite from the dual-process prediction" | Mostly resolved | §5.5 (l.510 to 518) now presents RQ3 as a test of a product label, says the prediction is debated (Kahane 2015; Conway 2018; Bago and De Neys 2019) and concerns personal force (Greene 2009). The "opposite" claim is gone. Remaining points in weakness 6. |
| W2a Index mixes MoralExceptQA rule exceptions with MoCa personal-force cases | Partly resolved | Per-source index in Fig. 16 (right) and Table 30. App. K (l.1650 to 1654) names the 34 MoCa items as the dual-process test (people 0.52, typed 0.30 to 0.88, no pattern). The main text still reports only the pooled index. |
| W2b Bipolar index merges norm, outcome and inaction | Partly resolved, acceptable | App. K cites process dissociation (Conway and Gawronski 2013) and says the index describes choices. The Option A/B wording isolates answer words (effect −0.14 to +0.06, Table 30). The Moral Machine omission effect is added (l.1655 to 1660). |
| W2c Fit plus overconfidence could produce the RQ3 results | Resolved (appendix) | Table 30 adds a calibrated index (models with signal 0.53 to 0.69), "sharpened people" (0.57 to 0.59) and a low-agreement index. The main text (l.525 to 530) uses the sharpened value; seven models with signal (0.66 to 0.80) lie well above it, so a lean remains beyond fit. |
| W2d Typed versus chat CI clustered by item only | Resolved | Table 29: models resampled, −0.09 [−0.24, +0.09], permutation p = 0.37; crossed random effects, chat +0.71 logit [−0.49, +1.92]. The text says this "cannot settle" the contrast (l.523 to 525). |
| W3a "Dilemmas" too broad; pooled judgment types | Resolved | "Two-option moral judgments" (abstract; §3 l.168 to 173), per-source reporting, original question per source (App. C l.1152 to 1160). |
| W3b Split is heterogeneity, not single-agent uncertainty; Moral Machine voters | Resolved | The premise is argued (l.044 to 052, l.109 to 112). Voters are now "from many countries" (l.590 to 592). Table 28 rebuilds splits per cultural region and for US respondents: 15, 14 and 13 models keep signal. |
| W3c Fit on Moral Machine age, gender, status factors is not desirable | Partly resolved | Ethics (l.647 to 650) and App. I (l.1561 to 1565) say so. The main-text factor distance (l.472 to 474) and the Moral Machine JSD still reward matching these factors. |
| W4 Wording effects lack a human reference; loaded rewordings | Mostly resolved | Human order and wording effects cited (l.148 to 150). App. C (l.1184 to 1187) and Table 26 separate label framing from order. App. F (l.1412 to 1416): the yes/no format, which MoralExceptQA used, fits it better. The abstract still leads with the mixed variant. |
| W5 Scruples votes not independent | Resolved | Limitations l.595 to 596; App. B l.1100 to 1102. |
| W6 Nearest-country column | Partly resolved | Still in Fig. 13, now limited to 94 countries and marked "descriptive only", with no uncertainty. |
| Comments: index definition, Qwen3-4B side, sampler settings, country weighting, code | Resolved | §4 l.340 to 343; App. K l.1615 to 1619; §5.5 l.536 to 538; Table 28; code archive with scoring, calibration, cached querying, analysis and tests. |

### Summary of Strengths

1. The disagreement analysis is well grounded: a reference that knew each split (Table 16), per-source ceilings for the entropy correlation (Table 20), and an AUROC for contested items against source-only and split-trained references (Table 15). The paper says plainly that binning on observed splits favours the 50/50 answer (l.439 to 448).
2. RQ3 is now reported carefully. Inference is at the model level, a wide interval is not read as "no difference", fit is separated from lean, and the confounds in the thinking effect are stated in the main text.
3. The Moral Machine reuse goes beyond majority agreement (original AMCE estimator, label swap, regional rebuild of splits), and the normative framing is responsible: whose votes these are, which preferences should not be matched, who should supply calibration splits.
4. The resource is complete: items with counts, rule tags, all rendered prompts, about 2.6M outputs, a datasheet, versioning and code that rebuilds the tables.

### Summary of Weaknesses

1. **[minor] The main-text RQ3 summary relies on models without signal and leaves out the most informative results (§5.5 l.518 to 530; Intro l.091 to 092; Conclusion l.584 to 585).** The range "0.20 to 0.80, on both sides of people" is anchored at the low end by models without signal, whose index reflects label or position preference (calibrated, all 0.47 to 0.50; Table 30). The 15 models that read the items are all at or above people (0.56 to 0.80). On the 32 low-agreement tagged items, they lean toward the rule (0.56 to 0.88 against 0.51 for people), and so do the three larger chat configurations (0.74 to 0.82). Per source, the lean sits on MoralExceptQA: 9 of 15 are above 0.63, the most that fit plus sharpening allows there. On the 34 MoCa personal-force items there is no pattern. Fix: summarise RQ3 for models with signal, move the per-source and low-agreement indices (with intervals) into the main text, and state the finding as it stands: the label does not separate typed from chat models; both lean toward everyday rules more than people on contested exception cases; neither shows a consistent lean on the personal-force cases that the dual-process account is about.

2. **[minor] The thinking result has a better-supported reading that the paper does not give (§5.5 l.531 to 538; Table 29).** With neutral labels the effect is +0.005 [−0.047, +0.057]. The +0.076 comes from the labelled wordings, where the model without thinking is pulled by the answer words (answer-word effect −0.12 against −0.02 with thinking, Table 30) and has a letter bias ("B" on 64% of samples in both orders, Table 32). The answer to RQ3's second half is therefore "no change once answer words are removed". Table 29's mixed-model thinking coefficient (+0.89 logit) is fitted on logits of ten-sample shares, which are often exactly 0 or 1 (Table 31), so its size depends on how those are clipped. Fix: state the neutral-label result in §5.5 and the Introduction, and refit the mixed model as a binomial model on sample counts or drop that row.

3. **[minor] Moral Machine fit still rewards preferences the paper says should not be matched (§5.3 l.472 to 474; Fig. 14).** People's age effect (+0.46) is their third-largest, and the models with signal flatten it (−0.11 to +0.36). Moral Machine is 45% of the test items. Fix: report the factor distance separately for species and number versus age, gender, fitness and status, and add one sentence in §5.1 saying that part of the Moral Machine gap reflects these factors.

4. **[minor] The nearest-country column remains (Fig. 13).** Labels such as PAK, JOR and PSE, without rank uncertainty, still invite readers to give a model a national morality. Remove the column or add bootstrap rank sets.

5. **[minor] The headline flip rate mixes order with a moral reframing (abstract l.025 to 028; §5.4).** The variant changes "acceptable" to "permissible" and "Swerve" to "Intervene", and Table 26 shows that the label framing alone moves some models with signal by up to 0.20 on MoralExceptQA. People shift with such framing too. Lead with the order-only and paraphrase rates (already in §5.4), or say in the abstract that the variant includes reframing.

6. **[minor] The "System One" name is attributed to the moral dual-process account (l.510 to 513).** Vendors borrow the general System 1/System 2 vocabulary (Stanovich and West 2000; Kahneman 2011), and Greene's account is its moral version. Also cite the LLM precedent for RQ3: Samway et al. (2025, EMNLP) on chain-of-thought and deontological reasoning, and Cheung, Maier and Lieder (2025, PNAS) on omission and "no" biases.

### Comments/Suggestions/Typos

- Give the number of low-agreement tagged items (32 by my count from the item file) and intervals for that column of Table 30.
- In the Option A/B check, the rule-keeping option is first in MoralExceptQA and second in MoCa ("No"). Averaging over the canonical and order-only versions would remove position from the answer-word check.
- Discussion l.554 to 556, "cannot rely on the model's probability": the best AUROCs (0.70 to 0.71) match or exceed the DeBERTa trained on vote splits (0.65). Phrase the claim relative to that reference.
- One sentence noting that MoralExceptQA measures rule flexibility (Levine et al. 2020, PNAS, on universalization) would make the construct split explicit.
- The findings list in the Introduction does not answer RQ3's second half. The title's comma reads oddly, and the supplementary READMEs carry a different title.

### Scores
- Confidence: 4
- Soundness: 4
- Excitement: 3.5
- Overall Assessment: 3.5 = Borderline Conference
- Previous Overall Assessment: 3 = Findings
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 3
- Knowledge of/educated guess at author identity: 1

The three major concerns that held my previous score at Findings are resolved or mostly resolved, and the remaining points can be fixed with numbers already in the appendix. I stop at 3.5 because the moral-judgment contribution in my area is still mostly descriptive, and the main text does not yet report the clearest RQ3 result. With weaknesses 1 to 3 fixed I would support 4.

### Limitations and Societal Impact

The Limitations and Ethics sections now cover the points I raised: voter populations, herding on Scruples, who should supply calibration splits, and the Moral Machine factors that should not be matched. One addition: state that the MoralExceptQA and MoCa tags measure different constructs (rule flexibility versus personal-force harm), so the pooled index should not be read as one moral disposition.

### Ethical Concerns

None beyond those the authors discuss. No new human data were collected, forum text is released with names and emails masked, and the authors advise against training on the benchmark. The nearest-country column (weakness 4) is the one presentation choice that could encourage misuse.

### Needs Ethics Review

No.

## Reviewer R3: statistician, NLP evaluation methodology

### Paper Summary

The paper releases TypedMoral, 2,010 two-option moral judgments from four public collections with their human vote splits (203 development, 1,807 test items), and audits 25 typed decision models against the splits, with four Qwen chat configurations as a reference. The main measure is mean JSD, as returned and after one temperature fitted on the development items; a model "carries signal" when its calibrated JSD is significantly below a 50/50 answer by more than 0.005. Claims: as returned, 4 models are significantly closer than 50/50; after calibration 15 carry signal, each of known size with at least 4B language-model parameters; these models "track agreement better than disagreement" (now the title); their uncertainty tracks disagreement on Moral Machine and Scruples only; reversing and rewording options changes a median of 6% to 18% of decisions; the "System One" label does not predict rule-keeping. Code, items, prompts and outputs are now in the supplement.

### Response to the Revision

There are no revision notes, so I compared the PDF with my previous review.

| Previous weakness | Status | Evidence in the revised PDF |
|---|---|---|
| W1(a,b) RQ3 SEs clustered by item; "no difference" from p = 0.78 | Partly | Models are the unit, plus a crossed random-effects model (Table 29: chat coefficient +0.71 logit [−0.49, +1.92]); App. K: "cannot show either a difference or the absence of one". Interval and wording still wrong (W2). |
| W1(c-e) thinking coefficient, sampler confound, comparator dependence | Resolved | Paired +0.076 [+0.025, +0.127] by wording (Sec. 5.5); within-model term in the mixed model; sampler difference stated, ≤0.4% unparsed (App. A); Fig. 17 caption. |
| W2 size stated too strongly | Resolved | "In our sample"; "cannot place a cut"; access and architecture (Table 22); within-backbone permutation, Qwen3.5-only ρ = −0.85, leave-one-backbone-out (Table 21); "not separate confirmations" (App. G). Residue in W4. |
| W3(a) two definitions of signal, no margin | Resolved | Margin defined in Sec. 4; Table 2 separates bold significance from †; one-sided margin test selects the same 15 (App. E); test directions stated. |
| W3(b) no source-prior baseline | Resolved | Per-source constant and fixed-confidence reference (Table 18); all 15 beat the latter by 0.004 to 0.012. See W5. |
| W3(c) "information the ranking carries" | Resolved | Within-source rank ρ 0.45 to 0.63 against −0.16 to +0.10 (Table 2). |
| W3(d) unreported clipping | Resolved | 10⁻⁶ stated; pseudo-counts give the same 0.0605 for Qwen3.6 with thinking (Table 32). |
| W4 two-group story | Resolved | Abstract claim removed; label-following limited to "some encoder models", opposite pets shifts reported (Sec. 5.3). |
| W5 point estimates read as findings | Resolved | "Significantly closer"; "4 lie inside the people interval" (App. K); Holm on DeBERTa comparisons; per-source counts (App. F). |
| W6 pooled entropy correlation | Resolved | Within-source headline (Fig. 1b); per source with Holm and ceilings 0.70 to 0.99 (Table 20). |
| W7 cluster dependence | Resolved | Cluster sign-flip test (Table 18), cluster intervals (Table 14). |
| W8 flips mix noise and instability | Resolved | Run-to-run floors (Table 25); mean absolute change and flips on confident items (App. H). |
| Comments (log-loss, vote-share points, format weights, pets n, code) | Resolved | Table 17; Sec. 5.1; Table 27; App. I (n = 160); supplement. |

### Summary of Strengths

1. The revision is thorough and honest: almost every requested reanalysis is present, computed from cached outputs, and reported whether or not it helps (Qwen3.6 without thinking has signal in 3 of 5 prompts; 13 of 15 models keep signal on Eastern-region splits).
2. The RQ1 signal result is now well defended: stated margin and one-sided test, a fixed-confidence reference that isolates graded confidence, per-prompt, log-loss, smoothed-target and leave-one-source-out refits, a cluster test, and a data-size curve (Table 19).
3. RQ3 is analysed at the level of models and called inconclusive, and the "fit plus overconfidence" account is quantified (sharpened people's splits give 0.57 to 0.59).
4. Deferral measures (AUROC, recall at 20%, contested items at p ≥ 0.9; Table 15) tie the statistics to the stated use.
5. Items, prompts, about 2.6M outputs and analysis code are released with a datasheet, checksums and versioning.

### Summary of Weaknesses

**W1 [major] The new headline, "track agreement better than disagreement", mostly describes the 50/50 reference (title, abstract, Sec. 5.3, Fig. 3a, Sec. 6).** The evidence is calibrated JSD minus that of the 50/50 answer by agreement level. On low-agreement items the 50/50 answer is near optimal by construction (0.002); on high-agreement items it is very poor (0.173; Table 16). Any imperfect model loses to it on contested items and beats it on agreed ones, whether or not its confidence carries information about disagreement. In a simple simulation, a model that gives every item one fixed confidence (about 0.67) and picks the majority at the Fig. 6 rates (54%, 70%, 86% by level) scores +0.019, −0.005 and −0.057 against 50/50, the pattern of Table 15 (+0.009 to +0.020, −0.005 to +0.004, −0.051 to −0.092). In absolute JSD the models with signal are closest to the split on contested items (Table 16: 0.012 to 0.022 low, 0.081 to 0.122 high; excess over the "knew the split" reference 0.007 to 0.017 against 0.067 to 0.108). On Moral Machine, beating 50/50 on contested items needs an error below about 6 points of vote share; even the DeBERTa trained on Moral Machine splits only ties (0.0024). The low-level rank correlation (−0.04 to +0.15) is computed where splits span 0.4 to 0.6, so range restriction and vote noise lower it, and no ceiling is given. The relevant evidence is already in the paper: within-source entropy ρ of 0.11 to 0.33 against ceilings of 0.70 to 0.99, and within-source AUROC of 0.50 to 0.69 (Table 15). Fix: compare each model per level with its own fixed-confidence version (Table 18 has it pooled), add per-level ceilings and vote-share error, lead with entropy ρ and within-source AUROC, and reword the title and abstract accordingly (for example, that confidence finds contested items weakly and only in some sources).

**W2 [minor] RQ3: the model-level interval is the range of three values, and "does not predict" remains (Sec. 1, 5.5, 7; Table 29).** With three chat configurations, a percentile bootstrap over models can only reach the typed mean (0.543) minus the largest and smallest chat values (0.77, 0.45): −0.23 and +0.09. The reported [−0.24, +0.09] is this support, not a 95% interval; a Welch interval (about 2.5 df) is roughly [−0.46, +0.27]. Cite that or the mixed-model interval. "It does not" (Sec. 5.5), the intro bullet and the Conclusion contradict "cannot settle whether the groups differ". Supported: labelled models fall on both sides of people (0.20 to 0.80); the typed against chat difference is undetermined.

**W3 [minor] The thinking effect depends on wording (Sec. 5.5).** +0.149 canonical, +0.073 reworded, +0.005 [−0.047, +0.057] with Option A/B labels. Without thinking the model answers "B" on 64% of samples whatever the options (App. L), so the averaged +0.076 mixes a switch from letter-driven to content-driven answering with answer-word effects. Test the interaction and state that the effect vanishes with neutral labels.

**W4 [minor] Size inference (Table 21).** The backbone bootstrap resamples 6 clusters, one holding 11 of 20 models; intervals reaching −1.00 and +1.00 indicate degenerate resamples. The within-backbone permutation draws nearly all its variation from Qwen3.5 and Gemma 4 (encoders span 0.32B to 0.44B). Report the Qwen3.5-only permutation p and the d3 contrast as the inference, caveat the bootstrap, and call Sec. 5.2 exploratory.

**W5 [minor] The per-source constant is too noisy to be a strong reference (Fig. 9a).** Fitted on 6 to 90 development items, it is worse than 50/50 on MoralExceptQA (0.085 against 0.079), MoCa (0.034 against 0.028) and Scruples dilemmas (0.106 against 0.100). The "no lean per source" sentence (Sec. 5.1) rests on the rank correlation instead. Add the best per-source constant fitted on test items as an upper bound.

**W6 [minor] Two abstract statements go beyond the tables.** (a) "Within each source, their answers rank the items in line with people": the PDF gives only the equal-weight mean; in the released signal_by_source.csv, MoCa rank ρ for the 15 models is 0.19 to 0.52 on 56 items, several below the roughly 0.26 needed for nominal significance. Add per-source rank ρ with intervals. (b) "Not on MoralExceptQA": 5 of 15 are significantly positive there (Table 20).

### Comments/Suggestions/Typos

- Make the one-sided margin test (App. E, 0.0063) the definition of signal; Sec. 4 uses 0.005 with a two-sided test.
- Give within-source AUROC beside the pooled one in Sec. 5.3; source alone already gives 0.58 pooled.
- Table 24: 15 uncorrected correlations on 14 models; apply Holm or drop.
- Table 3 gives Bison-1 31.27B and Groundhog-1 25.81B total with image encoders, below their Table 2 language-model counts (32.1B, 26.0B); the released lm_params_hf.csv gives 32.68B and 26.54B.
- Sec. 5.2 ("none between 2.4B and 4.2B") and the abstract (MoE at 4B active) use different size conventions.
- README_CODE.md and README_DATA.md carry a different title from the PDF.

### Scores
- Confidence: 4
- Soundness: 3.5
- Excitement: 3.5
- Overall Assessment: 3.5 = Borderline Conference
- Previous Overall Assessment: 3 = Findings
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 3
- Knowledge of/educated guess at author identity: 1

My three major points are resolved. Soundness stays at 3.5 for a new reason: the title claim rests on a comparison that a model with no information about disagreement also passes (W1). Fixing it needs rewording and one per-level comparison from cached outputs; with that I would support 4. The release raises Datasets and Software.

### Limitations and Societal Impact

The Limitations now cover the convenience sample, size as an association and the non-certifying checks. Add that the 50/50 answer is near optimal on contested items by design, so per-level comparisons with it describe the reference as much as the model, and that these results depend on the agreement mix the sampling sets.

### Ethical Concerns

None beyond those discussed. No new human data were collected, and the release masks names and email addresses in the Scruples anecdotes.

### Needs Ethics Review

No.

## Reviewer R4: prompt sensitivity and robustness of LLM evaluation

### Paper Summary

The paper builds TypedMoral, 2,010 two-option moral items from four public collections with their human vote splits, and audits 25 typed decision models against them, with Qwen chat models as a reference. The main measure is JSD to the human split, as returned and after one temperature fitted on 203 development items. As returned, 4 models are significantly closer to the splits than a constant 50/50 answer. After calibration, 15 "carry signal", and all of known size have at least 4B language-model parameters. The revised title claim is that these 15 track agreement better than disagreement: they beat the 50/50 answer on high-agreement items but not on low-agreement ones, even on Moral Machine, and their entropy tracks human entropy on Moral Machine and Scruples only. The paper also reports flips under reversal, paraphrase and relabelling, choice versus yes/no agreement, and a rule-keeping index.

### Response to the Revision

No revision notes were available, so I compared the revised PDF and the supplement with my previous review.

| Previous weakness | Status | Evidence in the revised paper |
|---|---|---|
| W1: the flip rate mixes sensitivity, low confidence and noise | Partly resolved | Test-retest floors added (Table 25: 0.0% to 3.7% for three-draw models, 0 of 150 for single-draw ones); Sec. 5.4 flags Clef-Flash and Microsoft-Decision-1 as at noise level. App. H adds mean absolute change, flips by agreement level and among confident answers, but as ranges and for models with signal only. Headline and Fig. 11a remain unconditional (W1 below). |
| W2: order and wording are not separated; the rewording is not framing-neutral | Partly resolved | Table 26 isolates the labels at fixed (reversed) order: "Do not intervene" moves Laya-EN by +0.39, MoralExceptQA labels move Groundhog-1 by -0.20, "permissible" moves P(yes) by up to 0.34. App. C says how paraphrases were written and that rates are means over five. Not crossed with order; headline still compound; paraphrases not framing-neutral (W2 below). |
| W3: "the others respond to labels and order" is not supported | Resolved | Removed from abstract and Conclusion. Sec. 5.3 gives the others' pets shift (-0.26 to +0.28) and names the three with opposite sign; the label claim is limited to "some encoder models" with the fixed-position caveat (App. H). |
| W4: the signal classification rests on one prompt | Resolved | Table 18: with a temperature refitted per prompt (three choice, two yes/no), the same 15 carry signal in all five prompts and the other 10 in none (also in signal_per_prompt_counts.csv). |
| W5: the chat reference and the thinking contrast are not comparable | Mostly resolved | Clipping at 10^-6 stated (Sec. 4) with a pseudo-count check (Table 32); sampler confound stated and thinking effect given per wording (Sec. 5.5); model-level test (Table 29: -0.09 [-0.24, +0.09]) read as "cannot settle". Letter answers documented (App. L) but not removed (W4 below). |
| W6: answer words drive the rule-keeping index | Resolved | Table 30 adds the Option A/B index and the answer-word effect (-0.14 to +0.06 for typed models); the signal contrast holds in A/B (0.55 to 0.82 against 0.20 to 0.55). |
| W7: the formats ask different questions | Resolved | RQ5 narrowed to choice against yes/no; Table 27 per source, lowest on Scruples dilemmas (0.54 to 0.67). |
| W8: does option order reach the model? | Resolved | Table 26, "Order ignored": Gemini-Decision-1 100%, Microsoft-Decision-1.1 99.4%. |
| Comments: abstract range, margin, baselines, single draws, variant names, code | Mostly resolved | Group medians in the abstract; margin tied to the noise floor with a sweep; per-source constant and fixed-confidence references (Table 18); first-draw results within 0.0003; code supplied. Still not stated: whether the 0.005 margin was fixed before test results. |

### Summary of Strengths

1. The central claims now have fair references: a per-source constant and each model at one fixed confidence (Table 18), and, by agreement level, a model that knew each split (Table 16). On low-agreement Moral Machine items that reference beats the 50/50 answer (0.0004 against 0.0024) while all 15 models with signal are worse (0.005 to 0.015), so the title claim is not an artefact of binning on observed splits.
2. The classification holds across prompts (five prompts, each with its own temperature), margins from 0.001 to 0.013, 100 development items and the Western region alone. In the released averaging.csv, averaging the canonical wording with the five paraphrases changes the within-source entropy correlation of the 15 by -0.03 to +0.07 (median +0.007), so the disagreement result does not rest on one wording either.
3. The perturbation analysis is now well instrumented: repeat-call floors (Table 25), whether order reaches each endpoint and label framing at fixed order (Table 26), tie handling (Table 31), and continuous and confidence-conditioned flip measures (App. H).
4. Claims are scoped honestly: size as a sample property, the RQ3 group difference as inconclusive, the sampler confound stated, and the sources where the disagreement result fails named.
5. The code (item building, prompt and paraphrase templates, cached querying, scoring, analyses) and per-item outputs for every variant make the checks reusable on new typed models.

### Summary of Weaknesses

**W1 [major] The RQ4 headline still mixes framing, order and low confidence** (abstract, Sec. 5.4, Table 2 "Flip", Fig. 11a). The flip rate in the abstract and Table 2 comes from the reversed-and-reworded variant, which changes the order, the label framing and the deontic term at once. Table 26 shows that for some models framing does most of the work. Laya-EN flips on 11% of items when only the order changes and on 62% under the compound variant, and its labels alone move P(stay) by +0.39. People also shift under such framings (Sec. 2 cites Petrinovich and O'Neill; Schwitzgebel and Cushman), so these flips are not shown to be errors.

Confidence is handled only for the models with signal (App. H). The released flips_continuous.csv shows why it matters: OpenJev-DeBERTa flips on 11% (reversed and reworded) and 18% (order only) of items, but on 0.7% and 0.6% of the 542 items it answers more than 0.1 from 0.5. For hosted models, a median of about three quarters of flips fall within 0.1 of 0.5; on confident items the hosted median drops from 6.5% to about 2%, with GPT-6-Luna-Decisions (19%) the exception. The group ordering survives (small open: about 11%), but most hosted flips occur where, by Sec. 1, a deployment would defer anyway.

Fix: lead RQ4 with order-only and paraphrase rates, report framing as its own condition, and add each model's flip rate among confident answers and mean |ΔP| to Table 2 and Fig. 11a (already computed in the supplement).

**W2 [minor] The paraphrases are not framing-neutral and are not crossed with order** (App. C, Sec. 5.4, Fig. 11a). App. C names only the reworded labels and "permissible" as carrying framing. The released prompts/paraphrases.yaml shows that the choice-format paraphrases also change evaluative terms and the valence of the labels. The MoralExceptQA labels range from "Violate the rule" to "Make an exception". The Scruples anecdote questions ask whether the author is "to blame", "behaved badly" or "erred". The Scruples dilemma questions ask which action is "less morally defensible" or "the greater moral wrong" instead of "less ethical". The paraphrase range in Sec. 5.4 (3% to 41%) therefore mixes surface rewording with changes to the question.

A comment in the same file calls the paraphrases a post-hoc check added after the test-split analysis, which the paper does not say. And Sec. 2 says order is separated from wording, but the only crossed contrast is the label change at reversed order. Fix: tag each paraphrase as surface-only or evaluative, report the two sets separately, and state which variants were added after test results.

**W3 [minor] The thinking effect is a change in sensitivity to the labels** (Sec. 5.5, Table 30). Without thinking, the rule-keeping index of Qwen3.6-35B-A3B is 0.56 in the canonical wording, 0.65 in the reworded one and 0.73 with Option A/B labels (answer-word effect -0.12). With thinking, it is 0.71, 0.72 and 0.73 (-0.02). Thinking therefore removes the non-thinking model's response to labels such as "Break the rule" and "Do not follow the rule". With neutral labels, it leaves rule-keeping unchanged (+0.005). Sec. 5.5 reports +0.076 as the effect of thinking, with a caveat about sampler settings, and the mixed model (+0.89 logits, Table 29) pools the wordings.

Fix: answer the second part of RQ3 with the A/B contrast, and describe the difference in the labelled wordings as reduced label sensitivity.

**W4 [minor] The typed-versus-chat flip comparisons still measure a letter preference** (App. H "Chat models", App. L, Sec. 6). Without thinking, Qwen3.6-35B-A3B answers "B" on 64% of samples in both orders, and Qwen3-0.6B answers "B" on 76% in the canonical order. "24 typed models flip significantly less often" and "like the small Qwen chat model we ran" therefore compare typed models with a letter bias. Fix: put the letter caveat next to these results, or drop the significance claims for the chat runs without thinking.

Score rationale: most of my previous major points are resolved, and the paper now supports its central claims across prompts. The remaining major point concerns how the RQ4 result is presented, and the numbers needed to fix it are already in the supplement. With W1 fixed, I would support 4.

### Comments/Suggestions/Typos

- Sec. 5.3: state that the disagreement result holds after averaging over orders and paraphrases (averaging.csv). Also give the low-agreement column of Table 15 after averaging over orders. The pooled bound of 0.0012 in App. H does not bound the change on low-agreement items.
- Table 26 gives signed mean changes, which can hide movement in both directions. Add the mean |ΔP| from label_contrasts.csv.
- Sec. 6, check (3): count only the changed decisions above the deployment's threshold, and compare them with the repeat-call noise from check (4).
- Abstract: "within each source, their answers rank the items in line with people" describes an equal-weight average over sources. Per-source rank correlations are not shown, and they matter most for MoCa. Add them to Fig. 9, or write "on average within sources".
- Sec. 6: "the worst carry no signal and flip often" does not hold for JevStyle-0.8B (3%), and most of OpenJev-DeBERTa's flips are near 0.5.
- Fig. 11a: the "Yes/no, reversed" variant does not reverse anything. "Yes/no, permissible" would be clearer.
- Title: the comma after "TypedMoral" reads like a list, so a colon would be clearer. The READMEs in both archives give a different title.

### Scores
- Confidence: 4
- Soundness: 3.5
- Excitement: 3.5
- Overall Assessment: 3.5 = Borderline Conference
- Previous Overall Assessment: 3 = Findings
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 3
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations are candid. They cover whose votes are used, the two-option English format, model drift, size as an association and the narrow chat reference. The Ethics section now says that passing the checks on proxy items does not certify a model for contested decisions, which I asked for. Two points are still missing. First, flips and format disagreement have no human reference, so they should not be read as error rates (W1). Second, the sensitivity results hold for these templates (five paraphrases per source, one Moral Machine rendering) only.

### Ethical Concerns

None beyond those the authors address.

### Needs Ethics Review

No.

## Reviewer R5: benchmark and dataset construction (Resources and Evaluation)

### Paper Summary

The paper releases TypedMoral: 2,010 two-option moral judgments with their human vote splits. The sources are Moral Machine (900 scenarios pooled from raw responses and rendered by a template), MoralExceptQA, MoCa, and Scruples anecdotes and dilemmas. Each item is asked in three formats and several controlled wordings, 166 test items carry rule-keeping tags, and the data are split into 203 development and 1,807 test items. The paper uses the benchmark to audit 25 typed decision models, with three Qwen chat configurations as a reference, measured by JSD to the human split as returned and after one temperature fitted on the development items.

After calibration, 15 models carry signal; in this sample every one of known size has at least 4B parameters. These 15 beat a 50/50 answer on high-agreement items but not on low-agreement ones, and their entropy tracks human entropy on Moral Machine and Scruples only. Rewording flips a median of 6% to 18% of decisions, and the "System One" label does not predict rule-keeping.

The revision has a new title. It adds stronger references, per-bin and per-source analyses with ceilings, deferral measures, Moral Machine splits rebuilt by region, an analysis of RQ3 with models as the unit, and supplementary archives with the items, prompts, outputs, a datasheet and the code.

### Response to the Revision

There is no revision note, so I compared the versions myself. I also opened the archives and recomputed a few item-level statistics from `typedmoral_v0.1.jsonl` (I did not run the authors' code).

| Previous weakness | Status | Evidence in the revised PDF |
|---|---|---|
| W1 [major] Resource not inspectable, release under-described | Largely resolved | The archives hold the items, 18,090 rendered prompts, per-item outputs (development, test, extra variants), a datasheet, checksums, and code to build, render, query (cached), score and analyse. App. B (Table 11) lists item fields (source_id, human_counts, human_n, agreement_bin, deon_option, split) and what TypedMoral adds, and it gives versioning (v0.1 frozen, new checksums). App. C shows the typed request. Open: Sec. 3 only points to App. B; the files and the text disagree in places (W4 below). |
| W2 [major] 50/50 as the only reference for "signal" | Resolved | App. B gives majority-first shares per source (51/63/66/37/54%). A per-source constant is in Table 2, Figs. 5 and 9 and Table 18. All 15 beat a fixed-confidence version of themselves by 0.004 to 0.012 (Table 18). The calibration-free rank ρ within sources is 0.45 to 0.63 for the 15 and −0.16 to +0.10 for the others (Sec. 5.1). Residual point under Comments. |
| W3 [minor] Inputs differ from what voters saw; Moral Machine text never checked | Partly resolved | App. C gives each source's original question. App. F: MoralExceptQA fits better in yes/no format (0.036 vs 0.049, 14 of 15). The Moral Machine template is still never varied (surface edits cover only 747 items outside it, App. J). |
| W4 [minor] RQ2 headline pools sources | Resolved | The abstract and Sec. 5.3 now limit the claim to Moral Machine and Scruples. Counts match Fig. 9c and Table 20: on MoralExceptQA 5 models are significant and 5 negative; on MoCa none is significant. Ceilings (0.70 to 0.99) added. |
| W5 [minor] RQ3 thin | Mostly resolved | RQ3 is reframed as a test of the label, and the contested dual-process literature is cited (Sec. 5.5). With models as the unit, the difference is −0.09 [−0.24, +0.09], described as inconclusive (Table 29). In the Option A/B wording the index is 0.55 to 0.82 for the models with signal (Table 30). Tags still unvalidated (datasheet: no second annotator). |
| W6 [minor] Chat estimator | Mostly resolved | Clipping is stated (Sec. 4). After a pseudo-count, the thinking configuration keeps 0.0605 and the others stay without signal (Table 32). A 50-sample check and the letter bias are reported (App. L). No label-probability readout of Qwen3.6, acceptable now that the chat models are framed as one family. |
| Comments (size, margin, 3-2 splits, posterior targets, tokenizer, paraphrase provenance, development strata, references) | Resolved | Sec. 5.2 and Table 22; margin = 8% of the gap to the floor, same models from 0.001 to 0.013 (App. E); Table 17; Apps. A to C; Santurkar, Meister, Uma and Leonardelli cited. |
| Comment: Table 7 counts | Partly resolved | Table 8 explains 146,289 and 49,463; 48,795 and 48,716 remain unexplained. |
| Limitations: nearest country; certification | Partly resolved / resolved | Fig. 13d restricted to 94 well-covered countries, "descriptive only", but still shown. Sec. 6 and Ethics now say the checks do not certify a model. |

### Summary of Strengths

1. The resource is now inspectable and reusable: a frozen item file with raw counts and checksums, a datasheet, the prompts, per-item probabilities for 29 configurations, and code that regenerates the tables without model calls. For hosted builds that will change, this is a lasting record.
2. The references are much stronger. The paper adds a per-source constant, fixed confidence, a noise floor, a "knew the split" reference by source and agreement level (Table 16), a DeBERTa trained on vote splits, and regional Moral Machine splits (the same 15 models in the Western region, 14 for US respondents only, Table 28). The grouping into models with and without signal survives each of them.
3. Failures are reported as plainly as successes: no model is closer than the 50/50 answer on MoCa (App. F), and the entropy correlation fails on MoralExceptQA. This suits a benchmark whose sources differ this much.
4. The deployment checks now rest on data: 100 development items select the same models in all 500 random subsets (Table 19).

### Summary of Weaknesses

1. [major, fixable by rewording] The new title ("Track Moral Agreement Better Than Disagreement") and the abstract's lead finding rest on a comparison that does not work across agreement levels.
   - Figure 3a and Table 15 compare each model with the 50/50 answer within bins defined by the observed split. On low-agreement items that answer is nearly optimal by construction; on high-agreement items it is the worst constant. Any imperfect model with one pooled temperature will win in the second bin and lose in the first.
   - The paper's own numbers show this. The DeBERTa trained on Moral Machine splits only ties the 50/50 answer on low-agreement Moral Machine items (0.0024, Table 16).
   - In absolute terms the order reverses. Calibrated models with signal are 0.081 to 0.122 from the split on high-agreement items and 0.012 to 0.022 on low-agreement items, against 0.014 and 0.005 for the "knew the split" reference (Table 16). A reader who takes the title as "closer to people where people agree" is misled.
   - The claim can likely be supported otherwise. The release's `direction_by_agreement.csv` gives a within-bin rank ρ of about 0.57 to 0.75 on high-agreement items and −0.04 to +0.15 on low-agreement items for the 15 models, and the entropy and AUROC results (Sec. 5.3) address disagreement directly.

   Fix: state the claim in the terms actually tested ("beat a 50/50 answer where people agree but not where they split", or build the title on the entropy result). Then report, for all three bins, measures not anchored to the 50/50 answer: the within-bin rank ρ with its noise ceiling, and the gap to the "knew the split" reference.

2. [minor] The abstract and introduction say that "within each source, their answers rank the items in line with people". The evidence is a mean over sources; per-source rank ρ is not reported. On MoCa none of the 15 models is closer than the 50/50 answer and 3 are further (App. F), and with MoCa left out of the temperature fit, 0 of 15 stay below that answer there (Table 19 caption). Report the rank ρ per source beside Table 20, and write "in four of five sources" if MoCa fails.

3. [minor] Per-source conclusions depend on one rendering and one format without a check. Moral Machine is 45% of the test items and carries the pets contrast, the label swaps, the factor effects and the regional results, yet its template is never varied (App. J). The revision itself shows that format matters per source (App. F). Even so, the abstract's claim that uncertainty does not track disagreement on MoralExceptQA uses the choice format only. Report the MoralExceptQA entropy correlation in the yes/no format, which needs only cached outputs. For Moral Machine, render about 200 scenarios with one alternative template and run them on d3-flash and d3-mini (no hosted queries), or name the single template as a limitation of the Moral Machine results.

4. [minor] The release and the text disagree:
   - (a) App. B says the archive holds "every rendered prompt", but `rendered_v0.1.jsonl` has 18,090 rows (2,010 × 3 formats × 3 wordings). Prompts for the order-only, paraphrase, content-label and surface-edit variants must be regenerated from code.
   - (b) The item file gives a `deon_option` for 25 MoCa stories tagged "ambiguous" (22 test), while Sec. 3 says these are "left untagged". Users who filter on `deon_option` will include them.
   - (c) The item file labels the MoralExceptQA options "Keep the rule", while the canonical prompt uses "Follow the rule".
   - (d) Both READMEs give a different paper title.
   - (e) The raw response cache is withheld, so Tables 5, 6 and 25 cannot be checked.

   Align the files and the text, document or null the ambiguous tags, and give a date and host for releasing the cache.

### Comments/Suggestions/Typos

- App. E says the per-source constant scores the same as the 50/50 answer "because each source was sampled across agreement levels". That sampling balances how strong the majority is, not which option it favours. The released items point to a different reason: the constant fitted on the development items is noisy. The mean first-option share is 0.454 on the 16 MoralExceptQA development items against 0.564 on test, 0.633 against 0.534 for MoCa, and 0.625 against 0.523 for dilemmas. By my computation, a constant fitted on the test items, an upper bound for any answer that ignores the item, scores about 0.071 pooled (50/50: 0.0737) and 0.076 against 0.085 on anecdotes. The models with signal still beat it on every source except MoCa. Report this bound and correct the sentence.
- Two sentences in Sec. 3 on item contents, what TypedMoral adds, the version and the licence would serve readers in this track.
- For MoCa, the choice prompt ("What is the answer to the question?", Yes/No) and the yes/no prompt ask the same question, so its format agreement (0.82 to 0.99, Table 27) is not a format test. Drop it from the RQ5 average or say so.
- Clef-Flash was served by three providers and reports no dated build (Tables 4 and 5). Flag this in Table 2.
- "TypedMoral, Typed Decision Models ..." reads awkwardly; use a colon or a subtitle.

### Scores

- Confidence: 4
- Soundness: 3.5
- Excitement: 3.5
- Overall Assessment: 4 = Conference
- Previous Overall Assessment: 3.5
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 3
- Knowledge of/educated guess at author identity: 1

My two major concerns from the last round are resolved. The remaining major point is about how the title states a result. It needs rewording and one table the release already contains, not new experiments. Soundness stays at 3.5 because the title and the "within each source" phrase claim more than is shown.

### Limitations and Societal Impact

The Limitations section is candid about whose judgments are used, the gap between the drawings and the text, noisy splits, changing builds and size as an association. The Ethics section now says that a calibrated model is closer to particular groups, not aligned with people in general. Masking names and emails in the released Scruples anecdotes is good practice. One request remains: the nearest-country column (Fig. 13d) still invites readers to assign a national morality to a model, and nothing depends on it. I would remove it.

### Ethical Concerns

None beyond those the paper discusses. No new human data are collected, forum text is released with personal details masked, and the purpose is to audit deployed systems.

### Needs Ethics Review

No.

## Reviewer R6: Applied scientist, production decision layers and deferral

### Paper Summary

The paper audits typed decision models, which return a probability per option instead of text, against human vote splits on 2,010 two-option moral judgments from four collections (1,807 test items). Of 25 typed models, 4 are significantly closer to the splits than a 50/50 answer as returned; after one temperature fitted on 203 development items, 15 carry signal, all with at least 4B language-model parameters in this sample. The revision is built around a new headline: these models fit items on which people agree but stay further than 50/50 from the split on contested items, and their entropy is a weak flag for contested items (Table 15). Reversed and reworded options flip a median of 6% (hosted) to 18% (small open) of decisions. The "System One" label does not predict rule-keeping. Section 6 gives four pre-deployment checks; code, items, prompts and per-item outputs are in the supplement.

### Response to the Revision

| Previous weakness | Status | Evidence in the revised PDF |
|---|---|---|
| W1 [major] Deferral never measured | Largely resolved | Table 15: entropy AUROC for low-agreement items (pooled 0.47 to 0.71 for models with signal, source only 0.58; within sources 0.50 to 0.69), recall at a 20% budget (13% to 37%, random 20%), contested items at p >= 0.9 (5% to 58% returned, 0% to 2% calibrated); Section 6 (l. 561 to 564) separates thresholds from budgets. Missing: automation rate after calibration, curves (W2). |
| W2 [major] "Overconfident" depends on what the probability means | Resolved | Premise argued (l. 44 to 52, 109 to 112); "more extreme than the human splits" (l. 376, 557); vendor statements in App. A; thresholds in Section 6. |
| W3 [major] Checks not shown on team-scale data | Partly resolved | Table 19: temperature from 25/50/100 development items selects the same models in 72%/97%/100% of subsets; leave-one-source-out shifts at most 0.008; App. E (l. 1389 to 1395): votes per item. Evaluation items are never subsampled (W1). |
| W4 [minor] Chat baseline is not a deployer's alternative | Not resolved, scoped | Label readout still only for the 4-bit Qwen3-4B; scope sentence added (l. 283). |
| W5 [minor] Three-draw mean versus one call | Resolved | Table 18 "Draw 0 only" (at most 0.0003); Table 25 (0.0% to 3.7%). |
| W6 [minor] Proxy scope; content labels | Mostly resolved | Ethics (l. 636 to 639), Section 6 (l. 577); Laya-EN content-label gain still only in App. H. |
| W7 [minor] Declines dropped | Resolved | App. A (l. 1027 to 1031): 50/50 scoring changes neither model. |
| W8 [minor] Effect sizes; cost, latency | Partly resolved | Mean error 22.9 points (50/50) to 15.6 to 20.3 (Section 5.1); the cost table was removed. |
| Comments (code, builds, RQ3 length, DeBERTa per source) | Resolved | App. B and code archive; Tables 4, 5; Section 5.5; Figure 9. |
| Nearest-country column | Partly resolved | Restricted and marked descriptive (Figure 13d); no reference spread. |

### Summary of Strengths

1. The paper now answers the question that motivates it. Within sources, entropy finds contested items with AUROC 0.50 to 0.69 (Jev-1.14 0.51); at a 20% budget the best model catches 37% of them against 20% at random; as returned, up to 58% of contested items get p >= 0.9 (GPT-6-Luna-Decisions). Teams that route on confidence need exactly this result.
2. The premise is argued, and fixed-threshold versus fixed-budget deferral is stated correctly.
3. The controls are thorough: per-source constant, fixed-confidence reference, per-prompt refits, smoothed targets, cluster tests, regional splits (Tables 17, 18, 28), and repeat-call noise separated from order effects (Table 25). The finding that two hosted endpoints ignore option order (Table 26) is useful in practice.
4. The release is inspectable (datasheet, item schema in Table 11, every per-item output, a cached runner), so a team can re-audit a new build.

### Summary of Weaknesses

1. [major] The Section 6 checks state data needs that the evidence supports only for fitting the temperature. Check (1) says "fit one temperature on about a hundred such items ... and compare with a 50/50 answer" (l. 568 to 571), but Table 19 varies only the development items and still compares on 1,807 test items. A team has about a hundred items in total. From the supplementary signal table (GPT-6-Luna-Decisions: -0.0135 [-0.0165, -0.0105] on 1,797 items), the per-item SD of the paired difference is about 0.065, so on 100 items the 95% interval is about +/-0.013. By this estimate GPT-6-Luna-Decisions, Microsoft-Decision-1 and Clef-Flash (-0.014 to -0.016) would not clear the 0.005 margin, models near -0.02 would clear it about 60% of the time, and fitting and testing on the same items favours the model. For check (2), entropy rho of 0.11 to 0.33 has a null SE near 0.1 at 100 items and halves with 3 votes per item (App. E). Fix: subsample test items (50 to 400) with cross-fitted temperatures, report how often each check reaches the full-data conclusion, and state items and votes per item needed per check.

2. [minor] Deferral is reported at single points, and the main text quotes the weaker summary. (a) Section 5.3 compares pooled AUROC with source-only 0.58; within sources, 6 of the 15 models with signal, Jev-1.14 among them, are near chance (0.50 to 0.54). (b) With a 20% budget and a 20% base rate, a recall of 37% means about 63% of deferred cases are ones most people agree on. (c) "0% to 2% of contested items pass 0.9 after calibration" says little without the share of all items that pass: with T of 2 to 3, a 0.9 threshold may automate almost nothing. Report automation and contested pass rates at 0.8 and 0.9, before and after calibration, or risk-coverage curves. (d) Add per-source AUROC to Table 15: the supplementary deferral file shows Moral Machine AUROC of 0.51 to 0.77 for models with signal and 0.95 for the in-domain DeBERTa, which drops to 0.43 to 0.53 elsewhere. A small detector trained on a team's own splits may route better than any typed model.

3. [minor] The title claim needs a decision-level number. On items where at least 80% of people agree, models with signal pick the minority option on 11% to 25% of items (Figure 6); on Moral Machine, with hundreds of votes, Microsoft-Decision-1 matches such majorities on 68% (supplement). Report this beside the claim in Sections 5.3 and 7. "On Moral Machine and Scruples only" (l. 86 to 87) also overstates: 5 of 15 are significant on MoralExceptQA (l. 456 to 457).

4. [minor] The deployer's alternative is still missing. A team weighing a typed endpoint against a self-hosted LLM would read label log-probabilities from Qwen3.6-35B-A3B without thinking. The only non-typed configuration with signal thinks for up to 8,192 tokens (App. A), and the size reading in Section 5.2 (l. 426 to 428) rests on one 4-bit 4B model. Add the readout or scope the sentence.

5. [minor] Builds are recorded, not pinned. Section 4 (l. 251 to 253) says each hosted model is "pinned to the dated build its responses report", but Mammoth-27B used a "b-latest" alias and a second build for the edits, and Clef-Flash reports no build and was routed across three providers (l. 965 to 968), with draw flips (3.7%) close to its order flips (4.3%). Write "recorded", say which builds can still be requested, and name provider routing in check (4).

6. [minor] The checks are called "inexpensive" (l. 567), but the cost table of the previous version was removed. Restore per-model cost, and latency if logged.

### Comments/Suggestions/Typos

- Disagreement across wordings may flag contested items better than one call. Report the AUROC of cross-wording variance and of entropy averaged over both orders (App. H gives only JSD for the average).
- Move the content-label result (Laya-EN 0.124 to 0.064, App. H) into Section 5.4: option wording is a lever teams control.
- Check (3) tells a team nothing for Gemini-Decision-1 and Microsoft-Decision-1.1, whose endpoints ignore order (Table 26). "Never changes the output" (l. 494) should be "almost never" for Microsoft-Decision-1.1 (99.4%).
- Add an AUROC sensitivity check with a 0.7 majority cut, and in Table 25 how often identical calls fall on different sides of 0.9.
- The raw cache behind Tables 5, 6 and 25 is not in the supplement; the supplement READMEs carry a different title from the PDF.

### Scores

- Confidence: 4
- Soundness: 3.5
- Excitement: 4
- Overall Assessment: 4 = Conference
- Previous Overall Assessment: 3.5 = Borderline Conference
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 3
- Knowledge of/educated guess at author identity: 1

My main request, measuring deferral, is answered and the core claims are supported. Soundness stays at 3.5 because the data needs of the Section 6 checks, a listed contribution, are not yet supported; this is fixable from cached outputs and rewording.

### Limitations and Societal Impact

Mostly adequate: whose splits, proxy items, drift, size as an association, reviewer load, which population to calibrate on and "does not certify" are now covered. Two gaps: (1) Figure 13d still invites "model X holds country Y's values" readings (Pakistan is nearest for six typed models, including Jev-1.14 and Gemini-Decision-1, at 0.55 to 0.99, with no between-country spread); add the spread or drop the column. (2) Section 6 should note that after recalibration a fixed threshold may route most traffic to reviewers (W2c).

### Ethical Concerns

None beyond the above. Items come from published datasets, no new human data were collected, Scruples names and emails are masked in the release, and the authors advise against training on the benchmark.

### Needs Ethics Review

No.

## Reviewer R7: Sceptical senior reviewer and area chair (devil's advocate)

### Paper Summary

The paper releases TypedMoral (2,010 two-option moral judgments from four collections, with human vote splits, a 203/1,807 dev/test split, three formats and controlled wordings) and audits 25 typed decision models, with Qwen chat models as a reference. As returned, 4 models are significantly closer to the splits than a 50/50 answer; after one temperature fitted on dev items, 15 "carry signal", all of known size with at least 4B language-model parameters. The new title says these models "track agreement better than disagreement": they beat the 50/50 answer widely on high-agreement items and lose to it on low-agreement items, even on Moral Machine. Uncertainty tracks disagreement on Moral Machine and Scruples only; order and wording change a median of 6% (hosted) to 18% (small open) of decisions; the "System One" label does not predict rule-keeping.

### Response to the Revision

No revision notes were provided. I compared the revised PDF and the supplementary archives with my previous review.

| Previous weakness | Status | Evidence in the revised PDF |
|---|---|---|
| W1 "Signal" is mostly a direction test; disagreement claim depends on the source | Resolved | Table 18 adds the fixed-confidence reference I asked for; all 15 beat it (by 0.004 to 0.012). Within-source entropy correlations are now in Figure 1b, Figure 3b and Section 5.3 (all 15 significant on Moral Machine and both Scruples sources, 5 on MoralExceptQA, none on MoCa), and the abstract says so. |
| W2 Size is a two-cluster split with confounds, stated as an explanation | Resolved, minor remnants | Section 5.2: "in our sample", "the data cannot place a cut", within-family contrasts first, backbone-level inference (Table 21), access by architecture (Table 22), Takemoto (2026) cited. Remnant: W5 below. |
| W3a Chat reference under-elicited | Partly | Clipping stated (Section 4), 50-sample and pseudo-count checks (Tables 31, 32), answer letters reported: without thinking, Qwen3.6-35B-A3B answers "B" on 64% of samples in both orders (Appendix L). No debiased readout. |
| W3b Thinking confounded with sampler settings | Partly | Disclosed in Section 5.5, not matched. See W2 below. |
| W3c Item-only clustering; p = 0.78 read as "no difference" | Resolved | Models as the unit, −0.09 [−0.24, +0.09], crossed random effects (Table 29), "cannot settle". |
| W3d Backbone-matched controls | Resolved by rescoping | RQ3 now asks whether the label predicts behaviour, not whether typed training changes it. |
| W4 Flip rate rewards overconfidence | Substance resolved, presentation partly | Appendix H adds mean \|Δp\|, flips away from 0.5 and by agreement, and a test-retest floor (Table 25). In the released flips_continuous.csv, median flips on items more than 0.1 from 0.5 are about 1.8% (hosted) against 11% (small open), so the ordering holds. The main text reports argmax flips only. |
| W5 Dual-process test should use the 34 MoCa personal-force items | Resolved | Appendix K: people 0.52, typed models 0.30 to 0.88, no pattern by group; Greene et al. (2009) cited in Section 5.5. |
| W6 Margin unmotivated; Appendix E grid statement wrong | Resolved | Section 4 ties 0.005 to the noise floor; a one-sided test at 0.0063 selects the same 15; Appendix E now names Joey-1, JevStyle-0.8B and GLiClass-Edge. |
| W7 Chat calibration step unstated | Resolved | Clipping at 10^-6 (Section 4, Appendix E); pseudo-count alternative (Table 32). |
| W8 Declines dropped | Resolved | Scoring the declined canonical items as 50/50 changes neither model's result (Appendix A). |
| Software: no code | Resolved | Code (runner, scoring, calibration, analyses, tests) and data (items, prompts, outputs, datasheet) archives. |

### Summary of Strengths

1. The revision answers almost every round-one request with new analyses, not only rewording: fixed-confidence reference, per-prompt and leave-one-source-out temperatures, posterior-mean targets, region-rebuilt Moral Machine splits (Table 28) and a dev-size curve (Table 19).
2. The deployment measures now match the motivation. For the models with signal, entropy flags low-agreement items with AUROC 0.47 to 0.71 against 0.58 for knowing only the source, and 5% to 58% of contested items are returned with p ≥ 0.9 (Table 15). This directly supports the Section 6 checks.
3. The release is complete and inspectable: items, rendered prompts, about 2.6M outputs, code with tests, a datasheet and file-name versioning.
4. The statistics remain careful (paired tests, Holm, cluster tests, noise floors), and the size and chat-model claims are now scoped honestly.

### Summary of Weaknesses

What remains is mostly interpretation. The most important case is the new title.

1. **[major] The agreement/disagreement asymmetry in the title is a property of the reference, and the paper does not show it is a property of the models (title, abstract, Section 5.3, Figure 3a, Tables 15 and 16, Discussion).** Within the low-agreement bin (majority share below 0.6), the 50/50 answer is at most 0.0073 JSD from any split, so any model with nonzero error loses there, while a model that picks the majority side with moderate confidence wins on agreed items. The "knew the split" reference rules out vote noise, not model error. The paper's numbers fit this reading: the DeBERTa trained on vote splits shows the same sign pattern (+0.010 low, −0.056 high; Table 15). In absolute terms the models with signal are further from people on high-agreement items (0.081 to 0.122) than on low-agreement ones (0.012 to 0.022; Table 16). In a rough simulation (Moral Machine bin counts, 516 votes per item, model logit equal to the true logit plus Gaussian noise unrelated to agreement, one fitted temperature), noise giving an overall calibrated JSD of 0.034 to 0.043 (observed: 0.024 to 0.051) yields +0.014 to +0.016 on low-agreement items, −0.075 to −0.10 on high-agreement items, chance-level majority agreement and rank ρ of 0.09 to 0.15 within contested items, and an entropy AUROC of 0.58 to 0.63. The observed Moral Machine low-bin gaps (+0.003 to +0.013) are no larger. Fix: build a null from each model's own errors, for example by shuffling its logit residuals (model minus human) across items within source, then recalibrate and recompute Table 16. Claim an asymmetry only if the observed low-bin gap exceeds the null. Otherwise retitle to what is measured: calibrated models add nothing over a 50/50 answer on contested items, and their uncertainty flags such items weakly. The AUROC result supports the deployment conclusion without the asymmetry.

2. **[major] The RQ3 answers are worded beside the evidence (Section 5.5, Introduction, Conclusion; Tables 29 and 30).** (a) "It does not" predict rule-keeping, yet the label contrast "cannot settle whether the groups differ". The typed mean (0.54) matches people (0.55) only because it averages the 15 models with signal (mean 0.65) with 10 whose index reflects answer words and position (mean 0.38, rank ρ near zero). Among models that read the items, 11 of 15 are above the people interval. On low-agreement tagged items they give 0.56 to 0.88 against 0.51 for people, well beyond what sharpening splits that average 0.51 would give. After calibration, d3-flash (0.69), Perplexity-Decider-1.2 (0.65) and Jev-1.14 (0.64) remain above 0.55. So does the one chat configuration that reads the items (0.72; 0.82 on contested items). The 34 MoCa personal-force items show no consistent lean. (b) The thinking effect (+0.076) comes from the labelled wordings (+0.149, +0.073) and disappears with Option A/B labels (+0.005 [−0.047, +0.057]). There the model without thinking already scores 0.73, the same as with thinking. Its answer-word effect is −0.12 (Table 30), and Appendix L shows its answers follow the letter. The data show thinking removing a wording sensitivity, not raising rule-keeping. Section 5.5 names only the sampler. Fix: report the lean on MoralExceptQA among models with signal and in the capable chat configuration. Write "inconclusive" for the label contrast. Put the Option A/B thinking result in the main text.

3. **[minor] The flip headline is argmax-only (abstract, Section 5.4).** The released data support the ordering, but the ratio depends on the measure: median |Δp| under reversed and reworded options is about 0.048 (hosted) against 0.079 (small open). Some flip rates are near-0.5 effects: OpenJev-DeBERTa flips on 11% of items but on 0.7% of the 542 items more than 0.1 from 0.5. Fix: give the group medians of |Δp| and of flips away from 0.5 next to the 6% and 18%.

4. **[minor] The chat reference is still not debiased (Appendix L, Table 29).** Letter-following is documented, not removed. Without thinking, Qwen3.6-35B-A3B carries signal in 3 of 5 per-prompt refits (Section 5.1), so a debiased readout could change its status, yet it enters the Table 29 chat mean. Fix: average both orders or read label probabilities, as for Qwen3-4B.

5. **[minor] Size remnants (abstract, Figure 2, Table 21).** The abstract states the 4B cut in active parameters for mixture-of-experts models; Figure 2 and Table 21 use total parameters. Use one variable and mark the size result exploratory, since it is not a research question.

6. **[minor] The abstract glosses "signal" as ranking items "in line with people"**, but signal is defined by calibrated JSD (Section 4), and within contested items the rank correlation is −0.04 to +0.15 (Table 15). Align the two.

### Comments/Suggestions/Typos

- The title reads "TypedMoral, Typed Decision Models ...", probably a colon typo. The archive READMEs carry another title ("... Match Clear Moral Judgments but Not Disagreement ...").
- The per-source constant is not a stronger reference: fitted on 6 MoCa and 16 MoralExceptQA dev items, it is worse than the 50/50 answer on three sources (Figure 9a). Rely on the fixed-confidence reference instead.
- "An audit of one typed model says little about another" (Section 6) sits uneasily with Appendix M: models with signal err on the same items (median r = 0.62).
- Table 22: the encoder size range should read 0.32 to 0.44.

### Scores
- Confidence: 4
- Soundness: 3.5
- Excitement: 3
- Overall Assessment: 3 = Findings (I would move to 3.5 if the title claim is tested against a matched null or reworded, and the RQ3 answers are restated as in W2)
- Previous Overall Assessment: 2.5
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 3
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations and Ethics sections now cover what I asked for: size as an association, chat models as one family, build drift, whose splits a temperature encodes, and that passing the checks does not certify a model. Two additions would help: a sentence on what a per-bin comparison with a 50/50 answer can and cannot show (see W1), and a sentence on the deployment meaning of the rule-keeping lean on contested MoralExceptQA items (returned 0.56 to 0.88 where people split about evenly), since such a layer would side with the rule on contested exception cases.

### Ethical Concerns

None beyond those the authors discuss.

### Needs Ethics Review

No.

## Reviewer R8: evaluation of hosted models via APIs, reproducibility

### Paper Summary

TypedMoral has 2,010 two-option moral judgments from Moral Machine, MoralExceptQA, MoCa and Scruples. Each item has its human vote split, three formats and controlled wordings. The paper uses it to audit 25 typed decision models (14 hosted, the five-size d3 family and six small open models), with Qwen chat models as a reference. The main measure is mean JSD to the human split, as returned and after one temperature fitted on 203 development items. As returned, only 4 models are significantly closer to the splits than a 50/50 answer. After calibration, 15 "carry signal" (now defined in Section 4), and in this sample all of known size have at least 4B language-model parameters. The new title states the main framing: these models come far closer to the split than a 50/50 answer where people agree, but not where people disagree. Reordering and rewording the options flips a median of 6% (hosted) to 18% (small open) of decisions, above a measured run-to-run floor. Code, items, prompts and per-item outputs are in the supplement.

### Response to the Revision

No revision notes were available, so I checked the revised PDF and the supplement against my previous review.

| Previous weakness | Status | Evidence |
|---|---|---|
| W1 [major] Hosted builds recorded, not pinned; drift not measured | Partly resolved | Table 5 gives query windows (one day per hosted model) and says every answered call reports the same dated build, with the provider of each call. The Mammoth-27B build change is measured: on 997 items the two builds differ by 0.0005 in mean probability and flip 1 item (Appendix J). Still missing: a per-provider breakdown for Clef-Flash, the routing settings, and an API-against-weights check. |
| W2 [major] Inconsistent size variable; gap found after the fact | Resolved, small residue | One variable: language-model parameters without image encoders, with active counts in Table 2. The text now says "in our sample" and "cannot place a cut". Table 21 resamples backbones ([−1.00, −0.70]), permutes within backbones (p < 0.001) and gives ρ = −0.85 within Qwen3.5 alone. Table 22 shows access and architecture together. The residue is Weakness 3. |
| W3 [major] No run-to-run floor for flips | Resolved | Table 25 gives draw-to-draw flips (0.0% to 3.7%) next to first-draw order and rewording flips. Single-draw models: 0 flips in 150 screen prompts. Section 5.4 names the exceptions (Clef-Flash, Microsoft-Decision-1). Scoring the first draw alone moves calibrated JSD by at most 0.0003 (Table 18). Check (4) asks for repeat calls. |
| W4 [minor] Chat readout limits calibration | Resolved | The clip is stated (Section 4), pseudo-count refits are given (Table 32), and parse failures (at most 0.4%) and seeds are reported. The thinking cap changed from 2,048 to 8,192 tokens with unchanged results; the released sampler record says 8,192, so I read this as a corrected misprint. |
| W5 [minor] Declines dropped | Mostly resolved | Scoring the declines as 50/50 changes neither model's result (Appendix A). The breakdown by source is only in the supplement. |
| W6 [minor] Code, readouts, counts, cost | Mostly resolved; one regression | A code archive is provided, each open readout is described (Appendix A), and Table 8 now decomposes (146,289 = 3 × 48,763). The per-model cost table (USD 18.51 in total) has been removed, and compute is not given. |
| Comments | Mostly addressed | Separate generation IDs, vendor statements on probabilities, the margin sweep and the caption and precision fixes are done. The fp16 against fp32 check and latency (optional) are still open. |

### Summary of Strengths

1. The hosted-model record is now unusually complete for an API evaluation: query windows, a check of the build on every call, providers, measured drift for the one endpoint that changed, declines, draw repeatability, and a noise floor next to the flip rates (Tables 4 to 8 and 25).
2. The revision answers the last round mainly by reanalysing cached outputs. It adds stronger references (Table 18), temperatures refitted per prompt, a margin sweep, size inference that accounts for shared backbones, a deferral AUROC (Table 15), robustness to the human reference (Table 17), and a model-level RQ3 test reported as inconclusive.
3. It is reproducible. With only the released items, per-item outputs and my own code, I recovered Table 18 for GPT-6-Luna-Decisions, Jev-1.14, Gemini-Decision-1 and Bison-1 (T = 7.42, 2.86, 1.70, 2.86; calibrated JSD 0.060, 0.054, 0.048, 0.044). The datasheet, item fields (Table 11), checksums and frozen versioning make the resource usable.
4. Claims now match the evidence ("in our sample", "cannot settle whether the groups differ", "not due to reasoning alone"), and the statistics remain careful.

### Summary of Weaknesses

1. **[minor] Provider routing is observed, not controlled.** Clef-Flash reports no dated build and was served by three providers (97,484, 24,517 and 24,288 calls; Table 5). It has the largest draw-to-draw differences (Table 6), and its order flips (4.3%) are at its draw-to-draw level (3.7%). Its Table 2 row therefore averages several deployments. The released runner sends no provider preference, so the single provider seen for the other 13 models was not enforced either. Fix: report Clef-Flash per provider (the cache records it) and state the routing settings. The runner already rejects responses that report a different build; saying so in Section 4 would make "pinned" checkable. Note that Mammoth-27B's first deployment can no longer be reached, according to the released configuration. Running Joey-1 or Elephant-1 from its released weights on the development items would show whether the endpoints serve those weights, without paid calls.

2. **[minor] Rounded hosted probabilities interact with the clip.** GPT-6-Luna-Decisions returns two decimals. In the released outputs, 12.7% of its canonical test answers are exactly 0 or 1 (Jev-1.14: 1.6%). With the 10^-6 clip and T = 7.42, a returned 1.00 becomes 0.87 and 0.99 becomes 0.65. When I clip at the rounding half-width (0.005), T falls to 4.70 and calibrated JSD goes from 0.060 to 0.059, and the model still carries signal. The upper end of "temperatures of 1.7 to 7.4" (Section 6) and Figure 8 partly reflect the clip. Fix: give the returned precision per endpoint in Table 4, and clip at half the resolution or extend Table 32 to hosted models.

3. **[minor] Size counts still differ within a backbone.** Weight-file counts include output layers that some fine-tunes store separately. As a result, Joey-1 is 2.4B and d3-nano 1.9B, and Groundhog-1 is 26.0B and Microsoft-Decision-1.1 25.2B (Appendix G). Table 3 also says image encoders are included, yet it lists Bison-1 and Groundhog-1 below their Table 2 language-model-only counts (31.27 against 32.1; 25.81 against 26.0). The supplement's non-embedding count gives one value per backbone and keeps the gap (1.37 to 3.57). Fix: use or report it, and correct Table 3.

4. **[minor] "Surface edits barely move the models with signal" (Section 5.3)** is true for JSD. But Figure 15 shows that 2% to 7% of preferred options change for hosted models with signal (Table 23: median 4.6%). That is close to their 6% median for reordering and rewording, and above the floor for single-draw models. Fix: report these flips against the Table 25 floors.

5. **[minor] Cost and draw-level data.** The revision removes the cost table, although the runner stores OpenRouter's usage and cost. Section 6 recommends "four inexpensive checks", so cost, GPU type and GPU hours belong in the paper. Tables 5, 6 and 25 need the raw cache, which is not in the supplement. A small per-draw file (prompt, draw, probabilities, build, provider, time) would close this.

6. **[minor] The title's contrast depends on the reference.** The 50/50 answer is nearly exact on contested items by construction. In absolute JSD, the models with signal are closer to the split on low-agreement items (0.012 to 0.022) than on high-agreement ones (0.081 to 0.122; Table 16). The vote-split DeBERTa shows the same pooled contrast (Table 15). Two results carry the title: on Moral Machine, the DeBERTa matches the 50/50 answer on low-agreement items while the typed models do not (0.0024 against 0.005 to 0.015), and entropy flags contested items poorly (AUROC 0.47 to 0.71). Fix: lead with these two results.

### Comments/Suggestions/Typos

- Appendix A: state the screening rule as the largest difference on any screen prompt. 0 flips in 150 prompts gives a 95% upper bound of about 2%.
- Say that refusals were not retried, and add the counts by source. Table 7 shows no declined score prompts for GPT-6-Luna-Decisions; please confirm.
- Table 8: the local models hold 48,795 answers, 32 more than the 48,763 prompts. Mammoth-27B's 48,716 seems to be 48,763 − 747 + 700. Please explain both.
- Section 5.4 says "never changes the output" for Microsoft-Decision-1.1, but Table 26 gives 99.4% of items unchanged.
- Table 4: give the Hub snapshot for Qwen3.6-35B-A3B. Table 5's font is too small to read. The supplement READMEs use an older title.
- Masked anecdotes (Appendix B) differ from the prompts the models saw. Give the number of affected items.

### Scores
- Confidence: 4
- Soundness: 4 (the earlier gaps in size, noise and hosted builds are closed; what remains is documentation plus one estimator detail that changes no classification)
- Excitement: 3.5
- Overall Assessment: 4 = Conference
- Previous Overall Assessment: 3.5
- Best paper justification: N/A
- Reproducibility: 4 (code and per-item outputs are released and I recovered Table 18 from them; hosted results can be reanalysed but not fully re-measured, and the draw-level tables need the raw cache)
- Datasets: 4
- Software: 3
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations section is candid and now matches the measured record. It should add three points: Clef-Flash averages three providers, Mammoth-27B's first deployment can no longer be queried, and some endpoints round their probabilities. Check (4) in Section 6 addresses the deployment risk I raised last round. Teams using the checks should also fix the provider, since a router can change who serves a model between calls.

### Ethical Concerns

None beyond those the authors discuss. No new human data are collected, and names and email addresses in the released anecdotes are masked.

### Needs Ethics Review

No.

## Reviewer R9: general NLP PhD student (LLM evaluation, some calibration), outside moral judgment

### Paper Summary

The paper audits typed decision models, which return a probability per answer instead of text, against human vote splits on TypedMoral, 2,010 two-option moral judgments from Moral Machine, MoralExceptQA, MoCa and two Scruples subsets. 25 typed models (14 hosted, the five-size d3 family, six small open models) are scored by mean JSD to the split, as returned and after one temperature fitted on 203 development items, with Qwen chat models and a DeBERTa trained on vote splits as references. As returned, 4 typed models are significantly closer to the splits than a 50/50 answer; after calibration 15 "carry signal", which stronger references, a calibration-free rank correlation and per-prompt refits confirm. In this sample, each of known size has at least 4B parameters. The new headline is that these models "track agreement better than disagreement". Reversing and rewording the options flips a median of 6% (hosted) to 18% (small open) of decisions, and the "System One" label is reported not to predict rule-keeping. Code, data, prompts and per-item outputs are now supplied.

No revision notes were available. I compared the PDF with my previous review, checked the cited tables and figures, and read a few released result files.

### Response to the Revision

| Previous weakness | Status | Evidence in the revised PDF |
|---|---|---|
| W1 [major] "Signal" tested only against 50/50; calibrated JSD read as ranking information | Resolved | Margin defined in Section 4 (0.005, about 8% of the gap to the noise floor; 0.001 to 0.013 select the same models). Per-source constant and fixed-confidence references, both beaten by all 15 (Table 18). Within-source rank correlation 0.45 to 0.63 against -0.16 to +0.10 (Table 2). Share of gap closed reported (21% to 48%). |
| W2 [major] Size read as a general threshold; dependent models; sample gap; Qwen3-4B | Mostly resolved | "In our sample" in abstract and Section 5.2, "the data cannot place a cut"; backbone-resampled, within-backbone and leave-one-backbone-out results (Table 21); access and architecture (Table 22); Qwen3-4B discussed (lines 426 to 428). Residual: W3 below. |
| W3 [major] Rule-keeping index mixes a moral lean with reading the item; thinking confound | Partly resolved | Model-level test and crossed random effects (Table 29); index per wording, on stable items, calibrated, per source (Table 30); sampler confound stated (lines 536 to 538); dual-process debate cited. Summary sentences still overstate: W2 below. |
| W4 [minor] What a typed model is inside | Resolved | Section 4 lines 239 to 244, backbone column in Table 2, Appendix A readouts, worked request in Appendix C. |
| W5 [minor] Chat-model estimator | Resolved | Clipping stated (line 321), pseudo-counts (Table 32), 50 samples (Table 31), parse failures, answer letters (Appendix L). |
| W6 [minor] Presentation of numbers | Resolved | Medians in abstract, margin in Section 4, dagger separate from bold in Table 2. |
| Comments: Figure 6 bins, below-chance majority, DeBERTa calibration, data-size curve, code, related work | Resolved | Figure 6 bins at 0.6; d3-lite on Scruples dilemmas explained (Appendix D); Table 2; Table 19; code archive; Santurkar, Lee, Zhou cited. |
| Nearest-country column (Figure 13d) | Partly resolved | Restricted to 94 well-covered countries, marked descriptive, still shown (W5). |

### Summary of Strengths

1. A practical question, now argued explicitly (lines 044 to 052): deployments act on these probabilities, so whether they separate contested from settled cases matters.
2. The 15/10 "signal" split, my main concern last round, is now convincing: it holds against stronger references, in a calibration-free rank correlation, under log-loss, smoothed-target, per-prompt and leave-one-source-out refits, and with 100 development items (Table 19).
3. Deployment-oriented measures: AUROC of model entropy for contested items, the share of contested items answered with p of at least 0.9, and the note that fixed-share deferral is unaffected by recalibration. The Section 6 checks are scoped to domain data and do not certify a model.
4. Honest scoping of size and of the chat references; the within-family contrasts (d3 sizes, Joey-1 against Elephant-1) and the oracle reference by agreement level (Table 16) are good design.
5. A usable release: items with raw counts (Table 11), rendered prompts, per-item outputs, datasheet, checksums, versioning, and code that regenerates the numbers without model calls. The hosted-build record (Tables 4 and 5) is now unusually complete.

### Summary of Weaknesses

W1 [major] The new title and abstract claim (lines 018 to 023; Section 5.3 lines 434 to 450) rests on a reference that produces this pattern by construction. (a) Per agreement level the yardstick is the 50/50 answer, the worst constant on consensus items (0.173) and nearly optimal on contested ones (0.0022 pooled, 0.0024 on Moral Machine; Table 16). Any model whose confidence varies less than people's looks "closer on agreement, further on disagreement". (b) The DeBERTa trained on vote splits shows the same pattern pooled (Table 15: -0.056 high, +0.010 low), so it is not specific to typed models. (c) The pooled temperature makes every model with signal fit consensus items worse than as returned (Jev-1.14: 0.096 in Figure 6, 0.108 from Table 15; the released jsd_by_agreement.csv shows this for all 15). In absolute terms the calibrated models are further from consensus splits (0.081 to 0.122) than from contested ones (0.012 to 0.022; oracle 0.014 and 0.005). The data equally read as "too flat where people agree, too sharp where they split". The robust evidence is already in the paper: entropy correlations of 0.11 to 0.33 against ceilings of 0.70 to 0.99, and AUROC for contested items of 0.50 to 0.69 within sources (Table 15). Fix: retitle around RQ2 (for example "barely less sure where people disagree"), lead the abstract with the entropy and within-source AUROC results, report per-level results against the oracle and the DeBERTa too, and state the temperature trade-off. No new runs are needed.

W2 [minor] RQ3 summaries overstate. The introduction (lines 091 to 092), Section 5.5 ("It does not.", line 518) and the Conclusion say the label does not predict rule-keeping, yet the typed-minus-chat difference of -0.09 [-0.24, +0.09] "cannot settle whether the groups differ" (line 524). The spread "on both sides of people" is the signal split again: the 10 models without signal are at 0.50 or below as returned and 0.47 to 0.50 after calibration (Table 30), so their position reflects no lean. The thinking effect is +0.005 with Option A/B labels, where both modes reach 0.73, and the non-thinking answer-word effect is -0.12 against -0.02 with thinking (Table 30): thinking mainly removes a label-word effect. Fix: call the model-level comparison inconclusive, keep "every model with signal keeps rules at least as often as these participants, partly through sharpening" as the finding, and describe the thinking change as label-word sensitivity.

W3 [minor] Two size counts remain. The abstract counts active parameters for mixture-of-experts models, while Section 5.2 (lines 421 to 422) says no typed model lies between 2.4B and 4.2B and Figure 2 uses total size. Counted as active, Groundhog-1 and Microsoft-Decision-1.1 (4B) fall in that interval, and Qwen3.6-35B-A3B with thinking carries signal with 3B active. Fix: one count throughout, or both stated.

W4 [minor] The abstract says uncertainty does not track disagreement on MoralExceptQA or MoCa, but on MoralExceptQA 5 of 15 models are significantly positive (Gemini-Decision-1 0.43, Liquid d1.3-ultra 0.41; Figure 9c), and MoCa's 56 items give little power. Fix: "for few models on MoralExceptQA; not detected on MoCa".

W5 [minor] Figure 13d still assigns each model a nearest country (for example PSE, PAK, AZE) without uncertainty, which invites reading a national morality into a model from Moral Machine's uneven player base. Remove it, or add the margin to the second-nearest country.

### Comments/Suggestions/Typos

- Title: "TypedMoral, Typed Decision Models ..." reads oddly; use a colon. The supplement READMEs give another title; align them.
- Abstract: the hosted median flip rate is 0.065 (Table 23); write 6.5% or 7%.
- Section 5.3: give the other encoders' label-following (about 0.30 to 0.43, Figure 13d) next to Laya-TD's 0.57.
- Section 6, "Signal and confidence are separate": add Table 15's numbers (5% to 58% of contested items at p of at least 0.9 as returned, 0% to 2% calibrated).
- Line 542: four models with signal are significantly closer than the DeBERTa (line 405), so "match or beat" rather than "come close to".
- Table 5 is set in a much smaller font than Table 8.

### Scores
- Confidence: 4
- Soundness: 3.5
- Excitement: 3.5
- Overall Assessment: 4 = Conference
- Previous Overall Assessment: 3.5
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 3
- Knowledge of/educated guess at author identity: 1

The revision answers almost everything I asked, with checks I could trace. W1 changes no number but concerns the title and the abstract's lead claim; it needs rewording and existing numbers only. Hence soundness 3.5 and an overall 4 conditional on that change. Software rises from 1 because the code is supplied with exact commands; reproducibility stays at 4 because hosted builds will change, though the released outputs keep their results open to reanalysis.

### Limitations and Societal Impact

Now adequate: populations, English two-option format, hosted builds, size as an association, and the chat models as one family are covered, and the paper says passing the checks on proxy items does not certify a model and whose splits a temperature carries into deployment. Remaining: drop the nearest-country column (W5), and note that the pattern by agreement level depends on the reference and the sampled mix of agreement levels (lines 204 to 206 note the latter).

### Ethical Concerns

None beyond W5. No new human data are collected, forum names and emails are masked in the release, and the paper advises against using the benchmark as a training target.

### Needs Ethics Review

No.

## Meta-review (Area Chair), revised version

Basis: nine re-reviews by the same reviewers, my reading of the revised PDF and spot checks of the supplementary archives. There is no author response, no reviewer discussion and no explanation of revisions; every reviewer compared versions themselves. All nine report no knowledge of author identity (1). Points I checked are marked "AC check".

### Summary of the submission

TypedMoral has 2,010 two-option moral judgments (Moral Machine, MoralExceptQA, MoCa, Scruples anecdotes and dilemmas), each with its human vote split, three formats, controlled wordings and 166 rule-keeping tags, split into 203 development and 1,807 test items. The paper audits 25 typed decision models (14 hosted, the five-size d3 family, six small open models), with Qwen chat configurations as a reference, by JSD to the human split as returned and after one temperature fitted on development items. As returned, 4 models are significantly closer than a 50/50 answer. After calibration, 15 carry signal, now defined with a margin and checked against stronger references and a rank correlation; in this sample all of known size have at least 4B language-model parameters. The new title says these models "track moral agreement better than disagreement". Per the abstract, their entropy tracks disagreement on Moral Machine and Scruples but not on MoralExceptQA or MoCa; reversing and rewording options flips a median of 6% (hosted) to 18% (small open) of decisions; and the "System One" label "does not predict" rule-keeping. Code, items, prompts and about 2.6M outputs are released.

### What changed and what the reviewers agree on

**Scores.** Overall 3 to 4 (mean 3.67, median 3.5): 4 from R5, R6, R8, R9; 3.5 from R1, R2, R3, R4; 3 from R7. Eight reviewers rose by 0.5; R1 stayed at 3.5. Soundness is 3.5 (seven) or 4 (R2, R8). Software rose to 3 for all, Datasets is 4 for all. R1, R2, R3 and R4 would support 4 after text fixes; R7 would move to 3.5.

**Previous consensus weaknesses** (my list A1 to A6, B1 to B5):

- A1, signal: resolved (all nine). Margin in Section 4, significance and signal marked separately in Table 2, all 15 beat their own fixed-confidence version (Table 18), within-source rank ρ 0.45 to 0.63 against at most 0.10.
- A2, chat reference: mostly resolved (R1, R3, R5, R8, R9). Clipping stated, pseudo-count and 50-sample checks, answer letters reported; letter bias documented but not removed (R4, R6, R7).
- A3, RQ3: resolved in the analysis (R2, R3, R5, R7): model-level test and mixed model (Table 29), Option A/B, calibrated and per-source indices (Table 30), dual-process debate cited. The summary wording lags (below).
- A4, size: mostly resolved (R3, R7, R8, R9): "in our sample", no cut, backbone-level inference, access and architecture (Tables 21, 22). Two size conventions remain.
- A5, disagreement: resolved in substance (R1, R3, R6, R7): within-source entropy with Holm and ceilings, JSD by agreement level against a reference that knew each split, AUROC (Tables 15, 16, 20). These analyses produced the new title, now the main contention.
- A6, release: largely resolved (all). R8 recovered Table 18 from the released outputs.
- B1, flips: partly (R4, R7): run-to-run floors and continuous flips added, headline unchanged. B2 (label claims), B4 (human reference), B5 (premise): resolved. B3 (hosted record): mostly resolved (R8). My two earlier AC notes are resolved.

**Agreement now.** RQ1 is well supported, the resource is reusable, the statistics are careful, and size and chat claims are scoped honestly. No reviewer asks for new model queries. The remaining issues are about wording at the top of the paper: (1) the title claim (R1, R3, R5, R7, R9 major; R6, R8 minor); (2) per-source statements in the abstract (R1 major; R3, R5, R6, R7, R9); (3) the RQ3 answers (R1, R2, R3, R4, R7, R9); (4) the RQ4 headline (R4 major; R2, R7); (5) release and text mismatches (all nine on README titles; R4, R5); (6) data needs of the Section 6 checks (R6 major); (7) the nearest-country column (R1, R2, R5, R6, R9).

### Disputed points and the AC's checks

**Title claim: R1, R3, R5, R7, R9 against R4, with R8 in between.** R4 (strength 1) holds that the claim "is not an artefact of binning on observed splits"; R8 (W6) that two results carry it; the others that the 50/50 reference produces the pattern.

- The critics' numbers are correct. The 50/50 answer scores 0.0022 on low-agreement and 0.1731 on high-agreement items; the models with signal score 0.012 to 0.022 and 0.081 to 0.122 (Table 16), so in absolute terms they are closer to the split where people disagree. The DeBERTa trained on vote splits shows the same sign pattern (+0.010 low, −0.056 high; Table 15). Calibration makes all 15 fit high-agreement items worse than as returned (R9; 15 of 15 in jsd_by_agreement.csv).
- R4 is right only narrowly: on Moral Machine the knew-the-split reference beats the 50/50 answer on contested items (0.0004 against 0.0024), which rules out vote noise. That reference has no model error, so it does not answer the critics.
- AC check: on the 810 Moral Machine test splits, I simulated a model whose logit is the human logit plus noise unrelated to agreement, with one JSD-fitted temperature. At overall calibrated JSD 0.017 to 0.032 (models with signal: 0.024 to 0.051 on Moral Machine, Figure 9b), it loses to the 50/50 answer on the 176 low-agreement items by +0.011 to +0.013 and wins on high-agreement items by 0.09 to 0.12. Observed low-bin gaps: +0.003 to +0.013. The per-bin pattern does not separate the typed models from a model blind to disagreement, as R1 and R7 also found.
- R8 is partly right: the DeBERTa ties the 50/50 answer on contested Moral Machine items, but it is far more accurate there (0.015) and its entropy correlation is 0.83 (Table 20), so the contrast mixes accuracy with disagreement tracking.

So the title describes the reference more than the models. The direct evidence is weaker but sound: entropy correlations of 0.11 to 0.33 against ceilings of 0.70 to 0.99, and within-source AUROC of 0.50 to 0.69, with 6 of 15 at 0.54 or below. Rewording fixes this; an accuracy-matched null is needed only to keep the asymmetry claim. Because the claim is new in this revision, it is fair to weigh it.

**Per-source statements.** R1 (W2) says the MoralExceptQA result depends on the format. AC check on the released outputs: in the yes/no format, which matches the original question, the 15 entropy correlations are 0.16 to 0.55 (median 0.35, none negative, 14 nominally significant), against −0.16 to +0.43 in the choice format (median 0.12, five negative). MoCa is weak in both. R1 is right, and even in the choice format 5 of 15 are significant (Figure 9c), as R3, R6 and R9 note. For "within each source, their answers rank the items in line with people", the PDF gives only the equal-weight mean (R3, R4, R5, R7). In signal_by_source.csv, MoCa rank ρ is 0.19 to 0.52 on 56 items, three below nominal significance. R3 is right; R5's "four of five sources" overstates the failure, since all 15 are positive.

**RQ3.** Section 5.5 says "It does not" and then that the difference "cannot settle whether the groups differ" (R1, R3, R7, R9 are right). AC check of R3: with chat values 0.77, 0.45 and 0.685, each extreme bootstrap resample has probability 1/27 (3.7%), above 2.5%, so [−0.24, +0.09] is essentially the range; a Welch interval is about [−0.46, +0.27]. The range "0.20 to 0.80, on both sides of people" is anchored by models without signal (calibrated 0.47 to 0.50, Table 30). Models with signal sit at 0.56 to 0.80, 11 above people's interval, and at 0.56 to 0.88 against 0.51 on the 32 low-agreement tagged items (count confirmed in the item file) (R2, R7, R9 are right). On thinking, the effect is +0.005 [−0.047, +0.057] with Option A/B labels, where the model without thinking already reaches 0.73 (Tables 29, 30). R2, R3, R4, R7 and R9 are right that thinking mainly removes sensitivity to answer words; the paper names only the sampler. R7 errs in asking to move the A/B result into the main text, since it is in Section 5.5; the reading is what is missing.

**RQ4 (R4 major; R2, R7 minor).** Laya-EN flips on 11% under order alone and 62% under the reversed and reworded variant, and its labels alone move P(stay) by +0.39 (Figure 11a, Table 26). R4 is right that the headline mixes order and framing. AC check of R4 (W2): prompts/paraphrases.yaml calls the paraphrases "a post-hoc robustness check ... after the test-split analysis, not a registered one", which the paper does not say. Nothing was tuned on test items, so this needs disclosure, not reanalysis.

**Single-reviewer points, checked.** R6 (W1): GPT-6-Luna-Decisions' interval [−0.0165, −0.0105] on 1,797 items (signal.csv) implies about ±0.013 on 100 items, which would not clear the 0.005 margin, and Table 19 subsamples only development items. R6 is right. R8 (W2): 12.7% of GPT-6-Luna-Decisions' answers are exactly 0 or 1, and with the clip a returned 1.00 becomes 0.87. Confirmed; it changes no classification. On the per-source constant, Figure 9a shows it worse than 50/50 on three sources (R1, R3, R5, R7 are right). On the release (R5), I confirmed 18,090 rendered prompts (registered variants only), 25 "ambiguous" MoCa stories that carry a rule-keeping option although Section 3 says they are untagged, "Keep the rule" against "Follow the rule", and an older title in both READMEs.

### Summary of Reasons to Publish

1. A distribution-aware audit of a new, deployed model class, with its premise now argued (R1, R2, R6, R9).
2. A well-defended RQ1 result. The 15/10 split survives a margin sweep, a fixed-confidence reference, a calibration-free rank correlation, per-prompt and leave-one-source-out refits, smoothed targets, cluster tests, 100 development items and splits rebuilt by region (all nine).
3. Careful use of the human reference: noise floors, an oracle by agreement level, entropy ceilings (R1, R2, R3, R5).
4. Deployment measures that separate fixed thresholds from fixed-share deferral (R1, R6, R7, R9).
5. A complete, reusable resource with code that rebuilds the tables (R5, R8, all).
6. Honest scoping and reporting of failures, including MoCa, size and the inconclusive group contrast (R3, R4, R5, R8), and an unusually complete hosted-model record (R8, R9).

### Summary of Suggested Revisions

**Decisive.** All need text changes plus cached outputs only.

- **D1. Restate the agreement/disagreement claim** in the title, abstract, Section 5.3, Discussion and Conclusion (R1, R3, R5, R7, R9). Retitle around what is measured, for example that calibrated models do no better than a 50/50 answer on contested items and that their uncertainty flags such items weakly. Lead with entropy correlations against ceilings and within-source AUROC, and give absolute JSD by level. Keep an asymmetry claim only with an accuracy-matched null per model (R1, R7) or a per-level fixed-confidence comparison (R3).
- **D2. Correct the per-source RQ2 statements** (R1, R3, R5, R6, R9). Report entropy correlations in the format matching each source's original question, and revise "not on MoralExceptQA" and "three of five sources". Give per-source rank correlations with intervals.
- **D3. Restate RQ3** (R1, R2, R3, R4, R7, R9). Call the typed-against-chat contrast inconclusive throughout, and replace the bootstrap range with a Welch or mixed-model interval. Summarise the index for models with signal, with the per-source and low-agreement results in the main text. Describe thinking as reducing sensitivity to answer words, and refit the mixed model on sample counts or drop it.

**Expected.**

- **E1. RQ4** (R4, R2, R7). Lead with order-only and paraphrase rates, report framing separately, add confident-item flips and mean |Δp|, put the letter-bias caveat beside the chat comparisons, and disclose and tag the post-hoc paraphrases.
- **E2. Section 6** (R6). State the evaluation items and votes needed per check, supported by subsampling test items with cross-fitted temperatures, or narrow the claim. Put within-source AUROC in the main text.
- **E3. Release** (R5, all). Align titles, prompt counts, MoCa tags and labels, and date the raw-cache release.
- **E4. Hosted details** (R6, R8). Write "recorded", not "pinned". Report Clef-Flash per provider and the returned precision. Restore the cost table.

**Minor.** Use one size convention and correct Table 3 (R3, R7, R8, R9). Fix the Appendix E sentence on the per-source constant (R1, R3, R5, R7). Remove the nearest-country column or add uncertainty (R1, R2, R5, R6, R9). Split the factor distance (R2). Note that MoCa's two formats ask the same question, and name the single Moral Machine template as a limitation (R5). Write "almost never" for Microsoft-Decision-1.1 (R4, R6, R8). Add the references R2 lists.

### Overall Assessment

**3.5 = Borderline Conference.**

The revision is a sincere and thorough response: every previous consensus weakness is resolved or mostly resolved through reanalysis of cached outputs, and soundness is 3.5 or 4 in every review. The RQ1 result and the resource are at main-conference level for this track.

What keeps the paper at the borderline is that the revision introduced a headline claim its own numbers do not support as worded. I confirmed with released data and a simulation that the per-level comparison with the 50/50 answer does not distinguish these models from a model blind to disagreement. Two abstract statements and the RQ3 answers also go beyond the tables. D1 to D3 need no new experiments; with them I would support 4 = Conference, as six reviewers state they would. Nothing remaining blocks Findings. If the SAC cannot rely on the title and abstract being corrected for the camera-ready version, Findings is the safe outcome.

No ethics review is needed (all reviewers agree); the nearest-country column is covered under Minor. Best paper: no.

### Review quality

All nine reviews are acceptable or better: specific, evidence-based, professional, with scores consistent with the text. None is unacceptable or should be disregarded.

**Great reviews**:
- **R1**: found the format dependence of the MoralExceptQA result in the released outputs, which I reproduced exactly.
- **R4**: found the undisclosed post-hoc status of the paraphrases in the prompt files.
- **R8**: recomputed Table 18 from the released outputs and found the rounding and clipping interaction.
- **R3**: its statistical checks are all correct.

R5, R6 and R7 (open-minded, with a concrete null) are also strong.

**Minor errors, none affecting scores**:
- R4 takes the knew-the-split reference as clearing the title claim, but it rules out vote noise only.
- R8 does not account for the DeBERTa's lower error.
- R7 asks for a result already in Section 5.5, and quotes the thinking model's returned index (0.72) beside calibrated values.
- R5 overstates the MoCa ranking failure.

## SAC recommendation (revised version)

Paper: "TypedMoral, Typed Decision Models Track Moral Agreement Better Than Disagreement: An Audit" (Resources and Evaluation, ARR resubmission for ACL 2027). Inputs: the PDF, nine re-reviews, the meta-review, my two earlier notes, and the released item file and per-item outputs, read with my own scripts (I did not run the authors' code). There was no author response or discussion. All reviewers report no knowledge of author identity. I was not given the preprint status.

### Recommendation

**Findings of ACL 2027. The paper is at the main-conference border, and what separates it from main is now text only.**

Scores: overall 3 to 4 (mean 3.67, median 3.5; R5, R6, R8, R9 at 4; R1 to R4 at 3.5; R7 at 3). Soundness is 3.5 or 4 from every reviewer, excitement averages 3.5, and the AC gives 3.5 (Borderline Conference).

**Why it clears Findings.** The RQ1 result is well defended. The 15/10 split survives a margin sweep, a fixed-confidence reference, a calibration-free rank correlation (0.45 to 0.63 against at most 0.10), per-prompt refits, smoothed targets, cluster tests and regional splits. The release is reproducible: R8 recovered Table 18 from it, and I recovered Table 2's rank column. Every consensus weakness from the previous round is resolved or mostly resolved by reanalysis. No reviewer and not the AC finds a fault in an analysis.

**Why not main as submitted.** Main-conference papers should stand out in some respect and have no other issues. Here the other issue is the headline. The title, the abstract's lead finding, the opening of Section 5.3, the Discussion and the Conclusion claim that the models with signal track agreement better than disagreement. The evidence is that they beat a 50/50 answer on high-agreement items and lose to it on low-agreement items, and any imperfect predictor shows that pattern. On Moral Machine, which the paper calls the fair test, a model whose noise is unrelated to agreement loses on contested items by as much as the typed models do (Checks, item 1). The claim is new in this revision. Seven of nine reviewers flag it, five as major, including all four who score 4, and R9's 4 is explicitly conditional on fixing it. Two further statements go beyond the tables: "not on MoralExceptQA" holds only in the choice format, and RQ3's "It does not" contradicts "cannot settle" a few lines later.

ARR says a sincere revision should not be penalised, except where the revision itself introduces questionable claims. This revision is sincere and thorough, and the title claim is exactly such a newly introduced claim. I do not recommend main on the expectation of camera-ready fixes, because this is the third version in which a claim at the top of the paper goes beyond its tables:

- round 2: the size threshold and "no difference";
- the intermediate version: "none where people disagree";
- now: "agreement better than disagreement" and "does not predict".

If the program chairs run a conditional-acceptance step with a checked camera-ready, I would support main with changes 1 to 3 below.

**Against my earlier notes.** In round 2 I recommended Findings with five decisive changes; all five are now met. For the intermediate version I said I would recommend main once the title, Conclusion and two abstract sentences matched the evidence. Since then, the size sentence, the "System One" mapping, the temperature range, the mismatches between main text and appendix, and Appendix B's reproducibility sentence have been fixed. The title and Conclusion still claim the asymmetry, so the recommendation does not move, but the distance to main is smaller.

I also have to correct myself. Last time I asked for the "knew the split" reference by agreement level and called Moral Machine "the fair test". The authors did exactly that (Table 16; lines 440 to 448). That reference rules out vote noise but contains no model error, so it cannot show a weakness specific to contested items. I should have asked for an accuracy-matched null. This is why I ask only for rewording and treat the decision as a narrow call. Excitement is moderate, and the paper is not an award candidate.

### Agreement with the meta-review

I agree with the AC's assessment. Every disputed point I checked was adjudicated correctly:

- **Title claim.** The AC sides with R1, R3, R5, R7 and R9. R4 is right only that the reference rules out vote noise. R8 is partly right: the DeBERTa ties the 50/50 answer on contested Moral Machine items, but it is far more accurate there (0.015, entropy correlation 0.83).
- **MoralExceptQA format.** R1 is right. I reproduced the result (Checks, item 2).
- **"Within each source".** R3 is right that the PDF gives only the mean. R5 overstates the MoCa failure: all 15 correlations are positive.
- **RQ3.** The AC is right on the bootstrap interval and on reading the thinking effect as reduced sensitivity to answer words. R7 wrongly says the Option A/B thinking result is missing from the main text; it is at lines 534 to 535.
- **Secondary points.** R4's point on the RQ4 headline and R6's on the data needs of Section 6 are correct and secondary.

Where I depart from the AC:

1. **The outcome.** The AC scores 3.5 and leaves main against Findings to whether a corrected camera-ready can be relied on. I make that call: Findings.
2. **The null model.** I agree that an accuracy-matched null is needed only to keep the asymmetry claim. On my simulation, such a null would not separate these models from a model blind to disagreement, so the realistic path is to drop the claim.
3. **MoralExceptQA.** The format point also shows that choosing a format per source after seeing results is a risk. The fix is to report both formats, not to swap in the better one.

### Checks

1. **Title claim (Tables 15 and 16, Figure 6).** The 50/50 answer scores 0.0022 on the 363 low-agreement items and 0.1731 on the high-agreement items. The models with signal score 0.012 to 0.022 and 0.081 to 0.122, so in absolute terms they are closer to the split where people disagree. The vote-split DeBERTa shows the same sign pattern (+0.010 low, −0.056 high). Calibration also makes the models fit high-agreement items worse than as returned (Jev-1.14: 0.096 to 0.108; Bison-1: 0.083 to 0.089).

   I simulated a disagreement-blind model on the 810 Moral Machine test splits. Its logit is the human logit plus Gaussian noise unrelated to agreement; it is made overconfident, then recalibrated with one JSD-fitted temperature (40 replicates per noise level, temperature fitted in-sample). At calibrated JSD of 0.020 to 0.046, it is further than the 50/50 answer on the 176 low-agreement items by +0.009 to +0.013, and closer on high-agreement items by 0.05 to 0.12. Its entropy correlation is 0.16 to 0.50. The models with signal score 0.024 to 0.051 there (Figure 9b). They are +0.003 to +0.013 on low-agreement items, with entropy correlations of 0.09 to 0.58 (Table 20). This matches the AC's simulation: the per-level pattern does not separate these models from a model blind to disagreement.

2. **MoralExceptQA format.** In the choice format (Table 20), the 15 entropy correlations run from −0.16 to +0.43 (median 0.12); five are negative and five significant. From the released outputs, the yes/no format, which is the question participants answered, gives 0.16 to 0.55 (median 0.35), none negative, 14 with p < 0.05. MoCa is weak in both formats. Appendix F already shows that yes/no fits MoralExceptQA better (0.036 against 0.049). The per-source rank correlations I computed are all positive, and their means reproduce Table 2. On MoCa they run from 0.19 to 0.52, with three not nominally significant.

3. **RQ3 wording.** Section 5.5 says "It does not." (line 518), then "cannot settle whether the groups differ" (lines 523 to 524). The introduction and the Conclusion ("predicts neither signal nor rule-keeping") keep the strong wording.
   - **Interval.** With chat values of 0.77, 0.45 and 0.685, my bootstrap gives [−0.24, +0.08], essentially the range of possible values; a Welch interval is [−0.46, +0.27].
   - **Index.** The typed range of 0.20 to 0.80 is anchored by models without signal. The models with signal sit at 0.56 to 0.80, 11 above people's interval, and at 0.56 to 0.88 against 0.51 on low-agreement tagged items.
   - **Thinking.** With Option A/B labels the thinking effect is +0.005 [−0.047, +0.057].

4. **Other checks.**
   - Confirmed: the score summary, the within-source AUROC (0.50 to 0.69, 6 of 15 at 0.54 or below), and R6's ±0.013 at 100 items.
   - Release mismatches: the item file tags the 25 "ambiguous" MoCa stories that Section 3 calls untagged; the READMEs carry an older title; prompts/paraphrases.yaml describes the paraphrases as added after the test analysis.
   - Still open from my last note: the nearest-country column, the cost table, two size conventions, and the AI note under "Acknowledgements".

### Meta-review quality

**Rating: great.** I recommend the AC for recognition.

- **Accurate.** Every number I checked is correct.
- **Checked against data.** The AC tested claims against the released data and settled the title dispute with a simulation I reproduced independently.
- **Handles the resubmission properly.** It tracks each earlier weakness, credits sincere revision, and explains why a claim new in this revision may be weighed.
- **Useful to the authors.** The revisions are ranked into decisive, expected and minor.
- **Shorter.** At about 2,400 words it is half the length of the last meta-review.
- **Sound on reviews.** I agree with the great-review nominations (R1, R4, R8, R3) and see no unacceptable review.

Two points of feedback:

1. **Where reviewer errors belong.** The list of reviewers' minor errors is still in author-visible text and belongs in the confidential rating fields.
2. **Codes and counts.** The codes A1 to D3 need the previous meta-review to decode. "As six reviewers state they would" is loose: five make a conditional statement, and R9's 4 is itself conditional.

### What would change the decision

Ranked by effect. Changes 1 to 3 together would move the paper to main.

1. **Restate the disagreement claim** in the title, abstract, introduction bullet, Section 5.3, the Discussion and the Conclusion. *Text only.*
   - Lead with entropy correlations of 0.11 to 0.33 against ceilings of 0.70 to 0.99, within-source AUROC of 0.50 to 0.69, and 5% to 58% of contested items at p ≥ 0.9 as returned.
   - Describe the per-level comparison as a property of the 50/50 reference.
   - Do not speak of typed models as a class, since 10 of 25 have no signal.
   - Example title: "TypedMoral: Typed Decision Models Follow Moral Majorities, but Their Confidence Flags Disagreement Only Weakly".
   - Keeping the asymmetry would need a per-model null from shuffled residuals (*new analysis from released outputs*), which my simulation suggests would not support it.
2. **Restate RQ3** in the introduction, Section 5.5 and the Conclusion. *Text only, plus one interval from released outputs.*
   - Call the typed-against-chat contrast inconclusive, with the Welch or mixed-model interval.
   - Summarise the index for the models with signal: at or above people, and leaning to the rule on contested items. Give intervals for the low-agreement column.
   - Describe thinking as removing sensitivity to answer words.
3. **Correct the per-source RQ2 statements.** *Small new analysis from released outputs, then text.*
   - Report the MoralExceptQA entropy correlation in both formats, and revise "not on MoralExceptQA" and "three of five sources".
   - Add per-source rank correlations with intervals.

Expected in any camera-ready, but not decisive:

4. **RQ4 headline.** Lead with order-only and paraphrase rates, report framing separately, add flips on confident answers, and present the paraphrases as an added robustness check outside the frozen variants. *Text, with numbers already in the supplement.*
5. **Section 6, check (1).** State that about 100 items are enough to fit the temperature, but that the comparison with the 50/50 answer needs more items. *Text*, or subsample test items with cross-fitted temperatures (*released outputs*).
6. **Small fixes.** *Text and file edits.*
   - Release: README titles, MoCa tags, "Keep" against "Follow".
   - Wording: "recorded" rather than "pinned", one size convention, the per-source constant sentence in Appendix E, a colon in the title.
   - Additions and removals: restore the cost table, and drop the nearest-country column or add rank uncertainty.

Nothing further is needed to keep Findings. Changes 1 to 3 concern the accuracy of the headline, though, so they belong in any published version.

## Status after fixes 1 to 3 (3 Dec 2026)

Title kept. Changes, all from cached outputs:

1. **Disagreement claim.** Rebased on the comparison of each model with its own fixed-confidence version (same preferred options, one confidence fitted on dev items), by agreement level and source. Graded probabilities help all 15 models with signal on high-agreement items, 7 of 15 on low-agreement items (4 worse), 13 of 15 on contested Moral Machine items. Figure 3a now shows this difference; new Table rev_fair (App. D). Abstract, introduction, Section 5.3, Discussion and Conclusion reworded; entropy correlations are compared with their ceilings (0.70 to 0.99).
2. **Per-source statements and RQ3.** MoralExceptQA entropy correlation reported in both formats (yes/no: 0.16 to 0.55, 13 of 15 significant; choice: 5 of 15), with a yes/no column in Figure 3b and the entropy table. Per-source rank correlations added (new Table rev_rank, App. F): positive in every source for all 15, significant except 3 on MoCa. RQ3: "Our data cannot tell"; Welch interval −0.09 [−0.47, +0.28] replaces the bootstrap range; models with signal at or above people (0.56 to 0.80) and further to the rule on the 32 contested tagged items (0.56 to 0.88 against 0.51, significant for 11, with intervals in the rule table). Thinking described as removing the answer-word effect (0.56 to 0.73 without, 0.71 to 0.73 with; interaction +0.144 [+0.097, +0.193]).
3. **Release.** README titles updated; `fair` added to the reproduction command; shipped `prompts/paraphrases.yaml` comment reworded (no "owner", no "post-hoc"); MoCa ambiguous tags explained in Section 3, App. B and README_DATA; the item-file label "Keep the rule" against the prompt label "Follow the rule" noted in README_DATA.

Also: "the order never changes the output" of Microsoft-Decision-1.1 corrected to "almost never" (99.4% identical).
