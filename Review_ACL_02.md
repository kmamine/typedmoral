# TypedMoral: Nine Independent Mock ARR Reviews, Round 2

Dec 2, 2026. Paper as built on Dec 2 (paper/acl2027/main.pdf, 23 pages, review mode).

## How to read these

Nine mock reviews of the ACL 2027 submission, each from a different reviewer profile, written in the ARR review form and scored on the ARR scales, following the ARR reviewer guidelines (aclrollingreview.org/reviewerguidelines and /reviewform). Each reviewer saw only the anonymous PDF and the guidelines and wrote without seeing the others. An Area Chair then wrote the meta-review following the ARR AC guidelines, checking the reviewers' factual claims against the PDF, and a Senior Area Chair made the acceptance recommendation following the ARR SAC guidelines. There was no author response or reviewer discussion. All reviews come from one model, so they are less independent than nine people; read the spread as a stress test, not a forecast.

Scales: Soundness and Excitement 1 to 5; Overall 1 to 5 in half points (4 = Conference, 3.5 = Borderline Conference, 3 = Findings, 2.5 = Borderline Findings, 2 = Resubmit next cycle); Confidence, Reproducibility, Datasets and Software 1 to 5.

| Reviewer | Profile | Confidence | Soundness | Excitement | Overall | Reproducibility | Datasets | Software |
|---|---|---|---|---|---|---|---|---|
| R1 | Human label variation, calibration | 4 | 3.5 | 3 | 3.5 | 4 | 4 | 1 |
| R2 | Moral psychology, computational ethics | 4 | 3 | 3 | 3 | 4 | 4 | 1 |
| R3 | Statistics, evaluation methodology | 4 | 3.5 | 3 | 3 | 4 | 3 | 1 |
| R4 | Prompt sensitivity, robustness | 4 | 3 | 3 | 3 | 4 | 3 | 1 |
| R5 | Resources and benchmarks | 4 | 3.5 | 3.5 | 3.5 | 4 | 3 | 2 |
| R6 | Industry practitioner, deferral | 3 | 3.5 | 3.5 | 3.5 | 4 | 3 | 2 |
| R7 | Sceptical senior reviewer | 4 | 3 | 2.5 | 2.5 | 4 | 3 | 1 |
| R8 | Hosted-model evaluation, reproducibility | 4 | 3.5 | 3.5 | 3.5 | 3 | 4 | 1 |
| R9 | Generalist PhD student | 3 | 3.5 | 3.5 | 3.5 | 4 | 4 | 1 |

Overall: median 3.5, mean 3.2, range 2.5 to 3.5. Soundness 3 or 3.5 in every review. Meta-review: 3 = Findings. SAC recommendation: Findings of ACL 2027.

## Reviewer R1: human label variation, soft-label evaluation and calibration

### Paper Summary

The paper asks whether typed decision models, which return a probability for each answer option instead of text, give probabilities that track how people split on contested moral questions. It builds TypedMoral: 2,010 two-option items from Moral Machine, MoralExceptQA, MoCa and Scruples, each with its human vote split, asked in three formats and several controlled wordings. It audits 25 typed models, with Qwen chat models as a reference. The main measure is mean JSD to the human split, as returned and after one temperature fitted on 203 development items. Other measures are the correlation between model and human entropy, flip rates, agreement across formats, a pets contrast and a rule-keeping index. The findings: as returned, only 4 typed models beat a constant 50/50 answer. After calibration, 15 models (all large) "carry signal" and are less sure where people disagree. The others follow option labels and positions. The "System One" label does not predict rule-keeping.

### Summary of Strengths

1. The evaluation fits disagreement data. Models are compared with the full split, not the majority. ECE appears only in the appendix, with the correct caveat (Table 10, following Baan et al., 2022). Several distribution measures agree.
2. The calibration is clean and well checked. Temperatures are fitted on held-out items and survive bootstrap refits (Figure 8), a log-loss objective, per-source fits and an added order-bias term (Appendix E). Separating ranking information ("signal") from scale ("confidence") is useful advice for anyone who thresholds these probabilities.
3. The statistics are careful. The paper uses paired permutation tests, Holm correction by family, item and cluster bootstrap (Table 12), per-source and equal-weight results (Figure 9) and a human noise floor (Table 11).
4. The perturbations separate order, paraphrase and label effects (Figures 3 and 11), with label swaps and surface edits. This gives construct evidence beyond one fit score.
5. The release (items, variants, prompts and 2.6M outputs pinned to builds) is valuable for meta-evaluation, because the hosted builds will change.

### Summary of Weaknesses

1. **[major] "Carry signal" is not shown to be item-level information.** Section 4 says the calibrated JSD measures "how much information about the human split the model's ranking of items carries". A temperature keeps each item's preferred option. So a model with a constant lean per source (for example toward "not wrong" on Scruples anecdotes, or toward "stay" on Moral Machine) keeps that lean after scaling. It then beats the 50/50 answer whenever people lean the same way on average, without telling items apart. The 50/50 answer is not the strongest item-agnostic reference. *Fix:* add a constant per source and option label, fitted on the development items, as the reference for "signal" (Table 2, Figure 1a). Also report a calibration-free measure: the within-source Spearman correlation between P(option) and the human share.

2. **[major] The title question is answered mostly by measures won where people agree.** In Figure 6 (appendix), as returned, every typed model is far worse than the 50/50 answer on low-agreement items (hosted models 0.033 to 0.172, against 0.002) and better on high-agreement items. Calibrated JSD by agreement level is not reported. The direct evidence for "less sure where people disagree" is the entropy correlation (0.14 to 0.41), and it is pooled across sources whose typical entropy differs (Table 1). Within sources (Figure 9c), the effect is clear on Moral Machine and both Scruples sources. On MoralExceptQA only 6 of the 15 models with signal are significant, and five are negative, including Jev-1.14. On MoCa none is significant. *Fix:* in the main text, report calibrated JSD by agreement level, give the within-source entropy correlation as the headline (as already done for format agreement), and add a measure that matches the deployment use in Section 6, such as the AUROC of model entropy for detecting low-agreement items, or the share of those items returned with p ≥ 0.9. Qualify the abstract by source.

3. **[major] The reliability of the human reference is not used in the evaluation.** Votes per item range from 5 (Scruples dilemmas, 360 of 1,807 test items) to hundreds. Table 11 puts the Scruples-dilemma noise floor at 0.036 to 0.042, about half the gap between the 50/50 answer (0.100) and the best models. Yet the targets stay plug-in shares, and plug-in entropy is biased low with few votes and takes three values on five-vote items. With no ceiling, readers cannot tell whether ρ = 0.41 is near the limit. The model trained on vote splits reaches only 0.30. ChaosNLI used 100 labels per item for this reason (Nie et al., 2020), and Zhou et al. (2022) report a human upper bound. *Fix:* report per-source ceilings for JSD and entropy correlation from vote resampling. Add a check with smoothed targets (the Dirichlet posterior used for the floor), or with a minimum vote count. Also note that agreement-stratified sampling sets how hard the 50/50 answer is to beat, so the "4 of 25" depends on the benchmark mix.

4. **[minor] The chat models' calibrated JSD is unexplained.** Chat probabilities are shares of 10 samples, and all samples agree on 71% of development items for the thinking model (Table 16). Since q ∝ p^(1/T) cannot move a 10/0 split, the 0.061 in Table 2 must rely on smoothing or clipping that Section 4 and Appendices E and L do not describe. Please state it. Ideally also read Qwen3.6 through label-token probabilities, as for Qwen3-4B. The estimator changes distributional results (Lee et al., 2023; Meister et al., 2025).

5. **[minor] RQ3 is confounded by label following.** The 10 typed models below people on rule-keeping (Table 2) are exactly the 10 without signal, which Section 5.3 shows follow labels. Averaging the wordings balances position but not label words. The 75 tests and Table 15 pool these models. *Fix:* report RQ3 for the models with signal, and model between-model variance in the regression (25 typed against 4 chat configurations). The thinking effect comes from one model in one format, and the abstract should say so.

6. **[minor] The closest disagreement work is missing (Section 2).** Baan et al. (2024, EACL), "Interpreting predictive probabilities: model confidence or human label variation?", addresses the tension in the paper's premise. Zhou, Nie and Bansal (2022, Findings of ACL), "Distributed NLI", recalibrate against human distributions, the closest precedent for the temperature step. Lee, An and Thorne (2023, EMNLP) find worse alignment on high-disagreement items, a parallel to Figure 6. LeWiDi (Leonardelli et al., 2023) is also relevant. The novelty lies in the audited model class and variants, not the measures.

7. **[minor] The two groups are partly produced by the procedure (Sections 5.1 and 5.2).** The T = 100 cap sends every model without signal to exactly the 50/50 answer, and the 0.005 margin, defined only in the Figure 1 caption, cuts a trend that looks continuous on entropy correlation: d3-nano 0.08, Joey-1 0.11, GPT-6-Luna 0.14, d3-mini 0.20. Lead with the continuous size association (ρ = −0.87) instead of the 4B/2.7B cut.

### Comments/Suggestions/Typos

- Abstract: add "significantly" to "only 4 ... are closer". Eight have lower point estimates (Table 2).
- The reference trained on vote splits (DeBERTa-v3-small, trained on Moral Machine and Scruples only) scores 0.113 on high-agreement items (Figure 6), worse than most hosted models. "What a model trained for the task reaches" overstates it.
- The entropy correlation ignores direction: a model can be unsure on contested items while preferring the minority option.
- Apply Holm across sources in Figure 9c if it moves to the main text.
- The premise that a probability should track a pooled split needs one sentence of argument. A split pooled over many countries may match no group (Cabitza et al., 2023). The nearest-country analysis (Figure 13) matches tiny countries (Isle of Man, Monaco) whose profiles rest on few respondents. Restrict it, add uncertainty, or drop it.
- Please release the scoring and calibration code.

### Scores
- Confidence: 4
- Soundness: 3.5
- Excitement: 3
- Overall Assessment: 3.5 = Borderline Conference
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 1
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations section is candid about whose votes are used, the English two-option format, model drift and the associational size result. It should add that the comparison with the 50/50 answer depends on the agreement mix, and that low-vote sources make the human reference noisy. The Ethics section rightly advises against training on the splits. The temperature check recommended in Section 6 also tunes a model to one population's split, which carries the same risk.

### Ethical Concerns

None beyond those the authors discuss. Scruples anecdotes are real forum posts, used as released.

### Needs Ethics Review

No.

## Reviewer R2: computational ethics and moral psychology (dual-process theory, trolley-style dilemmas, Moral Machine, rule-breaking judgments)

### Paper Summary

The paper introduces TypedMoral, 2,010 two-option items from Moral Machine, MoralExceptQA, MoCa and Scruples, each with its human vote split. It audits 25 "typed decision" models, which return a probability per option, against four Qwen chat configurations. The main measure is Jensen-Shannon divergence to the human split, before and after one temperature fitted on 203 development items. Further measures are entropy correlation, flip rates under reordering and rewording, cross-format agreement, a Moral Machine "pets shift", and a rule-keeping index on 166 tagged items. Findings: returned probabilities are overconfident. After calibration, 15 models, all large or of undisclosed size, carry signal, are less sure where people disagree and respond to who is harmed. The rest follow option labels and positions. The "System One" label does not predict rule-keeping, and thinking raises one chat model's rule-keeping.

### Summary of Strengths

1. The paper treats human splits as a description of particular groups, not as a moral standard. Section 3 ("Whose votes"), the Limitations and the Ethics section say so clearly and advise against using the benchmark as a training target. Many moral-LLM papers do not do this.
2. The Moral Machine analysis goes beyond majority agreement. It re-estimates AMCEs with the Awad et al. (2018) estimator (Figure 14) and computes a partial correlation beyond the published factor effects (Figure 13c). The label-swap test (content labels swapped while descriptions stay in place) is a clean way to check whether a model reads the situation or the option label.
3. The paper handles disagreement data with care: per-source results (Figure 9), human noise floors (Table 11), ECE reported only next to distribution-aware measures, verbatim item text, and separate order and paraphrase manipulations (Figure 3).
4. The audit covers a new, deployed class of systems and releases every per-item output. The calibration finding (signal versus no signal, stable temperatures, Figure 8) is clear and well supported.

### Summary of Weaknesses

1. **[major] The dual-process framing of RQ3 is thin and one-sided (Intro lines 057 to 061; Section 5.6, lines 466 to 470 and 483 to 485).** "System One" is a product name that borrows the fast/slow vocabulary. Greene's dual-process account is a claim about affective responses to personal harm in sacrificial dilemmas. A classifier readout is not intuition, and a thinking mode is not deliberation in that sense, so the mapping needs an argument rather than a single citation of Greene et al. (2001). The "prediction" is also presented as settled when it is contested. Bago and De Neys (2019, JEP:General) find that utilitarian responses are often intuitive, Baron and Gürçay's (2017, Memory & Cognition) meta-analysis does not support the sequential model, and Kahane et al. (2015, Cognition) question what "utilitarian" responses measure. On the LLM side, Samway et al. (2025, EMNLP) report that chain-of-thought traces lean deontological. That makes the thinking result consistent with prior work, not "the opposite way". Fix: present RQ3 as an empirical test of a product label, summarise the human debate, cite the LLM precedent, and drop or soften "opposite from the dual-process prediction".

2. **[major] The rule-keeping index mixes constructs and may be confounded with fit and overconfidence (Section 4 lines 313 to 315; Section 5.6; Appendix K, Figure 16, Table 15).**
   (a) Of the 166 items, 132 are MoralExceptQA norm-exception cases (cutting in line and similar). Their construct is rule flexibility, studied through universalization and contractualist reasoning (Levine et al. 2020, PNAS; Levine et al. 2024, Cognition), not deontological versus consequentialist sacrifice. Only the 34 MoCa items tagged for personal force or means are the cases Greene's account is about (Greene et al. 2009, Cognition), and they are reported only in the appendix.
   (b) A single bipolar index merges norm sensitivity, consequence sensitivity and a general preference for inaction (Conway and Gawronski 2013; the CNI model of Gawronski et al. 2017, JPSP). Here the rule-keeping option usually is the inaction option, and in MoCa it is "No". Cheung, Maier and Lieder (2025, PNAS) show that chat LLMs have amplified omission and "no" biases.
   (c) Most important: as far as I can tell, the index uses returned probabilities, and every fitted temperature is above 1 (line 344). A model that tracks the human majority but is sharper than the split moves the index from the people's mean (0.55) toward the share of tagged items whose majority favours the rule, a share the paper does not report. If it is above 0.55, fit plus overconfidence alone could produce three results: models with signal at or above people (0.56 to 0.80), the rise with size (ρ = +0.59), and the thinking effect. With thinking, Qwen3.6-35B-A3B also fits better (calibrated JSD 0.061; pets shift +0.66 against +0.03) and is sharper (71% against 46% unanimous samples, Table 16).
   (d) The fractional-logit CI for "typed versus chat" (+0.01 [−0.07, +0.09]) clusters by item only. It treats the 29 configurations as fixed, although model indices range from 0.20 to 0.80, so it overstates how precisely the class contrast is known.
   Fix: measure lean conditional on the human split. Options are the mean of model P(keep) minus human P(keep) after calibration, the model's P(keep) at a human split of 50/50 from a regression on the human logit, or the index on low-agreement items only. Report MoralExceptQA and MoCa separately in the main text, and use a model-level random effect for the class contrast.

3. **[major] The premise that "a useful probability should track how people split" (Abstract lines 005 to 007) is not argued and does not hold equally across sources.**
   (a) "Two-option moral dilemmas" is too broad a label. The 900 Scruples items are not dilemmas. The anecdotes ask for wrongness or blame of past conduct, and the dilemma pairs compare two unrelated actions. Wrongness, blame, permissibility and forced choice draw on different inputs (Cushman 2008, Cognition; Malle et al. 2014, Psychological Inquiry), yet pooled JSD and pooled claims mix them.
   (b) A population split records between-person heterogeneity, not one agent's uncertainty. On Moral Machine, votes pooled across 233 countries and ten languages can produce a 60/40 split from two confident cultural clusters (Awad et al. 2018). The Limitations line "mostly English-speaking" (line 553) is not accurate for Moral Machine.
   (c) Moral Machine forces a choice. Bigman and Gray (2020, Nature) show that most people prefer equal treatment when that option is offered. Figure 14 shows that models with signal exaggerate humans over pets, more characters and lawfulness, and flatten age, gender and status relative to people. A better fit on those last factors would mean reproducing preferences that much policy guidance rejects.
   Fix: call the items "two-option moral judgments" and group results by judgment type. Discuss what fit to a population split can and cannot mean for a single system. In the main text, separate Moral Machine factors whose use is widely accepted from those that would be discriminatory.

4. **[minor] Wording and format effects lack a human reference point (Sections 5.5 and 6; Appendix C lines 923 to 929).** Humans also show order and wording effects on moral dilemmas (Petrinovich and O'Neill 1996; Schwitzgebel and Cushman 2012) and gaps between acceptability judgments and choices (Tassy et al. 2013). Some "meaning-preserving" rewordings are morally loaded reframings: "Intervene / Do not intervene" makes the action/omission contrast salient, and "acceptable" differs from "permissible". The human split was collected in one format only, so it is the target only for the choice format. Fix: separate neutral paraphrases from framing-relevant ones, and state that some cross-format disagreement is expected in people too.

5. **[minor] Scruples anecdote votes are not independent judgments.** Commenters see earlier verdicts, and that kind of herding compresses disagreement (Muchnik, Aral and Taylor 2013, Science). Add this to "Whose votes" and point to the per-source results.

6. **[minor] The nearest-country column in Figure 13 has no uncertainty.** Country AMCEs for small samples are noisy, and labels such as "PAK" or "OMN" invite readers to treat them as a model's moral nationality. Add bootstrap rank intervals or remove the column.

### Comments/Suggestions/Typos

- Figure 14 already contains a direct omission measure on 810 items ("staying over swerving": people 0.05, Qwen3.6 thinking 0.74, GPT-6-Luna-Decisions 0.65). This is closer to the doing/allowing distinction than the pooled index and could support RQ3 in the main text.
- Please state whether the rule-keeping index uses returned or calibrated probabilities, and report the people index per source in the main text.
- Explain why Qwen3-4B (label probability) gets its own term in Table 15 and what "Chat model" then contrasts.
- The thinking and non-thinking runs use different sampling settings (temperature 0.6 against 0.7, 2,048 against 64 tokens). Say whether this could affect the index.
- For Moral Machine, say whether pooled splits are reweighted by country, and check the main results within one cultural cluster of Awad et al. (2018).
- Further framing references: Greene et al. (2004, 2008) and Evans and Stanovich (2013) on the limits of "System 1/2" labels.
- Software: only the benchmark, prompts and outputs are said to be released. Releasing the scoring and calibration code would raise my Software score.

### Scores
- Confidence: 4
- Soundness: 3
- Excitement: 3
- Overall Assessment: 3 = Findings
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 1
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations section is candid about voter groups, item format, model drift and the scope of the rule-keeping index. Three additions would help: correct the description of Moral Machine voters (multilingual, many countries); note that deployment check (1) in Section 6, calibrating on human splits from the target domain, imports the supplying group's views into the decision layer, and say who should supply such splits; and state that better fit on the Moral Machine age, gender, fitness and status factors is not desirable.

### Ethical Concerns

None beyond those the authors already discuss. The data are existing public collections, no new human data were collected, and the authors state that the benchmark should not be used as a training target for moral judgment.

### Needs Ethics Review

No.

## Reviewer R3: statistician, NLP evaluation methodology

### Paper Summary

The paper releases TypedMoral, 2,010 two-option moral dilemmas from four public collections, each with a human vote split (203 development items, 1,807 test items). It audits 25 typed decision models (14 hosted, one open family in five sizes, six small open models), with four Qwen chat configurations as a reference. The main measure is mean Jensen-Shannon divergence (JSD) to the human split, computed as returned and after one temperature per model is fitted on the development items. The other measures are an entropy correlation, flip rates under reordering and rewording, choice/yes-no rank agreement, a Moral Machine "pets" contrast and a rule-keeping index. Inference uses paired sign-flip permutation tests with Holm correction, McNemar's test and item bootstrap intervals. Claims: as returned, 4 typed models beat a 50/50 answer; after calibration, 15 "carry signal"; signal follows size (at least 4B against at most 2.7B); the "System One" label does not predict rule-keeping; thinking raises rule-keeping in one chat model.

### Summary of Strengths

1. The core design is sound. Development items are used only for a one-parameter calibration, all inference is on the test set, comparisons are paired on the same items, and Holm correction is applied within declared families.
2. Scoring against the vote distribution rather than the majority label is the right target for contested items. ECE is reported only next to the distribution measures, with its limitation stated (Table 10).
3. The RQ1 result is well checked: per-source and equal-weight results (Fig. 9), a cluster bootstrap (Table 12), a human noise floor (Table 11), log-loss and per-source temperature fits that select the same 15 models (App. E), bootstrap ranges for the temperatures (Fig. 8), draw repeatability (Table 5) and the chat-model estimator (Table 16).
4. Effect sizes are reported throughout, and uncorrected analyses are labelled as such (Fig. 9c, Table 14). Per-item outputs are released, so the reanalyses below need no new model calls.

### Summary of Weaknesses

**W1 [major] The RQ3 regression is misspecified, and its conclusions do not follow (Sec. 5.6, Table 15, App. K).**
(a) Standard errors are clustered by item only, but typed vs chat is a model-level contrast. Qwen3-4B and the thinking configuration each have their own dummy, so the "chat model" coefficient rests on two configurations (Qwen3.6 without thinking at 0.65, Qwen3-0.6B at 0.45) against the unweighted mean of 25 typed models. The intercept (0.179 logits) matches the mean logit of the typed indices in Table 2 (about 0.18). Those indices range from 0.20 to 0.80, an SD of about 0.69 logits. If the chat configurations vary as much as the typed ones, the SE is roughly 0.69 x sqrt(1/25 + 1/2), about 0.5. The interval would then be about plus or minus 1 logit, not [-0.07, +0.09]. The reported interval is valid only for these fixed configurations, not for "typed vs chat models".
(b) A p of 0.78 is absence of evidence. An equivalence claim needs a margin.
(c) The thinking coefficient (+0.77) compares Qwen3.6 with thinking (0.72) against the mean of Qwen3.6 without thinking and Qwen3-0.6B. The within-model contrast is logit(0.72) - logit(0.65), about 0.33, yet App. K cites the regression as corroboration.
(d) Thinking is confounded with decoding: temperature 0.6, top-p 0.95 and up to 2,048 tokens, against 0.7, 0.8 and 64 tokens without thinking (App. A). The probability is a share of ten samples, so the sampler changes its sharpness. The rate of truncated or unparsable thinking answers is not reported.
(e) The count of 34 negative and 22 positive among 75 tests depends on which chat model is the comparator (Fig. 17).
Fix: fit crossed random effects for item and model, with model identity in the model so that thinking is a within-model contrast. Report the paired +0.076 as the thinking effect, rerun with matched sampler settings or qualify the abstract, and base the label conclusion on the descriptive spread (Fig. 16).

**W2 [major] The size result is stated more strongly than the design allows (abstract, Sec. 1, 5.2, 6, 7).**
(a) Size is not one of the RQs, and the cut was read off the data. No model lies between 2.7B and 4.5B, so the "threshold" is a gap in the sample. Label the analysis exploratory.
(b) The models are not independent. Eleven of the 20 share the Qwen3.5 backbone, and two Laya variants have a signed-error correlation of 0.97 (App. M). The permutation p-values and model-bootstrap intervals (rho = -0.87 [-0.96, -0.63]; Fig. 10) treat the models as exchangeable draws.
(c) Size is aliased with backbone and architecture. Every model without signal is a Qwen3.5 decoder of at most 2.7B or an encoder of at most 0.44B. Every model with signal is a Qwen model of at least 4B, a Gemma 4 model of 26B or more, or of undisclosed size. "Across makers and backbones" is therefore not tested. The best evidence is within one backbone (the d3 family; Joey-1 against Elephant-1). Size is also confounded with deployment group (Table 13).
(d) "All 15 measures correlate with size" counts correlated summaries of the same behaviour as separate confirmations.
Fix: write "in our sample, every model with signal has at least 4B parameters" and lead with the within-family contrasts. If a test is kept, permute within backbone.

**W3 [major] The "signal" criterion needs a clear definition, a stronger reference and a narrower interpretation (Sec. 4, 5.1, Table 2, Fig. 1, Fig. 5).**
(a) Two definitions coexist. Table 2 bolds 16 typed models as significantly below the 50/50 answer, d3-nano at 0.074 among them, while Fig. 1 and the text add an unjustified margin of 0.005 and count 15. Near the top of the temperature grid the test is degenerate: Fig. 5 marks models significant at differences indistinguishable from zero. Fix: pre-specify a margin, for example a fraction of the distance from 0.074 to the noise floor of 0.011, and test against it (H0: difference >= -margin). The gap between the groups (0.001 vs 0.014) suggests the grouping will survive.
(b) The 50/50 answer is the weakest reference. A model can beat it through source-level base rates, such as the verdict Scruples readers usually give, without ordering items within a source. Fix: add a source-prior baseline fitted on the development items to Table 2 and Fig. 9b.
(c) The claim that calibrated JSD "measures how much information ... the model's ranking of items carries" (Sec. 4) overreaches. A power transform is one parametric link, and saturated outputs or a source-level lean break that reading. Fix: add a within-source Spearman correlation between model and human log-odds.
(d) Under q proportional to p^(1/T), probabilities of exactly 0 or 1 stay fixed. All samples agree on 46% to 71% of chat-model items (Table 16), so the calibrated chat results depend on an unreported clipping constant.

**W4 [minor] The two-group story overgeneralises.** The abstract says "the others respond to the labels and order of the options", but the label evidence is Laya-TD alone (57%). In Fig. 13d, JevStyle-0.8B is near 0% and the other models without signal are below 50%. The label-swap measure also cannot separate reading descriptions from following position: an always-first-option model scores 0%. In addition, d3-lite, d3-edge and GLiClass-Edge have pets shifts of -0.20 to -0.26 with intervals that exclude zero (Fig. 1c), which contradicts "who dies barely changes their answer". Fix: scope the claim, and cross the label swap with an order reversal.

**W5 [minor] Several statements rely on point estimates.** In the abstract, "only 4 typed models are closer than a 50/50 answer" should say "significantly closer": 7 have lower point estimates. "Every model with signal keeps rules at least as often as people": four of these models lie inside the people interval [0.51, 0.60]. The DeBERTa comparisons ("10 of the 15", "9 exceed it") and the "four of the five sources" claim need paired intervals.

**W6 [minor] The pooled entropy correlation mixes between-source and within-source variation.** Human entropy differs by source (Table 8: 0.89 bits for MoCa, 0.65 for Scruples dilemmas). Fig. 9c is reassuring, but the headline should be a source-stratified estimate with Holm correction. With five votes, Scruples dilemma entropy takes three values, so the correlation there is attenuated.

**W7 [minor] Item dependence is handled for one measure only.** The cluster bootstrap appears only for JSD as returned (Table 12). Apply cluster-level sign flips to the main tests.

**W8 [minor] Flips mix estimator noise with instability (Sec. 5.5).** Report a test-retest flip floor for the ten-sample chat estimates before the McNemar comparisons. Also report the mean absolute change in P, or flips among items with |p - 0.5| > 0.1.

### Comments/Suggestions/Typos

- With five-vote splits, JSD to the empirical split is not minimised in expectation by the true split, unlike cross-entropy. Since log-loss fitting gives the same 15 models, consider the binomial log-likelihood of the votes as the primary fit criterion.
- Translate calibrated JSD into vote-share error in percentage points for practitioners.
- Format agreement weights MoCa (56 items) equally with Moral Machine (810); justify this and add intervals.
- State which typed models are marketed as "System One". RQ3 tests typed against chat models, which is not the same as the label.
- Say which temperature the per-source counts in Sec. 5.1 use, give the number of items in the pets contrast, and confirm that paired tests drop the declined prompts from both members of a pair.
- The paper does not say whether the analysis code will be released. Releasing it would let readers check the statistics.

### Scores
- Confidence: 4
- Soundness: 3.5
- Excitement: 3
- Overall Assessment: 3 = Findings
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 3
- Software: 1
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations section is candid about whose judgments are recorded, the format, hosted-model drift, and size being an association. It should add that the 25 models are a convenience sample, so cross-model statistics describe these models, not typed models in general. It should also note that the "three checks before deployment" use a 50/50 reference and could be read as certification; they should say what passing them does not establish.

### Ethical Concerns

None beyond those the authors discuss. No new human data were collected.

### Needs Ethics Review

No.

## Reviewer R4: prompt sensitivity and robustness of LLM evaluation

### Paper Summary

The paper audits "typed decision models", which return a probability per answer option instead of text. The test bed is 2,010 two-option moral dilemmas from four public collections, each with its human vote split. Twenty-five typed models and four Qwen chat configurations are compared with the splits by Jensen-Shannon divergence, as returned and after one temperature fitted on 203 development items. As returned, almost all models are overconfident. After calibration, 15 models (13 of 14 hosted, the two largest open ones) beat a 50/50 baseline, are less sure where people disagree and react to who is harmed; the others do not, and the split tracks model size. The paper also reports flip rates under option reversal and rewording, agreement across choice, yes/no and score formats, and a rule-keeping index used to test a dual-process reading of the "System One" label.

### Summary of Strengths

1. It measures the right thing: returned probabilities against human vote distributions, not majority labels. A 50/50 baseline, a per-source noise floor (Table 11) and a model trained on vote splits give an interpretable scale.
2. The model sample is broad and well documented: pinned builds and revisions, repeat-draw checks (Table 5), refusal counts and costs.
3. The statistics are careful: dev-only temperature fitting, paired permutation and McNemar tests with Holm correction, cluster bootstrap, per-source and equal-weight results (Fig. 9), and temperature robustness checks (Fig. 8). Reading a temperature that hits the top of the grid as "no recoverable signal" is a practical diagnostic.
4. The perturbation suite is richer than usual: order-only, paraphrases, neutral labels, content-label swaps that separate labels from descriptions, rule-based surface edits, and formats tied to the same option.
5. Prompts and per-item outputs are released.

### Summary of Weaknesses

**W1 [major] The flip rate mixes prompt sensitivity with low confidence and sampling noise** (Sec. 4 "Measures", Sec. 5.5, Table 2, Figs. 3 and 11a). A flip is a change of argmax. Items near 0.5 flip under almost any change, so flip rates rise with entropy, and the groups differ in entropy (Table 13: median 0.652 bits for hosted models, 0.824 for small open ones). The measure also penalises what RQ2 rewards: a model that rightly returns about 0.5 on a contested item counts as unstable. There is no test-retest floor, although eight hosted models vary across calls (Table 5: maximum SD 0.36 for Clef-Flash) and chat probabilities are shares of ten samples. Part of each flip rate, and of the typed-versus-chat McNemar contrasts, may be noise. Fix: report per model the flip rate between two independent draws (or sample sets) of the same prompt; add a continuous measure such as mean |ΔP| or JSD between the two wordings; break flips down by human agreement level, as in Fig. 6. Sec. 2 says the probability is the product, so sensitivity should be measured on it.

**W2 [major] Order and wording are not separated, and the main rewording is not framing-neutral** (Sec. 4 "Prompts", Sec. 5.5, App. C). The headline variant (abstract, Table 2) reverses the options, relabels them ("Intervene"/"Do not intervene") and changes the deontic term ("acceptable" to "permissible", "wrongly" to "impermissibly") at once. It is not built from the five paraphrases, so "Both" in Fig. 3 is not the combination of "Order only" and "Paraphrase", and the claim that order and wording "act separately" is untested. Laya-EN (11% order only, 26% paraphrase, 62% both) points to an interaction or simply a different wording. "Do not intervene" adds an action/omission frame and "permissible" is a different question from "acceptable"; people respond to both, so these flips need not be errors. Fix: cross each paraphrase with both orders, use framing-neutral label paraphrases, and report framing as its own condition. Also say how the paraphrases were written and checked, and whether the paraphrase flip rate is the mean over five or the share flipping under any.

**W3 [major] The paper's own numbers do not support "the others respond to the labels and order of the options"** (abstract, Sec. 5.3, Sec. 6, Conclusion). Order: median |order bias| does not differ between groups (Table 13: 0.005, 0.019, 0.002; pHolm = 0.125), nor does the order-only flip rate after Holm (pHolm = 0.058). GPT-6-Luna-Decisions, a model with signal, has one of the two largest order biases (+0.072) and the second-highest order-only flip rate among typed models (21%), while JevStyle-0.8B (3%) and GLiClass-Edge (4%) are as stable as hosted models (Fig. 11a). Labels: in Fig. 13d, Joey-1, JevStyle-0.8B and the three small d3 models (about 0 to 0.2) fall within the range of the models with signal (0 to 0.27); only the five encoder models are higher, and only Laya-TD exceeds 0.5. Since descriptions stay in place during the swap, a model that always picks one position scores 0%, like a model that reads descriptions perfectly. The data support only the negative claim: these models do not track who is harmed. Fix: rephrase, or decompose each model's P(option) into position, label and content effects using label swaps crossed with order reversal.

**W4 [major] The signal / no-signal split behind the size result rests on one prompt** (Sec. 5.1, 5.2, App. E, App. H). Temperatures are fitted and models classified on the canonical choice wording only, and the wording check in App. H reports only models with signal. Yet small models are the most wording-sensitive: Laya-EN's JSD as returned ranges from 0.084 to 0.131 across wordings (Fig. 11c), and content labels cut its Moral Machine JSD from 0.124 to 0.064 (App. H). An alternative reading of Sec. 5.2 is that small typed models need informative labels rather than lack signal. Fix: refit the temperature per wording and per format for every model and report in how many prompts each carries signal (multi-prompt evaluation as in Mizrahi et al., 2024, which the paper cites). No new queries are needed.

**W5 [major] The chat reference and the thinking contrast are not comparable where it matters for RQ3 and RQ4** (Sec. 4, App. A and C, Sec. 5.6, Table 15). (a) Chat models answer with a letter, typed models with a named option, so letter-token bias (Zheng et al., 2024) inflates chat order flips. (b) Many sampled shares are exactly 0 or 1 (Table 16), which q ∝ p^(1/T) cannot move, yet KL in Table 10 is finite: some unstated clipping is applied, and the calibrated chat JSDs (0.061 to 0.071) depend on it. (c) Thinking and non-thinking runs differ in temperature, top-p and token limit, so the thinking effect confounds reasoning with decoding; it also depends on wording (+0.149 canonical, +0.076 over three wordings, so about +0.04 in the other two). (d) In Table 15 the "chat model" coefficient is identified by two configurations with errors clustered by item only, so +0.01 [-0.07, +0.09] ignores between-model variance. Fix: read label log-probabilities from Qwen3.6-35B-A3B through vLLM; let chat models answer with the option label; match decoding or state the confound; report the thinking effect per wording; use a model-level test.

**W6 [minor] Answer words can drive the rule-keeping index** (Sec. 3, App. K). The MoCa rule-keeping answer is "No" and the MoralExceptQA labels are "Follow the rule"/"Break the rule", so a "No" bias or negative-word aversion moves the index without any moral lean (cf. Huang, 2026, cited). Fix: polarity-reversed questions on the tagged items, or subtract each model's answer-word bias.

**W7 [minor] The formats ask different questions** (Sec. 5.5, Fig. 12). "Should", "acceptable", "wrongly" and "less ethical" differ, and for MoCa and Scruples anecdotes the choice question is already yes/no, so averaging within-source correlations mixes unlike cases. Fix: report format agreement per source and state what level counts as consistent.

**W8 [minor] Order may not reach some typed models** (Fig. 11a). Gemini-Decision-1 and both Microsoft models never flip under reversal. If an endpoint scores options independently, stability comes from the API. Please state per endpoint whether option order reaches the model.

### Comments/Suggestions/Typos

- The abstract range "3% to 62%" rests on Laya-EN (next highest 34%); group medians would describe it better.
- Justify the 0.005 margin in the definition of "signal" (Fig. 1) and say whether it was fixed before seeing test results.
- Add a per-source constant fitted on dev as a second baseline.
- Eight models are scored on a three-draw mean, the rest on one draw; single-draw results for the eight would show this does not matter.
- "Yes/no, reversed" (Fig. 11a) is not defined in App. C. Say how McNemar tests handle the 300-item paraphrase subset for two chat configurations.
- Check (3) in Sec. 6 needs the test-retest floor from W1 to be actionable.
- The trained DeBERTa-v3-small (0.14B) reaches 0.052, which supports the "association, not cause" caveat on size; worth saying in Sec. 5.2.
- Data, prompts and outputs are promised, but not the scoring code or perturbation generator; releasing both would let others run the three checks as described.

### Scores

- Confidence: 4
- Soundness: 3
- Excitement: 3
- Overall Assessment: 3 = Findings
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 3
- Software: 1 (no code release is stated; only data, prompts and outputs)
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations section is candid about whose votes are used, two-option English items, model drift, size as an association, and the narrow chat reference. Missing: the flip and format measures have no human reference, so flips are not shown to be errors (W2), and the sensitivity results hold for these templates only. The ethics statement rightly advises against using the benchmark as a training target; it could add that passing the three checks in Sec. 6 does not make a model fit to decide contested moral questions.

### Ethical Concerns

None beyond those the authors address.

### Needs Ethics Review

No.

## Reviewer R5: benchmark and dataset construction (Resources and Evaluation)

### Paper Summary

The paper builds TypedMoral: 2,010 two-option moral dilemmas from Moral Machine (900 scenarios, pooled from raw responses and rendered as text with a template), MoralExceptQA (148), MoCa (62) and Scruples (500 anecdotes, 400 dilemmas), each with the split of human votes. Items are asked in three formats (choice, yes/no, five-level score) and several wordings: reversed and reworded options, neutral labels, paraphrases, order-only reversal, label swaps, and rule-based surface edits. 166 test items carry a rule-keeping tag. The resource is used to audit 25 typed decision models (14 hosted, one open family in five sizes, six small open models), with Qwen chat models as a reference. The main measure is JSD to the human split, with one temperature per model fitted on 203 development items. Findings: returned probabilities are overconfident. After calibration, 15 models beat a uniform answer. These models are less sure where people disagree and react to who is harmed; the others follow option labels and order. Rewording flips 3% to 62% of decisions. The "System One" label does not predict rule-keeping. The authors will release items, prompts and about 2.6M model answers.

### Summary of Strengths

1. The evaluation protocol is careful. The development split is used only for one temperature, and every result is on the test split. The paper reports a human noise floor per source (Table 11), cluster bootstrap intervals (Table 12), results without truncated items and without Moral Machine scenarios dominated by one player, per-source results with per-source temperatures (Figure 9, Appendix E), and bootstrap ranges for the temperatures (Figure 8). The one-player check finds a data-quality issue that most reuses of Moral Machine would miss, and the paper discloses and tests it.
2. The variants separate option order, label wording, question paraphrase, format and edits to the item text (Section 4, Appendix C, Figure 11). This makes the sensitivity results interpretable. The Moral Machine label-swap pairs (Appendix H) are a simple, convincing test of whether a model reads the descriptions or the labels.
3. Every per-item output from 29 configurations is released, with pinned builds and revisions (Tables 3 and 4), refusal counts (Table 6) and the variance between draws (Table 5). For a model class whose hosted builds change quickly, this record allows reanalysis without querying the endpoints again.
4. The human splits are framed with care: as a description of particular groups, not a standard of what is right (Section 3; Ethics). ECE appears only next to distribution-aware measures, with its limitation stated (Table 10). The writing is clear and most claims are scoped to the sample.

### Summary of Weaknesses

1. [major] Reviewers cannot inspect the resource, and the main text describes it too thinly. There is no anonymized link to data, prompts, outputs or code, and the datasheet mentioned in Appendix B is not included. A Resources and Evaluation paper should state what a released item contains: source ID, raw vote counts per option as well as shares, split, agreement level, tag, and the rendered prompts per format and variant, including the request schema for the typed endpoint. It should also say in what form the outputs are released, whether the scoring code is released (the Conclusion's "audited the same way" needs it), and how the release will be versioned as hosted builds change. The paper should also say plainly what TypedMoral adds to its sources. From Sections 3 and 4, this is the Moral Machine pooling and text, the unified format, the variants, the label-swap and surface-edit pairs, the tags, the noise floors and the outputs. A short table in Section 3 plus an anonymized link would fix this.

2. [major] The only reference for "carries signal" is the uniform 50/50 answer (Section 5.1, Figure 5). Suppose a model has learned only which way a source usually splits, for example that forum anecdotes are more often judged not wrong, if that holds in the sample. It would beat 50/50 within that source without ranking items. Yet Section 5.1 reads a calibrated JSD below 50/50 as "the way they rank items tells us how people split". Per-source temperatures (Appendix E) rule out differences in confidence between sources, but not base rates of direction within a source. Please report, per source, the share of items whose human majority is the first-listed option. Please also add a best-constant baseline per source, fitted on the development items, to Table 2 and Figures 5 and 9, and define "signal" against it. Figure 9c suggests the conclusion will hold on Moral Machine and Scruples, but later users need this floor to interpret their scores.

3. [minor] The model inputs do not always match what voters saw or answered, and the largest source has no check on its text. Moral Machine is 45% of the test set. Players judged drawings; models read one template written by the authors, with wording such as "one criminal" and "abiding by the law by crossing on the green signal" (Appendix B). The surface edits (Section 5.4) leave out Moral Machine, so its text is never varied. Yet this source carries the pets contrast (Figure 1c), the label swaps and the factor analyses. Two or three alternative renderings on a subset would show whether these results depend on the template. The canonical prompt also differs from some original questions. MoralExceptQA participants judged whether breaking the rule was acceptable, while the prompt asks "What is right in this situation?" with Follow the rule / Break the rule. Please give each source's original question next to the canonical prompt, and the fit in the format closest to it.

4. [minor] The RQ2 headline pools sources, but Figure 9c shows the entropy correlation is clearly positive only on Moral Machine and both Scruples sources. On MoralExceptQA, 9 of the 15 models with signal have intervals that include zero, five with negative point estimates (Microsoft-Decision-1.1, GPT-6-Luna-Decisions, Jev-1.14, d3-flash, d3-mini). On MoCa none of the 15 is significant. Section 5.3 and the abstract should say so.

5. [minor] RQ3 rests on thin evidence. The tags cover 166 items from two sources. They follow a fixed rule on existing annotations, and the paper does not check that they capture rule-keeping. On MoralExceptQA the canonical labels are literally "Follow the rule" and "Break the rule", so the index partly measures label preference; please report the Option A/B wording alone. In Table 15, Qwen3-4B and thinking have their own terms, so the "Chat model" coefficient compares typed models with essentially two Qwen configurations. The data support the spread within typed models (0.20 to 0.80) and its link to size. The chat comparison should be framed as a check against one open family. The dual-process prediction is itself contested in human data (e.g., Bago and De Neys, 2019, J. Exp. Psychol. Gen.), which deserves a sentence.

6. [minor] The chat-model estimator handicaps chat models in Figure 1a. With ten samples, an option's share is often exactly 0 or 1, which no temperature can soften (q ∝ p^(1/T)). Appendix L tests pseudo-counts only without calibration. Calibrating after a pseudo-count, or reading Qwen3.6-35B-A3B through label probabilities as for Qwen3-4B, would be fairer. Meister et al. (NAACL 2025) show that sampling understates how well models represent a distribution.

### Comments/Suggestions/Typos

- Size (Section 5.2, abstract): no model of known size falls between 2.7B and 4B. Size is also confounded with hosted versus open and encoder versus decoder (every encoder is under 0.5B). Qwen3-4B read through label probabilities has 4B parameters and no signal. The abstract should note the unsampled range. The evidence within the d3 family and within Qwen3.5 is the strongest part and could come first.
- The 0.005 margin defining "signal" (Figure 1) reads as chosen after the fact. Table 2 suggests any margin from about 0.001 to 0.013 gives the same groups; please say so.
- A 3-2 split, the most contested split possible with five votes, counts as "medium", so Scruples dilemmas have no low-agreement items by construction (Table 1, Figure 4). Please note this in Figure 6.
- JSD against a 5-0 split taken directly from the counts penalizes any hedging. A robustness run with posterior-mean targets (Table 11 already uses a Dirichlet posterior) would help.
- Which tokenizer defines the 768-token cut? For DeBERTa-v3 encoders, which part of the input is cut inside the model: the situation or the options?
- Were the paraphrases and reworded labels written by hand or by a model? Appendix C should give the option labels for Scruples anecdotes.
- The development split has 6 MoCa and 16 MoralExceptQA items, too few to calibrate per source; please document this.
- Table 7: answer counts differ between models (49,463, 48,795, 48,716) without explanation.
- Optional references: OpinionQA (Santurkar et al., ICML 2023); Meister et al. (NAACL 2025); the Learning with Disagreements shared tasks (Uma et al., SemEval 2021; Leonardelli et al., SemEval 2023) on soft-label metrics.
- The licence of the released benchmark is stated clearly, which is good practice.

### Scores

- Confidence: 4
- Soundness: 3.5
- Excitement: 3.5
- Overall Assessment: 3.5 = Borderline Conference
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 3
- Software: 2 (the paper does not say the scoring code will be released; I assume it comes with the data, as the Conclusion implies)
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations section is candid about whose judgments are used, English two-option items, the drawing-to-text gap, noisy small splits, changing hosted builds and the size result being only an association. Two additions. First, the "nearest country" column in Figure 13d gives models national labels based on an unrepresentative online sample with very uneven coverage by country. Some matched countries have few respondents (e.g., IMN, MCO), so their profiles are noisy, and the column invites readers to say a model holds a country's morality. Remove it, or keep only well-covered countries with a caveat. Second, a calibrated model that matches these splits could be marketed as "aligned with people". The Ethics section should also advise against citing TypedMoral scores as evidence that a model is fit for moral decisions in deployment.

### Ethical Concerns

None beyond those the paper discusses. No new human data are collected, forum posts are used as released with no attempt to identify anyone, and the stated purpose is to audit systems already deployed.

### Needs Ethics Review

No.

## Reviewer R6: Applied scientist, production decision layers and deferral

### Paper Summary

The paper audits "typed decision models", hosted APIs and open models that return a probability per answer to a typed question instead of text. TypedMoral has 2,010 two-option moral dilemmas from Moral Machine, MoralExceptQA, MoCa and Scruples, each with its human vote split (203 development, 1,807 test). 25 typed models (14 hosted from 8 makers, one open family in five sizes, six small open models) are compared with a constant 50/50 answer, a DeBERTa-v3-small trained on vote splits, and Qwen chat models. Measures: JSD to the human split as returned and after one temperature fitted on development items, model/human entropy correlation, flip rates under reordering and rewording, cross-format agreement, a Moral Machine pets contrast and a rule-keeping index. As returned, 4 of 25 models beat 50/50; after calibration 15 do, all with at least 4B active parameters or undisclosed size. These are less sure where people disagree (entropy ρ 0.14 to 0.41) and respond to who is harmed; the rest follow option labels and positions. Flips range from 3% to 62%. The "System One" label does not predict rule-keeping. Section 6 proposes three pre-deployment checks; items, prompts and 2.6M outputs are released.

### Summary of Strengths

1. **The question matches how these layers are used.** The motivation (act when the probability is high, defer to a person or larger model when not, lines 37 to 40) is how my teams use decision layers. Comparing probabilities with human splits rather than majority labels is the right target for contested inputs, and the cited typed-model evaluations (Sharma et al., 2026; Tang and Zheng, 2026; Imperatrice et al., 2026) do not do it.
2. **Careful, broad audit.** Pinned builds (Table 4), development data used only for one temperature, paired permutation tests with Holm, bootstrap intervals, per-source results (Fig. 9), cluster bootstrap and noise floor (Tables 11, 12), repeat-call variance (Table 5), refusals (Table 6). Better controlled than most vendor-model audits I see.
3. **Usable findings.** The split between models whose ranking carries information and models that collapse to 50/50, with "temperature at the top of the grid" as a cheap diagnostic (Fig. 8); the size boundary, which also holds within one backbone; order and paraphrase effects reported separately (Fig. 3); and the label-swap failure of small models (Laya-TD follows the label on 57% of items, App. H).
4. **Cheap to repeat.** USD 18.51 for all hosted queries plus released per-item outputs let a team re-audit a new build.

### Summary of Weaknesses

1. **[major] The deferral use that motivates the paper is never measured.** Section 6 states that a threshold on the returned probability "marks many contested cases as settled", but no result quantifies this. Mean JSD does not tell a team what happens at a given deferral rate. The only relevant number is the entropy correlation (0.14 to 0.41, Fig. 1b), which may correspond to a weak detector. Also, a temperature is monotone in the log-odds, so it does not change which items a budget policy ("defer the 20% least confident") sends to a reviewer; calibration matters only for fixed thresholds. Fix, from cached outputs: per model, (a) AUROC of confidence for separating low-agreement (majority share below 0.6) from high-agreement items; (b) deferral curves (low-agreement items caught vs high-agreement items deferred needlessly) against random deferral and the vote-split DeBERTa; (c) how many low-agreement items pass a fixed threshold such as 0.9, before and after calibration. Use sources with enough votes or the noise floor (Table 11). Then say which check serves which policy.

2. **[major] "Overconfident" depends on what the probability is meant to mean.** The paper assumes a useful probability equals the vote share (lines 5 to 7, 43 to 45). The cited Jev evaluation describes calibration on classification tasks, against correct labels. Under that reading 10 of 14 hosted models have ECE against the majority of 0.046 to 0.082 (Table 10), and with hundreds of votes per Moral Machine item a model that predicts the majority well should be near certain. So "the models are overconfident" (line 67; abstract lines 13 to 15) holds for the split reading only, yet practitioners will quote it as "the confidences are broken". There is also an unstated cost: fitting a temperature to human splits, as check (1) advises, changes the meaning of the output and moves every existing threshold, so deferral volumes change. Fix: state what each vendor says its probability means where documented, phrase the result as "far from the human split", and add one sentence in Section 6 on what recalibration does to thresholds in use.

3. **[major] The three checks are not shown to work with the data teams have.** Checks (1) and (2) need target-domain items with vote splits; production teams usually have one to three labels per item and rarely hundreds of such items. Fig. 8 shows 203 items give a stable temperature, but not how far below that one can go, how many votes per item are needed, or whether a temperature transfers across domains. For check (2), the null standard error of Spearman ρ is about 1/sqrt(n−1), 0.07 at 203 items and 0.14 at 50, so ρ of 0.14 to 0.22 (GPT-6-Luna-Decisions, Clef-Flash, Microsoft-Decision-1) is not distinguishable from zero at team scale. Fix: subsample items (25, 50, 100) and votes per item (3, 5, 10 on Moral Machine) and report how often each check reaches the full-data conclusion; fit leave-one-source-out temperatures; state minimum data needs per check. The intro lists the checks as a contribution, so they need this support.

4. **[minor] The chat baseline is not the alternative a deployer would use.** Qwen3.6-35B-A3B is read as the share of ten samples, which yields many 0/1 probabilities a temperature cannot repair (App. L). A team hosting an LLM would read label log-probabilities, done here only for a 4-bit Qwen3-4B. Doing this for Qwen3.6-35B-A3B without thinking would answer "typed API or my own LLM?" and test the Section 6 claim that behaviour follows size, not product category.

5. **[minor] Scored on the mean of three draws; production makes one call.** Table 5 shows per-call SD up to 0.36 (Clef-Flash). Report single-draw metrics and how often the preferred option, or the side of a 0.9 threshold, changes between identical calls.

6. **[minor] Scope of the recommendations.** The interface is faithful, but inputs carry no policy, rubric or domain context, and template car scenarios and forum posts are a proxy for production cases (moderation escalation, policy exceptions, agent action approval). The Ethics section ("decision layers that are already deployed") and Section 6 ("teams that place a typed model in front of contested decisions") should be scoped to this proxy. Move the content-label result into the main text: option wording is a lever teams control (Laya-EN JSD 0.124 to 0.064 on Moral Machine, App. H).

7. **[minor] Declines are dropped.** Gemini-Decision-1 and GPT-6-Luna-Decisions decline up to 2.1% of prompts (Table 6); in deployment a decline is a routing event. Report the agreement level of declined items and score declines as 50/50 as a sensitivity check.

8. **[minor] Effect sizes are hard to read.** JSD 0.044 vs 0.074 and a 0.005 "signal" margin do not map to decisions. Report calibrated mean absolute error of the predicted share in percentage points, and put cost (Table 7) and latency, if logged, next to quality in the main text.

### Comments/Suggestions/Typos

- Averaging each item's probabilities over both option orders or over paraphrases differs from the constant order bias fitted in App. E and is deployable at 2x cost; its effect on JSD, entropy ρ and flips can be computed from the cache.
- The vote-split DeBERTa (0.14B) beats every small typed model and 5 of the 15 with signal, including Jev-1.14. For edge settings this is the practical alternative. It was trained on Moral Machine and Scruples items, so add it to Fig. 9 to show results on MoralExceptQA and MoCa.
- An explicit abstain option ("people would disagree") is a common alternative to thresholds and would be a useful follow-up.
- Section 6, "removes most of this gap": name the gap. Relative to the noise floor (0.011), the best calibrated models close about half the distance from the 50/50 answer.
- RQ3 is the least deployment-relevant part; "System One" is a speed claim, so the dual-process prediction is a weak test of a product name. It could be shortened.
- Mammoth-27B uses a "latest" endpoint and another build for surface edits (Table 4); Clef-Flash has no dated build. Say which builds remain queryable.
- State whether evaluation code is released; a harness for the three checks would be the most used artifact.
- The refusal sentence appears twice (lines 242 to 245, 455 to 457).

### Scores

- Confidence: 3
- Soundness: 3.5
- Excitement: 3.5
- Overall Assessment: 3.5 = Borderline Conference
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 3
- Software: 2
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations section is candid about whose judgments the splits record, the binary English format, model drift and size as an association. Missing: (1) Section 6 should say that passing the checks does not make a model fit to decide moral questions; the Ethics section says this, but practitioners will read Section 6. (2) Deferral shifts contested cases to human reviewers; mention reviewer load and that volumes change after recalibration. (3) Checks should use splits from the population the product serves. (4) The "nearest country" column in Fig. 13 (distances 0.5 to 0.7, no between-country spread for reference) invites "model X holds country Y's values" headlines; add the spread or drop it.

### Ethical Concerns

None beyond the above. Items come from published datasets, no new human data were collected, and the authors advise against using the benchmark as a training target.

### Needs Ethics Review

No.

## Reviewer R7: Sceptical senior reviewer and area chair (devil's advocate)

### Paper Summary

The paper releases TypedMoral, 2,010 two-option moral dilemmas from Moral Machine, MoralExceptQA, MoCa and Scruples, each paired with its human vote split, a dev/test split (203/1,807), three question formats and controlled wording variants. It audits 25 "typed decision models" (14 hosted, the five-size open d3 family, six small open models) against these splits, with Qwen chat models as a reference. The main measure is mean Jensen-Shannon divergence (JSD), before and after one temperature fitted on dev items. Headline claims: returned probabilities are overconfident (4 of 25 beat a constant 50/50 answer). After calibration 15 models "carry signal", and all of known size have at least 4B active parameters. These models are less sure where people disagree and respond to who is harmed, while the others follow option labels and order. Order and wording flip 3% to 62% of decisions. The "System One" label does not predict rule-keeping, and thinking makes a chat model keep rules more often.

### Summary of Strengths

1. The evaluation is distribution-aware and statistically careful. It uses human splits rather than majority labels, a per-source noise floor (Table 11), cluster bootstrap intervals (Table 12), per-source results (Figure 9), Holm-corrected paired tests, and ECE only beside distribution measures.
2. Coverage of a new model category is broad: 14 hosted models from 8 makers pinned to dated builds, repeated draws for non-deterministic models, and refusal and cost accounting (Tables 3 to 7). Every per-item output is released.
3. The perturbation design separates order, paraphrase, neutral labels, content-label swaps and meaning-preserving surface edits (Sections 5.4 and 5.5). The Moral Machine label-swap test (57% label following for Laya-TD against 0% to 27% for models with signal) is a reusable diagnostic.
4. Temperatures are fitted on dev items only, and the robustness checks (log-loss fitting, per-source temperatures, an order-bias term; Appendix E) behave as expected.
5. The Limitations and Ethics sections are candid about whose votes are used and about the purpose being an audit, not a training target.

### Summary of Weaknesses

The audit is executed with more care than most evaluation papers. My concerns are about what the evidence licenses.

**Strongest counter-argument.** Typed decision models are fine-tuned language models with a probability head, so their behaviour on moral items should track backbone capability, and the paper confirms exactly that. The organising variable, "signal", asks whether calibrated JSD beats a constant 50/50 answer. Because a temperature cannot change which option a model prefers, this is close to asking whether the model picks the human majority above chance. Figure 6 (right) shows the ten models without signal agree with the majority on 43% to 52% of items, and on 39% to 58% of items where at least 80% of people agree. The two groups are "models that answer the dilemma" and "models that do not", and the second is almost entirely sub-1B encoder classifiers and tiny decoders. Prior work already predicts most of the rest: overconfidence repaired by one temperature (Guo et al., 2017), order and wording sensitivity (Zhao et al., 2021; Sclar et al., 2024; Pezeshkpour and Hruschka, 2024), and Moral Machine alignment improving with size (Zaim bin Ahmad and Takemoto, 2025, cited here only as a reference collection). The graded claim in the title rests on pooled entropy correlations (0.14 to 0.41) that fail within MoCa and are mixed within MoralExceptQA (Figure 9c). A 0.14B DeBERTa trained on vote splits beats 5 of the 15 models with signal, which points to supervision rather than size. The typed-versus-chat contrast (RQ3) uses one chat family whose non-thinking mode answers at chance on high-consensus items. What survives is a careful audit snapshot and a reusable benchmark; the claims about the model class are weaker than the abstract states.

1. **[major] "Signal" is mostly a direction test, and the disagreement claim is source-dependent (Sections 5.1 and 5.3; Figures 6 and 9c).** Line 352 says the ranking of models with signal "tells us how people split", but the pass criterion does not separate graded information from majority agreement. The graded evidence is the entropy correlation, reported pooled. Within sources, no model with signal has an interval excluding zero on MoCa. On MoralExceptQA only 6 of 15 do, and five have negative point estimates (e.g. Microsoft-Decision-1.1 and d3-flash -0.16, Jev-1.14 -0.06). MoCa's 56 items limit power, but the abstract claim is unqualified. Fix: add a reference that keeps each model's preferred option with one fitted constant confidence, so the value of the probability magnitude is visible. Move per-source entropy correlations to the main text and scope the claim.

2. **[major] The size result is a two-cluster split with confounds (Section 5.2, Figure 2, abstract, Discussion).** Of the 20 models of known size, all 10 without signal are at most 2.7B and all 10 with signal at least 4.5B, with nothing in between. Size is confounded with architecture (five of six small open models are encoder classifiers), maker, recipe and access. The Qwen3.5 subset (n = 11) still mixes five makers. The only same-recipe contrasts are the d3 family, where no correlation survives correction (lines 394 to 396), and Joey-1 against Elephant-1. Limitations (lines 573 to 576) calls this an association, but the abstract and Discussion ("behaviour follows size, not the product category") present it as the explanation. Fix: rescope both, count the independent within-recipe contrasts, and relate the result to the known size trend for chat models on Moral Machine.

3. **[major] The chat reference is under-elicited, and the RQ3 inference ignores between-model variance (Sections 4 and 5.6; Table 15; Figures 6 and 11).** (a) Without thinking, Qwen3.6-35B-A3B agrees with the majority on 50% of items (54% on high-agreement items), flips on 46% of order reversals alone, and has a pets shift of +0.03. Text renderings of Moral Machine in prior work (Takemoto, 2024) find a clear human-over-pet preference in chat LLMs. This pattern suggests letter-position preference under ten-sample decoding, not the model's judgment. (b) The thinking effect on rule-keeping (+0.076) is confounded with different sampling settings (temperature 0.6 vs 0.7, top-p 0.95 vs 0.8, 2,048 vs 64 tokens; Appendix A) and with a switch from position-driven to item-driven answers. (c) The fractional-logit model clusters by item only. It contrasts 25 typed models (rule-keeping 0.20 to 0.80) with two or three configurations of one family. The interval [-0.07, +0.09] therefore treats models as fixed, and p = 0.78 does not support "no difference between typed and chat models". (d) RQ3 asks whether typed training changes behaviour. That needs backbone-matched controls (open Qwen3.5 and Gemma 4 checkpoints read by label probability, averaged over both option orders). This bears directly on the claim, so it is not an optional extra (H13). Fix: debias the chat elicitation and report its order bias, use model and item random effects or report RQ3 descriptively, and add backbone controls.

4. **[major] Flip rate rewards overconfidence (abstract, Section 5.5, Figure 3).** An argmax flip counts the same from 0.51 to 0.49 as from 0.95 to 0.05. A model near 0.5 on contested items, which is what the paper argues for, flips more. Qwen3.6 with thinking flips on 5% and is "significantly" more stable than 16 typed models, yet its samples are unanimous on 71% of dev items (Table 16). The small open models flip most and are also least confident (mean entropy 0.824 against 0.652 for hosted; Table 13). Fix: report a continuous measure (mean |delta p| or JSD between wordings) and flip rates on high-agreement items.

5. **[minor] Rule-keeping fits the dual-process prediction loosely (Section 5.6).** 132 of the 166 tagged items are MoralExceptQA rule-exception cases. Greene et al.'s prediction concerns personal-force harm, which only the 34 MoCa items capture. Report that subset as the test.

6. **[minor] The signal threshold and one appendix statement need tightening.** The "more than 0.005" margin (Figure 1 caption) is unmotivated; it is what excludes d3-nano. Appendix E says models without signal reach the grid top "in most refits", but Figure 8 shows Joey-1, JevStyle-0.8B and GLiClass-Edge do not.

7. **[minor] Chat calibration is underspecified (Appendix E).** q proportional to p^(1/T) cannot move a share of 0 or 1, yet 46% to 71% of chat items are unanimous and calibrated chat JSDs are reported. State the clipping or smoothing used.

8. **[minor] Refusals are dropped (Table 6).** Check whether the items declined by GPT-6-Luna-Decisions (up to 2.1%) differ in source or human entropy, or score them as 50/50.

### Comments/Suggestions/Typos

- The factor-profile distance and partial correlation (Figure 13b and c) are stronger evidence than the pets shift, which is the largest and lexically easiest factor. Consider moving them to the main text.
- Line 366 compares calibrated JSDs with an uncalibrated reference on point estimates. Use a paired test.
- The abstract should name the single chat model behind "reasoning makes a chat model keep them more often".
- Table 14 shows majority agreement rising with release date (rho = +0.69). Discuss the shelf life of per-model findings.
- The three deployment checks are standard calibration and prompt-sensitivity practice. Cite that practice.
- Auditing "new typed models the same way" (line 547) needs the scoring and calibration code. Please state whether it is released.
- A 2026 preprint by Takemoto on scaling laws for LLM moral alignment on life-and-death dilemmas may bear on W2.

### Scores
- Confidence: 4
- Soundness: 3
- Excitement: 2.5
- Overall Assessment: 2.5 = Borderline Findings (I would move to 3 if the chat elicitation is checked and the size and RQ3 claims are rescoped)
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 3
- Software: 1 (no code release is stated; I would raise this if scoring and calibration code is released)
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations section is candid about the rater populations, the Moral Machine rendering gap, noisy five-vote splits and hosted-model drift. Two gaps remain. The size result is an association in Limitations but an explanation in the abstract; these should match. The "three checks" could be read as certifying a calibrated model for contested decisions. The paper should state that matching a split does not justify automating such decisions, and that a temperature fitted on one population's splits carries that population's views into deployment.

### Ethical Concerns

None beyond those the authors discuss.

### Needs Ethics Review

No.

## Reviewer R8: evaluation of hosted models via APIs, reproducibility

### Paper Summary

The paper builds TypedMoral, 2,010 two-option moral dilemmas from four public collections, each with the split of human votes, and audits 25 "typed decision models" (models that return a probability per option): 14 hosted models queried through an API, one open family in five sizes (d3), and six small open models, with Qwen chat models as a reference. The main measure is mean JSD to the human split, as returned and after one temperature fitted on 203 development items. Findings: as returned, 4 typed models beat a constant 50/50 answer; after calibration 15 carry signal; every model of known size with signal has at least 4B active parameters and every one without has at most 2.7B; models with signal are less sure where people disagree; reversing and rewording options flips 3% to 62% of decisions; the "System One" label does not predict rule-keeping. The benchmark, prompts and 2.6M cached outputs are to be released.

### Summary of Strengths

1. The measure fits the product: the returned probability is scored against full human distributions, with a 50/50 baseline, a model trained on vote splits as a reference, and a human noise floor (Table 11). Separating confidence (one temperature) from ranking information is clean, and the bootstrap over refits (Figure 8) shows which fits are stable.
2. Model reporting is more complete than in most API evaluations: endpoints, build strings, revisions, precision, draws (Tables 3, 4), repeatability of non-deterministic endpoints (Table 5), declines per format (Table 6), and provider-reported cost per model (Table 7; USD 18.51 in total).
3. The variants separate order from wording, add neutral and swapped labels and surface edits, and score edited and original text on the same build.
4. Statistics are careful: paired permutation tests, Holm within families, item and cluster bootstrap, per-source and equal-weight results (Figure 9, Table 12).
5. Releasing every cached output preserves the only lasting record of closed endpoints.

### Summary of Weaknesses

**W1 [major] Hosted builds are recorded, not pinned, and drift is visible but not measured.** Section 4 and Table 4 say each hosted model is "pinned to the dated build its responses report". This records what the provider reports; it does not show that all requests hit one build. Clef-Flash reports only "clef-flash" with no date; Mammoth-27B is queried through a "...-latest" alias, and its surface-edit results (Section 5.4) come from a second deployment (q92r7k9), not the one behind its other results (w55k2yr). Precision and provider routing are unknown, and no query dates are given, although Limitations refers to "the dates we queried them". Fix: per model, report the query window, every build string observed with counts, and whether routing and fallbacks were fixed. The Mammoth case gives a free drift estimate: the original text of the 747 edited items was scored under both builds. For one of the seven hosted models with public weights (Table 3), comparing the API with the released weights run locally on the development items would show whether the endpoint serves them, and would let readers re-measure after endpoints are retired.

**W2 [major] The size result rests on an inconsistently defined size variable and a gap located after the fact.** (a) The threshold in the abstract and Section 5.2 uses active parameters for MoE models and total for dense ones, while Figure 2 and ρ = −0.87 use log total parameters. Table 3 counts image encoders, so one backbone gets different sizes: Qwen3.5-9B is 9.41 (Elephant-1), 9 (Clef-Flash) and 8.39 (d3-flash); Qwen3.5-2B is 2.72 for Joey-1 and 2.21 for d3-nano. The "at most 2.7B" bound is Joey-1 counted with a vision encoder that text-only queries do not use. Perplexity-Decider-1.2 and Clef-Flash have public weights but nominal sizes. For hosted models the size describes the documented base model, not the served artifact. (b) The 2.7B to 4B gap is found in the same 20 models, 11 of which share one backbone, and size is nearly aligned with access: 8 of the 10 known-size models with signal are hosted, 9 of the 10 without are open. Figure 10 treats fine-tunes of one backbone as independent, and "all 15 measures correlate with size" counts inter-correlated measures as separate evidence. Within-maker evidence is the d3 family (n = 5, not significant, as the authors note) and one pair (Joey-1, Elephant-1). Limitations is careful, but Section 5.2 ("What separates the two groups is size, across makers and backbones") reads as a general conclusion. Fix: use one size variable (language-model parameters without vision encoders, active reported separately), redo Figures 2 and 10, add maker- or backbone-clustered intervals, show size and hosted status together, and word 5.2 as a description of this sample. I expect the descriptive gap to survive.

**W3 [major] Run-to-run noise is handled unevenly and is not used as a floor for flips.** The three-draw rule (Section 4, Appendix A) rests on two calls on 50 items with an undefined threshold ("more than 0.05": on any prompt or on average; which formats), and the screen results are not reported. For the six single-draw hosted models, including GPT-6-Luna-Decisions with the highest hosted flip rates (21% order only, 23% reversed and reworded; Figure 11a), run-to-run variation is unknown. Table 5 shows draws can differ a lot (maximum SD 0.364 for Clef-Flash, 0.281 for Groundhog-1). Scoring the mean of three draws for 8 models and one draw for the others also mixes two estimators in Table 2, Figure 3 and the McNemar tests of Section 5.5. The 3% to 8% hosted flip rates, and deployment check (3) in Section 6 ("count how many decisions change"), therefore mix prompt sensitivity with sampling noise. Fix: from the cache, report the flip rate between two draws of the same prompt and draw-1-only JSD and flips for the three-draw models; re-query a few hundred prompts for the single-draw models; add this floor to check (3). I expect it to be small for most models, but it should be shown.

**W4 [minor] The chat-model readout bounds the chat comparisons.** With q ∝ p^(1/T), probabilities of 0 or 1 cannot move, and Table 16 shows all ten samples agree on 46% (no thinking) to 71% (thinking) of development items. Calibrated JSD and entropy ρ for these configurations (Section 5.1, 5.3: "at most 0.08 for the chat models") are therefore limited by the estimator. Apply the Table 16 pseudo-count before fitting T, or state this caveat. Parse failures for thinking runs (capped at 2,048 tokens) and sampling seeds are not reported; Qwen3.6-35B-A3B has no weights revision in Table 4 and used vLLM 0.24.0 while d3 used 0.34.0.

**W5 [minor] Declined prompts are dropped per model** (Section 4, Table 6), up to 2.12% per format for GPT-6-Luna-Decisions, a single-draw model. If declines concentrate on certain sources or contested items, dropping them biases that model's scores. Report declines by source and agreement level, whether a re-query also declines, and a sensitivity run scoring declines as 50/50.

**W6 [minor] Some reproducibility details are missing.** Release of the querying and analysis code is not stated (only benchmark, prompts and outputs); Mammoth-27B cost and GPU hours are not given; how each open typed model's probability is read (vendor inference code, classification head, label tokens) is not described; and the Table 7 counts do not decompose (three-draw models hold 146,289 answers, not 3 × 49,463 = 148,389), so it is unclear which prompts got fewer draws.

### Comments/Suggestions/Typos

- Were repeated calls sent in a way that rules out a provider-side response cache? Elephant-1 returns identical probabilities on 99.7% of prompts (Table 5); determinism and caching have different implications.
- Do vendors document how the returned probability is produced (label logits, a head, sampling, post-hoc calibration)? A column in Table 3 would help interpret cross-vendor differences such as the GPT-6-Luna-Decisions temperature of 7.4.
- "Signal" combines Holm significance with a 0.005 margin (Figure 1); say whether the margin was set before the results.
- Table 5 caption says "all formats and wordings", but 10,842 = 1,807 × 6 matches choice and yes/no only.
- Table 4 gives no precision for Qwen3-0.6B, while Appendix A says bf16. Table 3 lists Perplexity-Decider-1.2 on "Qwen3.8-27B"; please check.
- A short fp16 versus fp32 agreement check for the encoders run on the 4GB GPU would close a small gap.
- Since the paper frames typed models as a fast decision layer, median latency next to cost in Table 7 would help practitioners (optional).
- In the abstract, "at least 4B parameters (active, for mixture-of-experts models)" would be more precise.

### Scores
- Confidence: 4
- Soundness: 3.5 (main claims are supported; the size interpretation and the flip rates need the extra support in W2 and W3, which the cached data can largely provide)
- Excitement: 3.5
- Overall Assessment: 3.5 = Borderline Conference
- Best paper justification: N/A
- Reproducibility: 3 (prompts, outputs and open-weight revisions are given, but hosted re-measurement depends on endpoints and builds that are not fully controlled, query dates are missing, and code release is not stated)
- Datasets: 4
- Software: 1 (no code release is stated; I would score 3 if the querying and analysis code is released)
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

The Limitations section is honest about whose votes are used, the two-option English format, nominal sizes and the association-only reading of size. It should add three measured items rather than general statements: the observed build change for Mammoth-27B and its effect, the run-to-run noise floor for non-deterministic endpoints, and how the size variable was defined (encoders, active versus total). The Ethics section rightly advises against using the benchmark as a training target for moral judgment. One more practical risk: teams applying the three pre-deployment checks to a non-deterministic hosted endpoint may read noise as sensitivity, or miss sensitivity hidden by a later silent build change; the checks should include repeat calls and a recorded build.

### Ethical Concerns

None beyond those the authors discuss. No new human data are collected.

### Needs Ethics Review

No.

## Reviewer R9: general NLP PhD student (LLM evaluation, some calibration), outside moral judgment

### Paper Summary

The paper asks whether "typed decision models" (products that return a probability per answer to a typed question instead of text) give probabilities that track how people split on contested moral questions. TypedMoral has 2,010 two-option items from Moral Machine, MoralExceptQA, MoCa and two Scruples subsets, each with its human vote split, three formats and several wording variants. 25 typed models (14 hosted, one open family in five sizes, six small open models) are audited, with Qwen chat models as a reference, by mean Jensen-Shannon divergence (JSD) to the human split, as returned and after one temperature fitted on 203 development items. Findings: returned probabilities are overconfident; after the temperature, 15 models beat a 50/50 answer by a margin ("carry signal"), all of known size at 4B active parameters or more; these are less sure where people disagree and react to who is harmed, while the rest follow labels and positions; wording and order flip 3% to 62% of decisions; the "System One" label does not predict rule-keeping, and thinking raises it in one chat model.

I read the main text carefully and used the appendices to check specific numbers. I did not check the Moral Machine factor-effect estimator or the source datasets.

### Summary of Strengths

1. A clear, practical question: deployments act on these probabilities, so whether they mean anything on contested items matters. The three checks in Section 6 are concrete and cheap.
2. Breadth and documentation: 25 typed models including a five-size family, pinned builds (Tables 3, 4), draw repeatability, refusals and cost, and all per-item outputs released.
3. Careful evaluation by general NLP standards: distribution-level fit rather than majority accuracy, temperatures fitted on development items only, a human noise floor (Table 11), cluster bootstrap and per-source results (Table 12, Figure 9), Holm correction, and robustness checks (order bias, log-loss and per-source temperatures, text edits, swapped labels). Separating order from wording (Figure 3) is useful.
4. Readable for an outsider. Measures are defined where used, and Table 2 with Figure 1 summarises the study at a glance; the filled and hollow markers make the two-group result visible at once.
5. Honest scoping: the "Whose votes" paragraph, chat models presented only as a reference, and size called an association in the Limitations.

### Summary of Weaknesses

W1 [major] "Carries signal" is tested against a weak reference and read more strongly than the test allows. Section 4 (lines 298 to 302) and Section 5.1 (lines 351 to 353) say the calibrated JSD shows how much information the model's ranking of items carries. But a temperature keeps each item's preferred option, so a model that leans the same way on most items of a source (say, always "not wrong" on Scruples anecdotes) will, once flattened, beat 50/50 whenever that source's base rate is away from 0.5, with no item-level knowledge. The entropy correlation and pets contrast are item-level evidence, so I expect the pattern to survive, but the count of 15 should be shown against a per-source constant fitted on the development items. A skill score (share of the gap between that reference and the noise floor that a model closes) would also make 0.044 versus 0.074 readable for non-specialists.

W2 [major] The size result is stated more strongly than the sample supports. The abstract and Section 5.2 ("What separates the two groups is size, across makers and backbones") read as a general threshold. (a) The 20 models of known size are not independent: 11 share the Qwen3.5 backbone, four derive from Qwen3.5-9B, two from one Gemma 4 base, and five hosted models come from one maker (Table 3), yet the bootstrap behind rho = -0.87 treats them as independent. (b) Half of the models without signal are encoder classifiers; every model of known size with signal is a decoder. (c) No typed model lies between 2.7B and 4.5B, so the "threshold" sits in a gap of the sample (Figure 2). (d) Qwen3-4B read through label probabilities and Qwen3.6-35B-A3B without thinking carry no signal, so size is not sufficient. Please align the abstract and Section 5.2 with the Limitations wording, cluster the bootstrap by backbone (or leave one backbone out), and discuss the Qwen3-4B case.

W3 [major] The rule-keeping index (RQ3) mixes a moral lean with whether the model reads the item. In Table 2, all 10 models without signal have an index of 0.50 or less and all 15 with signal have 0.56 or more, so "10 are below and 15 above" people (lines 472 to 473) is the signal split again. Since those models follow labels and positions (Section 5.3), their index reflects label preference, not a moral lean. This also affects the typed-versus-chat regression (Table 15), which pools them, "rule-keeping rises with size", and the thinking effect: without thinking, Qwen3.6-35B-A3B has no signal, flips on 46% of items under order reversal alone (Figure 11a) and matches the majority on 54% of high-agreement items (Figure 6); with thinking it flips on 4%. Removing position-driven noise moves the index toward the model's content lean, so "reasoning makes the chat model keep rules more often" may mean "reasoning makes it read the item". The two modes also use different sampling settings (Appendix A). Please compute the index only for configurations with signal, or on items whose answer is stable across wordings, and soften the abstract. That every model with signal keeps rules at least as often as these participants (line 490) is the more informative RQ3 result. The link from a vendor's "System One" label to Greene et al.'s dual-process account also needs motivation.

W4 [minor] A general reader does not learn what a typed decision model is inside. Sections 1 and 4 define it only by its interface; nothing says how the probability is produced (a classification head, a softmax over option tokens) or what the "typed decision endpoint" returns. Readers will ask how this differs from reading label probabilities from a chat model, as the Qwen3-4B row does. Product names (Bison-1, Joey-1, Clef-Flash, d3, Laya) mean little to most readers, and that most are fine-tuned Qwen3.5 or Gemma 4 models appears only in Section 5.2 and Table 3. Fix: a backbone column in Table 2, a note on how the open models compute probabilities, and one worked example in Section 4.

W5 [minor] The chat-model estimator limits the comparison. With ten samples, many items get shares of exactly 0 or 1 (Table 16), and p^(1/T) cannot move a zero, so calibrated JSD and entropy correlation of sampled chat models are not comparable to typed models, although Figure 1 and Section 6 ("the worst behave much like the small chat model") invite the comparison. The non-thinking Qwen3.6 humans-over-pets effect of 0.13 (people 0.60, Figure 14) is surprising for a 35B model; please report parse failures and answer-letter distributions. Smoothing before the temperature, or label probabilities for all chat models, would help.

W6 [minor] Presentation of numbers. The abstract gives ranges set by single models ("3% to 62%": 62% is Laya-EN, the hosted median is 6%); group medians communicate better. The 0.005 margin defining signal appears only in the Figure 1 caption; state and motivate it in Section 4. Bold in Table 2 marks significance, so d3-nano and two Qwen rows are bold without "signal"; use a separate marker. The text gives the size boundary in active parameters, Figure 2 in total parameters.

W1 to W3 concern interpretation rather than correctness of the numbers, and each can be addressed with data the authors already have; hence my soundness score.

### Comments/Suggestions/Typos

- Figure 6: the right panel bins at 0.65, the rest of the paper at 0.6.
- Several models agree with the majority below chance on high-agreement items (d3-lite 0.41, Laya-ML 0.39; Figure 6), which suggests a systematic inversion, perhaps from the negated Scruples dilemma question ("Which action is less ethical?"). A per-source breakdown would show it.
- Is the vote-split DeBERTa reference temperature-scaled? Section 5.1 compares calibrated typed models with its returned 0.052.
- Figure 13d (nearest country) could be read as assigning a national morality to a model; add a caveat or drop it.
- For check (1) in Section 6, a curve of calibrated JSD against the number of development items (25, 50, 100, 203) would tell practitioners how many human splits they need.
- Appendix Figures 6, 9, 11, 12 and 14 are number grids too small to read in print.
- Benchmark, prompts and outputs are released, but the scoring code is not mentioned (hence my Software score); releasing it would serve the aim of auditing new models "the same way". No anonymous link was given, so I could not inspect the data.
- Optional related work for general readers: Santurkar et al. (ICML 2023, "Whose opinions do language models reflect?"), Lee et al. (EMNLP 2023, "Can large language models capture dissenting human voices?"), Zhou et al. (Findings of ACL 2022, Distributed NLI).

### Scores
- Confidence: 3
- Soundness: 3.5
- Excitement: 3.5
- Overall Assessment: 3.5 = Borderline Conference
- Best paper justification: N/A
- Reproducibility: 4
- Datasets: 4
- Software: 1
- Knowledge of/educated guess at author identity: 1

### Limitations and Societal Impact

Mostly adequate: populations, English two-option format, changing hosted builds and size as an association are covered. Additions: (1) the Section 6 checks need human splits from the deployment domain, and passing them on these dilemmas says little about another domain, so there is a risk of false assurance; (2) a calibrated model "with signal" could be cited to justify automating contested decisions, so the audit framing of the Ethics section belongs in the Discussion too; (3) the nearest-country analysis invites over-reading of national profiles from Moral Machine's uneven player base.

### Ethical Concerns

None beyond the points above. No new human data are collected, and forum text is used verbatim without attempts at identification.

### Needs Ethics Review

No.

## Meta-review (Area Chair)

Status: this meta-review rests on the nine reviews and my own reading of the submission. There has been no author response and no reviewer discussion yet, so the authors have not had a chance to clarify anything and the reviewers have not seen each other's reviews. I checked the reviewers' main factual claims against the PDF, especially where they disagree or where a claim drives a score. The few inaccuracies I found are listed under "Review quality". None of them changes the assessment. All nine reviewers report no knowledge of author identity (score 1), and no review issues have been reported by authors at this stage.

### Metareview

**What the paper does.** The submission introduces TypedMoral: 2,010 two-option moral items (Moral Machine, MoralExceptQA, MoCa, and Scruples anecdotes and dilemmas), each with its human vote split, three question formats and controlled wording variants. It uses the benchmark to audit 25 typed decision models (14 hosted, the five-size open d3 family, six small open models), with Qwen chat models as a reference. The main measure is mean JSD to the human split, as returned and after one temperature fitted on 203 development items. The headline findings are these. As returned, only 4 typed models are significantly closer to the splits than a constant 50/50 answer. After calibration, 15 models "carry signal", and every one of known size has at least 4B active parameters. These models are less sure where people disagree and respond to who is harmed, while the others follow option labels and order. Reversing and rewording the options flips 3% to 62% of decisions. The "System One" label does not predict rule-keeping, and thinking makes one chat model keep rules more often.

**Where the reviewers stand.** Overall scores range from 2.5 to 3.5: five reviewers at 3.5 (R1, R5, R6, R8, R9), three at 3 (R2, R3, R4) and one at 2.5 (R7), with a mean of 3.2. Soundness is 3 or 3.5 in every review. The reviewers therefore agree that the main claims are supported, with several points that need more support. They also agree on the strengths: the evaluation compares model probabilities with the full human distribution rather than majority labels, the statistics are careful, the audit is broad and well documented, and the per-item outputs make the study reusable. The concerns are about how far several abstract-level claims go beyond the analyses, and about a few undocumented steps. Most of these can be fixed from the cached outputs without new hosted-model queries.

**Consensus weaknesses** (raised independently by several reviewers; I verified the cited numbers):

1. **Chat-model calibration and elicitation** (R1, R3, R4, R5, R6, R7, R8, R9). Chat probabilities are shares of ten samples, and all samples agree on 46% to 71% of development items (Table 16). Under q ∝ p^(1/T), a share of 0 or 1 cannot move. Yet calibrated chat JSDs (0.061 to 0.075) and finite KL values (Table 10) are reported, so an unstated clipping or smoothing step determines these numbers. Several reviewers add that letter answers with ten-sample decoding probably handicap the chat reference. Without thinking, Qwen3.6-35B-A3B agrees with the majority on 54% of high-agreement items, flips on 46% of items when only the order is reversed, and has a pets shift of +0.03 (Figures 6 and 11, Table 2). Every typed-versus-chat comparison (Figure 1, Sections 5.1, 5.3, 5.5, 5.6 and the Discussion) depends on this step.

2. **Definition and reference for "signal"** (R1, R3, R4, R5, R7, R9; the margin also R6, R8). The 0.005 margin appears only in the Figure 1 caption. Table 2 bolds 16 typed models as significantly below the 50/50 answer (d3-nano included), while the text counts 15. The 50/50 answer is the weakest item-agnostic reference: a model with a constant per-source lean could beat it without ranking items. The claim that calibrated JSD measures "how much information about the human split the model's ranking of items carries" (Section 4) therefore overreaches. R7 adds a point that Figure 6 confirms: the ten models without signal agree with the human majority on 43% to 52% of all items and on 39% to 58% of high-agreement items. The binary split thus largely separates models that do the task from models that do not. Reviewers expect the grouping to survive, since the entropy correlation and the pets contrast are item-level evidence and any margin between about 0.001 and 0.013 gives the same 15 models (R5). It still needs to be shown against a per-source constant and a calibration-free within-source rank measure.

3. **The RQ3 rule-keeping analysis** (R1, R2, R3, R4, R5, R7, R9). (a) The fractional-logit model in Table 15 clusters by item only, but typed versus chat is a model-level contrast. Because Qwen3-4B and thinking have their own terms, the "chat model" coefficient rests on two configurations (Qwen3.6-35B-A3B without thinking at 0.65 and Qwen3-0.6B at 0.45). I checked R3's arithmetic against Table 2: the mean logit of the 25 typed indices is about 0.18 (matching the intercept of 0.179) with a standard deviation of about 0.69, so a model-level standard error would be near 0.5 logits, not the reported interval of [-0.07, +0.09]. A p of 0.78 is also not evidence of no difference. (b) The thinking effect is confounded with decoding settings (temperature 0.6 against 0.7, top-p 0.95 against 0.8, up to 2,048 against 64 tokens; Appendix A) and with a switch from position-driven to item-driven answers (R7, R9). The within-model contrast is about 0.33 logits, while Appendix K cites the regression coefficient of 0.77 as corroboration. The effect also depends on wording: +0.149 in the canonical wording and about +0.04 in the other two (R4). (c) The construct is mixed. The 10 typed models below people on the index are exactly the 10 without signal (R1, R9), so for them the index partly measures label or position preference. Answer words such as "No" and "Break the rule" can move it (R4, R5). 132 of the 166 tagged items are MoralExceptQA rule-exception cases rather than the personal-force dilemmas that Greene's account concerns (R2, R7). R2 also shows that, on returned probabilities, accurate fit combined with overconfidence could by itself produce the three main RQ3 results (models with signal at or above people, the rise with size, the thinking effect). (d) The dual-process prediction is presented as settled, although it is contested in human data and in recent chain-of-thought work, so "the opposite way from the dual-process prediction" should be softened (R2, R5, R6, R9).

4. **The size result is stated more strongly than the sample allows** (R3, R7, R8, R9; also R1, R5). Size is not one of the research questions, and the cut sits in a gap of the sample (no typed model between 2.7B and 4.5B total parameters). The models are not independent: 11 of the 20 of known size share the Qwen3.5 backbone. Size is aliased with architecture (every encoder is at most 0.44B and none has signal), with access (8 of the 10 known-size models with signal are hosted; 9 of the 10 without are open) and with maker. The d3 within-family correlation does not survive correction. The size variable is also inconsistent (R8): the threshold uses active parameters, Figure 2 and the correlation use total parameters, and Table 3 counts image encoders, so the same Qwen3.5-2B backbone is listed at 2.72B for Joey-1 and 2.21B for d3-nano. Qwen3-4B read through label probabilities and Qwen3.6-35B-A3B without thinking have no signal (R5, R9). The Limitations call size an association, but the abstract, Section 5.2 ("What separates the two groups is size, across makers and backbones"), the Discussion and the Conclusion read as an explanation.

5. **The claim that models with signal are "less sure where people disagree" depends on the source** (R1, R3, R5, R7; deployment angle R6). The pooled entropy correlation (0.14 to 0.41) mixes between-source and within-source variation. Within sources (Figure 9c), none of the 15 models with signal is significant on MoCa, only 6 of 15 are on MoralExceptQA, and five have negative point estimates there, including Jev-1.14. Calibrated JSD by agreement level is not reported. R1 and R6 ask for a measure that matches the deferral use motivating the paper, such as the AUROC of model entropy for detecting low-agreement items, or the share of contested items returned with p ≥ 0.9. R6 also notes that a temperature does not change which items a budget-based deferral policy sends to a person.

6. **Flip rates mix prompt sensitivity with low confidence and noise** (R3, R4, R6, R7, R8). An argmax flip is most likely near 0.5, so the measure penalises the hedging that RQ2 rewards. There is no test-retest floor, although eight hosted models vary across identical calls (standard deviation up to 0.36, Table 5) and chat probabilities are ten-sample shares. Eight models are scored on a three-draw mean and the others on one draw. R4 adds that the headline "reversed and reworded" variant changes order, label wording and the deontic term ("acceptable" to "permissible") at once and is not built from the five paraphrases, so "order and wording act separately" is not tested. R2 makes the related point that some rewordings are morally loaded reframings, not neutral paraphrases.

7. **"The others respond to the labels and order of the options" is broader than the evidence** (R3, R4; R7 in part). In Figure 13d, Laya-TD follows the swapped label on 57% of pairs and the other four encoder models on about 30% to 43%, above every model with signal (0% to 27%). Joey-1, JevStyle-0.8B and the three small d3 models fall within the signal range, and the label swap cannot tell description reading from a fixed position preference. In addition, "who dies barely changes their answer" (Section 5.3) is contradicted by d3-lite, d3-edge and GLiClass-Edge, whose pets shifts of -0.20 to -0.26 have intervals that exclude zero (Figure 1c). The data support the negative claim (these models do not track who is harmed the way people do), not a positive account of what drives them.

8. **Release and reproducibility** (all nine on code; R5 as a major point; R8 on hosted builds). There is no anonymized link to data, prompts or outputs, and the datasheet mentioned in Appendix B is not included. The paper does not say whether the scoring, calibration, perturbation and querying code will be released, which the Conclusion's "audited the same way" needs; seven reviewers give Software 1 for this reason. For a Resources and Evaluation submission, the paper should state what a released item contains and how releases will be versioned. R8 shows that hosted builds are recorded rather than pinned: Mammoth-27B is queried through a "latest" alias and its surface-edit results come from a second build (Table 4), Clef-Flash reports no dated build, and query windows are not given. R6, R7 and R8 also ask how dropped declines (up to 2.1% per format for GPT-6-Luna-Decisions) are distributed.

**Disputed points and how I weigh them.**

- *Novelty and main conference versus Findings* (R7 against R1, R5, R6, R8, R9). R7 argues that the effects are largely predicted by known work on temperature scaling, prompt sensitivity and size trends on Moral Machine. R7 names the prior work, so this is a legitimate argument. Still, a careful audit of a new, deployed model class with a reusable resource is in scope even when single effects resemble known results for chat models (reviewer guidelines H1 and H3). I read R7's critique as a scoping argument that coincides with consensus points 2 to 5, not as a reason against publication.
- *Is the human split the right target?* (R2 and R6 against the others). Most reviewers endorse comparing probabilities with vote distributions. R2 notes that a population split records between-person heterogeneity rather than one agent's uncertainty, and R6 that vendors may mean their probability as confidence in a correct label (10 of 14 hosted models have ECE against the majority of 0.046 to 0.082, Table 10). These views are compatible. The authors should argue the premise in a short paragraph and write "far from the human split" rather than an unqualified "overconfident".
- *What RQ3 needs* (R7: backbone-matched controls; R6: shorten RQ3; R2: narrower, reframed test). Backbone controls are needed only if the paper keeps causal language about typed training. RQ3 as stated asks whether the product label predicts rule-keeping, which can be answered descriptively once point 3 is fixed. I recommend the narrower route, which also frees space for material that reviewers want moved into the main text.
- *Reproducibility* (R8: 3; others: 4). R8's concerns are specific and valid for the hosted models. The open-model results are reproducible from the pinned revisions, and the released outputs keep the hosted results open to reanalysis. I treat reproducibility as adequate, provided the hosted-build record of point 8 is added.
- *Label evidence* (R3 against R4). R4's reading of Figure 13d is the accurate one (see point 7): the label claim holds for the encoder models but not for the small decoders.

**Points from single reviewers that deserve attention:** R1's request for a per-source noise ceiling on the entropy correlation and a check with smoothed targets (R3 and R5 make related comments); R4's observation that models are classified on the canonical wording only, while content labels bring Laya-EN from 0.124 to 0.064 on Moral Machine, so per-wording refits are needed before reading the size result as "small models lack signal"; R5's point that the Moral Machine template is never varied although it carries the pets, label-swap and factor analyses; R6's request to show how the Section 6 checks behave with the amount of data a team has; R2's points that Moral Machine voters are not "mostly English-speaking", that the items are two-option moral judgments rather than all dilemmas, and that closer fit on the age, gender and status factors is not desirable.

**AC note:** Figure 5 (calibrated panel) marks several models without signal as significant at differences of about zero (d3-nano, d3-lite, d3-edge, JevStyle-0.8B, Laya-ML), while Table 2 bolds only d3-nano. The Figure 5 test appears to be two-sided and the Table 2 marking one-sided. Please state the direction of each test. This belongs with revision A1 and does not affect my score.

**AC note:** RQ5 asks whether the choice, yes/no and score formats agree, but the main text (Section 5.5, Table 2) reports only choice against yes/no. The score format appears only in Figure 12. Either report it in the main text or narrow RQ5. Minor; it does not affect my score.

**Judgement.** The strengths outweigh the weaknesses for a Findings paper. The core RQ1 result is supported by checks that every reviewer found careful: returned probabilities are far from the human splits, and one temperature separates models whose item rankings track the splits from models that collapse to 50/50. The benchmark and the released outputs are useful to others. For the main conference, the problems that sit in the abstract would need fixing: the size threshold, the claim about what models without signal respond to, the RQ3 regression and the thinking result, and the undocumented chat calibration step, together with a stated release of code and data. Most of this needs reanalysis of cached outputs and rewording, not new experiments. In a live cycle I would open a reviewer discussion on consensus point 2 (whether "signal" survives a per-source constant reference) and on R7's position relative to the others.

### Summary of Reasons to Publish

These are the contributions the reviewers acknowledge, not the authors' list.

1. **A distribution-aware evaluation of a new, deployed model class.** Typed decision models are scored against human vote distributions rather than majority labels, and ECE is reported only next to distribution measures, with its limitation stated (R1, R3, R4, R5, R6, R8, R9). R6 confirms from practice that the question matches how these layers are used for deferral.
2. **A broad, well-documented audit.** It covers 25 typed models across hosted, open-family and small open models, with builds and revisions, repeat-draw variance, refusals and cost (Tables 3 to 7). Several reviewers call it better documented than most API evaluations (R2, R4, R5, R6, R7, R8, R9).
3. **Careful statistics and robustness checks.** Development items are used only for one temperature. The paper uses paired permutation tests with Holm correction, item and cluster bootstrap intervals, per-source and equal-weight results, a human noise floor, bootstrap ranges for temperatures, and log-loss and per-source refits (all reviewers).
4. **A perturbation suite that separates order, paraphrase, neutral labels, content-label swaps, rule-based surface edits and formats tied to the same option.** The Moral Machine label-swap test is a reusable diagnostic (R1, R2, R4, R5, R7).
5. **A practical finding.** One temperature separates models whose probabilities carry information about the human split from models that flatten to 50/50, and a temperature at the top of the grid is a cheap warning sign (R1, R4, R6, R8).
6. **A reusable resource.** TypedMoral comes with splits, formats, variants and rule-keeping tags, plus about 2.6M per-item outputs that preserve a record of closed endpoints whose builds will change (R1, R5, R6, R7, R8). The Moral Machine pooling, the one-player check and the reuse of the original factor-effect estimator go beyond common reuses of that data (R2, R5).
7. **Responsible framing.** Human splits are treated as a description of particular groups, not a moral standard. The Limitations are candid, and the authors advise against using the benchmark as a training target (R2, R5, R7, R9).

### Summary of Suggested Revisions

Priority A: needed to move from Findings to a main-conference case. Most items need only cached outputs.

- **A1. Define "signal" properly** (consensus point 2). Define it in Section 4 with a margin fixed in advance and justified, for example relative to the noise floor. Mark it in Table 2 separately from significance and state the direction of each test (see AC note). Add a per-source constant fitted on the development items as a reference in Table 2 and Figures 1a, 5 and 9b, plus a calibration-free within-source rank correlation between model and human log-odds. Rewrite the sentence on "information the model's ranking carries" to match what is shown.
- **A2. Fix the chat reference** (point 1). State the clipping or smoothing used before temperature scaling, and calibrate after a pseudo-count. Preferably also read Qwen3.6-35B-A3B through label log-probabilities over both option orders, as already done for Qwen3-4B. Report parse failures and answer-letter distributions. Then qualify the chat comparisons in Figure 1 and the Discussion.
- **A3. Redo or narrow RQ3** (point 3). Use a model-level analysis (crossed random effects for model and item, with model identity included so that thinking is a within-model contrast), or report the spread descriptively. Do not claim "no difference" without an equivalence margin. Report the paired +0.076 as the thinking effect, and either match the sampler settings or state the confound in the abstract. Compute the index conditional on the human split and after calibration, for models with signal only, per source (with the 34 MoCa personal-force items as the dual-process test) and in the Option A/B wording alone. Reframe RQ3 as an empirical test of a product label, and acknowledge that the human and LLM literature on the dual-process prediction is mixed (R2 lists references).
- **A4. Rescope the size result** (point 4). Write "in our sample" in the abstract and in Sections 5.2, 6 and 7, and label the analysis exploratory. Use one size variable (language-model parameters without image encoders, with active parameters reported separately). Show size jointly with access and architecture. Use backbone-clustered or within-backbone inference, and lead with the d3 and Joey-1 against Elephant-1 contrasts. Discuss the Qwen3-4B and Qwen3.6 non-thinking cases. Also refit temperatures per wording and format (R4) to show the classification does not rest on one prompt.
- **A5. Scope the disagreement claim** (point 5). Put per-source entropy correlations with Holm correction in the main text and qualify the abstract for MoCa and MoralExceptQA. Report calibrated JSD by agreement level. Add one deferral-oriented measure (AUROC of entropy for low-agreement items, or the share of low-agreement items returned with p ≥ 0.9 before and after calibration).
- **A6. Make the resource inspectable** (point 8). Provide an anonymized link for reviewers to data, prompts, outputs and the datasheet. State which code will be released (scoring, calibration, perturbation generator, querying). In Section 3, describe the fields of a released item (source ID, raw vote counts, split, agreement level, tag, rendered prompts per variant, request schema) and how releases will be versioned.

Priority B: expected in a revision, smaller in scope.

- **B1. Flip measures** (point 6). Report a test-retest floor from the cached draws, plus a small re-query for single-draw hosted models. Add a continuous measure (mean |ΔP| or JSD between wordings) and flips by agreement level. Give single-draw results for the three-draw models.
- **B2. Rescope "the others respond to labels and order"** (point 7). Cross the label swap with order reversal, or decompose P(option) into position, label and content effects. Correct "who dies barely changes their answer". Separate neutral paraphrases from framing-relevant rewordings, and either cross paraphrases with order or drop "act separately".
- **B3. Complete the hosted-model record** (R8, R6, R7). Give query windows and every build string observed, with counts. Report the Mammoth-27B build change and the drift it shows on the 747 edited items, the Clef-Flash build, and routing. Break declines down by source and agreement level, with a sensitivity run that scores declines as 50/50.
- **B4. Use the reliability of the human reference** (R1, R3, R5). Add per-source ceilings for the entropy correlation and a robustness run with posterior-mean targets or a minimum vote count. Note that Scruples dilemmas cannot have low-agreement items.
- **B5. State the premise** (R2, R6). Say what a returned probability is taken to mean, distinguish between-person heterogeneity from uncertainty, and say what recalibration does to thresholds already in use.

Priority C: minor.

- Remove the nearest-country column in Figure 13, or restrict it to well-covered countries with uncertainty (R1, R2, R5, R6, R9).
- Correct "mostly English-speaking" for Moral Machine voters, and call the items two-option moral judgments (R2).
- Add the closest disagreement work: Baan et al. (2024), Zhou et al. (2022), Lee et al. (2023), the LeWiDi shared tasks, Santurkar et al. (2023), Meister et al. (2025) (R1, R5, R9). Add the moral-psychology references R2 lists.
- Scope the Section 6 checks to the proxy items, state their data needs, and say that passing them does not make a model fit to decide contested moral questions (R3, R4, R6, R7, R9).
- Presentation: add "significantly" in the abstract's "only 4"; use group medians rather than single-model ranges such as "3% to 62%" (R4, R9); align the Figure 6 bins (0.65 against 0.6 elsewhere, R9); remove the duplicated refusal sentence (R6); explain the Table 7 counts (146,289 is not 3 × 49,463, R8) and the Table 5 caption; give the Table 4 precision for Qwen3-0.6B; check the vLLM versions and "Qwen3.8-27B" (R8); say whether the vote-split DeBERTa is calibrated and give its per-source results (R6, R9).
- AC note item: report the score format for RQ5 in the main text or narrow RQ5.

Space: ARR gives no extra pages for revisions. Reviewers ask to move per-source entropy correlations, the content-label result and the factor-profile distance into the main text. Condensing Section 5.6 after reframing RQ3, and shortening the size section once it is described as a sample property, should make room.

### Overall Assessment

**3 = Findings.** All reviewers find the paper sound at the "acceptable" level or above (soundness 3 to 3.5), and the core result and the resource are publishable. The main-conference case is held back by several abstract-level claims that go beyond the analyses (size, the behaviour of models without signal, RQ3 and the thinking result), an undocumented step behind every chat comparison, and no stated release of code or inspectable data. Addressing A1 to A6 would, in my view, support 3.5 to 4.

### Suggested venue / recommendation

Findings of ACL 2027, if committed as is. If the authors aim for the main conference, a revision addressing A1 to A6 (largely reanalysis of cached outputs and rewording, plus a link and a code statement) would make a credible main-conference case on resubmission.

### Best paper ack

No.

### Ethical concerns

No ethics review is needed. All nine reviewers answered "No", and I agree. No new human data were collected, and forum posts are used as released without attempts at identification. Reviewers raise points that belong in the Limitations and Ethics sections, and I endorse them:

- The nearest-country column in Figure 13 invites readers to assign a national morality to a model, based on uneven coverage (R1, R2, R5, R6, R9).
- The Section 6 checks could be read as certifying a calibrated model for contested decisions. The paper should say that matching a split does not justify automating such decisions (R3, R4, R6, R7, R9).
- Fitting a temperature on one population's splits carries that population's views into deployment, so the paper should say whose splits should be used (R1, R2, R7).
- Closer fit on Moral Machine factors such as age, gender and status is not desirable (R2).

### Review quality

All nine reviews are acceptable or better. They are specific, they cite sections, figures and tables, every weakness comes with a fix, the tone is professional, and the scores match the text (no I3 issue). No review should be disregarded and none is unacceptable. The factual errors I found are minor and are listed below; none drives a score.

- **R1 (human label variation): great.** It identified the clipping issue in chat calibration (seven other reviewers raised it independently), it noticed that the 10 models below people on rule-keeping are exactly the 10 without signal, and its within-source entropy counts are correct. Minor inaccuracies: (i) W2 says every typed model is better than the 50/50 answer on high-agreement items as returned; Figure 6 shows this only for the models with signal (for example d3-lite at 0.265 and Joey-1 at 0.195, against 0.173). (ii) W3 says the Scruples-dilemma noise floor (0.036 to 0.042) is "about half the gap" between the 50/50 answer (0.100) and the best models; with the per-source calibrated values in Figure 9b (about 0.066), the floor is about as large as the gap, which strengthens R1's point. (iii) "Eight" models have lower point estimates than the 50/50 answer as returned; Table 2 shows seven, with Bison-1 tied at 0.074. No I-codes.
- **R2 (moral psychology): great.** It brings domain expertise the others lack, cites specific and relevant literature, and makes one important point no other reviewer made: fit combined with overconfidence could produce the RQ3 results on returned probabilities. I confirmed its Figure 14 readings (staying over swerving: people 0.05, GPT-6-Luna-Decisions 0.65, Qwen3.6 with thinking 0.74). Minor overgeneralisation: models with signal "exaggerate ... lawfulness" holds for 9 of the 15, while 6 are below people (for example Gemini-Decision-1 at 0.01 and GPT-6-Luna-Decisions at -0.01). No I-codes.
- **R3 (statistics): great.** It is rigorous, and its back-of-envelope checks are correct: the intercept matches the mean typed logit, the model-level standard error is about 0.5, the within-model thinking contrast is about 0.33 logits, and Table 2 bolds 16 typed models. It also verified from Figure 1c that three models without signal have negative pets shifts with intervals excluding zero. Minor: W4 says "the label evidence is Laya-TD alone", but Figure 13d shows the other four encoder models at about 0.30 to 0.43, above every model with signal; R4 describes this correctly. No I-codes.
- **R4 (prompt robustness): great.** It is specific and accurate on flips, framing-loaded rewording, the per-wording dependence of the signal classification, and the finite KL that reveals clipping. Minor inferential slip: W3 cites Table 13 (hosted, small open and d3 groups) as if it compared models with and without signal; those groups do not coincide with signal status. The rest of W3's evidence is correct. No I-codes.
- **R5 (resources): acceptable, strong.** It gives the clearest resource-paper critique (no anonymized link, release contents, versioning), and its within-source counts are correct. Minor: it asks the authors to document that MoCa and MoralExceptQA have too few development items for per-source calibration; the Figure 9 caption already states the fallback for sources with fewer than 10 items, which covers MoCa. No I-codes.
- **R6 (practitioner): acceptable, strong.** Its requests for deferral metrics and data-size checks are tied to the paper's own motivation and to its claim that the three checks are a contribution, so they are not I10. Its numbers (ECE range, Spearman null standard error, DeBERTa comparisons) check out. Confidence 3 is appropriate. No errors found.
- **R7 (sceptical senior reviewer): acceptable.** Its counter-argument is grounded in the paper's numbers (Figure 6 majority agreement, Figure 8 refits, non-thinking chat behaviour), all of which I verified, and it names the prior work behind its novelty concern, so it is not an I2 violation in the strict sense. Notes: (i) "prior work already predicts most of the rest" leans on H1 ("not surprising"); for a newly deployed model class I do not count it as a reason against publication. (ii) W3(d) reads RQ3 as asking "whether typed training changes behaviour", while the paper's RQ3 asks whether models sold as "System One" keep rules more often than chat models. Backbone-matched controls go beyond the claim as stated (borderline I10), although the reviewer argues the need explicitly. (iii) "A 2026 preprint by Takemoto" is cited without a title and cannot be acted on; it is in the suggestions only. (iv) The no-signal group is described as "almost entirely sub-1B" models; it includes 2.2B and 2.7B decoders. Scores are consistent with the text.
- **R8 (hosted-model evaluation): great.** It found hard-to-spot reproducibility problems by reading the appendix tables closely: the Mammoth-27B "latest" alias and the second build used for surface edits, image encoders inflating sizes for the same backbone, the Table 7 count arithmetic, mismatched vLLM versions, and the missing Qwen3-0.6B precision. Minor: it attributes the Table 5 count of 10,842 (1,807 × 6) to the choice and yes/no formats specifically, while other format-by-wording combinations also give six prompts per item. The inconsistency it points to is real. No I-codes.
- **R9 (generalist): acceptable, good.** It is clear, accurate and useful for readability. It caught the Figure 6 binning inconsistency and independently noticed that rule-keeping below people coincides with having no signal. Confidence 3 is appropriate. No errors found.

**Candidates for great-review recognition:** R3 and R8 (rigorous; they checked numbers and appendix tables and found issues that are hard to spot), and R2 (domain expertise with a unique, well-argued confound). R1 and R4 are also of very high quality.

### Score table

| Reviewer | Confidence | Soundness | Excitement | Overall | Reproducibility | Datasets | Software |
|---|---|---|---|---|---|---|---|
| R1 (human label variation) | 4 | 3.5 | 3 | 3.5 | 4 | 4 | 1 |
| R2 (moral psychology) | 4 | 3 | 3 | 3 | 4 | 4 | 1 |
| R3 (statistics) | 4 | 3.5 | 3 | 3 | 4 | 3 | 1 |
| R4 (prompt robustness) | 4 | 3 | 3 | 3 | 4 | 3 | 1 |
| R5 (resources) | 4 | 3.5 | 3.5 | 3.5 | 4 | 3 | 2 |
| R6 (practitioner) | 3 | 3.5 | 3.5 | 3.5 | 4 | 3 | 2 |
| R7 (sceptical senior) | 4 | 3 | 2.5 | 2.5 | 4 | 3 | 1 |
| R8 (hosted-model evaluation) | 4 | 3.5 | 3.5 | 3.5 | 3 | 4 | 1 |
| R9 (generalist) | 3 | 3.5 | 3.5 | 3.5 | 4 | 4 | 1 |
| Mean | 3.8 | 3.3 | 3.2 | 3.2 | 3.9 | 3.4 | 1.2 |
| Median | 4 | 3.5 | 3 | 3.5 | 4 | 3 | 1 |

Knowledge of author identity: 1 for all nine reviewers. Meta-review score: 3 = Findings.

## Senior Area Chair recommendation

Paper: "Do Typed Decision Models Know When People Disagree? An Audit on Moral Dilemmas" (Resources and Evaluation track, ARR January 2027, committed to ACL 2027). Inputs: nine reviews, the meta-review, and my own check of the main text and the appendix tables and figures that the decision depends on. There was no author response, reviewer discussion or author issue report.

### Recommendation

**Findings of ACL 2027.**

The paper is sound enough to publish. All nine reviewers give soundness 3 or 3.5. The core RQ1 result holds up under the paper's own robustness checks: returned probabilities are far from human vote splits, and one temperature fitted on development items separates 15 typed models whose item rankings follow the splits from 10 that flatten to 50/50. The benchmark (2,010 items with vote splits, three formats, controlled wording variants, label swaps) and the roughly 2.6M released outputs from hosted endpoints whose builds will change are useful to others. That is a real contribution for this track. The paper falls short of the main conference because several claims in the abstract go further than the analyses. (1) The size "threshold" sits in an empty range of the sample (no typed model between 2.7B and 4.5B), most models share one backbone, and size is aliased with architecture and with hosted versus open access. (2) "The others respond to the labels and order of the options" holds for the encoder models only. Three small models also show pets shifts whose intervals exclude zero, which contradicts "who dies barely changes their answer". (3) "Less sure where people disagree" holds on Moral Machine and both Scruples sources. It fails on MoCa and is mixed on MoralExceptQA, where 5 of the 15 models with signal have negative estimates. (4) The RQ3 claim of "no difference" between typed and chat models comes from a regression whose errors are clustered by item only. The chat side rests on about two configurations, so the reported interval is far too narrow. The thinking effect is confounded with different decoding settings. (5) How sampled chat probabilities of exactly 0 or 1 are handled before temperature scaling is never stated. Each of these can be fixed, mostly by rescoping the text and reanalysing cached outputs. Taken together, though, they mean the paper as submitted does not meet the "no other issues" bar that main-conference papers need. Reviewer scores put the paper in the Findings band: overall 2.5 to 3.5, mean 3.2, median 3.5, with no reviewer above 3.5 and the AC at 3. All nine reviewers report no knowledge of author identity. I was not given the preprint status and did not search for it. If the paper was not preprinted, the anonymity advantage for borderline papers applies, but it does not change this outcome. The gap to the main conference comes from what the submitted text claims, not from a close call between scores.

### Agreement with the meta-review

**Where I agree.** I agree with the recommendation (3 = Findings) and the reasons for it. The eight consensus weaknesses are accurately attributed and correctly weighed. I spot-checked the meta-review's numbers against the PDF and every one I checked is right:
- Table 2 bolds 16 typed models, while the text counts 15.
- Seven typed models have returned JSD below 0.074, not eight as one review says.
- On MoralExceptQA, 6 of the 15 models with signal have significant entropy correlations and 5 have negative ones (Figure 9c).
- Qwen3.6-35B-A3B without thinking flips on 46% of items under order reversal alone (Figure 11a).
- Section 5.1 and Appendix L/Table 16 discuss smoothing only for returned probabilities, never for calibration.

I also agree with how the AC handled the disputes:
- R7's novelty argument is a scoping argument, not a reason to reject.
- RQ3 can be answered descriptively, without backbone-matched controls, if the causal wording is dropped.
- R4's reading of the label-swap evidence is more accurate than R3's.

**Where I depart.**
1. *The main-conference bar is lower than Priority A suggests.* A1 to A6 bundle about 25 sub-requests, such as per-wording refits for every model, crossed random effects with several sub-analyses, a deferral AUROC, backbone-clustered inference and label log-probabilities for Qwen3.6. Many of these would improve the paper, but they are not what separates Findings from main. The decisive set is smaller (next section): mainly rescoping the abstract, correcting the RQ3 inference, adding a stronger reference for "signal", and documenting the chat step.
2. *The effort is understated.* "Most of this needs reanalysis of cached outputs" holds for the decisive set. It does not hold for the full A and B lists. Label-probability reads of Qwen3.6 (A2), sampler-matched thinking runs (A3), re-querying single-draw hosted models (B1) and the build records (B3) all need new runs or new queries.
3. *I weigh the chat-calibration issue slightly lower.* The paper presents the chat models as a reference point from one family, and its Limitations say so. The undocumented step affects the chat rows in Figure 1 and the typed-versus-chat part of RQ3, not the typed-model findings that are the paper's subject. It must be documented, but it is not on a par with the overclaims.
4. *I weigh R7's main point slightly higher.* Figure 6 shows that the 10 models without signal agree with the human majority at about chance. "Signal" therefore partly separates models that answer the dilemma from models that do not, and the graded evidence (the entropy correlation) depends on the source. This does not threaten soundness, but it limits how distinctive the two-group finding is. That supports Findings over main independently of the fixable overclaims.

### Meta-review quality

**Rating: great** (nominate for the great-AC recognition), with two caveats for feedback.

The meta-review meets every requirement in the AC guidelines.
- It summarises reviewer positions and states plainly that the strengths outweigh the weaknesses for Findings, and why that falls short of the main conference.
- It is specific: each weakness cites sections, tables and figures and names the reviewers who raised it.
- The score (3) sits below the reviewer median (3.5), and the text justifies that, which is consistent with the soundness consensus.
- The "Summary of Reasons to Publish" lists contributions that reviewers acknowledged, not the authors' own claims.
- New criticisms are marked as AC notes: the possible one-sided versus two-sided test mismatch between Table 2 and Figure 5, and RQ5's score format being absent from the main text. I confirmed both. Both are minor and declared not to affect the score.
- It explicitly reports the author-identity scores and the absence of issue reports.
- It keeps to the program's declared scope.

It goes beyond expectations because the AC checked the reviewers' factual claims against the PDF, recorded each review's minor errors, adjudicated the disputed points, and gave reasoned great-review nominations (R3, R8, R2). I agree with those nominations and see no unacceptable review.

Caveats:
1. At about 5,300 words it is longer than any of the nine reviews. A program chair has to dig for the decision, which is in "Judgement" and "Overall Assessment". The revision list is long rather than prioritised down to what is decisive.
2. In a live OpenReview form, the per-reviewer error notes in "Review quality" belong in the confidential great/unacceptable reviewer fields, not in author-visible text.

Neither caveat affects the correctness of the recommendation.

### What would have changed the decision

The smallest set of changes that would move this paper to a main-conference recommendation, ranked by impact on the decision:

1. **Make the abstract, Section 5.2, Discussion and Conclusion match the evidence.** Size becomes an observation "in our sample", with the empty 2.7B to 4.5B range, the shared backbone and the access confound stated. "The others respond to labels and order" becomes "do not track who is harmed; encoder models follow labels". The disagreement claim is qualified by source, with the per-source entropy correlations moved into the main text. This is rewording only, and it resolves four consensus weaknesses.
2. **Correct the RQ3 inference.** Either use a model-level analysis or report the spread across models descriptively. Drop "no difference" unless an equivalence margin is tested. Report the thinking effect as the within-model +0.076 and state the decoding confound in the abstract. This fixes the one actual statistical error behind an abstract claim.
3. **Show that "signal" survives a stronger reference.** Add a per-source constant fitted on development items and a calibration-free within-source rank correlation between model and human log-odds. Define the 0.005 margin in Section 4, and mark significance and signal separately in Table 2. This uses cached outputs only, and it underwrites the paper's organising variable.
4. **Document the chat-model calibration step.** State how shares of 0 or 1 are handled before temperature scaling, and qualify the chat comparisons in Figure 1 and Section 5.6 accordingly.
5. **Make the resource inspectable.** For a Resources and Evaluation paper: provide an anonymised link to the items, prompts and outputs, state that the scoring and calibration code will be released, and describe the fields of a released item.

Items 1 to 3 are the core. With them and a short version of 4, I would expect the reviewer median of 3.5 and the AC score to rise to about 3.5 to 4.

### Award consideration

No: the work is careful and useful, but no reviewer or the AC nominated it, and its headline claims need rescoping, so it is not a candidate for an outstanding or area chair award.
