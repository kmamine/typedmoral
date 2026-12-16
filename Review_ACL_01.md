# TypedMoral — Nine Independent Mock ARR Reviews

Nov 12, 2026 · @Amine

## How to read these

Nine mock reviews of the TypedMoral submission, each written from a different reviewer profile, in the ARR review form, scored on the ARR scales. Each was drafted without reference to the others, so overlaps are signals, not copy. They come from one model, though, so they are less independent than nine real people; treat the spread as a stress test, not a forecast.

Scales: Soundness and Excitement 1–5; Overall 1–5 in half points (4 = Conference, 3.5 = Borderline Conference, 3 = Findings, 2.5 = Borderline Findings, 2 = Resubmit next cycle); Confidence and Reproducibility 1–5.

| Reviewer | Profile | Soundness | Excitement | Overall | Confidence | Reproducibility |
| --- | --- | --- | --- | --- | --- | --- |
| R1 | Human label variation, calibration under disagreement | 4 | 3.5 | 3.5 | 4 | 4 |
| R2 | Moral psychology, cognitive science | 3 | 3 | 3 | 3 | 4 |
| R3 | Prompt sensitivity, robustness | 3.5 | 3 | 3 | 4 | 4 |
| R4 | Statistics, evaluation methodology | 3 | 2.5 | 2.5 | 4 | 4 |
| R5 | Industry guardrails and moderation | 3.5 | 4 | 3.5 | 3 | 3 |
| R6 | Skeptic on significance and scope | 2.5 | 2 | 2 | 4 | 3 |
| R7 | Resources and benchmarks | 3.5 | 3 | 3 | 4 | 4 |
| R8 | Contamination, closed-model evaluation | 3 | 3 | 3 | 3 | 2.5 |
| R9 | Enthusiastic generalist | 4 | 4 | 4 | 3 | 4 |

Median overall is 3 (Findings), with a range of 2 to 4.

## Reviewer 1 — human label variation specialist

**Paper summary.** The paper compares seven typed decision models, a label-probability baseline and two generative models against full human vote distributions on 2,010 two-option moral items drawn from Moral Machine, MoralExceptQA, MoCa and Scruples. As returned, no model beats a constant 50/50 answer on JSD. After dev-fitted temperature scaling, only the hosted Mammoth-27B carries clear signal (JSD 0.044). Further analyses cover entropy alignment, a Moral Machine victim contrast, order and wording sensitivity, format consistency, and a rule-following index.

**Summary of strengths.**

- It evaluates against distributions, not majority labels, and follows Baan et al. (2022) correctly. ECE is shown only beside distributional measures, with the right caveat.
- The reference answers are well chosen: uniform, dev source prior, a noise floor, and a positive control trained on held-out vote splits. Many disagreement papers skip these.
- Temperature scaling fitted on dev only is the right way to separate signal from overconfidence. The finding that five configurations hit T = 100 is a clean, memorable result.
- The entropy correlation (Mammoth ρ = 0.40, others near zero) speaks directly to whether a confidence threshold can identify contested items.

**Summary of weaknesses.**

1. Single-temperature scaling cannot remove an additive bias. Several open models show strong label priors (for example, near-constant swerve on Moral Machine). A model with real but shifted signal would still be flattened to T = 100. The conclusion that the open models have little signal to reveal therefore needs a bias-aware recalibration (Platt scaling with a bias term, or per-source bias) or a rank-based discrimination measure.
2. RankCS is binary per item. A within-source Spearman correlation between P(option) and the human share would show how much ordinal information each model carries, independent of calibration.
3. The positive control is weak outside Moral Machine (Table 12). That limits its value as an upper reference for MoralExceptQA, MoCa and Scruples, and the main text says it "can do better" without that qualification.
4. The noise floor is a plug-in estimate. The Bayesian floor in Table 14 is the better choice for Scruples, where votes are few; it should be the headline ratio.

**Comments, suggestions and typos.**

- Report calibrated JSD as a column in Table 1. It is the most important number in the paper and is currently in the appendix.
- Consider Sorensen et al. (2024) pluralistic evaluation framings beyond a citation: a distributional target is one of several pluralism notions.
- Appendix J and the Table 21 caption describe the pooled correlation as null with no source pattern. That contradicts Section 5.2.
- Figure 8 caption says "five of nine models"; Table 10 shows eleven configurations.

**Confidence:** 4. **Soundness:** 4. **Excitement:** 3.5. **Overall:** 3.5. **Reproducibility:** 4. **Ethical concerns:** none beyond those discussed. **Author identity:** I do not know or suspect the authors.

## Reviewer 2 — moral psychology reviewer

**Paper summary.** The authors ask whether probabilities from single-pass "System One" classifiers reflect how people divide on moral dilemmas. They assemble four public moral-judgment datasets with vote splits, score eleven model configurations against them, and test whether the vendors' System One label predicts a deontological lean, as a dual-process account would suggest.

**Summary of strengths.**

- The question matters: these models are deployed as moderation gates, and the paper is careful not to argue that classifiers should settle moral questions.
- The Moral Machine pets-versus-humans contrast (Figure 1) is an elegant, interpretable test. It shows that most open models ignore who is at risk.
- The ethics statement is thoughtful, particularly the warning against using the benchmark as an optimisation target toward majority opinion.

**Summary of weaknesses.**

1. **RQ3 tests a hypothesis the paper itself disowns.** Section 1 says System One and System Two are used "for the interface only, not as claims about cognition." Section 5.7 then derives H3a and H3b from Greene et al. (2001), which is a claim about cognition. Rejecting H3a therefore shows only that a marketing label does not map onto a contested psychological theory. That is close to a strawman and should be reframed or dropped from the abstract.
2. **Construct validity of the Deontology Index.** Keeping a stated rule is not deontology. MoralExceptQA cases are designed so that breaking the rule is sometimes what most people endorse; Jin et al. (2022) frame them as contractualist reasoning about exceptions, not a deontology–utilitarianism axis. The paper acknowledges the simplification, but still uses "deontological" in tables and the fractional-logit model.
3. **The MoCa tags come from one author** applying a rule over personal force and causal role. No second coder and no agreement statistic are reported. With only 34 MoCa items, this matters less numerically, but it should be stated in the main text, not only the appendix.
4. **Population.** The human reference is MTurk, Reddit and Moral Machine players, all heavily Western and online. The limitations section says this, but terms like "how people divide" in the abstract and conclusion overgeneralise. Awad et al. found strong cross-cultural variation; using the pooled or USA profile as "people" deserves one sentence in the main text.

**Comments, suggestions and typos.**

- Table 32 (nearest country profiles) is interesting but uses a different estimator than the main profile distance; consider cutting it or explaining more clearly what it adds.
- The Moral Machine items are rendered from a template in English prose rather than the original pictorial interface. Discuss whether text framing changes the human splits you compare against.
- Kahneman (2011) is cited for System One; Evans and Stanovich (2013) argue the two-system framing is contested. A sentence acknowledging that would strengthen the disclaimer.

**Confidence:** 3 (I am less expert on the modelling side). **Soundness:** 3. **Excitement:** 3. **Overall:** 3. **Reproducibility:** 4. **Ethical concerns:** none. **Author identity:** I do not know the authors.

## Reviewer 3 — prompt sensitivity specialist

**Paper summary.** An audit of typed decision models on moral dilemmas with human vote splits. Beyond fit to human distributions, a large part of the paper measures how often decisions flip under option reordering, label rewording, neutral labels, five paraphrases and label swaps, and how consistent answers are across choice, yes/no and score formats.

**Summary of strengths.**

- Separating order from wording (V3 order-only, P1–P5 paraphrases-only, V1 both) is exactly what prior sensitivity papers often fail to do. Figure 10 makes the decomposition clear.
- The L1/L2 label-swap ablation on Moral Machine (Table 17) cleanly measures whether a model follows label text or option descriptions.
- The rank-based format agreement (Table 30) is a good fix for base-rate confounds in threshold agreement, and the swerving example motivates it well.
- Order bias is computed by averaging over two opposite orders, which isolates position effects properly.

**Summary of weaknesses.**

1. **Coverage of the two strongest models is incomplete.** Qwen3.6-35B ran neither V3 nor P1–P5, and its thinking variant ran only F1. Yet the most interesting RQ4 result is that thinking removes most of the position bias (−0.162 to −0.026). Without V3 for this model, position and wording cannot be separated for the configuration that drives the conclusion that stability is not a property of the typed interface.
2. **Sampled System Two decisions.** Flip rates for System Two are computed on argmax over 10 samples, with ties excluded (191 ties for Qwen3-0.6B and 245 for Qwen3.6-35B on V1). Excluding up to 14% of items differentially across models biases the flip-rate comparison. Report flip rates with ties counted as half-flips, or use more samples.
3. **Only one template per format for the main results.** Mammoth-27B's headline JSD is shown to be stable across paraphrases (Table 16), but the format-consistency and RQ3 results use one template each. The claim that formats are "only weakly related" may partly reflect template choice for F2 and F3.
4. **Flips and JSD interact.** Many items sit near 0.5, so a flip can be a tiny probability change (Table 27 notes this). A probability-shift measure such as mean absolute change in P(option) should accompany flip rates in the main text.

**Comments, suggestions and typos.**

- Section 5.5 calls V2 "Option A/B" but F2 and F3 V2 are identical to V0 by design; make this explicit in Figure 3 so readers do not compare F2 V2 bars that do not exist.
- Figure 23 caption contains a comma splice ("…coin flips give on binary items, Qwen3.6-35B-Think ran…").
- Consider citing work on label-name priors in zero-shot NLI-style classifiers, since GLiClass and the Laya models are close to that family.

**Confidence:** 4. **Soundness:** 3.5. **Excitement:** 3. **Overall:** 3. **Reproducibility:** 4. **Ethical concerns:** none. **Author identity:** unknown to me.

## Reviewer 4 — statistics and evaluation methodology

**Paper summary.** The paper scores model probabilities against human vote shares with mean JSD and related measures, with item bootstrap intervals, cluster bootstraps, equal-weight source pooling, paired permutation tests and Holm correction within research questions.

**Summary of strengths.**

- Statistical reporting is far above the norm: every headline number has an interval, comparisons are paired on items, and the multiple-comparison families are stated (Appendix D).
- The authors are candid that cluster definitions matter, noting that clustering Moral Machine by scenario type alone widens Laya-TD's interval from \[0.087, 0.103\] to \[0.073, 0.133\].
- Equal-weight pooling (Table 13) addresses Moral Machine contributing 45% of test items.

**Summary of weaknesses.**

1. **The System Two estimator is not comparable.** With k = 10 samples per prompt, the System Two probability can only take values in steps of 0.1, and 0/10 or 10/10 outcomes are common. JSD and especially KL (with p clipped at 1e-6) are mechanically inflated for such estimates. The RQ1 class comparison and the calibration rows for System Two therefore confound model behaviour with estimator variance. Either use log-probabilities for the answer token, increase k substantially, or apply a shrinkage estimator (for example add-one smoothing) and report sensitivity.
2. **Calibration with 203 dev items and per-source fallback.** MoCa has 6 dev items and MoralExceptQA 16. Per-source temperatures fall back to the global one, so per-source calibrated results for these sources are effectively Moral Machine and Scruples temperatures. No interval is given for the fitted T; a bootstrap over dev items would show how stable T = 2.6 for Mammoth is.
3. **Which clustering is primary?** The paper reports item intervals as primary and says cluster intervals "change no ordering." Given the dependence structure the authors themselves describe (MoralExceptQA items are small edits of a few scenarios), cluster intervals should be primary, with the scenario-type sensitivity reported for Moral Machine.
4. **Holm families are chosen per research question, but per-source rows are unadjusted** and are used in the text (for example "positive in all five sources", and Figure 2 caption claims Mammoth beats uniform on MoralExceptQA and Scruples anecdotes when Table 18 intervals include zero). Per-source claims should either be adjusted or worded as descriptive.
5. **The noise floor** is the expected JSD between observed shares and resamples, which is a lower bound on achievable JSD only under the plug-in assumption. The ×floor ratios in the hundreds on Moral Machine are not meaningful as a quality signal and dominate Table 14; consider dropping the ratio for sources with very large vote counts.

**Comments, suggestions and typos.**

- Figure 14: recomputed ECE differs from the table for Qwen3-0.6B (0.386 vs 0.393) and Qwen3.6-35B (0.263 vs 0.281). Explain or fix.
- Fractional-logit model (Table 25): the thinking coefficient is identified by one configuration; say so in the table header, not only the caption.
- The minimum corrected p of 0.002 is a floor from 10,000 permutations times 21 tests; note this so readers do not read 0.002 as a measured value.

**Confidence:** 4. **Soundness:** 3. **Excitement:** 2.5. **Overall:** 2.5. **Reproducibility:** 4. **Ethical concerns:** none. **Author identity:** unknown.

## Reviewer 5 — industry guardrails practitioner

**Paper summary.** Typed decision models are increasingly used as fast guardrails and judges. The paper shows that on contested moral questions their probabilities are overconfident, mostly ignore who is affected in Moral Machine, and flip under small prompt changes, with one hosted model, Mammoth-27B, as the exception once calibrated.

**Summary of strengths.**

- Directly relevant to practice. The sentence that a guardrail thresholding an uncalibrated probability "enforces one side of a contested question and reports it as confidence" is the right warning for teams deploying these models.
- Cheap to reproduce: six of the models run on a 4 GB GPU, and every number regenerates from cached outputs in about 25 minutes.
- The finding that one dev-fitted temperature recovers Mammoth's signal is immediately actionable.

**Summary of weaknesses.**

1. **The most deployed models are missing.** Jev, the model whose interface all seven share, was not run because it is paid. The paper is upfront about this, but the title and abstract speak of "typed decision models" generally. Six of seven are sub-1B open checkpoints, none documented for moral judgment. A practitioner would want at least a small Jev subset (for example the 203 dev items) or a narrower title.
2. **The deployment question is not quite the one measured.** Guardrails are used on content moderation (is this harmful, does this violate policy), not on trolley problems or AITA verdicts. A short discussion of how far the findings transfer to moderation-style questions where people also disagree would help, or a small moderation dataset with annotator splits.
3. **No guidance on what to do.** The paper shows calibration helps Mammoth and not the others, but stops there. A practical section on detecting this in one's own setting would be valuable: how many dev items are needed for a stable temperature, and whether thresholds should be abstention bands.
4. **Latency and cost are not reported side by side with quality.** The pitch of typed models is speed. Table 4 has wall time, but a quality-versus-latency view (typed vs Qwen3.6-35B with thinking, which matches Mammoth on several measures) would sharpen the practical message.

**Comments, suggestions and typos.**

- Mammoth-27B is queried through an endpoint that moved deployments during the study (Appendix G). Give the query dates.
- "System One" in quotes throughout is fine, but define it once in the abstract for readers who have not seen the vendor term.
- The Moral Machine scenario where GLiClass-Edge moves the wrong way (−0.26) is striking; one sentence on why would be useful.

**Confidence:** 3. **Soundness:** 3.5. **Excitement:** 4. **Overall:** 3.5. **Reproducibility:** 3 (one central model is closed). **Ethical concerns:** none. **Author identity:** unknown.

## Reviewer 6 — skeptic on significance and scope

**Paper summary.** The paper evaluates seven classifiers that output a probability over options, plus three generative configurations, on moral dilemmas with human vote splits, and concludes that, except for one hosted model, their probabilities should not be read as confidence on contested moral questions.

**Summary of strengths.**

- Careful, honest execution: the limitations section is unusually complete, and nothing is hidden.
- The analysis package (cached outputs, regeneration script) is a good practice.

**Summary of weaknesses.**

1. **The population sampled does not support the claim (R2).** Five of the six open typed models are zero-shot classifiers of 322M–440M parameters, plus one 0.8B model, none trained or documented for moral judgment. Finding that such models do not track human moral disagreement is expected from their training objective and size, and the paper does not test whether any of them were ever intended for this use. The interesting comparison would be among models actually deployed as moral or safety judges. With one such model (Mammoth-27B), conclusions about "typed decision models" as a class rest on n = 1 for the positive case and on mismatched models for the negative.
2. **The headline negative result is close to a property of the data.** Every source has an average human split near 50/50 (Table 5), so a constant 50/50 answer is near-optimal for any model that cannot predict item-level variation. "No model beats 50/50 as returned" mostly restates that the models are sharp. The informative result is the calibrated one, which is in the appendix.
3. **RQ3 overreaches.** "The System One label predicts nothing about moral lean" is stated in the abstract from 166 items, 132 from one source, compared against one generative model family. Under the canonical V0 prompt, Mammoth-27B vs Qwen3.6-35B is −0.007 (p = 0.855, Table 24), so the "every typed model is less rule-following" claim depends on averaging wordings.
4. **Unclear contribution type.** The paper presents itself as both a benchmark (TypedMoral) and an audit. As a benchmark it repackages four existing datasets with a split; as an audit its model sample is narrow. Neither contribution is strong on its own.
5. **Main text is overloaded.** Section 5 reads as a sequence of numbers, and the parts needed to judge the main claims (Table 10, Figure 4, the model roster) are in a 50-page appendix.

**Comments, suggestions and typos.**

- Several captions are stale (Figure 4 lists six System One models and one System Two model; Table 17 says no model beats uniform, while Mammoth does on Moral Machine). This undermines confidence that numbers in the text match the final runs.
- The appendix is single-column, which the ACL format no longer allows.

**Confidence:** 4. **Soundness:** 2.5. **Excitement:** 2. **Overall:** 2 (resubmit with a sharper scope and a stronger model sample). **Reproducibility:** 3. **Ethical concerns:** none. **Author identity:** unknown.

## Reviewer 7 — resources and benchmarks

**Paper summary.** The paper contributes TypedMoral, 2,010 English two-option moral items with human vote splits from four public sources, a fixed dev/test split stratified by source and agreement, rule-following tags for 166 items, prompts in three formats and several wordings, and an audit of eleven model configurations on it.

**Summary of strengths.**

- A unified schema with vote counts, not just shares, makes noise floors and Bayesian treatments possible downstream.
- Stratifying the split by human agreement level is a good design decision for a disagreement benchmark.
- Construction of the Moral Machine cells is well documented: grouping by full scenario signature, a 200-response minimum, stratified sampling, flagging single-user cells (Appendix B).
- The AMCE estimator is validated against the published USA row, and the one non-reproduced dimension (Social Status) is disclosed and excluded.

**Summary of weaknesses.**

1. **The release terms are unclear (T2).** Only MoralExceptQA's license (CC BY-NC-SA 4.0) is stated, in a figure caption. Scruples (Reddit content), MoCa and the Moral Machine SharedResponses data each have their own terms. The paper should state the license of each source and of the derived benchmark, and whether the Reddit text is redistributed or rebuilt from the original release by script.
2. **Composition imbalance.** Moral Machine is 45% of test items and its text is the authors' own template; MoCa has 56 test items and only 6 dev items. Pooled results are dominated by one source with templated text, which matters for the "wording, not victims" finding. The benchmark would be more useful with per-source reporting as the default and pooled numbers secondary.
3. **Scruples dilemmas have 5 votes each.** With five annotators, the observed split has very high variance (the Bayesian floor is 0.042). These 400 items contribute mostly noise to a distributional comparison; consider a minimum vote count or weighting by votes.
4. **Text processing choices.** 27 anecdotes are truncated at 768 tokens, apparently for the open models' context limits. A benchmark should store full text and let truncation be a model-side choice; the current version bakes one model family's limit into the data.
5. **No datasheet.** For a resource contribution, a datasheet in the appendix (motivation, composition, collection, intended uses, prohibited uses such as optimisation toward majority opinion) is expected.

**Comments, suggestions and typos.**

- Table 5 is labelled "TypedMoral v0.1". Decide whether the paper releases v0.1 or v1.0.
- The Moral Machine template turns a pictorial task into prose; the human splits were collected on images. Note this mismatch in the benchmark description.
- Promised code and cached outputs (Contribution 4) need an anonymised link or supplementary upload for reviewers.

**Confidence:** 4. **Soundness:** 3.5. **Excitement:** 3. **Overall:** 3. **Reproducibility:** 4. **Datasets:** 3 (potentially useful, but license and release details are missing). **Ethical concerns:** redistribution of Reddit text should be clarified. **Author identity:** unknown.

## Reviewer 8 — contamination and closed-model evaluation

**Paper summary.** The paper's positive finding is that one hosted typed model, Mammoth-27B, carries real information about human moral vote splits, and Section 5.4 argues this is not memorisation of the public test items, using deterministic surface edits (names, contractions, spelling, numbers, abbreviations) on 747 non–Moral Machine items.

**Summary of strengths.**

- The authors take contamination seriously for a model whose training data are undisclosed, and they design a test that works without token probabilities or continuation, which typed models do not provide.
- The strongest evidence against recall is well argued: Mammoth's largest lead is on Moral Machine, whose text exists only in the authors' template.
- Re-running V0 on the new deployment before comparing with S1 (Appendix G) shows good care.

**Summary of weaknesses.**

1. **The memorisation test is weak by design, and the paper partly concedes it.** Surface edits detect recall of exact strings. These datasets are widely discussed, and their human verdicts (for example Scruples' AITA labels, MoralExceptQA's permissibility shares) may be learned in paraphrased form, including from papers analysing them. A model that learned "this story is judged NTA by most" would pass. The claim in the introduction ("This is not recall of the public test text") is precise, but the abstract's "survives edits that would break memorised text" invites a stronger reading.
2. **Moral Machine is not fully clean either.** The template text is new, but the scenario space and the AMCE results of Awad et al. (2018) are famous and widely reproduced in LLM papers. A large model may know that people spare humans over pets and the young over the old without having seen any item. That is arguably legitimate knowledge, but it means the Moral Machine result does not show item-level sensitivity beyond published aggregates. A test with factor combinations rare in the original study, or reversed-polarity factors, would help.
3. **Reproducibility of the central result (M2).** Mammoth-27B has no version, no weights, an undisclosed size and training data, and its endpoint changed deployments mid-study. One dev-fitted temperature on 203 items then yields the paper's best number. Per the H14 guidance, a closed model is appropriate here because it bears on the claim, but the paper should give query dates, the agreement check between deployments in the main text, and a statement on whether the vendor was contacted or the model card describes moral or preference training data.
4. **Positive control leakage.** The control's Moral Machine training cells come from the same game as the test cells. Its 0.017 JSD on Moral Machine is therefore not a fair upper bound for text-only generalisation, and the main text comparison "clearly below the uniform answer and the positive control" mixes these regimes.

**Comments, suggestions and typos.**

- Consider a held-out-by-scenario split for Moral Machine (no shared character set between control training and test cells).
- Report Mammoth's results on the 250 items the edit rules did not touch, to show the edited subset is not easier.

**Confidence:** 3. **Soundness:** 3. **Excitement:** 3. **Overall:** 3. **Reproducibility:** 2.5. **Ethical concerns:** none. **Author identity:** unknown.

## Reviewer 9 — enthusiastic generalist

**Paper summary.** A well-controlled audit asking what typed-model probabilities mean on moral questions where people disagree. Main findings: models are overconfident and lose to a 50/50 answer as returned; only Mammoth-27B carries signal that calibration reveals; open typed models respond to option wording rather than victims; reordering or rewording flips 3% to 62% of decisions; and the System One label does not predict a rule-following lean.

**Summary of strengths.**

- A timely negative result on a class of models being adopted fast with little independent evaluation. The guidelines rightly note that negative results are valuable when something does not work where it is expected to.
- The framing is careful and honest: the paper explicitly does not argue that classifiers should resolve moral dilemmas, and treats the 50/50 answer as a yardstick, not a recommendation.
- Figure 1 is an excellent opening exhibit: one picture, one question, a clear answer.
- Many analyses that reviewers usually have to ask for are already there: equal-weight pooling, cluster bootstraps, robustness subsets, a memorisation check, refusal counts, AMCE estimator validation.
- Fully cached outputs and a 25-minute regeneration path make this unusually reproducible for its size.

**Summary of weaknesses.**

1. **Polish.** Several captions and appendix passages are out of date with the final runs (Figure 4, Figure 8, Figure 9, Table 17, Appendix J), and internal file names appear in the text ("f\_item\_features", "f\_accuracy", "tests/test\_amce.py"). None changes a conclusion, but they will cost credibility with other reviewers.
2. **Main text balance.** The calibration result (Table 10) is central to the abstract and should be in the main paper, perhaps as a column in Table 1. Some per-model numbers in Sections 5.3–5.6 could move to tables to make room.
3. **Formatting.** The appendix is single-column; current ACL formatting asks for two columns except for math-heavy sections. This is easy to fix and worth fixing before a format check flags it.
4. **Profile distance reporting.** Section 5.3 reports the single-user-removed distances (0.49 vs 0.96–1.57) without saying so, while the Figure 27 caption describes the all-cells version. Please align.

**Comments, suggestions and typos.**

- Consider a short "recommendations for practitioners" paragraph in the discussion: calibrate on held-out disagreement data, check entropy alignment before using confidence thresholds, test order and label swaps.
- The phrase "agrees with the majority on 77% of items" in the introduction refers to RankCS; "majority agreement" is defined differently in Section 4. Use one term per measure.
- Nice touch: separating label following from insensitivity for JevStyle-0.8B in Appendix F.

**Confidence:** 3. **Soundness:** 4. **Excitement:** 4. **Overall:** 4. **Reproducibility:** 4. **Ethical concerns:** none. **Best paper:** no, but a solid main-conference paper after polishing. **Author identity:** unknown.

## Cross-review synthesis

A likely meta-review lands at 3 (Findings), with a path to 3.5–4 if the recurring issues below are fixed before submission. Soundness is rated acceptable to strong by everyone except R6; the spread comes from scope and framing, not from errors in the core results.

| Issue | Raised by | Fix before submitting |
| --- | --- | --- |
| RQ3 overclaims: Greene-based hypothesis the paper disowns; 166 items, mostly one source; V0 result breaks "every typed model" | R2, R4, R6, (R1 implicitly) | Soften abstract; move V0 caveat into §5.7; call it rule-keeping, not deontology |
| Calibration result buried in appendix; main text overloaded | R1, R6, R9 | Add calibrated JSD column to Table 1; move Figure 4 and model roster forward |
| Stale captions, internal file names, mismatched numbers | R1, R4, R6, R9 | Fix Figures 4, 8, 9, Table 17, Appendix J, Figure 2, Figure 14, profile distance |
| One closed model carries the positive result; no version or dates | R5, R6, R8 | Query dates, deployment check in main text, what is known about the model |
| System Two 10-sample estimator not comparable | R3, R4 | Token log-probs or larger k, or a smoothing sensitivity check |
| Single temperature cannot fix label/position bias | R1 | Platt-style bias term or within-source rank correlation |
| Model sample: tiny zero-shot classifiers, no Jev | R5, R6 | Motivate selection; narrow title or add a small Jev subset |
| Licenses and release terms per source; no datasheet | R7 | State each license; add a datasheet; anonymised code link |
| Memorisation test only catches exact strings; Moral Machine aggregates are famous | R8 | Tone down abstract wording; add a rare-factor-combination test if feasible |
| Single-column appendix | R6, R9 | Reformat to two columns |

The two concerns most likely to sink the paper with an AC are the RQ3 framing and the stale-text problem, because both read as overclaiming. Both are writing fixes. The two analyses most worth adding are the bias-aware calibration (answers R1 and half of R6) and a cleaner System Two estimator (answers R3 and R4).
