# SAC recommendation (revised version)

Paper: "Typed Decision Models Match Clear Moral Judgments but Not Disagreement: A TypedMoral Audit" (Resources and Evaluation). Previous title: "Do Typed Decision Models Know When People Disagree? An Audit on Moral Dilemmas". Inputs: the 32-page PDF, the round-2 reviews, meta-review and SAC recommendation, and the supplement (file listings, README_CODE.md, README_DATA.md, data/DATASHEET.md). There is no author response. I checked numbers against the tables and figures, not only the text.

## Recommendation

**Findings for this version, now at the main-conference border. I would recommend the main conference once the title, Conclusion and two abstract sentences match the evidence. That needs mostly text and one cheap analysis from cached outputs.**

The revision does what the previous round asked, with real analysis rather than rewording. RQ3 is tested at the model level. "Signal" is defined in Section 4 and survives stronger references, per-prompt refits and changed human targets. The chat calibration step is documented and tested. Size is scoped to the sample, with the access and architecture confound shown. Code and data are supplied. All five decisive changes and all eight consensus weaknesses are met in substance.

Why not main yet. The first decisive change last round was "make the headline claims match the evidence". The revision removed the old overclaims but added a new one in the most visible place: the title, repeated in the Conclusion ("15 match the human split where people agree, none where people disagree"). The agree/disagree contrast is measured against a 50/50 answer that is close to unbeatable on low-agreement items by construction (problem 1). The paper's own data also show uncertainty tracking disagreement on three of five sources, so "Not Disagreement" contradicts Figure 3b and the abstract. And the abstract states a size fact that cannot be checked for 5 of the 15 models. The main-conference bar asks for no other issues; these are other issues. They are cheap to fix.

Excitement is moderate. R7's point that "signal" mainly separates models that answer from models that do not is partly answered: all 15 beat their own preferred option at one fixed confidence (Table 17), but by small margins (−0.004 to −0.012). This is a careful audit and resource, which is enough for main in this track if the headline is accurate. I was not given the preprint status, so I cannot apply the anonymity advantage.

## What changed against the previous round

| Previous concern | Status | Evidence checked |
|---|---|---|
| SAC 1: headline claims match the evidence | Partly resolved | Size is "in our sample" with the 2.4B to 4.2B gap stated (5.2). Label claim scoped to "some small encoder models" (5.3). Abstract limits uncertainty tracking to Moral Machine and Scruples. New overreach in title and Conclusion; two abstract slips (problems 1, 2). |
| SAC 2 / meta 3: RQ3 inference | Resolved | Models as the unit: −0.09 [−0.24, +0.09], "cannot settle" (5.6, Table 28). Thinking reported as paired +0.076, by wording +0.149 / +0.073 / +0.005, sampler confound stated; abstract drops the claim. Table 29: sharpened human splits give 0.57 to 0.59; Option A/B; MoCa personal-force items (people 0.52, typed 0.30 to 0.88); calibrated and per source. Debate cited. |
| SAC 3 / meta 2: "signal" and its reference | Resolved | Margin defined in Section 4; 0.001 to 0.013 and a one-sided margin test give the same 15 (App. E). Table 2 separates bold from †. All 15 beat the fixed-confidence reference (Table 17). Rank ρ 0.45 to 0.63 against −0.16 to +0.10. Same 15 in five per-prompt refits, with smoothed targets, with at least 10 votes, under log loss (Tables 16, 17). |
| SAC 4 / meta 1: chat calibration | Resolved | Clipping at 10⁻⁶ stated (Section 4). Pseudo-count refits keep thinking at 0.0605 and the rest without signal (Table 31). Parse failures at most 0.4%. Letter bias reported (64% "B" in both orders). |
| SAC 5 / meta 8: inspectable resource | Resolved, one overstatement | Code and data supplied; item fields (Table 11); v0.1 frozen with checksums; datasheet. Appendix B overstates what regenerates (problem 6). |
| Meta 4: size | Resolved in the body | One size variable. Backbone-resampled interval [−1.00, −0.70], within-backbone permutation p < 0.001 (Table 20). Signal in 8 of 9 hosted decoders, 2 of 6 open decoders, 0 of 5 encoders. Qwen3-4B has no signal. |
| Meta 5: disagreement by source | Resolved, but see problem 1 | Figure 3b in the main text: significant for 15 of 15 on Moral Machine and both Scruples sources, 5 on MoralExceptQA (5 negative), 0 on MoCa; ceilings 0.70 to 0.99. Deferral: AUROC 0.47 to 0.71, against 0.58 for the source alone and 0.65 for the vote-split DeBERTa. |
| Meta 6: flip rates | Resolved | Test-retest floors 0.0% to 3.7% (Table 24). Mean absolute change, flips by agreement, framing separated from order (Table 25). First draw alone changes calibrated JSD by at most 0.0003. |
| Meta 7: "the others follow labels and order" | Resolved | Laya-TD 57% against 0% to 27%; reverse pets shifts named (5.3); first-position caveat (App. H). |
| Meta 8: hosted builds, declines | Mostly resolved | Query dates and providers (Table 5). Mammoth-27B's second build differs by 0.0005 and on 1 of 997 items (App. J). Declines as 50/50 change nothing. Still a "latest" alias for Mammoth-27B; cost no longer reported. |
| AC notes, B4, B5, C items | Mostly resolved | Two-sided tests stated (App. D); RQ5 narrowed. Premise argued (lines 044 to 052), vendor meanings (App. A), threshold against budget deferral (Section 6), references added, Section 6 scoped. Nearest-country column remains (problem 8). |

## New or remaining problems

1. **The title's contrast is partly built into the reference (text plus one cheap analysis).** On low-agreement items the 50/50 answer scores 0.002 (Figure 6). That is below the noise floor of Scruples anecdotes (0.011) and MoCa (0.008) in Table 13, and those sources supply 164 of the 363 low-agreement items (Table 1). A model that reproduced every split up to vote-sampling noise would score about the floor there, so it too would be "further than the 50/50 answer". Stratifying on the observed split also selects on the outcome: with 15 votes, some items look contested by chance. The vote-split DeBERTa shows the same pattern (+0.010 low, −0.056 high; Table 15). On high-agreement items the bar runs the other way: the 50/50 answer scores 0.173, and the models with signal score about 0.08 to 0.12, still 7 to 11 times the pooled floor. "Not Disagreement" also conflicts with Figure 3b: all 15 have significantly positive entropy correlations on the three sources that hold 1,619 of 1,807 test items. And the title speaks of typed models as a class, although 10 of 25 agree with the majority on only 39% to 58% of high-agreement items (Figure 6), and Section 6 says "The interface is not a class". The models with signal (+0.009 to +0.020 on low items) are probably worse than a noise-limited model, so the direction may hold, but the paper does not show it.

2. **Two abstract and introduction statements are wrong as written (text).** "Each of them has at least 4B language-model parameters": 5 of the 15 do not disclose size, and two sizes are nominal (Table 2). "Within each source, their answers order the items as people do": mean within-source rank ρ is 0.45 to 0.63, per-source values are not reported, and on MoCa none of the 15 beats the 50/50 answer (App. F).

3. **The "System One" label is never mapped to models (text).** The Conclusion says the label "predicts neither group nor rule-keeping". Hosted models are served through OpenRouter's "System One" endpoint (Section 4), and 13 of these 14 carry signal against 2 of 11 open models, so on that reading the label does predict the group. RQ3 also puts Qwen3-4B on the chat side (Table 28), although its label-probability readout is the typed one. The abstract's "does not predict" should match 5.6: typed models span 0.20 to 0.80, and the difference from chat models is inconclusive.

4. **Discussion error (text).** "Temperatures of 1.7 to 3.1" for the models with signal: GPT-6-Luna-Decisions has T = 7.42 (Table 17).

5. **Main text and appendix disagree (text).** (a) "Framing in the labels moves small models most" (5.5) holds on Moral Machine only; on MoralExceptQA, reworded labels move Groundhog-1 by −0.20 and d3-mini by −0.18, both significant and both with signal (Table 25). (b) Section 5.5 names only Clef-Flash as near noise, but Appendix H says Microsoft-Decision-1's order flips are at noise level; its order flip rate appears as 0%, 0.3% and 0.4% (Figure 11a, Table 24, App. H). (c) Section 5.1 says only the thinking chat configuration has signal; Table 17 gives Qwen3.6-35B-A3B without thinking signal in 3 of 5 prompts. (d) Table 28's mixed-model thinking effect is +0.89 logits, while the paired change from 0.65 to 0.72 is about 0.33 logits; explain or drop the row. (e) Table 18 uses a paired t test; the rest uses sign-flip tests.

6. **Reproducibility claim goes beyond the supplement (text).** Appendix B says the code "regenerates every number, table and figure ... without calling a model". README_CODE says the run-to-run, answer-letter, build-record and region analyses need files not in the archives and ship precomputed. README_DATA says MoralExceptQA counts are reconstructed from shares; the paper should say so, since its noise floor and ceiling depend on them. The datasheet says the 900 Moral Machine items are "taken whole"; Section 3 says they were sampled.

7. **Weaker supporting points (text).** The per-source constant is fitted on 6 MoCa and 16 MoralExceptQA items and is worse than 50/50 on three sources (Figure 9a); the stated reason does not explain a direction lean. Lean on the rank correlation and the fixed-confidence reference instead. The same backbone gets different sizes: Joey-1 2.4B and d3-nano 1.9B, Elephant-1 9.0B and d3-flash 7.9B (Tables 2, 3); explain the counting.

8. **Nearest-country column (text or figure).** Figure 13d still labels models with countries (PAK, JOR, PSE, AZE), now from 94 better-covered countries but without uncertainty. The ethics concern from five reviewers stands.

9. **ARR items.** The main text ends on page 8; Limitations and Ethics follow. The PDF is anonymous, and the READMEs and datasheet carry no names; I did not inspect the code files. The compute budget and API cost are missing, which the Responsible NLP checklist asks for; the previous version had a cost table. The AI-assistance note sits under "Acknowledgements", which the ACL template asks authors to omit from review copies; a different heading avoids the question.

## Expected reviewer reception

As written: soundness 3.5 to 4, excitement 3 to 3.5, overall 3 to 4 with a median of 3.5 and a mean near 3.6. Software scores should rise from 1 to 3 or 4. The resources, deployment and hosted-model profiles (R5, R6, R8, R9) are likely to move to 4, and the statistics and prompt profiles (R3, R4) to 3.5 or 4. R1 is the most likely to raise problem 1, having noted last round that the 50/50 answer scores 0.002 on low-agreement items. R7 is likely to move to 3: size and RQ3 are fixed, but the novelty argument stands and the title gives a new target. I expect an AC score of 3.5, the band where ACL decides main against Findings on capacity.

With problems 1 to 3 fixed, I expect a median of 4 and an AC score of 3.5 to 4, and I would recommend main. The remaining risks are a reviewer who weighs novelty heavily, and one who finds the rule-keeping index thin, since it mixes rule-keeping with outcome concern (App. K says so). I am confident the paper clears Findings, and moderately confident on main against Findings.

## Remaining fixes, ranked

| Rank | Fix | Type |
|---|---|---|
| 1 | Report the noise-floor reference within each agreement level and the low-agreement comparison per source (Moral Machine is the fair test). Retitle and rewrite "none where people disagree": the models follow the majority on clear items, and their uncertainty only partly tracks disagreement (3 of 5 sources, AUROC at most 0.71). Do not speak of typed models as a class. | New analysis from cached outputs, then text |
| 2 | Correct "each of them has at least 4B" and "order the items as people do" in abstract and introduction. | Text |
| 3 | Say which models carry the "System One" label; align "predicts neither group" and "does not predict" with 5.6; note the Qwen3-4B readout. | Text |
| 4 | Fix the temperature range to 1.7 to 7.4. | Text |
| 5 | Align main text and appendix (problem 5 a to c, e). | Text |
| 6 | Explain or drop the mixed-model thinking row in Table 28. | Text or small reanalysis |
| 7 | Correct the Appendix B reproducibility sentence; state the MoralExceptQA reconstruction; align the datasheet. | Text |
| 8 | Report compute and API cost; rename the AI-assistance heading. | Text |
| 9 | Explain the per-source constant and the size counting for shared backbones. | Text |
| 10 | Drop the nearest-country column or add rank intervals. | Text or figure |

Fixes 1 to 3 decide main against Findings. Fixes 4 to 10 would not change the decision alone, but each is the kind of slip a careful reviewer cites as a sign that the text was not checked against the tables.
