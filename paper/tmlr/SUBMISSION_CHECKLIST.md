# TMLR submission checklist

Checked on 2026-11-18 against `paper/tmlr/main.pdf` (commit 4f2e0f1) and the supplement built by `scripts/make_supplement.py` (commit 0af74a5). Sources: TMLR [editorial policies](https://jmlr.org/tmlr/editorial-policies.html), [acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html), [author guide](https://jmlr.org/tmlr/author-guide.html), [reviewer guide](https://jmlr.org/tmlr/reviewer-guide.html), [action editor guide](https://jmlr.org/tmlr/ae-guide.html), [ethics guidelines](https://jmlr.org/tmlr/ethics.html). Not read: the Code of Conduct and FAQ pages, which the author guide also asks authors to read.

Status: **[x]** done and checked, **[ ]** open, **OWNER** needs your decision or a fact only you have. Part 2 lists proposed fixes for the open scientific points (P1 to P10).

## 1. Desk-rejection checks (action editor, first week)

The AE guide names three clear cases: not anonymised, modified style file, overlap with published or under-review work.

- [x] **Anonymised PDF.** Author line is "Anonymous authors". No name, user name, institution, URL or acknowledgement in the text. PDF metadata has no author field. Figure PDFs carry no identifying strings.
- [x] **Unmodified style file.** `tmlr.sty`, `tmlr.bst` and `fancyhdr.sty` are byte-identical to upstream `JmlrOrg/tmlr-style-file` main (commit 7bf90ef). `main.tex` only adds packages and link colours.
- [ ] **OWNER: no overlap with archival work.** TMLR accepts no expanded conference papers and no reuse of text, figures or results shared with any paper published, accepted or under review at an archival venue. So the ACL version must not go to ARR while the TMLR submission is open. Confirm that no earlier version was submitted to an archival venue. arXiv and non-archival workshops are allowed.
- [x] **In scope.** "Experimental studies" and "new analytical frameworks" are on the scope list.

## 2. Acceptance criterion 1: claims supported by accurate, convincing and clear evidence

The acceptance criteria page calls this the most important criterion. It says gaps are closed with more evidence or by reducing the claims.

| Claim (abstract, introduction) | Evidence | Status |
|---|---|---|
| As returned, no model beats the 50/50 answer; every model is overconfident | Table 2 (RQ1) | **At risk for the generative models**: their probabilities are shares of 10 samples, which inflates JSD (R3, R4). Fix: P1 |
| Calibrated, the open typed models only tie the 50/50 answer; Mammoth-27B beats it (0.044 against 0.074) | Calibration tables, Mammoth table | Supported for temperature scaling. A temperature cannot remove position or label bias (R1), so "only tie" may understate the open models. Fix: P2 |
| Mammoth-27B does this without recalling the test text | Memorisation test | Supported as worded (exact-text recall). Limitations states what the test cannot detect |
| Mammoth-27B is the only model unsure where people disagree | RQ2 figure and table | Supported |
| Open typed models react to option wording, not to who is at risk (Moral Machine) | Figure 1, Moral Machine factor effects | Supported. Whether Mammoth-27B's Moral Machine fit goes beyond published aggregates is open (R8). Fix: P7 |
| Rewording or reordering flips 3% to 62% of typed-model decisions | Figure 5, flip tables | Supported. Generative flip rates leave out tied items (R3). Fix: P6 |
| Thinking makes Qwen3.6-35B stable to order and wording | RQ4 | Partly: this model has no order-only (V3) or paraphrase (P1 to P5) runs, so order and wording are not separated for it. Fix: P5 |
| Every typed model keeps the rule less often than Qwen3.6-35B-Think | Table 3 (RQ3): all seven differences negative, corrected p at most 0.002 | Supported, on 166 items, 132 from MoralExceptQA (stated in Limitations). The MoCa tags have one tagger. Fix: P8 |
| Title: "Auditing Typed Decision Models ..." (the class in general) | Six small open models and one hosted model; no Jev | **Broader than the evidence** (R5, R6). Abstract and conclusion are already scoped. Fix: P4 |
| Contribution (4): code and cached outputs regenerate every number | Supplement | **Not true for the default supplement**, which withholds Mammoth-27B rows. Fix: include them (P3) or reword (4) |

## 3. Acceptance criterion 2: interest to some of TMLR's audience

- [x] The guidance says a reviewer who is unsure should assume this criterion is met, and that significance, impact and novelty are not grounds for rejection. What readers learn is stated: typed-model probabilities on contested questions are not calibrated confidence, a human-split check exposes this, and the instrument is reusable. This also weakens R6's significance objection, which mattered for ACL.
- [x] Clarity: setup, measures and statistics are defined in Section 4 before results.

## 4. Format, length, supplement

- [x] TMLR LaTeX template, anonymous mode (`\usepackage{tmlr}`). For arXiv: `[preprint]`. Camera-ready: `[accepted]` with month, year and OpenReview link.
- [x] Main text ends on page 12. Over 12 pages, excluding the appendix, the reviewers get 4 weeks instead of 2.
- [x] Appendix after the references, in the same PDF.
- [x] Supplement: one ZIP, 38.9 MB (limit 100 MB, PDF or ZIP only), anonymised and scanned, created by the authors. Checked from an unpacked copy: the CPU tests pass, and `make_all.py --final --no-rescore` regenerates every analysis table. The raw response cache (2.5 GB) does not fit and is described as released with the public dataset.
- [ ] **OWNER: Mammoth-27B rows in the supplement.** The default build withholds them, so `paper_figures.py` stops and contribution (4) overstates. Assume the supplement becomes public with the paper on OpenReview. If Baseten's terms allow publishing the model's outputs, rebuild with `--include-mammoth` (29.6 MB; checked: the full pipeline, paper floats included, runs from it).

## 5. Broader Impact Statement and ethics guidelines

The author guide requires the statement when the work carries a significant risk of harm: a concise, concrete account of positive and negative societal impact with possible mitigations. The ethics page adds questions about human-derived data.

- [x] Statement present (`\subsubsection*{Broader Impact Statement}`). It covers the risk of misreading model-human agreement as moral correctness and of using the benchmark as an optimisation target. It names the populations behind the votes and gives three concrete checks for deployers. None of the ethics page's seven harm categories applies.
- [x] Permission from data owners and its outcome: licence table in the appendix (Moral Machine, MoCa, Scruples reused with the authors' permission; MoralExceptQA CC BY-NC-SA 4.0).
- [x] No new human-subjects data; vulnerable groups: not applicable.
- [ ] **OWNER: personal information.** The statement says "we added no personal information", but nobody checked whether the 500 Scruples anecdotes (Reddit posts) contain names, user names, emails or links. Proposed: a local regex and named-entity scan, one sentence with the result. No model calls.
- [ ] **OWNER: offensive content.** The guidelines ask how offensive content is filtered. Proposed sentence: text is kept as released so that it matches what the human raters judged, and some posts contain offensive language; or report a toxicity scan.
- [ ] **OWNER: data handling.** Reddit-derived text was sent to one hosted API (Mammoth-27B on Baseten). The guidelines ask for best practice and GDPR compliance, including a right to be forgotten. Decide whether to say so, and whether the dataset card offers removal on request or rebuilds the Reddit text by script from the AI2 release instead of shipping it.
- [ ] **OWNER: ethics review.** The OpenReview form asks about human-subjects review (IRB). Confirm with your institution that secondary use of public vote data needs none.

## 6. OpenReview form and policies

- [ ] **OWNER: authors.** Every author needs a complete, active OpenReview profile (affiliations, conflicts, publication history). The author list cannot change after submission, with no exceptions, so settle co-authors first (for example a second tagger, see P8).
- [ ] **OWNER: action editors.** The form asks you to recommend action editors. Pick from the TMLR editorial board: evaluation, NLP, human label variation, calibration.
- [ ] **OWNER: form fields.** Funding and competing interests; reviewers do not see them before the decision.
- [ ] **OWNER: submission quota.** Each author has a yearly budget (harmonic quota rule); desk rejections also count.
- [x] **LLM policy.** LLMs may be used as assistive tools, authors are fully responsible for the content, and no disclosure is required. Papers that look largely LLM-generated get closer checks, so read the whole paper before submitting and be ready to defend every sentence.
- [x] **Licence.** Submissions are CC BY 4.0 from the moment of submission; copyright stays with the authors.
- [x] **Preprints.** arXiv is allowed at any time, with or without names, as long as the submission does not link to a named version. Do not link the Hugging Face dataset while it carries your user name.

## 7. Review process facts

- An action editor is assigned within a week, and at least three reviewers follow; the paper then becomes public. Reviews are due within 2 weeks for papers up to 12 pages.
- Discussion: answer and revise the PDF during discussion. TMLR recommends waiting until all three reviews are in before uploading a revision.
- Outcomes: accept, accept with minor revision, or reject (the AE says whether a significantly revised version would be considered). There is no major-revision outcome, so fixes that need new runs should be done before submission or during discussion.
- Certifications (Featured, Outstanding, Reproducibility, J2C) are considered automatically after acceptance.

## 8. Upload steps

1. Decide the OWNER items and which fixes from Part 2 to run.
2. Rebuild: `python analysis/paper_figures.py`, then `cd paper/tmlr && tectonic main.tex`.
3. Rebuild the supplement: `PYTHONPATH=src python scripts/make_supplement.py [--include-mammoth]`. It fails on any identity or secret string.
4. Upload `paper/tmlr/main.pdf` and `release/supplement/typedmoral_supplement.zip`.

# Part 2: open problems and proposed fixes

Sorted by value against cost. "Cache only" means no model calls and no GPU. Fixes that need calls go through the 50-item pilot with a cost and time estimate first. None of these is started; each changes or adds analyses and needs your approval.

**P1. Sampled probabilities of the generative models (R3, R4). Cache only, plus one optional small run.**
Problem: shares of 10 samples move in steps of 0.1, and on 44% to 69% of items all ten samples agree, which inflates JSD. The claim "every model is overconfident" rests partly on this. The log-probabilities were not stored, so a continuous estimate needs new calls.
Fix: (a) recompute generative-model JSD with smoothed shares (add 0.5 or 1 to each option's count) and report whether any conclusion changes. (b) Estimate the inflation directly, as for the human noise floor: redraw 10 samples per item from each model's own share and report the expected JSD increase per model. (c) Optional, on dev only: 40 more draws per prompt for Qwen3.6-35B on the 203 dev F1 V0 prompts, which is about 8,100 samples, roughly 3 minutes on the vLLM server without thinking and about 1.4 hours with it. This measures the real JSD change from 10 to 50 samples. Paper: one appendix table and one sentence in the RQ1 results.

**P2. Calibration that can remove position and label bias (R1). Cache only.**
Fit, on dev only, a temperature plus a bias towards the first-listed option. Dev has V0, V1 and V2 for every model, so order and content can be separated. Apply the fit to test and report it beside temperature-only. Add a bootstrap over dev items for the fitted temperature (R4), which shows how stable T = 2.6 for Mammoth-27B is. Either the open typed models stay at 50/50 and the claim gets stronger, or they move and "only tie" must be softened.

**P3. Mammoth-27B reproducibility (R8). Text, plus your decision on the supplement.**
Add the query dates and deployments to the setup: deployment w55k2yr on 1 November 2026 (48,716 calls), q92r7k9 on 3 November 2026 (1,744 calls), the 996 of 997 agreement already reported, and that the model is limited-access. With Mammoth rows in the supplement, contribution (4) holds as written. Without them, reword it to "every number except those of Mammoth-27B".

**P4. Model sample and title (R5, R6). Text now, paid runs optional.**
(a) No calls: make the title match the evidence, for example "Auditing Seven Typed Decision Models Against Human Moral Vote Distributions", and add one sentence in the setup on how the models were chosen. The candidate search is in `reports/System One model candidates.md`; the sentence should follow it. (b) Cheap hosted models: that report lists many hosted typed models behind the same interface, including 22 decision models from 13 makers on OpenRouter's System One endpoint, at prices it gives as $0.04 to $0.30 per million input tokens (October figures, to be rechecked). The 1,807 test choice prompts are well under a million tokens per model, so two or three more hosted typed models would cost little and would answer the "one hosted model" objection directly. Pilot first. (c) Paid: run Jev (`jev_1130`, version `jev-1.13.0`). Its adapter is tested on fixtures only. A 50-item pilot first, then F1 V0 on the 1,807 test items with 3 draws, which is 5,421 calls. Cost depends on TypeSafe's pricing, which I do not know. This would answer the most likely reviewer question: does the product the interface is named after behave like the open models?

**P5. Order and wording for Qwen3.6-35B (R3). New runs on the shared vLLM server.**
Measured rates: 0.021 s per sample without thinking, 0.603 s with it. Without thinking, V3 (order only) on the test choice prompts is about 6 minutes, and P1 to P5 on the full test set about 32 minutes. With thinking, V3 is about 3 hours and P1 to P5 on the 300-item paraphrase subset about 2.5 hours. This separates order from wording for the configuration behind "thinking makes it stable".

**P6. Ties in flip rates (R3). Cache only.**
Report generative flip rates with tied items counted as half a flip, beside the current rule that leaves them out. Up to 14% of items are ties under V1, so the comparison should not depend on the rule.

**P7. Moral Machine beyond published aggregates (R8). Cache only.**
Rare factor combinations would have too few human votes to compare against. Instead, predict each test cell's split from its factors alone with the published factor effects of Awad et al. (2018), then test whether Mammoth-27B tracks the human split beyond that prediction (partial correlation, and JSD against the predictor). If it adds nothing, its Moral Machine fit shows knowledge of published preferences, and the text should say so.

**P8. Second tagger for MoCa (R2). About one hour of a colleague's time.**
34 stories, using the existing tagging sheet. `scripts/tag_agreement.py` computes the agreement. Report kappa in the appendix and thank the tagger after review. Decide before submission whether this person is a co-author, because the author list is frozen at submission.

**P9. Clustered intervals as the primary intervals (R4). Cache only, a reporting change.**
Items are not independent. The clustered intervals already exist (appendix). Use them for the bracketed headline numbers, or show both. This changes the stated method, so it needs your approval under the study design rules.

**P10. Positive control and Moral Machine leakage (R8). Local GPU, optional.**
The control's Moral Machine training cells come from the same game as the test cells. This is stated in Limitations. The fix is to retrain without cells that share a scenario type with test cells (DeBERTa-v3-small fits the 4 GB GPU) or to report its Moral Machine number apart from the pooled one. Lowest priority.

**Suggested order.** P3, P4a, P1a-b, P2, P6 and P7 need no model calls and take about a day together; they cover the claims marked at risk in Section 2. Then P8 (one hour of someone else's time). P1c and P5 need the shared vLLM server and a pilot. P4b and P4c need a pilot and a budget decision; P4b is the cheaper way to widen the model sample. P9 and P10 can wait for reviewer requests.
