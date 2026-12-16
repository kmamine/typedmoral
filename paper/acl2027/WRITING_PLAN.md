# TypedMoral for ACL 2027: writing plan

Written 2026-12-01. Target: ARR January 2027 cycle, which feeds ACL 2027 (main conference 20 to 22 August 2027, Findings considered automatically). The paper is written from scratch in this folder. Older drafts (`paper/acl`, `paper/tmlr`, `paper/tmlr_v2`) are reference only; no prose is copied from them. Floats and numbers are regenerated from the cached results.

## 1. Hard constraints

### Deadlines

| Item | Rule | Source |
|---|---|---|
| Submission deadline | 4 January 2027, 11:59 pm AoE (UTC-12) | ACL 2027 call |
| Metadata and checklist | 48-hour grace period after the deadline; authors and PDF are final at the deadline | ARR authors page |
| OpenReview profiles | Every author has a complete profile within 1 week of the deadline: ORCID, affiliation history, emails, conflicts, DBLP and Anthology links where they exist. Otherwise desk rejection. | ARR CFP and authors page |
| Service contributor | Each submission names a designated service contributor, who fills in the registration form within 48 hours of the deadline. Maximum 2 submissions per contributor. | ARR authors page |

### Paper format and length

| Item | Rule | Source |
|---|---|---|
| Length | Long paper: 8 pages of content. References, Limitations, Ethical considerations and appendices are unlimited and do not count. Camera-ready gets 9 pages. | ARR CFP |
| Limitations | Required, titled "Limitations", after the conclusion and before the references. It may contain no new results, figures or analysis. Missing or abused: desk rejection. | ARR CFP |
| Ethics | "Ethical considerations" is optional and recommended. | ARR CFP |
| Appendices | After the references, in the same PDF, double-column. Related work must be in the main text; related work only in an appendix is treated as page-limit abuse. | ARR CFP and authors page |
| Template | Official `acl-style-files` with `\usepackage[review]{acl}`, style files unmodified. pdfLaTeX is recommended; XeLaTeX and LuaLaTeX are supported through `acl_lualatex.tex`. | acl-style-files |
| Format check | `aclpubcheck --paper_type long paper.pdf`. Its README says review versions with line numbers can trigger spurious margin errors. Its name check uploads the whole PDF to an external service (Scholarcy). | aclpubcheck |
| How we run it | `paper/acl2027/build.sh check`: builds the review PDF, then runs aclpubcheck (installed in `~/.venvs/aclpubcheck`) on a copy built with the `final` option, with the name check off so the paper is not uploaded. References are checked in our own citation audit instead. Tested 2026-12-01: the unmodified template and our skeleton with filler text both give "All Clear!"; the review build gives only line-number and page-number margin errors. | dry run |
| Build engine | tectonic. The system TeX Live has no Times fonts, so pdfLaTeX cannot build the template here. Tectonic embeds every font (Type 1, no Type 3). | dry run |

### Anonymity, dual submission and policies

| Item | Rule | Source |
|---|---|---|
| Anonymity | Two-way anonymous. No names, affiliations, non-anonymous links (no Hugging Face or GitHub links under our names) or self-identifying citations. The anonymous version may contain only one acknowledgement: the generative-AI disclosure. | ARR CFP and authors page |
| Preprints | Allowed; there is no anonymity period. The form asks whether we will post one, and "we do not intend to release" is binding. | ARR CFP |
| Dual submission | ARR will not consider a paper under review at any journal or conference at submission time. Nothing in the repository shows a TMLR submission. **Confirm** nothing is under review at TMLR. | ARR CFP |
| Supplementary material | One software archive and one data archive (.zip or .tgz), anonymised, no cloud links. No size limit is stated; check the OpenReview upload limit early. | ARR CFP |
| Responsible NLP checklist | Filled in the submission form (sections A to E). "Yes" answers point to sections; "No" answers need a justification. A misleading checklist is a desk-rejection reason. | ARR checklist page |
| AI assistance | Disclose in checklist item E1 and in the Acknowledgements. | ARR CFP |
| Citations | Every reference must exist and be correct. Invented or wrong citations ("hallucitations") are a desk-rejection reason. | ARR CFP |

### How reviewers judge

Reviewers score soundness, excitement and overall, with error bars or tests expected for main results. They flag unmotivated model choices (M4), overclaiming (R4) and missing reproducibility details (M2). They are told not to penalise negative results, papers that are "not SOTA", simplicity, or limitations the paper acknowledges (H5, H6, H7, H16).

## 2. Decisions (answered 2026-12-01)

| Item | Decision |
|---|---|
| TMLR | Not under review anywhere. No dual-submission issue. |
| Authors | Later. Still needed before the deadline: a complete OpenReview profile with ORCID for every author (by 11 January, else desk rejection), and one service contributor who registers within 48 hours of the deadline. |
| Area | Resources and Evaluation. The ACL 2027 special theme is not targeted. |
| Title | "Do Typed Decision Models Know When People Disagree? An Audit on Moral Dilemmas" |
| Size across makers | Yes. Table 2 gives parameters for every model whose size is known; the claim is stated over those models, and the models that do not disclose their size are named. |
| Preprint | Yes, posted on arXiv before reviewing starts. The submission form says we may post a preprint. The arXiv version is built with the `preprint` option (authors, no line numbers) and must compile with pdfLaTeX on arXiv. |
| MoCa tags | No second reading. The tags come from a fixed rule over MoCa's own expert annotations (clear when the harm uses personal force or is a means; the rule-keeping answer is "no"), so the paper describes the rule; no agreement statistic. |
| Chat models (2026-12-02) | No new models: no budget for paid ones, and the shared GPUs are unavailable. The five research questions stay unchanged; no question on typed against chat models is added. The chat models are a reference point: their rows appear in Table 2, and every comparison with them (fit, RQ3, RQ4) is worded as "the two open Qwen chat models we tested", never "LLMs" in general. Limitations says so. |
| RQ3 framing | Draft (2026-12-02) uses option 1 below: the question and tests are unchanged, the measure is called the rule-keeping index, and Section 5.6 tests whether the "System One" name predicts rule-keeping. **Owner to confirm.** |

**Open question: how to present research question 3.** The study asks whether models sold as "System One" lean more "deontological" (rule-following) than generative models, because in psychology fast judgments tend to keep rules and slow reasoning tends to pick the best outcome. The mock reviewers objected twice: no one claims a classifier thinks fast like a person, so the test looks like a strawman, and the measure (the share of probability on the rule-keeping option over 166 tagged items) does not measure a moral theory. Options:
1. Keep the question and its tests unchanged. Present it as checking whether the vendors' "System One" name predicts behaviour (it does not: 0.20 to 0.80 across typed models, 0.55 for people), and call the measure the rule-keeping index instead of the deontology index. Recommended.
2. Keep the original wording ("more deontological").
3. Move it to an appendix to free main-text space.

## 3. The story in 8 pages

**One sentence.** Typed decision models present a probability, but whether it carries any information about how people split on a moral question depends on the model, not on the shared interface or the "System One" label.

**Key findings.** Numbers are from the current analysis (25 typed models, 1,807 test items) and will be regenerated before writing.

1. **As returned, almost all models are overconfident.** Four of 25 typed models are significantly closer to the human splits than a constant 50/50 answer (paired permutation test, Holm).
2. **One temperature, fitted on 203 held-out items, separates two groups.** 15 typed models end clearly below the 50/50 answer: 13 of the 14 hosted models plus d3-mini and d3-flash. The other 10 flatten to the 50/50 level.
3. **The groups follow size, across makers.** Every typed model of known size that carries signal has at least 4B (active) parameters. All with at most 2.7B do not: Joey-1, d3-nano and smaller, and the six small open models. Five hosted models do not disclose their size.
4. **Only models that carry signal behave like people in the rest of the audit.**
   - They are unsure where people disagree (entropy correlation up to 0.41).
   - They move with people when the victims of a Moral Machine dilemma swap sides.
   - The others react to the wording of the options.
5. **Wording and order change decisions** for 3% to 62% of items, and two hosted models refuse some items.
6. **The System One label does not predict rule-keeping.** Typed models span 0.20 to 0.80 against 0.55 for people. Thinking makes the generative model keep rules more often, not less.

### Page budget

| Section | Pages | Content |
|---|---|---|
| Abstract | -- | About 200 words. Numbers only where they carry the claim. |
| 1 Introduction | 1.0 | Moral Machine opening example; what typed models are and where they are deployed; the question; findings 1 to 6; contributions (audit, controlled tests, benchmark, released outputs). Figure 1. |
| 2 Related work | 0.6 | Human label variation and evaluation against distributions; calibration and temperature scaling; moral judgment benchmarks for language models; prompt and order sensitivity; evaluations of typed decision models; pluralistic alignment. Must stay in the main text. |
| 3 TypedMoral | 0.7 | Four sources, construction, splits, agreement levels, rule-keeping tags, whose votes these are. Table 1. |
| 4 Models and protocol | 0.9 | Three groups of typed models and why they were chosen (answers M4); comparison models; reference answers; formats and wordings; draws and sampling; calibration; measures; statistics. The full roster is in Appendix A, and Table 2 carries group and size for every model. |
| 5 Results | 3.5 | 5.1 Fit as returned and after calibration (Table 2); 5.2 Size (Figure 2); 5.3 Uncertainty and what models respond to (Moral Machine contrast, label variants); 5.4 Memorisation check; 5.5 Order, wording and formats (Figure 3, refusals); 5.6 Rule-keeping. |
| 6 Discussion | 0.5 | Interface is not a class; signal versus confidence; reading options instead of situations; what the label promises; three practical checks for teams that deploy these models (calibrate on held-out disagreement data, check entropy alignment before thresholding, test order and label swaps). |
| 7 Conclusion | 0.2 | |
| Limitations | unlimited | No new results. |
| Ethical considerations | unlimited | |
| Acknowledgements | -- | AI-assistance disclosure only, in the review version. |

### Floats in the main text

At most five, sized for two columns:

| Float | Width | Content |
|---|---|---|
| Figure 1 | one column | Moral Machine teaser: P(stay) when pets are on the stay side versus the swerve side, for people and about eight representative models (both groups, all three families). |
| Table 1 | one column | Benchmark composition per source: items, dev/test, votes per item, mean entropy, agreement levels. |
| Table 2 | full width | One row per configuration (29) plus the reference answers. Columns: group, parameters, JSD as returned, JSD calibrated (with Holm-marked difference from 50/50), entropy correlation, flip rate (reversed and reworded), format rank agreement, pets shift, RKI. This answers the mock reviewers' main structural complaint that calibration and the roster sat in the appendix. |
| Figure 2 | one column | Calibrated JSD and entropy correlation against parameters, coloured by backbone family, with the five undisclosed models in a strip. |
| Figure 3 | one column | Order against wording: flip rates for order only, paraphrases, and both, by model group. |

### Rules for every number in the text

- No number is typed by hand. A script writes `numbers.tex` with one macro per reported number, read from `paper/tables/*.csv`. The text uses the macros, so stale numbers are impossible after a rerun.
- Each claim in the abstract and introduction appears in a claims ledger (`CLAIMS.md`): claim, table or test, value.

## 4. Appendices (in the PDF, double-column)

Each appendix supports a main-text claim; it does not add new claims. Wide tables use `table*`, and nothing is single-column.

| Appendix | Contents |
|---|---|
| A Models and runs | Roster with maker, backbone, parameters (with how each size is known), access, query dates, pinned builds and revisions, draws; compute and cost; repeatability of draws. |
| B Benchmark | Moral Machine cells and template example; rule-keeping tags; datasheet; licences per source. |
| C Prompts | The three formats for one item; templates per source; the variants. |
| D Measures and tests | Definitions; paired tests and Holm families; cluster and equal-weight intervals; noise floor. |
| E Calibration | Temperatures and their stability; order bias fitted with the temperature; temperature under other wordings; per-source calibrated results. |
| F Per-source results | Fit as returned and calibrated per source, majority agreement, entropy correlation per source. |
| G Order, paraphrase and labels | Full flip tables, order bias, Moral Machine label variants, format agreement. |
| H Moral Machine | Factor effects, profile distance, the published-effects predictor and partial correlations. |
| I Rule-keeping | Per source, all typed-against-generative tests, fractional-logit model. |
| J Memorisation check | Edit rules, results per model. |
| K Generative-model estimator | 10 against 50 samples, smoothed counts, ties counted as half a flip. |
| L Size and other model properties | The cross-model correlations from the descriptive report. |
| M Which models answer alike | Similarity clustering and error correlations. |

## 5. Supplementary material (anonymised)

**Software archive (.zip):**
- `src/`, `analysis/`, `scripts/`, `config/`, `tests/`
- a README with the reproduction path: rebuild the benchmark from the public releases, then regenerate every table and figure from the outputs without model calls
- environment files

No keys, no home paths, no names.

**Data archive (.zip):**
- the benchmark with splits and per-item licence fields;
- per-item model outputs for every configuration, enough to recompute every table;
- the full analysis tables;
- the descriptive report (anonymised build);
- the datasheet.

The raw response cache (7.5 GB) is probably too large to upload. Decide once the OpenReview limit is known: either per-item probabilities only, or the cache on an anonymous host.

**How it is built:** extend `scripts/make_supplement.py`, which already builds an anonymous supplement. A scrub check fails the build on names, the GitHub user, the private Hugging Face repository name, emails or home paths.

## 6. Responsible NLP checklist (answers point to sections)

`paper/acl/responsible_nlp_checklist.md` is the starting draft. The answers are rewritten for the new section numbers.

| Item | Answer and where |
|---|---|
| A1 limitations | Limitations section. |
| A2 risks | Ethical considerations. |
| B1 to B6 artifacts | Citations; licences (Appendix B); intended use; personal information (state what was and was not done); documentation (datasheet); statistics (Table 1). |
| C1 to C4 computation | Parameters and compute (Appendix A); settings and the absence of tuning beyond calibration (Section 4, Appendix E); intervals and tests (Section 4); packages and versions (Appendix A). |
| D human subjects | Not applicable. No new human data were collected; votes come from the published datasets. |
| E1 AI assistance | Yes. Acknowledgements. |

## 7. Mock-review issues and how this version handles them

The nine mock reviews in `Review_ACL_01.md` were written for the 7-model version.

| Issue | Status |
|---|---|
| Calibration result buried; main text overloaded | Writing: Table 2 carries calibrated JSD and the roster columns. |
| Positive result rests on one closed model; Jev missing | Done in the analysis: 25 typed models, 14 hosted including Jev-1.14, five sizes of one open family. Writing: say why these models were chosen. |
| RQ3 overclaims | Writing: reframe as above; report the canonical-wording result beside the three-wording average. |
| Stale captions and numbers | Writing: macros and captions generated from the tables; a final independent number audit. |
| Generative 10-sample estimator | Done: smoothing, 50-sample and ties-as-half checks (Appendix K). Writing: one sentence in Section 4. |
| Single temperature cannot fix label bias | Done: temperature plus order bias changes no JSD by more than 0.001 (Appendix E). |
| Licences and datasheet | Done in the release; writing: Appendix B. |
| Memorisation test only catches exact strings | Writing: word the claim precisely; Moral Machine text exists only in our template, and the published-effects predictor is reported. |
| Single-column appendix | Writing: double-column appendix with `table*` for wide tables. |
| Scruples dilemmas have 5 votes | Writing: report the Bayesian noise floor per source and keep per-source results visible. |
| No practical guidance | Writing: three checks in the Discussion. |
| Text versus pictorial Moral Machine | Writing: one sentence in Section 3 and in Limitations. |

## 8. Schedule

Today is 1 December; the deadline is 4 January.

| Week | Dates | Work | Done when |
|---|---|---|---|
| 1 | 1 to 6 Dec | Section 2 decisions. Set up `paper/acl2027` from the current acl-style-files. Check that the build engine passes aclpubcheck on the template (tectonic is XeTeX). Sign off the outline and float designs. Start verifying the reference list. | Empty template passes aclpubcheck; outline approved. |
| 2 | 7 to 13 Dec | Float generator for the ACL layout (Table 2, Figures 1 to 3, appendix tables in two columns). `numbers.tex` and the claims ledger. Draft Sections 3 and 4. | All main floats build; Sections 3 and 4 drafted. |
| 3 | 14 to 20 Dec | Draft Section 5, Introduction, Related work, Discussion, Conclusion, Limitations, Ethical considerations. | Full main-text draft, at most 8 pages. |
| 4 | 21 to 27 Dec | Then a round of revisions. | Audits closed. |
| 5 | 28 Dec to 3 Jan | Final 8-page check, aclpubcheck, OpenReview profiles for every author, service contributor chosen. Upload by 2 January to keep a margin. arXiv version built with the `preprint` option and tested with pdfLaTeX, ready to post. | Submitted; preprint ready. |
| -- | 4 Jan | Deadline (AoE). Then 48 hours for metadata and checklist, and 1 week for profiles. | |

Week 4 tasks in detail:
- Appendices.
- Supplement build and scrub.
- Checklist answers.
- Independent number audit: every number checked against the tables.
- Citation audit: every reference checked against ACL Anthology, DBLP, arXiv or the publisher.
- A mock ARR review against the reviewer guidelines.

## 9. Writing rules

- Plain and direct: no em-dashes, no hype words, one term per measure, no internal codes or file names in the text.
- The paper presents an audit of deployed decision layers. It does not argue that classifiers should decide moral questions.
- Method, results and interpretation only. Problems are fixed, not narrated.
- Hedge only where the evidence calls for it, and with the reason stated. Per-source results without correction are worded as descriptive.
- Model names as in the analysis; sizes with how they are known.

## 10. Risks

- **Holiday weeks.** Weeks 4 and 5 fall over Christmas and New Year. Weeks 1 to 3 carry the drafting so the last two weeks are for audit and polish.
- **OpenReview profiles and ORCID for every author.** These are needed early; missing ones mean desk rejection.
- **Fonts.** Resolved: tectonic builds pass aclpubcheck. The arXiv source must also compile with arXiv's pdfLaTeX, so the preamble stays standard (no engine-specific packages); test an arXiv build in week 5.
- **Supplement size.** Checked in week 1.
- **Crowding.** 29 configurations in two-column floats need careful design; Table 2 is the anchor and figures show groups where single models crowd.
