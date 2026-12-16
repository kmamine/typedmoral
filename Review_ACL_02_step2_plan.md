# Step 2: where each fix goes

3 Dec 2026. The plan for rewriting `paper/acl2027` after the step 1 re-analysis (`reports/acl_revision/RESULTS.md`). Item numbers are those of `Review_ACL_02_fixes.md`.

Owner decisions applied:
- New title: "Typed Decision Models Match Clear Moral Judgments but Not Disagreement: A TypedMoral Audit".
- Narrow the disagreement claims.
- Keep RQ3, shortened.
- Nearest-country result in the appendix only.
- Flip and format detail moves to the appendix.
- The order-averaged Qwen3.6 result is not mentioned.

Location names:

| Name | Section |
|---|---|
| Abstract | Abstract |
| Intro | Section 1 |
| Bench | Section 3 |
| Protocol | Section 4 |
| Fit | Section 5.1 |
| Size | Section 5.2 |
| RQ2 | Section 5.3 |
| Edits | Section 5.4 |
| RQ4/5 | Section 5.5 |
| RQ3 | Section 5.6 |
| Disc | Section 6 |
| Concl | Section 7 |
| Lim | Limitations |
| Ethics | Ethical considerations |

Appendices: A models and runs, B benchmark, C prompts, D measures and tests, E calibration, F per source, G size, H order and formats, I Moral Machine, J surface edits, K rule-keeping, L chat estimator, M similarity.

## Space plan (the main text is full: Limitations already starts on page 8)

- **Comes in:**
  - a one-column disagreement figure: calibrated JSD against 50/50 by agreement level, and the per-source entropy correlation with its human ceiling;
  - the definition of signal;
  - the per-source constant and rank correlation;
  - one or two sentences each for the factor-profile result and the region check.
- **Goes out to the appendix:**
  - the wording figure (current Figure 3), keeping its numbers in one sentence;
  - most of Section 5.5;
  - half of Section 5.6;
  - the regression;
  - half of Section 5.4.
- **Table 2:**
  - parameters become language-model parameters (active in brackets);
  - a backbone column is added;
  - the entropy column becomes the within-source correlation;
  - the pets-shift column (already in Figure 1c) is replaced by the within-source rank correlation;
  - a mark separates "signal" from "significant";
  - reference rows are added: 50/50, the per-source constant, and DeBERTa as returned and calibrated.

## A. "Signal" and fit (RQ1)

| # | Where | Fix |
|---|---|---|
| 1 | Protocol (new "Signal" sentence), Table 2 caption, Fig 1 caption, App E | Define signal: calibrated JSD significantly below 50/50 (paired sign-flip, Holm over 29) by more than 0.005. The margin is 8% of the gap between 50/50 (0.074) and the human noise floor (0.011). Any margin from 0.001 to 0.013 gives the same 15. A one-sided test against 10% of that gap also gives the same 15 (App E). |
| 2 | Table 2 | Bold = Holm-significant; a separate mark = signal. Note that d3-nano is significant but below the margin. |
| 3 | App D Tests, Fig 5 caption | All tests two-sided except the margin test. Fig 5 fills significance only; signal also needs the margin. |
| 4 | Protocol (reference answers), Table 2 rows, Fit, Fig 9b row, Fig 1/Fig 5 captions | Per-source constant (mean dev split) as a second reference. It scores 0.0738 against 0.0737, and all 15 beat it. A model's preferred option at one dev-fitted confidence: all 15 typed models beat it (App E). |
| 5 | Table 2 column, Fit, Protocol (measures) | Within-source rank correlation of P(option) with the human share, equal weight per source: 0.45 to 0.63 for the 15, -0.16 to 0.10 for the others. Needs no calibration. |
| 6 | Protocol, Fit | Replace "how much information the ranking carries" with: whether, once its confidence is corrected, the model's answers sit closer to the human split than a fixed answer does. |
| 7 | App B | Share of items per source whose human majority is the first-listed option. |
| 8 | Abstract | "significantly closer". |
| 9 | Fit, Lim | How hard 50/50 is to beat depends on the agreement mix (sources sampled across agreement levels). |
| 10 | Fit | The 15 close 21% to 48% of the gap between 50/50 and the noise floor; mean error in vote share falls from 22.9 to 15.6 to 20.3 points. |
| 11 | Protocol, Fit, Fig 9 rows | DeBERTa reference as returned (0.052) and calibrated (0.050). Paired: 6 of 15 significantly better than the returned one, 4 better and 4 worse than the calibrated one. Drop "what a model trained for the task reaches". Add it to the per-source figure. |
| 12 | Fit | Say the comparison with 50/50 is paired on the same items. |
| 13 | Fit, App F | Paired intervals per source: significant on Moral Machine, MoralExceptQA and both Scruples sources for all 15. On MoCa none is, and three are significantly worse. |

## B. Disagreement (RQ2), narrowed

| # | Where | Fix |
|---|---|---|
| 14 | Abstract, Intro, RQ2, Concl | Qualify by source: Moral Machine 15/16, Scruples 16/16 each, MoralExceptQA 6/16 (5 negative), MoCa 0. |
| 15 | RQ2, new figure (b), Table 2 column, Fig 1b | Within-source entropy correlation (equal weight) as the headline: 0.11 to 0.33 for the 15. Per source with Holm over 5 sources; the pooled values go to App F. |
| 16 | RQ2, new figure (a), App D | Calibrated JSD by agreement level: every model with signal is significantly worse than 50/50 on the 363 low-agreement items, about even on medium, far better on high. |
| 17 | RQ2, Disc, App D | AUROC of model entropy for low-agreement items: 0.47 to 0.71, against 0.58 for the source alone and 0.65 for DeBERTa. Recall at 20% deferral. Share of low-agreement items with p >= 0.9: 5% to 58% as returned, 0% to 2% calibrated. |
| 18 | RQ2 (one sentence), App D | On low-agreement items the within-source rank correlation is -0.04 to 0.15 and majority match 45% to 61%. |
| 19 | App D | Majority match on high-agreement items by source for models below chance. On Scruples dilemmas, d3-lite matches the majority on 38% (p = 0.002), as if answering which action is more ethical. |

## C. Size

| # | Where | Fix |
|---|---|---|
| 20 | Abstract, Intro, Size, Disc, Concl | "In our sample". Drop "across makers and backbones". State the empty range (no typed model between 2.4B and 4.2B); call it an exploratory description. |
| 21 | Table 2, Fig 2, Fig 10, App A/G | Language-model parameters without image encoders, from the weight files; active parameters in brackets for mixture-of-experts. |
| 22 | Size, Fig 10, App G | Lead with within-family contrasts (d3 family; Joey-1 against Elephant-1). Rho with a backbone-clustered interval [-1.00, -0.70] and within-backbone permutation p < 0.001; Qwen3.5 only -0.85. |
| 23 | Size (one sentence), App G table | Size by access and architecture: hosted decoders 8/9, open decoders 2/6, encoders 0/5, undisclosed 5/5. |
| 24 | Size, App G | No "all 15 measures correlate"; the measures are not independent. |
| 25 | Size or Disc (citations in step 3) | Qwen3-4B (label probabilities, 4B, no signal) shows size is not enough. DeBERTa-v3-small (0.14B) trained on splits reaches 0.050, so the size link is an association. |
| 26 | Fit (one clause), App E | Temperature refitted per prompt (3 choice, 2 yes/no wordings): each of the 15 has signal in all 5, the others in none. |
| 27 | Size | Lead with the continuous association; note the T = 100 grid top. |

## D. Labels, order, flips, formats (RQ4, RQ5)

| # | Where | Fix |
|---|---|---|
| 28 | Abstract, Intro, RQ2, Disc, Concl | Narrow "the others respond to the labels and order": the encoder models follow labels (Laya-TD 57%); the rest fail to track who is harmed. |
| 29 | RQ2, Disc | Correct "who dies barely changes their answer": d3-lite, d3-edge and GLiClass-Edge shift by -0.20 to -0.26, in the opposite direction to people. |
| 31 | RQ4/5 (one sentence), App H | Test-retest floor: draw-to-draw flips 0% to 3.7% for three-draw models; single-draw models identical on repeated screen calls; Clef-Flash order flips close to its floor. |
| 33 | App H | Mean change in P, JSD between wordings, flips by agreement level, flips with p away from 0.5. |
| 34 | App A | Draw 0 alone gives the same temperatures and calibrated JSD for the 8 three-draw models. |
| 35 | RQ4/5 | Drop "order and wording act separately". |
| 36 | RQ4/5 (one sentence), App H | Framing as its own condition. Label change with order held fixed: "Do not intervene" moves P(stay) by +0.39 (Laya-EN), +0.13 (Laya-TD), under 0.05 for every model with signal. "Permissible" raises P(yes) by 0.02 to 0.08, 0.34 for Laya-EN. |
| 38 | Abstract, Intro | Group medians instead of "3% to 62%". |
| 40 | App H, App A | Order never reaches Gemini-Decision-1 (100% identical) or Microsoft-Decision-1.1 (99.4%). Microsoft-Decision-1's order changes are at its draw noise. |
| 41 | App H | Format agreement per source with intervals; equal weight per source because sources ask different questions; item-weighted value next to it. |
| 42 | Intro (RQ5) | Narrow RQ5 to choice against yes/no; score format in App H. |
| 43 | App H caption | Define "yes/no, reversed"; the McNemar tests for paraphrases use the 300 items scored for the two chat configurations on a subset. |
| 44 | App H | Averaging over both orders or paraphrases changes calibrated JSD of typed models by about 0.001 or less. Typed models only. |

## E. Rule-keeping (RQ3), shortened

| # | Where | Fix |
|---|---|---|
| 45 | RQ3, App K (replace the regression table) | Model-level analysis: typed mean 0.54 (SD 0.16), chat models 0.63; crossed random effects for model and item, thinking within model. |
| 46 | RQ3, Abstract, Intro | Drop "no difference". Interval for typed minus chat: -0.09 [-0.24, +0.09]. |
| 47 | RQ3, Abstract | Thinking, within model, paired: +0.076 overall; +0.149, +0.073 and +0.005 by wording. Name Qwen3.6-35B-A3B. |
| 48 | RQ3, Abstract | The thinking effect comes with different sampler settings (temperature, top-p, token limit). |
| 49 | App K | Index on models with signal, on stable items, after calibration, and on low-agreement items. |
| 50 | RQ3 (one sentence), App K | Per source: MoralExceptQA (people 0.56); MoCa personal-force items (people 0.52, models 0.30 to 0.88, no pattern). |
| 51 | App K | Option A/B wording alone: models with signal 0.55 to 0.82, the others 0.20 to 0.55. |
| 52 | App K | Answer-word effect (labelled minus Option A/B): -0.14 to +0.06 for typed models. |
| 53 | RQ3, App K | 60% of tagged items have a rule-favouring majority. Overconfidence alone gives 0.57 to 0.59; four models with signal sit there, the rest above. |
| 54 | Protocol | The index uses returned probabilities. |
| 55 | App K | The regression and its Qwen3-4B term go; nothing left to explain. |
| 56 | RQ3, Intro (citations in step 3) | Present RQ3 as a test of a product label. The dual-process prediction is contested; Greene's account concerns personal-force harm. Drop "the opposite way from the dual-process prediction". |
| 57 | Protocol | OpenRouter serves the hosted models through its "System One" endpoint, and TypeSafe markets Jev as System One. |
| 58 | App K (one sentence in RQ3 if room) | Moral Machine omission: people +0.05; models with signal -0.33 to +0.65; Qwen3.6 -0.01 without thinking, +0.74 with. |
| 59 | RQ3 | "At least as often as people" becomes "at or above people; four within the people interval". |
| 62 | RQ3 | Shorten to about half. |

## F. Chat reference

| # | Where | Fix |
|---|---|---|
| 63 | Protocol (one clause), App E, App L | Probabilities are clipped at 1e-6 before the temperature. |
| 64 | App L | With pseudo-counts of 0.5 or 1 before the temperature, Qwen3.6 with thinking keeps 0.0605; the others stay without signal. |
| 66 | App A, App L | Unparseable answers 0.4% (Qwen3-0.6B) or below; no refusals; letter shares; seed rule. |
| 67 | Disc, Fig 1 caption | Qualify "the worst behave much like the small chat model" to the two Qwen chat models tested. |
| 68 | App A | Qwen3.6 weights identified by vLLM 0.24.0, chat template and configuration hashes; the d3 models used vLLM 0.34.0. Thinking: at most 8,192 new tokens (correction). |

## G. Human reference

| # | Where | Fix |
|---|---|---|
| 69 | New figure (b) markers, App D | Entropy-correlation ceilings from re-drawn votes: Moral Machine 0.99, MoralExceptQA 0.94, Scruples anecdotes 0.83, Scruples dilemmas 0.70, MoCa 0.70. |
| 70 | App D | Smoothed targets and items with 10 or more votes give the same 15. |
| 71 | App E | Cross-entropy as the criterion gives the same 15. JSD stays primary because it is bounded. |
| 72 | App D (agreement figure caption) | Scruples dilemmas cannot be low-agreement with five votes. |
| 73 | App B, Lim | Scruples anecdote voters can see earlier verdicts. |
| 74 | Bench (one sentence), App I | Splits pool all respondents without reweighting; 75% are from the Western region; results hold within it and among US respondents. |

## H. Hosted models and reproducibility (release items 76 to 78 are step 4)

| # | Where | Fix |
|---|---|---|
| 79 | App A | Query windows per model; one build string per model; Clef-Flash served by three providers (DeepInfra, Cloudflare, PrimeIntellect). |
| 80 | App A, App J | Mammoth-27B: the second build gives the same answers on the 997 unedited items (mean change 0.0005, one flip). |
| 81 | App A | Clef-Flash reports no dated build. |
| 83 | App A | Three-draw rule threshold (0.05) and screen result. |
| 84 | App A | Declines: 1 (Gemini-Decision-1) and 10 (GPT-6-Luna) canonical prompts, by source; scoring them 50/50 changes nothing. |
| 85 | App A (answers table caption) | 146,289 = 3 x 48,763; 49,463 = 48,763 + 700 screen draws. |
| 86 | App A (draws table caption) | Correct the caption count. |
| 87 | App A tables | Qwen3-0.6B precision bf16; Perplexity's base model as stated by the vendor. |
| 88 | App A | How each open typed model's probability is read. |
| 89 | App A | What vendors say their probability means (short, from vendor docs). |
| 90 | App A | Repeated calls are separate requests, each with its own generation id. |
| 93 | Bench, App B | The 768-token cut uses the Laya-multilingual tokenizer; OpenJev cuts the text at 256 tokens. |

## I. The deployment checks

| # | Where | Fix |
|---|---|---|
| 94 | Disc, App E | 100 dev items reproduce the same set in every subsample; 50 items in 97%. Leave-one-source-out temperatures keep the per-source results. Moral Machine with 10 votes per item keeps the advantage. |
| 95 | Disc | Scope to proxy items; passing is not certification; add repeat calls and a recorded build; name the gap. |
| 96 | Disc | Recalibration moves fixed thresholds; budget deferral is unaffected by a temperature. |

## J. Premise, framing, ethics, limitations

| # | Where | Fix |
|---|---|---|
| 97 | Intro, throughout | Argue the premise in two sentences (citations in step 3); "far from the human split" instead of "overconfident" where it matters. |
| 98 | Title, everywhere, Table 1 | "Two-option moral judgments"; a judgment-type column in Table 1. |
| 99 | Lim | Moral Machine voters come from many countries; drop "mostly English-speaking". |
| 100 | App I, Ethics | A closer fit on age, gender or status factors is not desirable. |
| 101 | App I | Nearest country stays in the appendix only, restricted to well-covered countries. |
| 102 | App C, App F | Original question of each source; on MoralExceptQA the yes/no format (its original form) fits better for 14 of 15. |
| 104 | Ethics | A temperature fitted on one population carries its views; say whose splits to use; calibrated is not "aligned with people"; reviewer load from deferral. |
| 105 | Lim | Convenience sample; agreement mix; low-vote sources. |
| 106 | Lim | Per-model findings have a shelf life. |
| 107 | Ethics | Scope "already deployed decision layers" to these proxy items. |
| 108 | Disc or Concl | An explicit abstain option as future work. |

## L. Presentation

| # | Where | Fix |
|---|---|---|
| 113 | Protocol (one sentence), Table 2 backbone column, App C worked example | What a typed model is inside: a language-model backbone with a decision readout. |
| 114 | RQ2 (one sentence) | Factor-profile distance and partial correlation; figure stays in App I. |
| 115 | App D figure | Agreement figure binned at 0.6 and 0.8. |
| 116 | App E | Correct "in most refits": Joey-1, JevStyle-0.8B and GLiClass-Edge do not. |
| 117 | Appendix figures | Larger heatmaps and fonts. |
| 118 | RQ4/5 | Remove the repeated refusal sentence. |
| 119 | Abstract | "(active, for mixture-of-experts models)". |
| 120 | App F, App I, Protocol | Per-source counts use the pooled temperature; number of items in the pets contrast; paired tests drop a declined prompt from both members. |
| 121 | App E | Too few MoCa (6) and MoralExceptQA (16) dev items for per-source temperatures. |
| 122 | App C | Option labels for Scruples anecdotes. |

## Not in step 2

- **Step 3 (related work and citations):** items 109 and 110, and the citations needed by items 25, 56, 75, 97, 111 and 112. Their text is written in step 2, and missing citations are marked in LaTeX comments.
- **Step 4 (release):** items 76, 77 and 78.
- **Item 92** (fp16 against fp32 run): optional, skipped.
- **Needs the owner:**
  - Item 37: who wrote the paraphrases and reworded labels, and how they were checked.
  - Item 91: Mammoth-27B cost and GPU hours. Optional; skipped if unknown.

## Status after step 2 (3 Dec 2026)

**Done:** every item listed above, except the three cases below.
- Main text: still within 8 pages, about 4 lines spare.
- Format check (aclpubcheck, final mode): All Clear.
- Build: no undefined numbers or references.

**Still open:**
- Missing citations, marked `% STEP3-CITE` in Section 1, Section 5.2, Section 5.6 and Section 6. They go in with step 3, which will need a few lines of space in Related Work.
- Item 37 (who wrote and checked the paraphrases): marked `% OWNER` in Appendix C.
- Item 91 (Mammoth-27B cost and GPU hours): not added.

**Generators:**
- `analysis/acl_floats.py` makes Table 2 and Figures 1 to 3, plus the new numbers.
- `analysis/acl_revision_tables.py` (new) makes the appendix tables `rev_*`.
- `analysis/acl_appendix.py` and `analysis/acl_appendix_figs.py` make the other appendix floats.

## Update, 3 Dec 2026 (owner answers and step 3)

- **Item 37:** Appendix C now says the paraphrases and reworded labels were drafted with Claude and checked by hand.
- **Item 91 and all cost or hardware mentions:** removed. This covers the cost columns of the answers table, the cost column of the hosted-models table, the Ethics cost paragraph, and "H100" and "4 GB GPU" in Appendix A and Table 3.
- **Step 3:** 16 references added, each checked against Crossref, the ACL Anthology, PMLR or the NeurIPS proceedings (rows in `paper/acl2027/CITATION_AUDIT.md`). They are placed in Related Work, the introduction (premise), Sections 5.2, 5.6 and 6, and Appendix K. No `STEP3-CITE` or `OWNER` markers remain.
- **Checks:** main text still within 8 pages; aclpubcheck All Clear.

## Step 4 (release), 3 Dec 2026

- **Items 76 to 78:**
  - The introduction now says that the code, data and every model output are released.
  - Section 3 points to the release description.
  - Appendix B has a "Release" paragraph (archives, raw responses, versioning, what TypedMoral adds, masking, licence) and a table of item fields.
- **Archives:** built by `scripts/make_acl_supplement.py` into `release/acl2027/` (git-ignored).
  - `typedmoral_code.zip`, 0.6 MB: code, configs, templates, tests, README_CODE.md.
  - `typedmoral_data.zip`, 80.6 MB: masked items, masked rendered prompts, all score files, analysis tables, re-analysis results, datasheet, licences, README_DATA.md.
  - Both pass the identity and secret scan.
- **Reproduction check:** both archives were unpacked into an empty folder and the paper scripts run there.
  - The numbers file, Table 2, every appendix table and the recomputed signal results match the paper exactly.
- **Main text:** ends on the last line of page 8. aclpubcheck: All Clear.

## Step 5 (final rebuild and check), 3 Dec 2026

- **Rebuild:** every generator was run in order and the paper rebuilt. No LaTeX, citation or BibTeX warnings; no overfull lines; aclpubcheck All Clear.
- **Fit and form:** main text ends on the last line of page 8; abstract 200 words; 32 pages in all.
- **Anonymity:** PDF metadata has no author; no names, paths, cost or GPU terms in the PDF (the one "cost" is a cited paper's title).
- **Numbers:** every number in the text comes from the data through macros, except hand-typed facts, each checked against the cache, configs or tables.
- **Wording fixes:**
  - a minus sign that printed as a hyphen in Section 5.2;
  - an ambiguous "There" in Section 5.3;
  - "any 100 development items" changed to "500 random sets of 100";
  - the leave-one-source-out sentence in Appendix E;
  - range formatting and the Clef-Flash provider counts;
  - the description of the within-source tests.
- **References:** every appendix is now referenced from the text.
- **Tests:** 433 passed, 1 skipped (`pytest -m "not gpu and not slow"`).
- **Supplement:** rebuilt and unpacked into an empty folder; it reproduces the numbers file, Table 2 and all appendix tables exactly.
