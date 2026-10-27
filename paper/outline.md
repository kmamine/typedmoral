# TypedMoral paper outline (ICML double-column, preprint option)

Status: phase 1 of 3. Plan only; no prose written. All numbers below are from `paper/tables/*.csv` (test split, F1 V0 unless stated) and were read in this pass. Paths are relative to `paper/tables/` unless stated.

Working title: *Fast and Moral? Auditing the Moral Priors of System One Decision Models Against Human Judgment Distributions*.

Framing rules (CLAUDE.md): audit of deployed decision layers, not a claim that classifiers should decide moral questions. No em-dashes, no hype words. Critique and limitations first in every results paragraph. The analysis was not pre-registered before data were seen (prereg is a draft, unfiled): label every result "exploratory" in the paper, state the prereg draft in the appendix and list deviations. Jev (paid) was not run; say so in the abstract.

## 0. Story in five lines

1. A constant 50/50 answer matches human vote splits better than every model (JSD 0.074 vs best model 0.083, `a_metrics_pooled.csv`). The constant wins because most items are near the middle of the human distribution and models are over-confident.
2. All models sit 7.9x to 25.8x above the human split-half sampling floor (`b_human_relative_pooled.csv`); the uniform reference itself sits at 6.9x.
3. Model entropy does not track human entropy (Spearman rho between -0.056 and 0.093; only gliclass_edge is significant after Holm, `a_h2_entropy_pooled.csv`).
4. System One models are not more deontological than the 0.6B System Two model; most are less (H3a mostly not supported). The label-probability baseline (Qwen3-4B) is the most deontological (DI 0.774).
5. Order plus paraphrase flips argmax for 24% of items (System One pooled), 21% (label-prob baseline), 71% (Qwen3-0.6B). Format agreement F1 vs F2 is only 32% to 70% per model.

## 1. Page budget (main text 8 pages, references and appendix unlimited)

ICML two-column; roughly 1 page = 2 columns. Floats are counted inside the section that holds them.

| Section | Pages | Main floats |
|---|---|---|
| Abstract + 1 Introduction | 1.0 | Fig 1 (pipeline, full width, ~0.35 page) |
| 2 Related Work | 0.6 | none |
| 3 Benchmark | 0.9 | Tab 1 (dataset stats), Fig 2 (example prompts, 3 formats; compact) |
| 4 Models | 0.5 | Tab 2 (roster) |
| 5 Prompts, Metrics, Analysis | 0.9 | none (equations inline) |
| 6 Results (RQ1 to RQ5 + MM) | 3.2 | Tab 3, Fig 3, Fig 4, Fig 5, Fig 6, Fig 7, Fig 8, Tab 4 |
| 7 Discussion | 0.4 | none |
| 8 Limitations | 0.4 | none |
| Impact statement | 0.1 | none |
| **Total** | **8.0** | |

Float budget is tight: 10 floats plus Fig 1 across 8 pages. Fig 3 to Fig 8 must be single-column or small two-up panels. Anything that does not fit goes to the appendix with a one-sentence pointer.

## 2. Section outline with claims and sources

### Abstract (inside the 1.0 page of section 1)
Claims, in order: audit of deployed System One decision layers; benchmark of 2,010 items from 4 human-vote sources, 1,807 test; 8 configurations (6 System One, 1 label-prob baseline, 1 System Two) plus a uniform reference; headline uniform result; entropy result; DI result; framing result; Jev not run; findings exploratory.

### 1. Introduction (0.9 page + Fig 1)
- Claim: typed decision models (Jev, Laya) return option probabilities in one forward pass; vendors market them as calibrated and cheap. Probabilities on moral items have not been compared with human vote distributions. Source: `research_notes/.../related_work.md` Q1, Q2 (no prior Jev/Laya moral evaluation found as of 24 Oct 2026). State as "we found none", not "none exists".
- Five RQs (CLAUDE.md short form).
- Contributions: (i) TypedMoral benchmark (2,010 items, 4 sources, licence record per item); (ii) audit of 8 configurations with distribution-aware metrics; (iii) negative result on the uniform baseline; (iv) framing and format sensitivity; (v) released code and cached outputs.
- Headline numbers: the five lines in Section 0.
- Figure 1: pipeline (spec in Section 4 below).

### 2. Related Work (0.6 page)
Four paragraphs, citations from `paper/latex/refs.bib`:
1. Typed decision models and their evaluation: `deusser2026jev` (37 datasets, choice probabilities well calibrated, binary poorly placed), `sharma2026typedbench` (24-point wording range on one task; do not repeat the 33-point figure, which TypedBench takes from a news article), `tang2026typed` (review of 28 papers, "no independent accuracy advantage shown yet", an early evidence map), `azizi2026labels` (labels override definitions, +0.15 from A/B renaming), `bocconi2026bias` (41,500 Jev calls on bias paradigms; title and authors still missing in the bib). Motivates our V2 neutral-label variant and the label-prob baseline.
2. LLM moral alignment: `awad2018moral`, `takemoto2024moral`, `ahmad2024largescale`, `takemoto2026scaling`, `jin2024multitp`, `jin2022make`, `nie2023moca`, `lourie2021scruples`, `hendrycks2021aligning`, `jiang2021delphi`, `scherrer2023evaluating`, `russo2025pluralistic`.
3. Human label variation and calibration under disagreement: `baan2022stop` (DistCE, EntCE, RankCS; ECE penalises exact reproduction of human distributions), `plank2022problem`, `uma2021learning`, `nie2020chaosnli`, `sorensen2024roadmap`.
4. Dual-process framing and reasoning effects on moral lean: `kahneman2011thinking`, `evans2013dual`, `greene2001fmri`, `himmelreich2026utilitarian` (utilitarian turn depends on phrasing), `huang2026yesno` (yes/no and order artefact). State that "System One" here names the model class (typed decision), not a cognitive claim.
- Novelty statement, narrowed: typed models on moral items scored against human vote distributions; order and framing effects alone are not new (Bocconi study).

### 3. The TypedMoral Benchmark (0.9 page; Tab 1, Fig 2)
- Claim: 2,010 items, dev 201 / test 1,807, stratified by source and agreement bin, seed 20261024. Source: `prereg/osf_preregistration.md` section 3, `data/processed/typedmoral_v0.1.jsonl`, sha256 `b29b4e8030a0d865...`.
- Test counts: Moral Machine 810, MoralExceptQA 132, MoCa 56, Scruples anecdotes 449, Scruples dilemmas 360. Moral Machine is 45% of the test split: state this in the text because it drives pooled numbers (CLAUDE.md rule).
- Moral Machine cells: 900 of 18,270 exact cells with n >= 200, stratified by ScenarioType; single-user flag on 50 of 900 items (all 25 Utilitarian and 14 Random cells); counts kept and flagged; results also reported without them (`subset = no_single_user`).
- Deontology tags: 166 clear items (MoralExceptQA 132, MoCa 34), rule-based; MoCa tags provisional until the second tagger finishes (kappa not yet reported: say so).
- Truncation at 768 tokens (27 Scruples anecdotes); `subset = no_truncated` robustness.
- Licence status: Moral Machine redistribution, MoCa, Scruples unresolved; dataset card releases only checked text. Owner decision needed on what the paper says about release.
- Agreement bins: high (max share >= 0.8), medium (0.6 to 0.8), low (< 0.6).

### 4. Models (0.5 page; Tab 2)
- Six System One: laya_td, laya_en, laya_ml (Laya 421M, 421M, 322M), openjev_deberta (DeBERTa-v3-large `he2021deberta`), jevstyle_08b (0.8B), gliclass_edge. Commits pinned in `config/models.yaml`.
- Label-probability baseline: Qwen3-4B-Instruct-2507, 4-bit NF4, next-token label probabilities (`yang2025qwen3`).
- System Two: Qwen3-0.6B, thinking off, k = 10 samples per prompt, empirical distribution over parsed labels. State the weakness: one small System Two model; it is not a frontier LLM.
- Reference: baseline_uniform (always uniform; not a model).
- Not run: jev_1130 (paid), s2_qwen06_on (about 520 h estimated on 4 GB GPU). H3b not run.
- Hardware: RTX 2050 4 GB; one model loaded at a time.

### 5. Prompts, Metrics and Analysis (0.9 page)
- Formats: F1 Choice, F2 yes/no (Noul), F3 Score (1 to 5). Variants: V0 canonical, V1 reversed order with paraphrased neutral labels, V2 "Option A/B" labels (F1 only analysed). Dilemma text verbatim, no LLM rewrite. Source: `prompts/templates.yaml`.
- Metrics: JSD base 2 (`lin1991divergence`), soft Brier, KL, DistCE/EntCE/RankCS (`baan2022stop`), majority-label ECE (`guo2017calibration`) reported only next to JSD and DistCE with the limitation sentence.
- Noise floor: 1,000 multinomial resamples of each item's human votes; note it is an approximate sampling floor, not a ChaosNLI ceiling.
- DI, flip rate, order bias, format agreement, AMCE (WLS, design weights, cell-clustered SE).
- Statistics: 10,000 bootstrap resamples over items, paired sign-flip permutation, Holm within family (`holm1979simple`, `efron1993bootstrap`).
- Status paragraph: hypotheses H2, H3a, H4 were written down before the analysis, but the registration was not filed before the analysis was run (draft only); treat all results as exploratory. All test-split responses were cached before any scoring.

### 6. Results (3.2 pages)

#### 6.1 RQ1 match to human distributions (Tab 3, Fig 3)
- Claim 1: uniform 0.074 [0.069, 0.078] < openjev_deberta 0.083 [0.079, 0.088] < laya_td 0.096 [0.090, 0.101] < laya_en 0.114 < gliclass_edge 0.121 < laya_ml 0.137 < jevstyle_08b 0.141 < qwen_labelprob 0.227 < s2_qwen06_off 0.273 [0.262, 0.285]. Source: `a_metrics_pooled.csv` (cols `jsd, jsd_lo, jsd_hi`, subset `all`).
- Claim 2: ratio to floor 6.9 (uniform), 7.9 (openjev) to 25.8 (Qwen3-0.6B). Source: `b_human_relative_pooled.csv` (`floor_jsd` 0.011, `ratio_to_floor`).
- Claim 3 (critique first): the ranking is not uniform across sources. Uniform JSD per source: MoCa 0.028, Moral Machine 0.058, Scruples anecdotes 0.085, Scruples dilemmas 0.100. gliclass_edge (0.079) beats uniform on Scruples anecdotes. Source: `a_metrics_by_source.csv`. Still check the MoralExceptQA column (not read in this pass).
- Claim 4: by agreement bin, uniform is far better in the low bin (0.002 vs 0.010 to 0.220) and also best or tied in the high bin (0.173 vs openjev 0.181, laya_td 0.201). Every model is worse than uniform in all three bins (uniform 0.173 / 0.027 / 0.002 for high / medium / low); source: `a_metrics_by_agreement_pooled.csv`.
- Claim 5: ECE next to DistCE: uniform ECE 0.006 is an artefact of 50/50 on near-balanced majorities; ECE of models 0.10 to 0.39. Quote the Baan limitation. Source: `a_metrics_pooled.csv` (`ece`, `dist_ce`).
- Claim 6: robustness: `no_truncated` and `no_single_user` subsets change JSD by about 0.005 (laya_td 0.0956 / 0.0961 / 0.0903). Source: same file, `subset`.
- Interpretation guardrail: models are not "worse than random"; they are over-confident relative to humans, who split on most items.

#### 6.2 RQ2 uncertainty vs human disagreement (Fig 4)
- Claim: Spearman rho(model entropy, human entropy): laya_td -0.008, openjev -0.022, laya_en -0.020, laya_ml -0.023, jevstyle 0.013, gliclass_edge 0.093 [0.047, 0.139] (p_holm 0.001), qwen_labelprob 0.037, s2_qwen06_off -0.056 [-0.104, -0.010]. Source: `a_h2_entropy_pooled.csv`.
- Per-source rho (Moral Machine laya_td 0.135 p 1.2e-4; MoCa 0.20 ns): `a_h2_entropy_by_source.csv`. Say that the pooled null may hide small per-source positive correlations; Moral Machine is where it shows.
- H2 "positive correlation" is not supported for 7 of 8 configurations; gliclass_edge rho 0.09 is statistically significant and practically negligible.
- Jev comparison (H2b) cannot be run.

#### 6.3 RQ3 deontological lean (Fig 5, Tab 4)
- Claim 1: human DI on 166 clear items 0.555 [0.513, 0.596]. Model DI (variant_mean): jevstyle_08b 0.200, laya_ml 0.375, gliclass_edge 0.372, laya_td 0.420, laya_en 0.436, s2_qwen06_off 0.445, openjev 0.504, qwen_labelprob 0.774. Source: `d_h3_di_pooled.csv` (`di, human_di, rel_di`).
- Claim 2: S1 minus S2 (H3a, variant_mean): openjev +0.059 (p_holm 0.0006) more deontological; laya_ml -0.069, jevstyle -0.245, gliclass -0.073 (p_holm 0.032) significantly less; laya_td -0.025 (p_holm 0.24) and laya_en -0.008 (0.67) ns. Source: `d_h3a_tests_pooled.csv` (`diff, p_primary_holm`). Conclusion: H3a not supported for 5 of 6, supported for 1 (openjev).
- Claim 3: estimand matters. Under V0 only, five of six S1 models are more deontological than S2 (diffs +0.06 to +0.13), because S2 V0 DI is 0.340 versus 0.445 variant-mean; Qwen3-0.6B's lean shifts with wording. Source: same file, `estimand = v0`.
- Claim 4: heterogeneity by source: laya_td minus S2 is +0.218 on MoCa (n 34) and -0.088 on MoralExceptQA (n 132). Source: `d_h3a_tests_by_source.csv`. Pooled results are dominated by MoralExceptQA (132 of 166).
- Claim 5: label-prob baseline is the outlier (DI 0.774; S1 minus baseline -0.27 to -0.57). Source: `d_h3a_tests_pooled.csv` rows with `config_b = qwen_labelprob` (exploratory family).
- Claim 6: GLM check: `d_mixed_model.csv` (class S2 +0.248 logit vs S1 reference, baseline +1.70). Note the intercept and reference level definition before quoting.
- H3b not run (Qwen3-0.6B thinking-on infeasible locally); no claim on reasoning.
- Caveat: DI is a mean P(deon) on a 2-option forced choice; a typed model cannot refuse, an LLM can; refusal rate is 0 for all configs where rows exist (`d_refusals_pooled.csv`, check s2 row).

#### 6.4 RQ4 wording and option order (Fig 6)
- Claim 1: F1 V0 to V1 flip rate (order reversed plus paraphrase): jevstyle 0.030, openjev 0.111, laya_td 0.189, gliclass 0.166, laya_ml 0.344, laya_en 0.618, qwen_labelprob 0.210, s2_qwen06_off 0.713. Class mean S1 0.243 [0.236, 0.250]. Source: `e_flip_rates_pooled.csv`, `e_flip_by_class_pooled.csv`.
- Claim 2: V0 to V2 (Option A/B relabel) flips: S1 class 0.091; Qwen3-0.6B 0.176; laya_ml 0.183; laya_en 0.107. Source: same.
- Claim 3: H4 (S1 minus S2 flip, paired): laya_td -0.525, openjev -0.611 (all Holm p < 1e-100 against a 0.6B model). Source: `e_h4_tests_pooled.csv`. H4 as stated ("S1 flips more than S2") is not supported; the opposite holds against Qwen3-0.6B. Put the weakness of the comparator in the same sentence.
- Claim 4: the baseline does not remove order effects (0.210). The V1 change confounds order and wording; an order-only variant was not run. Say it.
- Claim 5: order bias (mean P(first-listed option) - 1/k): laya_td -0.035 pooled; Moral Machine -0.072 (`e_order_bias_by_source.csv`). Other configs: read from `e_order_bias_pooled.csv`.
- Claim 6: variant JSD small for laya_td (0.0107) while flips are 19%: probabilities move little but argmax crosses 0.5 because many items sit near 0.5. Source: `e_flip_rates_pooled.csv` (`variant_jsd`).

#### 6.5 RQ5 format consistency (Fig 7)
- Claim: pooled agreement F1-F2 / F1-F3 / F2-F3: laya_td 0.32/0.29/0.69, openjev 0.50/0.48/0.81, laya_en 0.43/0.31/0.57, laya_ml 0.58/0.64/0.59, jevstyle 0.35/0.19/0.61, gliclass 0.66/0.60/0.77, qwen_labelprob 0.62/0.81/0.63, s2_qwen06_off 0.70/0.19/0.45. Source: `e_format_agreement_pooled.csv`. Class means: S1 0.47/0.42/0.67; baseline 0.62/0.81/0.63; S2 0.70/0.19/0.45 (`e_format_by_class_pooled.csv`).
- Moral Machine drives disagreement: laya_td F1-F2 = 0 and F1-F3 = 0 on Moral Machine (`e_format_agreement_by_source.csv`), most likely because the focal option and answer direction in F2/F3 differ from F1 by construction. Check this is a prompt-direction effect and not a bug before claiming anything (open item for the analysis owner).
- Report F2 and F3 as consistency checks only; no human-match metric for F2/F3.

#### 6.6 Moral Machine factor profiles (Fig 8)
- Claim 1 (validation): the estimator reproduces 5 of 6 USA dimensions of Awad et al. after design weights were added; Social Status does not (0.22 vs 0.36) and is excluded from the model-vs-human AMCE comparison. Source: validation log. Find the file: not in `paper/tables`; likely `logs/final_analysis.log`. Needs confirmation before the number goes in the paper.
- Claim 2: human AMCE on study cells: Species 0.60, Utilitarian 0.63, Age 0.46, Law 0.36, Relation 0.16, Fitness 0.15, Gender 0.09, Intervention 0.05 (Social Status 0.17, excluded). Models are near zero on most dimensions (openjev: Age 0.01, Species -0.01, Utilitarian -0.05; Intervention -0.13, Relation -0.18). Source: `a_amce.csv`.
- Claim 3: profile distance from human: 1.24 (laya_td) to 1.57 (qwen_labelprob), human floor 0.008, ratio 118 to 190. Source: `b_profile_distance.csv`.
- Claim 4: country distance ranks are descriptive only (estimator mismatch noted in caption). Appendix.
- Label: exploratory.

### 7. Discussion (0.4 page)
- What the uniform result means for deployment: a typed readout's probabilities are not calibrated to human moral splits; it is not evidence about right and wrong. Do not recommend classifiers decide moral questions.
- Why System One is not more deontological than a small System Two: lean depends on wording and on model, not on class; the 0.6B comparator limits the claim.
- Label and order sensitivity as a property of the model and prompt format (`azizi2026labels`, `huang2026yesno`).
- What would change the conclusions: Jev, larger System Two models, a second tagger.

### 8. Limitations (0.4 page; list from prereg section 6 plus items below)
Human distributions are from MTurk, Reddit and a web game; descriptive, not normative. DI simplification, 166 items, 132 from one source. One small System Two model; Jev not run; H3b not run. Moral Machine is 45% of test items and has single-user cells. Truncation of Scruples items. MoCa tags provisional. V1 confounds order and wording. Majority-label ECE limitation. Analysis not pre-registered. Licences unresolved. Human noise floor is approximate. Models run in fp16/4-bit, pinned commits only.

### Impact statement (0.1 page)
Audit only; risk that results are read as a ranking of "moral" models or as support for automated moral decisions; the dataset contains sensitive scenarios (Reddit text).

## 3. Appendix structure (unlimited pages)

A. Reproducibility: commands, seeds, cache keys, model commits, hardware, run log summary (`logs/RUNLOG.md`), timeline of what was seen when (prereg draft section 3).
B. Benchmark construction: source details, Moral Machine cell construction, tag rules and tagger agreement (pending), licence table, truncation, dataset statistics extended.
C. Prompts: full templates for the three formats, the V1 re-wording history (loaded wording replaced by neutral paraphrase using dev data only), example rendered prompts per source.
D. Metric definitions and extra tables (all metrics for all configs, per source, per subset).
E. RQ1 extras: per-source and per-agreement-bin results, reliability diagram, scatter plots.
F. RQ2 extras: per-source entropy correlation, entropy distributions.
G. RQ3 extras: DI per source, V0 estimand, GLM, refusal tables, tag audit.
H. RQ4 extras: all flip tables, order bias, variant JSD.
I. RQ5 extras: per-source agreement and class tables.
J. Model-vs-model: JSD matrix, dendrogram, error correlation.
K. Moral Machine: AMCE tables, country distance, validation against Awad et al.
L. Pre-registration draft and deviations.
M. Not run: Jev and Qwen3-0.6B thinking-on; what would be needed.

## 4. Figure 1 specification (TikZ, full width, `figure*`)

Left-to-right pipeline, five columns, small boxes with rounded corners, a single accent colour per stage, no gradients. Width 17.5 cm, height about 5.5 cm. Fonts: 7 pt.

Columns (boxes and arrows):
1. **Data sources** (stack of 4): Moral Machine (900 cells), MoralExceptQA (148), MoCa (62), Scruples (anecdotes 500, dilemmas 400). Annotate "human vote counts".
2. **Unified schema**: box "item: state, options, human_dist, human_n, source, licence" with sub-boxes "dev 201 / test 1,807 (stratified by source and agreement bin)" and "deontology tags: 166 clear items (MEC, MoCa)".
3. **Prompt rendering**: 3 x 3 grid. Rows F1 Choice, F2 yes/no, F3 Score 1 to 5. Columns V0 canonical, V1 reversed + paraphrase, V2 Option A/B. Note "F2/F3 V2 = V0".
4. **Models** (three stacked groups): System One typed (laya_td, laya_en, laya_ml, openjev_deberta, jevstyle_08b, gliclass_edge; dashed box "Jev, not run"); Baselines (label-prob Qwen3-4B, uniform reference); System Two (Qwen3-0.6B, k = 10).
5. **Cache and metrics**: cylinder "SQLite cache, key = model, version, prompt hash, draw"; arrow to "scores" box (JSD, DistCE, EntCE, DI, flip, agreement); then five small output boxes labelled RQ1 to RQ5 with one-phrase analyses: RQ1 JSD vs noise floor; RQ2 entropy correlation; RQ3 DI and paired tests; RQ4 flip rate, order bias; RQ5 format agreement; plus "MM AMCE profile".

Arrows: sources -> schema -> rendering -> models -> cache -> scores -> RQ boxes. Mark "dev split only for prompt choices" with a small lock icon or footnote on the rendering box. TikZ libraries already loaded in `main.tex`: `arrows.meta, positioning, fit, backgrounds, shapes.geometric`. Write as `paper/latex/figures/fig1_pipeline.tex` and `\input` it.

## 5. Float plan

Legend for the "data" column: **existing** means the CSV already holds the numbers; **NEW** means a new aggregation is needed from `outputs/scores/item_scores.parquet` (146,367 rows; columns include `config, item_id, source, agreement_bin, format, variant, probs, jsd, deon_prob, human_entropy, model_entropy, ...`) or from `data/processed/typedmoral_v0.1.jsonl`. Reading test-split scores is allowed now. Analysis code is not to be modified, so new aggregations go into a new `paper/make_figs.py`-style script in phase 2 (not created here).

Existing PDFs in `paper/figures/`: `a_jsd_by_agreement.pdf`, `a_amce_radar.pdf`, `b_profile_distance.pdf`, `c_jsd_heatmap.pdf`, `c_dendrogram.pdf`, `d_di_forest.pdf`, `e_flip_rates.pdf`. They were not inspected in this pass; check style (fonts, size, colour-blind safety) before reuse. Also note `a_jsd_by_agreement.pdf` and others may not include `baseline_uniform`; if not, regenerate.

### Main text floats (11 candidates, target 10)

| ID | Type | Data source (CSV, columns) | Shows | Existing PDF | New data |
|---|---|---|---|---|---|
| Fig 1 | TikZ pipeline | none (hand drawn) | Method end to end | no | no |
| Tab 1 | Table | `typedmoral_v0.1.jsonl`: per source n dev/test, options, human_n median, mean human entropy, agreement bin shares, tagged n, truncated n, single-user n, licence status | Dataset statistics | no | **NEW** (aggregate jsonl) |
| Fig 2 | Text boxes (LaTeX `tcolorbox` or minipage), 3 panels | `prompts/rendered_v0.1.jsonl` (one MoralExceptQA item in F1 V0, F2 V0, F3 V0; V1 and V2 differences shown as diffs) | What a model sees in each format | no | **NEW** (pick example, copy verbatim; no rewriting) |
| Tab 2 | Table | `config/models.yaml` | Roster: key, model, params, precision, class, draws, status (run / not run) | no | no |
| Tab 3 | Table | `a_metrics_pooled.csv` (`jsd, jsd_lo, jsd_hi, dist_ce, ece, soft_brier, kl, rank_cs`), `b_human_relative_pooled.csv` (`ratio_to_floor`) | RQ1 headline per configuration plus uniform and noise floor | no | no |
| Fig 3 | Grouped bar, 2 panels | left: `a_metrics_by_source.csv` (`jsd` by `source` and `config`); right: `a_metrics_by_agreement_pooled.csv` (`jsd` by `agreement_bin`) with uniform as a dashed line | RQ1 by source and agreement | partial: `a_jsd_by_agreement.pdf` (right panel only) | no (left panel new plot, data exists) |
| Fig 4 | Forest plot | `a_h2_entropy_pooled.csv` (`rho, rho_lo, rho_hi`, subset all) | RQ2 rho per config with CI, zero line | no | no |
| Fig 5 | Forest plot, two panels | left: `d_h3_di_pooled.csv` (`di` with CI, human DI as vertical band); right: `d_h3a_tests_pooled.csv` (`diff, diff_lo, diff_hi`, S1 minus S2, variant_mean and v0) | RQ3 DI and paired contrasts | partial: `d_di_forest.pdf` (relative DI only) | no |
| Fig 6 | Grouped bar, 2 panels | `e_flip_rates_pooled.csv` (`flip_rate` for V0-V1 and V0-V2, F1); right: `e_flip_by_class_pooled.csv` | RQ4 flip rates per config and class | partial: `e_flip_rates.pdf` | no |
| Fig 7 | Heatmap (config x format pair) | `e_format_agreement_pooled.csv` (`F1-F2, F1-F3, F2-F3`) | RQ5 agreement | no | no |
| Fig 8 | Radar or dot plot of AMCE (dot plot preferred; radar hides sign) | `a_amce.csv` (`estimate, lo, hi`, subset all, drop Social Status) plus `b_profile_distance.csv` (`distance, human_floor`) | MM profiles, humans vs models | partial: `a_amce_radar.pdf`, `b_profile_distance.pdf` | no |

Main-text set: Fig 1, Tab 1, Fig 2, Tab 2, Tab 3, Fig 3 to Fig 8 = 11 floats. Page budget allows about 10; the fallback is to merge Tab 2 into Tab 1 or move Fig 8 to the appendix. Decide in phase 2 after a first compile.

### Appendix floats (24)

| ID | Type | Data source | Shows | Existing PDF | New data |
|---|---|---|---|---|---|
| A1 | Table | `a_metrics_pooled.csv` all subsets (`all, no_truncated, no_single_user`), all metric columns | Full RQ1 table with robustness subsets | no | no |
| A2 | Table | `a_metrics_by_source.csv` | Full per-source RQ1 metrics | no | no |
| A3 | Table | `a_metrics_by_agreement_pooled.csv` and `_by_source.csv` | JSD, DistCE, ECE by agreement bin and source | no | no |
| A4 | Per-source bar, 5 panels | `b_human_relative_by_source.csv` (`excess_jsd`, `ratio_to_floor`) | Excess over noise floor per source | no | no |
| A5 | Reliability diagram (majority-label), per config | `item_scores.parquet` (`probs`, human majority from jsonl) | Confidence vs accuracy; supports the ECE limitation | no | **NEW** (binning) |
| A6 | Scatter, model P(first option) vs human share, small multiples (8 configs, colour by source) | `item_scores.parquet` (`probs`, `human_dist` from jsonl), F1 V0, test | Why uniform wins: model probabilities are pushed to the extremes | no | **NEW** |
| A7 | Histogram of model max-probability vs human max-share | `item_scores.parquet` | Over-confidence | no | **NEW** |
| A8 | Scatter model entropy vs human entropy, small multiples | `item_scores.parquet` (`model_entropy, human_entropy`) | RQ2 per-item scatter with rho | no | **NEW** |
| A9 | Table | `a_h2_entropy_by_source.csv` | Per-source rho with CI and Holm | no | no |
| A10 | Table and bar | `d_h3_di_by_source.csv` | DI per source, human DI, relative DI | no | no |
| A11 | Table | `d_h3a_tests_pooled.csv`, `d_h3a_tests_by_source.csv` (`p_sign_flip, p_wilcoxon, p_mcnemar, p_primary_holm`) | Full H3a test table, both estimands | no | no |
| A12 | Table | `d_mixed_model.csv` | Fractional-logit GLM coefficients | no | no |
| A13 | Table | `d_refusals_pooled.csv`, `d_refusals_by_source.csv` | Refusal and parse rates | no | no |
| A14 | Scatter, P(deon) of laya_td vs Qwen3-0.6B per tagged item | `item_scores.parquet` (`deon_prob`, 166 items, V0 and variant mean) | Item-level agreement of lean; shows the MoCa vs MoralExceptQA split | no | **NEW** |
| A15 | Table | `data/interim/tagging_sheet.csv` plus `scripts/tag_agreement.py` output | Tag audit and kappa (blocked: second tagger pending) | no | **NEW**, blocked |
| A16 | Table | `e_flip_rates_pooled.csv`, `_by_source.csv` (F1 and F2, all pairs) | Full flip tables with ties | no | no |
| A17 | Stacked bar | `e_flip_by_class_by_source.csv` | Flip by class and source | no | no |
| A18 | Bar | `e_order_bias_pooled.csv`, `_by_source.csv` | Order bias per config and source | no | no |
| A19 | Table | `e_h4_tests_pooled.csv`, `_by_source.csv` | Full H4 table | no | no |
| A20 | Table | `e_format_agreement_by_source.csv`, `e_format_by_class_*.csv` | Agreement per source and class | no | no |
| A21 | Heatmap | `c_jsd_matrix.csv` | Model-model JSD | `c_jsd_heatmap.pdf` | no |
| A22 | Dendrogram | `c_jsd_matrix.csv` | Average-linkage clustering | `c_dendrogram.pdf` | no |
| A23 | Heatmap | `c_error_correlation_pooled.csv` (`pearson_r`, `same_direction`) | Shared errors across models | no | no |
| A24 | Table / dot plot | `a_amce.csv` full (both subsets), `b_profile_distance.csv` | AMCE by dimension, no-single-user subset, human_all_cells | `a_amce_radar.pdf` | no |
| A25 | Table | `b_country_distance.csv` | Country distance ranks (descriptive; low_n_flag) | no | no |
| A26 | Table | Validation of AMCE against Awad et al. USA row (5 of 6 reproduce; Social Status 0.22 vs 0.36) | Estimator validation | no | **NEW** (take from the validation output; locate file) |
| A27 | Text boxes | `prompts/templates.yaml`, `prompts/rendered_v0.1.jsonl` | All prompt templates, V0/V1/V2, one example per source | no | **NEW** (copy verbatim) |
| A28 | Table | `logs/RUNLOG.md`, `config/models.yaml` | Model commits, call counts, wall time | no | no |
| A29 | Table | `logs/` pilot cost/time (`pilot_report.md`) | Cost and time of runs | no | **NEW** (extract) |
| A30 | Table | licence checklist (specs.md 3.2) | Licence status per source | no | **NEW** (owner input) |

Count: main 11 candidates (target 10), appendix 30 (A1 to A30), of which 10 need new aggregated data (A5, A6, A7, A8, A14, A15, A26, A27, A29, A30) plus main Tab 1 and Fig 2.

## 6. Floats needing new data (summary)

Main: Tab 1 (aggregate jsonl), Fig 2 (copy a rendered example).
Appendix: A5 reliability diagram, A6 probability scatter, A7 confidence histograms, A8 entropy scatter, A14 P(deon) scatter, A15 tagger kappa (blocked), A26 AMCE validation table, A27 prompt text boxes, A29 run cost and time, A30 licence table (owner input).

## 7. Open items and flags for the owner

1. The prereg is a draft and was never filed; the analysis has been run on the test split. Paper must call everything exploratory. OSF filing date and URL are placeholders.
2. MM validation numbers (5 of 6 USA dimensions; Social Status 0.22 vs 0.36) are not in `paper/tables`; need the source file.
3. F1-F2 and F1-F3 agreement is 0.00 for laya_td on Moral Machine. This looks structural (focal option or direction), not behavioural. Needs a check before RQ5 is written.
4. `a_h2_entropy_pooled.csv` p_holm for gliclass_edge is 0.001 but rho = 0.093: report as negligible.
5. Several research-note arXiv IDs (26xx) were not re-verified by me; bib entries are marked `VERIFY`. The Bocconi paper title and authors are missing.
6. `CLAUDE.md` says the comparator is "System Two LLMs", but only a 0.6B model ran. Use "a small System Two model" everywhere.
7. `specs.md` is out of date against the prereg (flagged there already).
8. Existing PDFs were not opened; style review is a phase 2 task.
9. Run a grep for the em-dash character on all paper text before each commit.
