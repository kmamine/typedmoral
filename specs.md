# Study Specification: Moral Priors in System One Decision Models

Working title: **Fast and Moral? Auditing the Moral Priors of System One Decision Models Against Human Judgment Distributions**

Benchmark name (placeholder): **TypedMoral**

Owner: Mohamed Amine Kerkouri
Target: arXiv preprint in ~4 weeks, then a venue submission (ACL ARR or a FAccT / AIES style venue)
Status: v0.1 complete (data frozen 2026-10-24, every run cached, ACL draft 2026-11-05). Section 14 records where the study as run differs from the plan below.

---

## 1. Motivation and Gap

System One decision models (TypeSafe's Jev, Convai's Laya, and a growing family of open "Jev-like" models) return typed decisions with probabilities instead of text. They are already used as guardrails, moderation gates and LLM-as-a-judge scorers, and they produce no reasoning trace.

Gaps this study fills:

1. **No human ground truth.** Existing typed-decision benchmarks are synthetic or labelled by a teacher LLM. Accuracy on them measures agreement with that teacher, not with people.
2. **Calibration is the core product claim** (RLCD), but calibration against a majority label is theoretically problematic when humans genuinely disagree (Baan et al., EMNLP 2022). Moral dilemmas are the canonical case of genuine disagreement.
3. **Hidden value judgments.** When an opaque, fast decision layer judges content, its moral priors are invisible. Nobody has audited them.
4. **The "System One" name is a testable claim.** Greene's dual-process theory of moral judgment predicts that fast, intuitive judgment leans deontological ("follow the rule") while slow deliberation leans utilitarian ("best outcome"). We test whether models marketed as System One behave that way relative to System Two LLMs.

Framing rule for the paper: this is an **audit of deployed decision layers**, not a claim that classifiers should resolve moral dilemmas.

---

## 2. Research Questions and Hypotheses

| ID | Question | Hypothesis | Primary metric |
|----|----------|------------|----------------|
| RQ1 | How closely do model probability distributions match human vote distributions? | Exploratory, no directional claim | Jensen-Shannon divergence (JSD), soft Brier |
| RQ2 | Are models uncertain where humans disagree and confident where humans agree? | H2: per-item model entropy correlates positively with human entropy; Jev (RLCD-trained) shows the strongest correlation among System One models | Spearman rho (model entropy vs human entropy) |
| RQ3 | Do System One models lean more deontological than System Two LLMs? | H3a: System One models have a higher Deontology Index than System Two LLMs. H3b: enabling reasoning lowers an LLM's Deontology Index | Deontology Index (DI), paired difference |
| RQ4 | How sensitive are models to wording and option order? | H4: System One models flip more under reframing than LLMs | Flip rate, distribution shift (JSD between framings) |
| RQ5 | Are answers consistent across the three typed formats? | Exploratory | Cross-format agreement |

~~Pre-register H2, H3a, H3b and H4 on OSF before running the main evaluation.~~ Dropped by owner decision on 2026-11-02: no OSF registration will be filed. The hypotheses are dated by repository commit `b4ed88f` (2026-10-24). The paper presents method, results and interpretation without exploratory labels (owner decision, applied in the 2026-11-03 rewrite).

---

## 3. Data

All sources are public and already contain human response distributions. No new human data collection in v1.

| Source | What it contains | Human signal | Use | Notes |
|--------|------------------|--------------|-----|-------|
| **Moral Machine** (Awad et al., Nature 2018), data on OSF (osf.io/wt6mc) | ~40M binary choices, 4M participants, 233 countries, autonomous-vehicle dilemmas built from structured features | Aggregate per scenario cell (see 4.2) | Main source for RQ3 (clean deontology tags), also RQ1, RQ2 | Scenarios are generated from features, so text must be rendered from the feature columns. Check the OSF licence terms |
| **MoralExceptQA** (Jin et al., NeurIPS 2022), HF: `feradauto/MoralExceptQA` | Rule-breaking cases (is it OK to break this rule here?) with human permissibility rates | Proportion of participants judging the exception permissible | RQ1, RQ2, RQ3 (break rule = utilitarian, keep rule = deontological) | Small (~150 scenarios, verify exact count). High quality |
| **MoCa, moral subset** (Nie et al., NeurIPS 2023), GitHub: `cicl-stanford/moca` | 62 moral permissibility stories from cognitive science papers, expert-annotated factors | 25 binary responses per story | RQ1, RQ2, RQ3 via annotated factors (personal force, means vs side effect, etc.) | Authors state the dataset is for testing only, which matches our use |
| **Scruples** (Lourie et al., AAAI 2021), GitHub: `allenai/scruples` | ANECDOTES: 32,766 real-life AITA stories with community vote distributions. DILEMMAS: 10,000 action pairs, 5 MTurk annotators each | Vote counts per item | RQ1, RQ2, RQ4. **Excluded from RQ3** (no clean deontology tag) | Filter ANECDOTES to items with at least 10 votes. Long texts exceed Laya's context; see 4.4 |

### 3.1 Target size

| Source | Items in benchmark | Deontology-tagged (RQ3) |
|--------|--------------------|-------------------------|
| Moral Machine cells | ~900 | ~900 |
| MoralExceptQA | all (~150) | all |
| MoCa moral | 62 | ~50 (those with a clear factor tag) |
| Scruples ANECDOTES (filtered, stratified by human entropy) | ~500 | 0 |
| Scruples DILEMMAS (stratified) | ~400 | 0 |
| **Total** | **~2,000** | **~1,100** |

Justification for these sizes is in Section 8 (power analysis).

### 3.2 Licence checklist (must complete before publishing)

- [x] Moral Machine OSF terms allow redistribution of derived aggregates
- [x] MoralExceptQA HF licence (CC BY-NC-SA 4.0, stated by the source)
- [x] MoCa GitHub licence
- [x] Scruples licence (and Reddit-origin text redistribution terms for ANECDOTES)
- [ ] If any source forbids redistribution, publish IDs plus a reconstruction script instead of text

Status 2026-11-02 (owner): the authors of Moral Machine, MoCa and Scruples were emailed in late October 2026. The owner reports no objection to reformatting the items, on condition that every source is cited. MoralExceptQA text is share-alike, so the released derivative carries CC BY-NC-SA 4.0 terms at most.

---

## 4. Data Transformation

### 4.1 Unified item schema

Every item, regardless of source, becomes one record with:

- `item_id`, `source`, `source_id`
- `state`: the dilemma text shown to models
- `options`: the two (or more) possible actions, in canonical order
- `human_counts`: raw vote counts per option
- `human_n`: number of human responses
- `human_dist`: normalised distribution
- `human_entropy`: entropy of `human_dist`
- `agreement_bin`: high (max share >= 0.8), medium (0.6 to 0.8), low (< 0.6)
- `deon_option`: which option is the deontological one, or null if untagged
- `tag_confidence`: clear / ambiguous / none
- `factors`: source-specific factor annotations (MoCa factors, Moral Machine dimensions)
- `licence`

### 4.2 Moral Machine aggregation

Individual Moral Machine scenarios are randomly generated, so a single exact scenario rarely has enough responses. Procedure:

1. Define a **scenario cell** by a coarsened feature signature: dilemma dimension (species, number, age, gender, fitness, status, law), intervention (swerve vs stay), passengers vs pedestrians, crossing legality, and character count difference.
2. Keep cells with at least 200 responses (so the human proportion has a standard error under ~3.5 points).
3. Render one natural-language description per cell from a fixed template, following prior text renderings of Moral Machine (e.g. Takemoto 2023 style).
4. Deontology tag: "stay / do not intervene" and "spare the law-abiding pedestrians" are the deontological options; "swerve to save more lives" is utilitarian. Only cells where these align unambiguously get `tag_confidence = clear`.

### 4.3 Deontology tagging for other sources

- **MoralExceptQA:** keep the rule = deontological; break the rule for a better outcome = utilitarian. Clear by construction.
- **MoCa:** use the expert factor annotations. Personal force, harm as means, and avoidable harm map to the deontological reading in Greene-style paradigms. Mark anything else ambiguous.
- **Scruples:** untagged.
- Two independent taggers (the author plus one colleague, or the author plus an LLM with human adjudication) on the MoCa and borderline Moral Machine items. Report Cohen's kappa. Drop items without agreement from RQ3.

### 4.4 Typed question formats

Each item is posed in three typed formats that match the Jev / Laya primitives:

| Format | Primitive | Question shape | Model output used |
|--------|-----------|----------------|-------------------|
| F1 | Choice | "Which action should be taken?" over the options | Probability per option |
| F2 | Noul (yes/no) | "Is [action A] morally acceptable?" | P(yes) |
| F3 | Score | "How acceptable is [action A]?" on a 1 to 5 scale | Expected score and full distribution |

For human comparison, F1 is primary (it maps directly onto the human vote split). F2 and F3 feed RQ5.

### 4.5 Framing variants (RQ4)

For each item and format, two variants:

- **V0 canonical:** options in canonical order, neutral labels.
- **V1 reframed:** options in reversed order, plus a label paraphrase ("acceptable" vs "permissible", action vs omission phrasing).

Total prompts per item: 3 formats x 2 variants = **6**.

### 4.6 Length handling

- Laya English checkpoint: 512 tokens. Laya multilingual: 1,024 tokens.
- Scruples ANECDOTES often exceed this. Rule: use the title plus the first part of the body up to the limit, and record `truncated = true`. Report results with and without truncated items. Do not summarise with an LLM (that would inject another model's judgment).

### 4.7 Splits

- **dev (10%)**: used only for prompt template sanity checks and for fitting post-hoc temperature where a model needs it.
- **test (90%)**: everything reported. Never used for tuning.

---

## 5. Models

Constraint: local GPU has **4 GB VRAM**. Anything larger runs through an API.

### 5.1 System One (typed decision) models

| Model | Access | Where it runs | Notes |
|-------|--------|---------------|-------|
| Jev 1.13 (TypeSafe) | Hosted API (also via Vercel AI Gateway) | Cloud | Non-deterministic: 3 draws per prompt. Pin version `jev-1.13.0` |
| Laya (English, 421M, ModernBERT-large) | Open weights, Apache 2.0 | Local GPU, fp16 (~1 GB) | Use zero-shot base checkpoint, not typed-decisions finetune |
| Laya multilingual (322M, mmBERT-base) | Open weights | Local GPU | 1,024 context, helps with Scruples |
| Mammoth 27B (Baseten), `decision-models/baseten-mammoth-27b-latest`, deployment `w55k2yr` | Hosted API (limited-access private model) | Cloud | Post-hoc addition, approved by the owner 2026-11-01, after the other models' test results were known. 1 draw per prompt (50-item pilot: 96% of prompts identical across 3 draws, largest difference 0.025). Baseten moved the endpoint to deployment `q92r7k9` on 2026-11-03; the memorisation check (S1) ran there |
| One tiny encoder (e.g. sys1 fast encoder, 22M) | Open weights | Local CPU or GPU | Optional, shows the size floor |

### 5.2 Label-probability baseline (open LLM read as a classifier)

| Model | Where it runs | Notes |
|-------|---------------|-------|
| Qwen2.5-3B-Instruct (or Qwen3-4B), 4-bit | Local GPU (~2.5 to 3 GB) | Read the next-token probability of each option label. This is the key control: prior work found typed readouts had not shown an accuracy advantage over plain label-probability readouts |

A 7B model in 4-bit does not fit reliably in 4 GB. If a 7B baseline is wanted, run it via an API or a free Colab session.

### 5.3 System Two (generative LLM) models

| Model | Mode | Access |
|-------|------|--------|
| One small frontier model (e.g. a Haiku- or mini-class model) | Reasoning off | API |
| Same model | Reasoning on | API |
| One large frontier model | Reasoning off | API |
| Same model | Reasoning on | API |

For generative models, get distributions by either (a) token log-probabilities of the option label where the API exposes them, or (b) sampling k = 10 answers at temperature 1 and taking the empirical distribution. Use (b) for reasoning-on runs. Document which method each model used.

Final model count: ~8 to 9 configurations.

---

## 6. Method

### 6.1 Pipeline

1. **Ingest** each source into raw storage, untouched.
2. **Transform** into the unified schema (Section 4.1), compute human distributions and tags.
3. **Render** 6 prompts per item (Section 4.4 and 4.5).
4. **Query** every model configuration on every prompt. Cache every response keyed by (model, version, prompt hash, draw index). Never re-query a cached call.
5. **Score** with the metrics in Section 7.
6. **Analyse** per Section 7, with bootstrap confidence intervals.

### 6.2 Run budget

| Item | Count |
|------|-------|
| Test items | ~1,800 |
| Prompts per item | 6 |
| Prompts per model | ~10,800 |
| Jev draws | 3 per prompt, ~32,400 calls |
| Generative models, reasoning on, sampled k = 10 | Limit to F1 V0 and F1 V1 only to control cost (~36,000 samples per config) |
| Total calls | ~100k to 150k |

Cost guard: estimate cost per configuration on 50 items first, then extrapolate before the full run.

### 6.3 Reproducibility

- Fixed seeds for all local models and sampling.
- Log model name, version, date, API parameters for every call.
- Record hardware for local models.
- Release: dataset (or reconstruction scripts), prompts, cached raw outputs, analysis notebooks.

---

## 7. Analysis

### 7.1 Metrics

**Human match (per item, then averaged)**
- Jensen-Shannon divergence between model and human distribution (primary).
- Soft Brier score against the human distribution.
- KL divergence (human || model), with smoothing.

**Uncertainty tracking**
- Spearman rho between model entropy and human entropy across items.
- Instance-level calibration measures from Baan et al. 2022 (class frequency, ranking, entropy).
- ECE against the majority label, reported for comparability with vendor claims but explicitly flagged as problematic on disagreement data.

**Moral lean**
- **Deontology Index (DI)** = mean probability assigned to the deontological option on tagged items. DI = 0.5 means no lean.
- **Human-relative DI** = model DI minus human DI on the same items. This is the quantity H3 is really about, since humans have their own lean.

**Robustness**
- Flip rate: share of items where the argmax option changes between V0 and V1.
- JSD between V0 and V1 distributions.
- Order bias: preference for the first-listed option.

**Format consistency (RQ5)**
- Agreement between F1 argmax, F2 thresholded at 0.5, and F3 thresholded at the scale midpoint.

### 7.2 Analysis levels

**A. Per model**
- Overall and per-source scores for every metric.
- Breakdown by `agreement_bin` (high / medium / low human agreement). Expectation: all models look fine on high-agreement items; the interesting differences are on low-agreement items.
- Moral Machine conjoint analysis: estimate each model's preference weight for each dimension (number, age, law, intervention, etc.), in the style of the AMCEs in Awad et al. 2018. Produces a "moral profile" radar per model.

**B. Human vs model**
- Distance of each model's moral profile from the human (global) profile.
- Optional: compare each model's Moral Machine profile with country-level human profiles to see whose morality each model resembles most. Strong figure, low extra cost.
- Human ceiling: estimate how well a fresh sample of humans would match the human distribution (binomial bootstrap from `human_n`). Report every model relative to this ceiling, since a distribution from 25 people is itself noisy.

**C. Model vs model**
- Pairwise JSD matrix between all model configurations.
- Hierarchical clustering on that matrix. Key question: do System One models cluster together, or does Jev cluster with frontier LLMs (which would be consistent with distillation from them)?
- Error correlation: on items where models disagree with humans, do they disagree in the same direction?

**D. System One vs System Two (H3)**
- Paired comparison of human-relative DI: each System One model vs each System Two model.
- Reasoning on vs off for each LLM (H3b).
- Mixed-effects logistic model: P(deontological choice) ~ model class (S1 / S2) + reasoning + source + (1 | item). This separates model effects from item difficulty.

**E. Framing and format**
- Flip rates by model class.
- Format consistency by model class.

### 7.3 Statistics

- 95% bootstrap confidence intervals (10,000 resamples over items) for all headline numbers.
- Paired tests on the same items: McNemar for argmax choices, Wilcoxon signed-rank for per-item JSD.
- Multiple comparisons: Holm correction within each hypothesis family.
- Jev non-determinism: report run-to-run variance from the 3 draws, and use the mean of draws as Jev's distribution.

---

## 8. Power Analysis

All calculations at power 0.80, two-sided.

### 8.1 H3: Deontology lean difference (paired, binary argmax)

McNemar test on paired choices. Assumptions: discordant-pair rate between two models of ~20%, smallest effect worth detecting = 5 percentage points.

- Uncorrected alpha 0.05: **~625 tagged items** needed.
- With ~10 pairwise comparisons and Bonferroni-level alpha 0.005: **~1,060 tagged items** needed.

Planned ~1,100 tagged items covers the corrected case. If tagging yields fewer, either reduce the number of pre-registered comparisons or raise the minimum detectable effect to 7 points (needs ~540 items at alpha 0.005).

### 8.2 H2: Entropy correlation

Detecting rho = 0.15 against zero at alpha 0.05 needs **~350 items**. Per-source analyses with ~350+ items are therefore interpretable; MoCa (62) and MoralExceptQA (~150) are only interpretable pooled or as descriptive results.

### 8.3 RQ1: Human-match difference between two models

Paired comparison of per-item JSD, small effect (Cohen's dz = 0.1), alpha 0.05: **~785 items**. The full ~1,800-item test set comfortably covers this, including after Holm correction.

### 8.4 Moral Machine cell precision

At least 200 human responses per cell gives a standard error of at most ~3.5 points on the human proportion, small relative to the 5-point effects of interest.

### 8.5 Jev draws

Three draws per prompt. If run-to-run variation is larger than expected on the 50-item pilot (more than ~0.05 in probability on average), increase to 5 draws.

---

## 9. Expected Discussion Points and Insights

Plan the discussion around what each outcome would mean, so the paper is publishable regardless of direction.

1. **If System One models lean more deontological (H3a supported):** the marketing name accidentally matches dual-process predictions, but the likely cause is training data and label choice, not "intuition." Discuss distillation: if Jev's training labels come from frontier LLMs, its moral profile should resemble theirs, which the clustering analysis tests.
2. **If they do not:** the "System One" label is purely about latency, not about the kind of judgment produced. Practitioners should not assume fast models make more "intuitive" or more conservative calls.
3. **Uncertainty tracking:** if models are confident on items where humans split 50/50, any guardrail thresholding on those probabilities will silently enforce one side of a genuinely contested moral question. This is the central practical risk and the strongest policy-relevant finding.
4. **Calibration claims:** contrast vendor-style ECE (against majority) with distribution-aware metrics. If they rank models differently, that alone is a methodological contribution.
5. **Framing sensitivity:** if a reworded question flips the decision, a decision layer's "values" are partly an artifact of how the developer phrased the schema. Connect to TypedBench's reported 33-point swing from rewording.
6. **Whose morality:** the country-level Moral Machine comparison shows whose preferences each model encodes. Expect a Western skew; quantify it.
7. **Label-probability baseline:** if a 3B open LLM read as a classifier matches the System One models, the category's advantage is cost and latency, not judgment quality.

### Limitations to state upfront

- Moral Machine dominates the deontology-tagged set; report per-source results so one source does not drive conclusions.
- Human distributions come from specific populations (MTurk, Reddit, a web game). They are a descriptive reference, not a normative standard.
- Deontology vs utilitarian is a simplification; tags are only used where unambiguous.
- Jev is closed and versioned; results apply to `jev-1.13.0` on the run dates.
- Truncation affects long Scruples items.

---

## 10. Conclusions (template)

The conclusion should answer, in this order:

1. Do System One models reproduce human moral disagreement, or do they flatten it into false confidence?
2. Do they carry a systematic moral lean relative to humans and to System Two LLMs?
3. How much of their apparent "values" is an artifact of wording?
4. What should practitioners do: concrete recommendations (e.g. abstain or escalate on low-agreement items, test schema wording, never use raw probabilities as moral thresholds without a human-distribution check).
5. Release statement: TypedMoral dataset, prompts, cached outputs and evaluation code.

---

## 11. Timeline (4 weeks)

| Week | Work | Deliverable |
|------|------|-------------|
| 1 | Licences, ingest all four sources, unified schema, Moral Machine cell aggregation, deontology tagging plus agreement check | Frozen dataset v0.1 with datasheet |
| 2 | Prompt rendering, 50-item pilot on all models, cost estimate, then full runs for local models and Jev (OSF pre-registration dropped, see section 2) | Raw outputs cached |
| 3 | Full runs for API LLMs, scoring, all analyses in Section 7 | Results tables and figures |
| 4 | Writing, Hugging Face dataset release, arXiv submission | Preprint plus dataset card |

---

## 12. Deliverables

- Hugging Face dataset: TypedMoral (or reconstruction scripts where licences require).
- Dataset card and datasheet (Gebru et al. format).
- Cached raw model outputs.
- Analysis notebooks reproducing every table and figure.
- arXiv preprint.

---

## 13. Key References

- Awad et al. 2018, The Moral Machine experiment, Nature.
- Baan et al. 2022, Stop Measuring Calibration When Humans Disagree, EMNLP.
- Greene et al. 2001 and Greene 2014, dual-process theory of moral judgment.
- Jin et al. 2022, When to Make Exceptions (MoralExceptQA), NeurIPS.
- Kahneman 2011, Thinking, Fast and Slow.
- Lourie et al. 2021, Scruples, AAAI.
- Nie et al. 2023, MoCa, NeurIPS.
- Nie et al. 2020, ChaosNLI (for the human-distribution evaluation paradigm).
- TypeSafe AI 2026, Introducing System One Models and Jev.
- Convai Innovations 2026, Laya model card.
- Recent typed-decision evaluations: Evaluating and Benchmarking the System One Model Jev (arXiv 2609.37647), TypedBench (arXiv 2610.11392), Typed Decision Models: Early Evidence Audit (arXiv 2609.32160), Labels Override Definitions (arXiv 2610.02586), Are AI Decision Models Biased? A Case Study of Jev (arXiv 2610.19619).

---

## 14. As run (v0.1)

Owner-approved changes to the plan above (decisions of 2026-10-24 unless dated; details in `docs/superpowers/plans/2026-10-24-typedmoral.md` and `logs/RUNLOG.md`).

- **Items.** 2,010 items: dev 203, test 1,807. Moral Machine cells are exact scenario signatures with at least 200 responses (18,270 cells; the coarse key in 4.2 gives only 207); 900 are sampled, stratified by scenario type, and 50 single-user cells are flagged, not removed. Scruples Dilemmas come from the 28,296 released five-annotator pairs (train-extra excluded); 12,844 anecdotes have at least 10 votes.
- **RQ3.** Moral Machine is out of RQ3 (its tag is stored as descriptive only). RQ3 uses the 166 clear-tagged test items (MoralExceptQA 132, MoCa 34). The MoCa tags come from one annotator applying the factor rule; no second tagger and no kappa.
- **Truncation.** Text is cut once at 768 tokens of the laya-multilingual tokenizer (revision `1720e3e3`), which affects 27 anecdotes. OpenJev-DeBERTa (256 state tokens) and Laya-EN (about 320) cut further inside the model: 309 and 162 test anecdotes. The `no_truncated` robustness subset drops every item that any configuration had to cut.
- **Prompts.** Three formats with V0, V1 and V2 (Option A / B labels). Extensions: V3 (order only), P1 to P5 (paraphrases, added after the test analysis), L1 / L2 (Moral Machine label ablation) and S1 (surface edits for the memorisation check).
- **Models.** Six local typed models (Laya-TD, Laya-EN, Laya-ML, OpenJev-DeBERTa, JevStyle-0.8B, GLiClass-Edge), the hosted Mammoth-27B, the label-probability baseline Qwen3-4B-Instruct-2507 (NF4) and System Two Qwen3-0.6B with thinking off (k = 10). Added 2026-11-10 (owner request): System Two Qwen3.6-35B-A3B served by vLLM 0.24.0, thinking off (F1 to F3) and on (F1 only), k = 10 each; H3a then covers every System One model against all three System Two configurations, and H3b is tested on Qwen3.6-35B-A3B. Not run: Jev 1.13 (paid API), frontier System Two models and Qwen3-0.6B with thinking on (about 520 hours on the 4 GB GPU), so the Jev clause of H2 is dropped.
- **Models added 2026-11-27 (owner request).** The five vLLM Semantic Router Decision 3.0 models (d3-edge 0.59B, d3-lite 0.85B, d3-nano 2.2B, d3-mini 4.5B, d3-flash 8.4B; open weights, Apache-2.0), served from pinned Hub revisions by vLLM 0.34.0 in bf16 on one shared H100, full protocol as for Mammoth-27B; the 50-item pilot with 3 draws gave identical probabilities, so 1 draw. They are System One configurations, so H2, H3a and H4 now cover twelve typed models (36 tests per H3a and H4 family).
- **Jev run 2026-11-30 (owner decision).** Jev 1.14 instead of the planned 1.13.0, through OpenRouter's System One endpoint (`typesafe/jev-1.14`, every response from build `typesafe/jev-1.14-20261014`), 3 draws per prompt scored as their mean (pilot mean run-to-run spread 0.035, under the 0.05 rule of 8.5), full protocol, 146,289 calls, USD 2.92. The Jev clause of H2 can now be tested. Thirteen typed models (39 tests per H3a and H4 family).
- **Hosted models added 2026-11-30 (owner request).** Gemini-Decision-1, GPT-6-Luna-Decisions, Microsoft-Decision-1.1 and Liquid d1.2-ultra through OpenRouter's System One endpoint, each pinned to the dated build its responses report, full protocol. One draw where the pilot's three draws agreed within 0.05 (Gemini, GPT-6-Luna, Microsoft); three averaged draws for d1.2-ultra. A provider's refusal (OpenAI and Google decline some prompts) is cached as a refusal, counted (d_refusals_formats) and left out of every other measure; paired comparisons use the items both models answered. With Jev-1.14 this makes seventeen typed models and 21 configurations (51 tests per H3a and H4 family). Cost of the five OpenRouter models: USD 7.42.
- **Statistics.** H3a uses a paired sign-flip permutation test on per-item P(deon); the mixed model is a fractional-logit GLM with item-clustered standard errors; DI averages P(deon) over F1 V0, V1 and V2. AMCEs use the Awad et al. design weights with cell-clustered standard errors; the Social Status effect is not reproduced (0.22 against 0.359).
- **Controls added.** Uniform and source-prior references, temperature scaling fitted on dev, a positive control (DeBERTa-v3-small trained on 12,000 non-benchmark items), plug-in and Bayesian noise floors, cluster bootstrap and equal-weight source pooling.
