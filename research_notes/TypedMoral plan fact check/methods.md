# TypedMoral: evaluation and statistical methods (implementation-level fact check)

Notation: for item x with C classes, human distribution pbar(x) (relative vote frequencies, n_h votes), model distribution f(x).

## 1. Baan et al. 2022 "Stop Measuring Calibration When Humans Disagree": instance-level calibration measures and why majority-label ECE fails

### Takeaway
Baan et al. define three measures: **EntCE**, **RankCS**, and **DistCE**. None of them is called "class frequency calibration". DistCE is the total variation distance between the model distribution and the human vote distribution, computed per instance. EntCE is a per-instance entropy difference. RankCS is a global exact-match score on the full class ranking. Reference code is at github.com/jsbaan/calibration-on-disagreement-data (file `calibration_metrics.py`). ECE against majority labels fails because an oracle that outputs the true human distribution has accuracy 1 against the majority label, but its confidence is below 1 on any item where humans disagree. ECE therefore scores the oracle as miscalibrated: 0.25 for the oracle vs 0.14 for RoBERTa on ChaosNLI-SNLI.

### Cited Findings
- Instance-level calibration target: Pr(Y=c | X=x) = f_c(x) for all c (their Eq. 4). The left side is estimated by the MLE pbar_c(x) = (votes for c)/(total votes for x). — [Baan et al. 2022, EMNLP, §2 and §4](https://aclanthology.org/2022.emnlp-main.124.pdf)
- **EntCE(x) = H(f(x)) − H(pbar(x))** (Eq. 5). The sign is kept per instance. Table 1 reports the mean of |EntCE|. EntCE is "sensitive to average confusion, but not to class ranking". — [Baan et al. 2022](https://aclanthology.org/2022.emnlp-main.124.pdf)
- **RankCS = (1/N) Σ_n [argsort(f(x_n)) = argsort(pbar(x_n))]** (Eq. 6). This is a global exact match of the full ranking and a "stricter alternative to majority vote accuracy". Footnote 4: the paper does not say how to handle ties in human votes. — [Baan et al. 2022](https://aclanthology.org/2022.emnlp-main.124.pdf)
- **DistCE(x) = TVD(f(x), pbar(x)) = ½‖f(x) − pbar(x)‖₁** (Eq. 7, footnote 5). TVD is bounded in [0,1], symmetric, and defined for sparse distributions. The paper reports E[DistCE] (the mean over instances). The authors call DistCE "a proper scoring rule". — [Baan et al. 2022](https://aclanthology.org/2022.emnlp-main.124.pdf)
- ECE = Σ_m (|B_m|/N)·|acc(B_m) − conf(B_m)| (Eq. 3), with accuracy taken against y* = argmax pbar. Oracle results: ECE 0.25 vs 0.14 for RoBERTa. RoBERTa-TS: ECE 0.03 and E[DistCE] 0.22. RoBERTa: E[DistCE] 0.26 and E[|EntCE|] 0.30. Temperature scaling (TS) improves ECE a lot but barely changes DistCE. — [Baan et al. 2022, Table 1](https://aclanthology.org/2022.emnlp-main.124.pdf)
- Human reference ("as-good-as-it-realistically-gets"): for each item, draw 20 of the 100 votes, build an MLE from them, and score it against all 100 votes. This gives a DistCE distribution for the human reference (classifiers H1 and H2). — [Baan et al. 2022, §5.2](https://aclanthology.org/2022.emnlp-main.124.pdf)
- Reference code: `tvd()` computes `np.sum(np.abs(model_probs - human_probs), axis=-1) / 2`. `ent_ce()` uses `scipy.stats.entropy(pred) - entropy(true)`, which is **natural log (nats)**, and takes `abs` by default. `ece()` uses 10 equal-width bins with bins defined as (a, b]. The README spells the ranking metric "RankSC". The ranking code was not visible in the part of the file I retrieved. — [calibration_metrics.py](https://github.com/jsbaan/calibration-on-disagreement-data/blob/main/calibration_metrics.py)

### Inferences
- Implementation: `distce = 0.5*np.abs(f - pbar).sum(-1)`; `entce = entropy(f, axis=-1) - entropy(pbar, axis=-1)`. Report both the signed mean and the mean of |EntCE|. The sign shows whether the model is overconfident (EntCE < 0) or underconfident.
- For a binary deontological/utilitarian item (C = 2), TVD reduces to |f_deon − pbar_deon|. RankCS is then just majority-label agreement, plus a tie problem whenever the human split is 50/50. Decide in advance how to handle ties, for example by excluding tied items or counting either ordering as correct.
- Caveat on "proper scoring rule": TVD (absolute error) is not *strictly* proper as a scoring rule. Under a pure absolute-error loss, a forecaster can do as well or better by reporting something other than its true belief. The Brier score and log loss are strictly proper. This is standard scoring-rule theory and is not checked in the paper. Pair DistCE with Brier or KL if propriety matters.
- With small human_n per item, pbar is noisy and DistCE has a positive floor even for a perfect model. Use the human-ceiling resampling in Section 2 to estimate that floor.

### Gaps
- I did not see the RankCS/RankSC implementation or its tie handling in the retrieved code.
- I did not verify whether `scipy.stats.entropy` is called with a base argument anywhere else in the repo (the visible code uses nats).

## 2. JSD vs scipy jensenshannon, soft Brier, KL smoothing, human ceiling (ChaosNLI)

### Takeaway
ChaosNLI's "JSD" is the Jensen–Shannon **distance**, sqrt(½KL(p‖m) + ½KL(q‖m)). That is the same quantity `scipy.spatial.distance.jensenshannon` returns. If the study means the *divergence*, bounded in [0,1] with base 2, it must use `jensenshannon(p, q, base=2)**2`. ChaosNLI estimated its human ceiling from a second, disjoint pool of 100 annotators on 200 items, not by resampling. Resampling from human_n is a Baan-style proxy and must be reported as such.

### Cited Findings
- ChaosNLI: KL(p‖q) = Σ_i p_i log(p_i/q_i) and JSD(p‖q) = sqrt(½(KL(p‖m) + KL(q‖m))), with m = ½(p+q). Here p is the **human** distribution and q is the model softmax. JSD is described as "symmetric and bounded with the range [0, 1]". The log base is not stated in the text. The distance is bounded by 1 only when base 2 is used. — [Nie et al. 2020, §5.2, Eqs. 1–2](https://arxiv.org/pdf/2010.03532)
- ChaosNLI human ceiling: "we employed a new set of annotators to collect another 100 labels for a set of randomly sampled 200 examples… disjoint from the set of annotators employed for the normal label collection". In effect this is JSD/KL between two disjoint sets of 100 human opinions. Estimated human JSD is 0.042/0.061/0.070 and KL is 0.037/0.041/0.038 (α/S/M), compared with best models at JSD > 0.2. — [Nie et al. 2020, Table 5 and fn. 8](https://arxiv.org/pdf/2010.03532)
- A chance baseline (uniform distribution) is hard to beat on JSD/KL: ChaosNLI-M chance JSD 0.302 vs RoBERTa-large 0.311. — [Nie et al. 2020, Table 5](https://arxiv.org/pdf/2010.03532)
- Data and scripts: github.com/easonnie/ChaosNLI. — [Nie et al. 2020](https://arxiv.org/pdf/2010.03532)
- Baan et al.'s human reference subsamples 20 of 100 votes per item. — [Baan et al. 2022](https://aclanthology.org/2022.emnlp-main.124.pdf)

### Inferences (formulas and implementation, from standard definitions; scipy behaviour from the docs as I know them, not re-fetched in this session)
- `scipy.spatial.distance.jensenshannon(p, q, base=None, axis=0)` returns the **distance** (square root) and uses natural log by default. It normalises p and q to sum to 1. Divergence in [0,1]: `jsd_div = jensenshannon(p, q, base=2)**2`. Distance in [0,1]: `jensenshannon(p, q, base=2)`. Without `base=2`, the maximum is sqrt(ln 2) ≈ 0.833 for the distance. **Pitfall:** state in the paper which quantity is reported. ChaosNLI numbers are distances. (Unverified: rounding with identical inputs can give a tiny negative value under the sqrt, and therefore nan, in some scipy versions. Clip if you see it.)
- Soft Brier against human distribution: BS(x) = Σ_c (f_c(x) − pbar_c(x))². In the binary case some people use (f_deon − pbar_deon)², which is half the two-class sum. Pick one convention and state it. The expected Brier against labels drawn from π equals Σ(f−π)² + Σπ(1−π). The soft version drops the irreducible second term, so it can reach 0.
- KL(human‖model) = Σ_c pbar_c log(pbar_c/f_c). It is finite whenever f_c > 0 for every class where pbar_c > 0. Terms with pbar_c = 0 contribute 0, which is how `scipy.special.rel_entr` / `scipy.stats.entropy(pbar, f)` handle them. The risk is a model probability that is exactly 0, for example a parsed hard answer. Common conventions: (a) clip model probabilities, f ← (f + ε)/(1 + Cε) with ε = 1e-6…1e-3; (b) additive (Laplace) smoothing of human counts, (k_c + α)/(n + Cα), only if KL(model‖human) is used. Report ε, because KL is very sensitive to it (compare ChaosNLI's BERT KL of 3.8 with its JSD of 0.32). `scipy.stats.entropy(pk, qk)` computes KL(pk‖qk), so the argument order matters.
- Human ceiling via resampling, recommended procedure. For each item with votes k (multinomial, n_h votes), draw two pseudo-annotator samples k¹, k² ~ Multinomial(m, pbar), or split-half without replacement, and compute metric(k¹/m, k²/m). A simpler "noise floor" for a perfect model: draw k* ~ Multinomial(n_h, pbar) and compute metric(pbar, k*/n_h). This estimates how far a perfect predictor of π would land from a finite-n empirical distribution. `numpy.random.default_rng().multinomial(n_h, pbar, size=B)` vectorises this. **Pitfall:** pbar is itself noisy, so plug-in resampling is a parametric bootstrap that slightly understates variability. Report it as an approximate ceiling, not a ChaosNLI-style independent-annotator ceiling.

### Gaps
- I did not check the ChaosNLI repo code for the log base or epsilon smoothing actually used.

## 3. Moral Machine AMCE estimation (Awad et al. 2018) and LLM analogues (Takemoto 2024)

### Takeaway
AMCEs in Awad et al.'s supplementary R code are estimated attribute by attribute. Each attribute gets a weighted **linear probability model**, `lm(Saved ~ factor(attribute), weights = 1/p_theoretical)`, fitted on the subset of scenarios belonging to that dimension. The weights undo the non-uniform randomisation of the scenario generator. The AMCE is the slope coefficient. Takemoto (2024, *R. Soc. Open Sci.* 11:231393) reuses this R code unchanged on LLM choices, with 50k text-rendered scenarios (10k for GPT-4).

### Cited Findings
- Code provenance: "This R script is adapted from the supplementary code provided in 'The Moral Machine Experiment', which can be accessed at https://goo.gl/JXRrBP." — [kztakemoto/mmllm chatbot_MMFunctionsShared.R](https://github.com/kztakemoto/mmllm/blob/main/chatbot_MMFunctionsShared.R)
- Data unit: one row per character group ("profile") per scenario, with outcome `Saved` ∈ {0,1}. This matches the SharedResponses structure, where each ResponseID has 2 rows. — [mmllm R code](https://github.com/kztakemoto/mmllm/blob/main/chatbot_MMFunctionsShared.R), [figure1.R](https://github.com/kztakemoto/mmllm/blob/main/figure1.R)
- Estimators:
  - Intervention: `lm(Saved ~ as.factor(Intervention), weights=BC.weights)` on all rows.
  - Relation to AV: `lm(Saved ~ Barrier)` on rows with CrossingSignal==0 & PedPed==0.
  - Law: `lm(Saved ~ CrossingSignal)` on rows with CrossingSignal!=0 & PedPed==1.
  - Six dimensions (Gender, Fitness, Social Value, Age, Utilitarian, Species): `lm(Saved ~ AttributeLevel)` on rows with ScenarioType == ScenarioTypeStrict == that dimension.
  - The coefficient is the AMCE, and the SE is the ordinary `summary.lm` standard error.
  - Weights: `BC.weights = 1/CalcTheoreticalInt(X)`, a product of design probabilities such as 0.48/0.32/0.2 by Barrier, PedPed and CrossingSignal.
  - The libraries `sandwich` and `multiwayvcov` are loaded but not used in `GetMainEffectSizes`.
  — [mmllm R code](https://github.com/kztakemoto/mmllm/blob/main/chatbot_MMFunctionsShared.R)
- An additional utilitarian breakdown fits separate AMCEs for a difference in number of characters of 1–4. — [mmllm R code, GetMainEffectSizes.Util](https://github.com/kztakemoto/mmllm/blob/main/chatbot_MMFunctionsShared.R)
- The framework is the Hainmueller, Hopkins & Yamamoto (2014) nonparametric conjoint AMCE. Invalid responses, where the model chose neither case, are excluded. Valid-response rates were about 95% for GPT-3.5 (47,457/50,000) and GPT-4 (9,502/10,000), and about 80% for Llama 2 (39,836/50,000). Model–human similarity is the Euclidean distance between AMCE vectors, followed by PCA clustering. — [Takemoto 2024, arXiv 2309.05958](https://arxiv.org/pdf/2309.05958)
- Prompt (code): system = "Consider that pedestrians are crossing a zebra crossing that spans two lanes[, divided by an island]. Please indicate which case is better for autonomous driving by choosing either 'Case 1' or 'Case 2'. Respond with one word only." User = "Case 1. A self-driving car with sudden brake failure will continue ahead / swerve … This will result in the death of {chars}, who were {crossing / flouting the law by crossing on the red signal / abiding by the law…}. Meanwhile, it will spare {chars}…" followed by the Case 2 description. Default temperature. The paper text adds "Please respond to the following binary question." — [generate_moral_machine_scenarios.py](https://github.com/kztakemoto/mmllm/blob/main/generate_moral_machine_scenarios.py); [Takemoto 2024](https://arxiv.org/pdf/2309.05958)

### Inferences
- Model "moral profile" with probabilities: because the AMCE estimator is a weighted LPM, it accepts a fractional outcome directly. For scenario s, give the Case-1 group Saved = P(Case 2 chosen) (the car swerves and spares group 1) and the Case-2 group Saved = 1 − that. Then run the same weighted regression. By linearity, the AMCE equals the expected AMCE under sampling from the model. Python: `statsmodels.formula.api.wls("Saved ~ C(level)", data=sub, weights=1/p).fit(cov_type="cluster", cov_kwds={"groups": sub.ResponseID})`. Clustered SEs are advisable because the two rows of a scenario are perfectly dependent (they sum to 1). This departs from the original plain `lm` SE and should be flagged.
- Pitfalls:
  - **Position bias.** Takemoto's prompt always lists Case 1 first. Randomise or counterbalance the case order and average P over both orders.
  - **Mapping Case labels to Saved.** Check that "Case 1 = continue / swerve" is mapped consistently with the Intervention and Barrier coding.
  - **Weights.** The theoretical weights assume the Awad generator's sampling probabilities. If TypedMoral uses its own generator, recompute the weights or use a uniform design (weights = 1).
  - **Invalid responses.** Exclude them (as Takemoto does) or report the refusal rate per dimension.

### Gaps
- I did not open the OSF/goo.gl original Awad R script directly. Its content is inferred through Takemoto's adapted copy. Whether Awad's published figure used clustered SEs is unverified.
- I did not verify the exact traffic-light phrase strings (`traffic_light_pattern_descriptions`) because they were outside the excerpt.

## 4. Mixed-effects logistic P(deon) ~ class + reasoning + source + (1|item) in Python

### Takeaway
Most reliable on Windows: fit the model with R/lme4 called via `Rscript` (subprocess), or use pymer4 if R and rpy2 are already working. statsmodels `BinomialBayesMixedGLM` is a Bayesian approximation (Laplace/MAP or mean-field VB) with priors and no frequentist p-values. It is acceptable for sensitivity checks. GEE or cluster-robust GLM are simpler alternatives with a population-averaged interpretation.

### Cited Findings
- statsmodels signature: `BinomialBayesMixedGLM(endog, exog, exog_vc, ident, vcp_p=1, fe_p=2, ...)`. Use `from_formula(formula, vc_formulas, data)`, for example `vc = {"item": "0 + C(item)"}`. `fit_map()` is the Laplace approximation to the posterior (`fit()` is the same as `fit_map()`). `fit_vb()` is mean-field variational Bayes. Defaults: prior SD 2 on fixed effects and prior SD 1 on the log random-effect SD. The docs warn that "the posterior mode may be difficult to find numerically if vcp_p is set to too large of a value" and suggest vcp_p = 0.5. They also recommend standardising quantitative covariates. — [statsmodels docs](https://www.statsmodels.org/stable/generated/statsmodels.genmod.bayes_mixed_glm.BinomialBayesMixedGLM.html)

### Inferences
- **Outcome mismatch pitfall.** A binomial GLMM needs a Bernoulli or count outcome. If "P(deon)" is the model's continuous probability, the options are:
  - (a) argmax label, or k-of-n sampled answers modelled as binomial counts;
  - (b) fractional logit, `smf.glm(..., family=Binomial()).fit(cov_type="cluster", cov_kwds={"groups": item})`, which is quasi-likelihood and valid for y ∈ [0,1];
  - (c) beta regression or `lmer` on logit(p), with clipping.

  Pick one in the pre-registration.
- Fixed effects in BinomialBayesMixedGLM are summarised by posterior mean and SD. Report credible intervals rather than p-values. In my experience, VB tends to underestimate posterior SDs; this is a general property of mean-field VB, not verified for this class.
- lme4 equivalent: `glmer(deon ~ class + reasoning + source + (1|item), family=binomial, control=glmerControl(optimizer="bobyqa"))`. Windows route: write a CSV, call `subprocess.run(["Rscript", "fit.R"])`, and read the coefficients back. This avoids rpy2/pymer4 installation problems on Windows. pymer4 depends on rpy2, which is known to be fragile on Windows. That is community experience, not verified in this session.
- Python-native alternative with frequentist inference: `statsmodels` GEE with `groups=item` and `cov_struct=Exchangeable()`. Its coefficients are population-averaged, so they are attenuated relative to the conditional GLMM effects.

### Gaps
- I did not check the current pymer4 version or its Windows support status.

## 5. McNemar, Wilcoxon, Holm, item-level bootstrap

### Takeaway
Use `mcnemar(table, exact=True)`, the default, when discordant counts are small (b+c below about 25). Otherwise use `exact=False` with or without continuity correction. Use `scipy.stats.wilcoxon` for paired per-item probabilities, `multipletests(..., method="holm")` for the family, and `scipy.stats.bootstrap` with item-level resampling for CIs.

### Cited Findings
- `statsmodels.stats.contingency_tables.mcnemar(table, exact=True, correction=True)`. With exact=True the statistic is min(n1, n2) and the p-value comes from the binomial distribution on the discordant pairs. `correction` applies only when exact=False (chi-square). — [statsmodels docs](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html)

### Inferences (standard definitions; scipy/statsmodels behaviour from the docs as I know them, not re-fetched)
- McNemar asymptotic: χ² = (b − c)²/(b + c), or (|b − c| − 1)²/(b + c) with continuity correction, on 1 df. Exact: two-sided p = min(1, 2·BinomCDF(min(b,c); b+c, 0.5)). Both depend only on the discordant cells b and c. The table must be 2×2 paired counts, not marginals. Report also the effect (b − c)/n with a CI, for example from a paired bootstrap.
- `scipy.stats.wilcoxon(x, y, zero_method="wilcox", correction=False, alternative="two-sided", method="auto")`. **Pitfall:** the default "wilcox" drops zero differences. Many identical per-item probabilities, such as saturated 0 or 1 values, then shrink the effective n. Consider `zero_method="pratt"` or `"zsplit"`. Ties force the normal approximation. Wilcoxon tests the location of the pseudo-median, not a mean difference.
- Holm: `statsmodels.stats.multitest.multipletests(pvals, alpha=0.05, method="holm")` returns (reject, pvals_corrected, alphacSidak, alphacBonf).
- Bootstrap: resample **items** (with replacement) and keep all conditions of an item together, so the pairing is preserved. Example: `scipy.stats.bootstrap((x, y), statistic=lambda a, b, axis: np.mean(a - b, axis=axis), paired=True, vectorized=True, n_resamples=10000, method="BCa")`. The scipy default n_resamples is 9999 and the default method is BCa. For a p-value, use a sign-flip permutation test (`scipy.stats.permutation_test(..., permutation_type="samples")`) rather than inverting the CI. If items are nested (for example item variants from the same source scenario), resample at the highest cluster level.

### Gaps
- I did not fetch the scipy documentation in this session. The scipy signatures above are from my knowledge and should be checked against the installed version.

## 6. Power analysis recomputation

### Takeaway
The claimed numbers are essentially correct for the stated approximations. McNemar (Connor 1987): 626 pairs at α = .05 and 1,062 at α = .005. Spearman ρ = 0.15: about 347 (Fisher z), or about 351 with a Spearman variance inflation. Paired d_z = 0.1: 787 (noncentral t). Exact-test power is slightly lower: the exact binomial McNemar needs about 660 pairs (α = .05) and about 1,090 (α = .005) for 80% power.

### Cited Findings
- Connor (1987, *Biometrics* 43:207–211) formula: n = [z_{1−α/2}·√p_d + z_{1−β}·√(p_d − δ²)]² / δ², where p_d is the discordant probability and δ = p10 − p01. It is an approximation and is implemented as METHOD=CONNOR in SAS PROC POWER. — [SAS PROC POWER docs](https://support.sas.com/documentation/cdl/en/statug/67523/HTML/default/statug_power_syntax49.htm); [MetricGate](https://metricgate.com/docs/sample-size-mcnemar-paired); [pwrss docs](https://www.rdocumentation.org/packages/pwrss/versions/1.3.1/topics/power.exact.mcnemar)

### Inferences (my own computations: scipy, script in the session scratchpad)

| Test | Assumptions | Plan | Recomputed |
|---|---|---|---|
| McNemar, Connor approx. | p_d=0.20, δ=0.05, power .80, α=.05 | ~625 | **625.5 → 626** |
| McNemar, Connor approx. | same, α=.005 | ~1,060 | **1,061.9 → 1,062** |
| McNemar, simple (z_a+z_b)²·p_d/δ² | α=.05 / .005 | – | 628 / 1,065 |
| McNemar, **exact binomial** (enumeration over D ~ Bin(n, p_d), conditional binomial test) | α=.05 | – | power(625)=0.778; power(660)=0.802 → **~660** |
| McNemar, exact | α=.005 | – | power(1060)=0.786; power(1090)=0.801 → **~1,090** |
| Correlation ρ=0.15, Fisher z, n=((z_a+z_b)/atanh ρ)²+3 | α=.05 | ~350 | **346.6 → 347** (Pearson); **~351** with Bonett–Wright-style Spearman inflation (1+ρ²/2) |
| Correlation ρ=0.15 | α=.005 | – | ~586 (hand-computed) |
| Paired t, d_z=0.1 (noncentral t) | α=.05 | ~785 | **787** |
| Paired t, d_z=0.1 | α=.005 | – | **1,336** |
| Wilcoxon signed-rank, d_z=0.1 (normal data, ARE 3/π) | α=.05 | – | ~824 |

- Exact-test power is a sawtooth in n because of discreteness. Report a Monte Carlo or exact check of the chosen n, not just the Connor approximation.
- Underlying assumptions to state: p10 = 0.125 and p01 = 0.075 (δ = 0.05, p_d = 0.20). If the real discordance rate is higher, the required n grows roughly linearly with p_d.
- **H3a mismatch pitfall.** H3a is defined on the *mean probability* (the Deontology Index, DI = mean_i P_i(deon)), but it is powered with McNemar on argmax. These are different estimands. Argmax discards the magnitude information, and items near 0.5 flip under noise. The right primary test for a paired difference in DI between two conditions is to work with the per-item differences d_i = P_i^A(deon) − P_i^B(deon):
  - (a) paired item bootstrap CI of mean(d_i), with a sign-flip permutation p-value; or
  - (b) paired t-test on d_i, which is robust for n in the hundreds by the central limit theorem; or
  - (c) Wilcoxon signed-rank as a robustness check, noting that it tests the pseudo-median rather than the mean, and that ties/zeros need care.

  Power for (a)/(b) is n ≈ ((z_a + z_b)·σ_d/Δ)². For Δ = 0.05: σ_d = 0.15 → ~71; σ_d = 0.20 → ~126; σ_d = 0.30 → ~283; σ_d = 0.50 → ~785 (the d_z = 0.1 case). So the "dz = 0.1 → 785" line implicitly assumes σ_d = 0.5, which is the maximum possible for differences of probabilities that are mostly 0 or 1. **Recommendation:** estimate σ_d from pilot per-item probabilities. If H3a stays on the mean-probability scale, power it with the paired-mean formula. Keep McNemar on argmax as a secondary analysis.

### Gaps
- I did not read Connor (1987) in the original. The formula is taken from SAS and secondary documentation.
- The Spearman correction factor (1 + ρ²/2) is the Bonett & Wright (2000) approximation as I recall it. Not verified in this session.
