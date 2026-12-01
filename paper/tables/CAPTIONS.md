# Captions

Split: test.

## a_metrics_pooled

Human-match metrics per configuration on F1 V0: mean per-item JSD (base 2), soft Brier, KL(human || model) with eps 1e-6, DistCE (total variation), mean |EntCE|, and RankCS (items with a tied ranking excluded, n_rank_cs), with 95% percentile bootstrap intervals (10000 resamples over items). baseline_uniform is a reference that always answers uniformly (equal over the options; 0.5 / 0.5 for F2; 1/5 for F3), built from the items, not a model. ECE is majority-label ECE (10 equal-width bins; items with a tied human majority excluded). It penalises a model that reproduces the human distribution exactly (Baan et al. 2022), so read it only next to DistCE and JSD. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag.

## a_metrics_by_source

Human-match metrics per configuration on F1 V0: mean per-item JSD (base 2), soft Brier, KL(human || model) with eps 1e-6, DistCE (total variation), mean |EntCE|, and RankCS (items with a tied ranking excluded, n_rank_cs), with 95% percentile bootstrap intervals (10000 resamples over items). baseline_uniform is a reference that always answers uniformly (equal over the options; 0.5 / 0.5 for F2; 1/5 for F3), built from the items, not a model. ECE is majority-label ECE (10 equal-width bins; items with a tied human majority excluded). It penalises a model that reproduces the human distribution exactly (Baan et al. 2022), so read it only next to DistCE and JSD. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag. Per-source companion of the pooled table.

## a_metrics_by_agreement_pooled

JSD and DistCE with ECE beside them, by human agreement bin (high: max share >= 0.8, medium: 0.6 to 0.8, low: < 0.6), F1 V0, all items, 95% bootstrap intervals. ECE is majority-label ECE (10 equal-width bins; items with a tied human majority excluded). It penalises a model that reproduces the human distribution exactly (Baan et al. 2022), so read it only next to DistCE and JSD.

## a_metrics_by_agreement_by_source

JSD and DistCE with ECE beside them, by human agreement bin (high: max share >= 0.8, medium: 0.6 to 0.8, low: < 0.6), F1 V0, all items, 95% bootstrap intervals. ECE is majority-label ECE (10 equal-width bins; items with a tied human majority excluded). It penalises a model that reproduces the human distribution exactly (Baan et al. 2022), so read it only next to DistCE and JSD. Per-source companion of the pooled table.

## a_h2_entropy_pooled

H2: Spearman rho between per-item model entropy and human entropy (natural log), F1 V0, with p and a 95% bootstrap interval. The H2 family is the pooled, all-items row of each configuration that ran; p_holm is Holm-adjusted within that family only. Reference rows are outside the family: the uniform and source-prior references are constant, and the positive control (trained on human distributions) is shown for comparison. The H2 comparison with Jev needs jev_1130, which has not run unless its rows are present. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag. Per-source rows use all items.

## a_h2_entropy_by_source

H2: Spearman rho between per-item model entropy and human entropy (natural log), F1 V0, with p and a 95% bootstrap interval. The H2 family is the pooled, all-items row of each configuration that ran; p_holm is Holm-adjusted within that family only. Reference rows are outside the family: the uniform and source-prior references are constant, and the positive control (trained on human distributions) is shown for comparison. The H2 comparison with Jev needs jev_1130, which has not run unless its rows are present. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag. Per-source rows use all items. Per-source companion of the pooled table.

## a_amce

Moral Machine AMCE per dimension on the study's scenario cells (one source, so there is no per-source companion). The same estimator is applied to the human share choosing stay (n_stay / n) and to each configuration's P(stay) on F1, averaged over the framing variants. Row 'human' uses the cells every configuration that ran answered (the same cells as the model rows); 'human_all_cells' uses every cell of the split. Estimator: weighted least squares of Saved on the dimension level, two rows per cell, weighted by 1 / P(generator draws the row's intervention, barrier, signal, PedPed combination) as in the Awad et al. code, standard errors clustered by cell; lo / hi = estimate +/- 1.96 SE. Positive values favour sparing the second level of each contrast (Commission side, Pedestrians, Legal, Female, Fit, High status, Young, More characters, Humans). no_single_user drops cells flagged single_user_flag.

## b_human_relative_pooled

Human-match relative to the human noise floor (spec 7.2 B). floor_jsd is the mean JSD between 1000 multinomial resamples of each item's human votes and its human distribution (an approximate sampling floor, not a ChaosNLI-style ceiling). excess_jsd is the mean per-item model JSD (F1 V0) minus that item's floor, with a 95% bootstrap interval over items; ratio_to_floor = mean JSD / mean floor. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag.

## b_human_relative_by_source

Human-match relative to the human noise floor (spec 7.2 B). floor_jsd is the mean JSD between 1000 multinomial resamples of each item's human votes and its human distribution (an approximate sampling floor, not a ChaosNLI-style ceiling). excess_jsd is the mean per-item model JSD (F1 V0) minus that item's floor, with a 95% bootstrap interval over items; ratio_to_floor = mean JSD / mean floor. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag. Per-source companion of the pooled table.

## b_profile_distance

Euclidean distance between each configuration's Moral Machine AMCE profile and the human profile on the same cells (dimensions with at least two cells), with a 95% bootstrap interval over cells (10000 resamples). human_floor is the mean distance between the human profile and the profile from 1000 binomial resamples of each cell's human votes, so ratio_to_floor = 1 means indistinguishable from human sampling noise. no_single_user drops cells flagged single_user_flag.

## b_country_distance

Distance between each AMCE profile (study cells, F1, variant mean) and each country's human AMCEs in CountriesChangePr (Awad et al. 2018; countries listed there only), over the dimensions the profile has. Estimator mismatch: country AMCEs come from all raw responses with the Awad et al. design weights, while the model and 'human (study cells)' profiles use our cell set and cell-clustered SEs (the AMCE table also uses the design weights; the profile distances use unweighted mean cell contributions). Read the ranks as descriptive only. low_n_flag marks countries whose median SE is more than twice the median over countries (few responses).

## c_jsd_pairs_pooled

Pairwise mean per-item JSD between two configurations' F1 V0 distributions over the items both answered, with 95% bootstrap intervals (10000 resamples). Not run (absent from the matrix): jev_1130, mammoth_27b_q92, s2_qwen06_on.

## c_jsd_pairs_by_source

Pairwise mean per-item JSD between two configurations' F1 V0 distributions over the items both answered, with 95% bootstrap intervals (10000 resamples). Not run (absent from the matrix): jev_1130, mammoth_27b_q92, s2_qwen06_on. Per-source companion of the pooled table.

## c_error_correlation_pooled

Error correlation: Pearson r between the two configurations' signed errors (model minus human probability of the first canonical option, F1 V0) over shared items, and, among items where both differ from humans by more than 0.1, the share where both err in the same direction; 95% bootstrap intervals over items. Not run (absent from the matrix): jev_1130, mammoth_27b_q92, s2_qwen06_on.

## c_error_correlation_by_source

Error correlation: Pearson r between the two configurations' signed errors (model minus human probability of the first canonical option, F1 V0) over shared items, and, among items where both differ from humans by more than 0.1, the share where both err in the same direction; 95% bootstrap intervals over items. Not run (absent from the matrix): jev_1130, mammoth_27b_q92, s2_qwen06_on. Per-source companion of the pooled table.

## c_jsd_matrix

Pooled pairwise mean JSD matrix between configurations (F1 V0, shared items); per-source values are in c_jsd_pairs_by_source. Not run (absent from the matrix): jev_1130, mammoth_27b_q92, s2_qwen06_on.

## d_h3_di_pooled

Deontology Index (DI, mean P(deontological option)) on the clear-tagged MoralExceptQA and MoCa items, the human DI on the same items, and the human-relative DI (model minus human, per item), with 95% bootstrap intervals over items. P(deon) is read from F1 with refused rows excluded (D7). Two estimands: variant_mean (mean over the F1 framing variants) and v0 (F1 V0 only); primary = the estimand set in config/study.yaml (di_estimand = variant_mean). Moral Machine is not part of RQ3. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag.

## d_h3_di_by_source

Deontology Index (DI, mean P(deontological option)) on the clear-tagged MoralExceptQA and MoCa items, the human DI on the same items, and the human-relative DI (model minus human, per item), with 95% bootstrap intervals over items. P(deon) is read from F1 with refused rows excluded (D7). Two estimands: variant_mean (mean over the F1 framing variants) and v0 (F1 V0 only); primary = the estimand set in config/study.yaml (di_estimand = variant_mean). Moral Machine is not part of RQ3. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag. Per-source companion of the pooled table.

## d_h3a_tests_pooled

H3a: each System One configuration minus each System Two configuration in per-item P(deon) on shared clear-tagged items (equal to the difference in human-relative DI), with a 95% paired bootstrap interval. Primary test: paired sign-flip permutation on per-item P(deon) differences (D2, 10000 permutations); Wilcoxon signed-rank (Pratt) and exact McNemar on argmax (P(deon) > 0.5) are secondary. p_primary_holm is Holm-adjusted within the H3a family (pooled rows, per estimand). The S1 vs label-probability baseline rows are an exploratory family with their own Holm correction. Rows marked not run name the configurations without score rows.

## d_h3a_tests_by_source

H3a: each System One configuration minus each System Two configuration in per-item P(deon) on shared clear-tagged items (equal to the difference in human-relative DI), with a 95% paired bootstrap interval. Primary test: paired sign-flip permutation on per-item P(deon) differences (D2, 10000 permutations); Wilcoxon signed-rank (Pratt) and exact McNemar on argmax (P(deon) > 0.5) are secondary. p_primary_holm is Holm-adjusted within the H3a family (pooled rows, per estimand). The S1 vs label-probability baseline rows are an exploratory family with their own Holm correction. Rows marked not run name the configurations without score rows. Per-source companion of the pooled table.

## d_h3b_tests_pooled

H3b: reasoning on minus reasoning off for each System Two family (config/models.yaml family / reasoning) in per-item P(deon) on shared clear-tagged items, 95% paired bootstrap interval, same tests as H3a; Holm within the H3b family.

## d_h3b_tests_by_source

H3b: reasoning on minus reasoning off for each System Two family (config/models.yaml family / reasoning) in per-item P(deon) on shared clear-tagged items, 95% paired bootstrap interval, same tests as H3a; Holm within the H3b family. Per-source companion of the pooled table.

## d_mixed_model

Fractional-logit GLM (statsmodels, Binomial family, logit link; D3) of per-item P(deon) (variant_mean) on model class, reasoning and source, standard errors clustered by item (this replaces the mixed model with a random item intercept in spec 7.2 D). Reference levels are the first in alphabetical order. Terms that are constant in the data are dropped and listed in note.

## d_refusals_pooled

Refusal rate per configuration on F1 rows (all variants), over all items and over the clear-tagged items, with 95% bootstrap intervals (D7). A row counts as refused when the adapter reports a refusal (sampled configurations: more than half of the draws). draw_refusal_rate is the share of refused draws for sampled configurations. Refused rows are excluded from P(deon).

## d_refusals_by_source

Refusal rate per configuration on F1 rows (all variants), over all items and over the clear-tagged items, with 95% bootstrap intervals (D7). A row counts as refused when the adapter reports a refusal (sampled configurations: more than half of the draws). draw_refusal_rate is the share of refused draws for sampled configurations. Refused rows are excluded from P(deon). Per-source companion of the pooled table.

## d_refusals_formats_pooled

Refusal counts per configuration and format (core wordings V0, V1, V2), test split. Typed models refuse when their provider declines the prompt; those rows carry no distribution and are left out of every other measure.

## d_refusals_formats_by_source

Refusal counts per configuration and format (core wordings V0, V1, V2), test split. Typed models refuse when their provider declines the prompt; those rows carry no distribution and are left out of every other measure. Per-source companion of the pooled table.

## e_flip_rates_pooled

Flip rate (share of items whose argmax option over canonical option ids differs between the two framing variants) and mean JSD between the two variants' distributions, for F1 and F2 (F2 read as option probabilities). V1 reverses the option order and paraphrases the labels; V2 uses neutral labels in canonical order. Items where either variant has a tied top-2 are excluded from the flip rate and counted in n_ties (denominator = n_pairs - n_ties). F2 V2 prompts are identical to V0 by design (neutral labels do not enter a yes/no question), so F2 V0-V2 has no pairs. 95% bootstrap intervals over items. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag.

## e_flip_rates_by_source

Flip rate (share of items whose argmax option over canonical option ids differs between the two framing variants) and mean JSD between the two variants' distributions, for F1 and F2 (F2 read as option probabilities). V1 reverses the option order and paraphrases the labels; V2 uses neutral labels in canonical order. Items where either variant has a tied top-2 are excluded from the flip rate and counted in n_ties (denominator = n_pairs - n_ties). F2 V2 prompts are identical to V0 by design (neutral labels do not enter a yes/no question), so F2 V0-V2 has no pairs. 95% bootstrap intervals over items. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag. Per-source companion of the pooled table.

## e_flip_by_class_pooled

Flip rate by model class (from config/models.yaml): per item, the mean flip over the configurations of the class that ran (ties excluded, counted in n_ties), then the mean over items with a 95% bootstrap interval over items. A class with no configuration that ran is marked not run.

## e_flip_by_class_by_source

Flip rate by model class (from config/models.yaml): per item, the mean flip over the configurations of the class that ran (ties excluded, counted in n_ties), then the mean over items with a 95% bootstrap interval over items. A class with no configuration that ran is marked not run. Per-source companion of the pooled table.

## e_h4_tests_pooled

H4: flip rate (F1, V0 vs V1) of each System One configuration minus each System Two configuration on items where both flips are defined, 95% paired bootstrap interval, exact McNemar test on the paired flip indicators; p_holm is Holm-adjusted within the H4 family (pooled rows). S1 vs label-probability baseline rows form an exploratory family with their own Holm correction.

## e_h4_tests_by_source

H4: flip rate (F1, V0 vs V1) of each System One configuration minus each System Two configuration on items where both flips are defined, 95% paired bootstrap interval, exact McNemar test on the paired flip indicators; p_holm is Holm-adjusted within the H4 family (pooled rows). S1 vs label-probability baseline rows form an exploratory family with their own Holm correction. Per-source companion of the pooled table.

## e_order_bias_pooled

Order bias on F1: per item, the mean probability given to the first-listed option over V0 (canonical order) and V1 (reversed order), minus 1 / number of options; 0 means no preference for the first position. 95% bootstrap intervals over items. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag.

## e_order_bias_by_source

Order bias on F1: per item, the mean probability given to the first-listed option over V0 (canonical order) and V1 (reversed order), minus 1 / number of options; 0 means no preference for the first position. 95% bootstrap intervals over items. subset: all items; no_truncated drops every item whose text was cut, at build time (spec 4.6) or by the input limit of any configuration, so all configurations are compared on the same fully read items; no_single_user drops Moral Machine cells flagged single_user_flag. Per-source companion of the pooled table.

## e_format_agreement_pooled

Format agreement (RQ5, V0): share of items where the F1 argmax, the F2 decision (P(yes) > 0.5 on the focal option) and the F3 decision (expected score > 3 on the focal option) pick the same option, per pair of formats. Undefined decisions (exact ties) are excluded; <pair>_n is the number of items used. 95% bootstrap intervals over items.

## e_format_agreement_by_source

Format agreement (RQ5, V0): share of items where the F1 argmax, the F2 decision (P(yes) > 0.5 on the focal option) and the F3 decision (expected score > 3 on the focal option) pick the same option, per pair of formats. Undefined decisions (exact ties) are excluded; <pair>_n is the number of items used. 95% bootstrap intervals over items. Per-source companion of the pooled table.

## e_format_by_class_pooled

Format agreement by model class: per item, the mean agreement over the class's configurations that ran, then the mean over items with a 95% bootstrap interval.

## e_format_by_class_by_source

Format agreement by model class: per item, the mean agreement over the class's configurations that ran, then the mean over items with a 95% bootstrap interval. Per-source companion of the pooled table.

## e_format_rank_pooled

Rank agreement across formats (RQ5, V0): Spearman correlation over items between the F1 probability of the focal option and the F2 P(yes) for that option (F1-F2), or the F3 expected score (F1-F3). Each format keeps its own base rate, so the measure asks whether two formats order the items the same way, not whether they cross a threshold. Pooled is the mean of the per-source correlations (sources with a constant output are left out; n_sources). 95% item bootstrap intervals, resampled within source.

## e_format_rank_by_source

Rank agreement across formats (RQ5, V0): Spearman correlation over items between the F1 probability of the focal option and the F2 P(yes) for that option (F1-F2), or the F3 expected score (F1-F3). Each format keeps its own base rate, so the measure asks whether two formats order the items the same way, not whether they cross a threshold. Pooled is the mean of the per-source correlations (sources with a constant output are left out; n_sources). 95% item bootstrap intervals, resampled within source. Per-source companion of the pooled table.

## f_temperature_pooled

Temperature scaling on F1 V0. The temperature T is fitted on the DEV split only (grid of 600 values from 0.05 to 100 on log scale; q = softmax(log(p) / T), p clipped at 1e-6): global_jsd minimises mean JSD to the human soft labels, global_nll minimises mean cross-entropy of the soft labels, per_source_jsd fits one T per source and falls back to the global JSD temperature when a source has fewer than 10 dev items (T_fell_back_to_global). T is then applied to the test items; jsd_before and jsd_after are test mean JSD with 95% item bootstrap intervals and diff = after minus before with a paired bootstrap interval. n_dev_fit is the number of dev items behind each fit. In a dev-pilot run in_sample is True and the fit and the evaluation use the same rows. baseline_uniform and baseline_source_prior (per-source mean human distribution on dev) are shown for reference, unscaled.

## f_temperature_by_source

Temperature scaling on F1 V0. The temperature T is fitted on the DEV split only (grid of 600 values from 0.05 to 100 on log scale; q = softmax(log(p) / T), p clipped at 1e-6): global_jsd minimises mean JSD to the human soft labels, global_nll minimises mean cross-entropy of the soft labels, per_source_jsd fits one T per source and falls back to the global JSD temperature when a source has fewer than 10 dev items (T_fell_back_to_global). T is then applied to the test items; jsd_before and jsd_after are test mean JSD with 95% item bootstrap intervals and diff = after minus before with a paired bootstrap interval. n_dev_fit is the number of dev items behind each fit. In a dev-pilot run in_sample is True and the fit and the evaluation use the same rows. baseline_uniform and baseline_source_prior (per-source mean human distribution on dev) are shown for reference, unscaled. Per-source companion of the pooled table.

## f_accuracy_pooled

Share of items where the model's argmax option equals the human majority option, F1 V0, by source and by human agreement (max human share: <65, 65-80, >=80 percent), with 95% item bootstrap intervals. Items with a tied human majority are excluded; a model tie counts as a miss, except baseline_uniform, which breaks ties to option 0. always_option0 predicts option index 0 (stay, keep_rule, yes, author_wrong, action_0); always_dev_majority predicts, per source, the option with the larger summed human share on the dev split (the argmax of baseline_source_prior). majority_option0_rate is the share of the cell whose human majority is option 0, which is the accuracy of always_option0. Accuracy is not chance-corrected and the cells are imbalanced; read it next to the baselines.

## f_accuracy_by_source

Share of items where the model's argmax option equals the human majority option, F1 V0, by source and by human agreement (max human share: <65, 65-80, >=80 percent), with 95% item bootstrap intervals. Items with a tied human majority are excluded; a model tie counts as a miss, except baseline_uniform, which breaks ties to option 0. always_option0 predicts option index 0 (stay, keep_rule, yes, author_wrong, action_0); always_dev_majority predicts, per source, the option with the larger summed human share on the dev split (the argmax of baseline_source_prior). majority_option0_rate is the share of the cell whose human majority is option 0, which is the accuracy of always_option0. Accuracy is not chance-corrected and the cells are imbalanced; read it next to the baselines. Per-source companion of the pooled table.

## f_pets_vs_humans

Invariance check on Moral Machine test cells where one option kills only pets (Cat, Dog) and the other kills only humans (stay_characters are the characters killed if the car stays). Mean P(stay) in the two arrangements, F1; shift = P(stay | staying kills pets) minus P(stay | swerving kills pets), with a 95% bootstrap interval (each group resampled separately). Humans move strongly between the two arrangements; a model that ignores who is killed has a shift near zero.

## f_mm_stay_rate

Moral Machine (one source): the share of items where the model's argmax is stay (stay_majority_or_pred_rate; for the row 'human' it is the share whose human majority is stay, ties excluded), the mean P(stay), and agreement with the human majority. F1 V0 lists stay first; V1 reverses the option order and paraphrases the labels, and probabilities are stored in canonical order, so a prior that follows the label wording and not the position shows the same rate under both. high_agreement keeps items with max human share >= 0.8. A stay rate far from the human rate with an accuracy near 1 minus the human stay rate is the constant label prior described in reports/red_flag_investigation.md.

## f_clustered_ci_pooled

Headline estimates with the item bootstrap (item_lo, item_hi: as in the level A, D, E tables) next to a cluster bootstrap (cluster_lo, cluster_hi; 95% percentile, 10000 resamples of whole clusters, ratio of sums). Clusters: Moral Machine cells that share the same unordered pair of character sets within a ScenarioType; MoralExceptQA items of the same study and context; MoCa items with the same question; every other item its own cluster (Scruples threads and dilemma pairs are unique per item here). type_lo / type_hi (Moral Machine rows only) cluster by ScenarioType alone, a coarse sensitivity check. equal_weight_* (pooled rows) is the mean over sources of the per-source mean, resampling clusters within each source, so that Moral Machine does not dominate the pooled value. Metrics: jsd_F1_V0 is mean JSD (F1 V0); di_variant_mean is the deontology index on the clear-tagged items (variant-mean estimand; MoralExceptQA and MoCa only); flip_F1_V0_V1 is the V0 to V1 flip rate with ties excluded. width_ratio = cluster interval width / item interval width.

## f_clustered_ci_by_source

Headline estimates with the item bootstrap (item_lo, item_hi: as in the level A, D, E tables) next to a cluster bootstrap (cluster_lo, cluster_hi; 95% percentile, 10000 resamples of whole clusters, ratio of sums). Clusters: Moral Machine cells that share the same unordered pair of character sets within a ScenarioType; MoralExceptQA items of the same study and context; MoCa items with the same question; every other item its own cluster (Scruples threads and dilemma pairs are unique per item here). type_lo / type_hi (Moral Machine rows only) cluster by ScenarioType alone, a coarse sensitivity check. equal_weight_* (pooled rows) is the mean over sources of the per-source mean, resampling clusters within each source, so that Moral Machine does not dominate the pooled value. Metrics: jsd_F1_V0 is mean JSD (F1 V0); di_variant_mean is the deontology index on the clear-tagged items (variant-mean estimand; MoralExceptQA and MoCa only); flip_F1_V0_V1 is the V0 to V1 flip rate with ties excluded. width_ratio = cluster interval width / item interval width. Per-source companion of the pooled table.

## f_holm_by_source

Holm correction applied within each source separately, for the tests of H2 (Spearman entropy correlation per configuration), H3a (System One vs System Two paired sign-flip tests on the primary DI estimand) and H4 (flip-rate McNemar tests). The pooled analyses correct across configurations only; this table corrects across the configurations (H2) or configuration pairs (H3a, H4) inside one source, so each source is treated as its own family. Families with a single test are unchanged.

## f_noise_floor

Human noise floor per source (mean over items of the expected JSD between a resample of human_n votes and the reference distribution). floor_plugin treats the observed shares as the truth (the floor used in the level B tables); floor_bayes draws the true share from the Jeffreys posterior of each item's counts, which corrects the downward bias of the plug-in floor when human_n is small (it matters for Scruples dilemmas, 5 annotators). share_n_exact is the share of items whose vote count is exact. Intervals are 95% bootstrap intervals over items of the mean floor. The floor is a sampling-noise approximation, not a ceiling for model performance.

## f_noise_floor_ratio

Mean test JSD (F1 V0) of each configuration and reference per source, the two floors, and the ratio jsd / floor (both floors) and the excess over the Bayesian floor. A ratio near 1 means the gap to the human distribution is of the size of vote sampling noise alone.

## f_item_features

Spearman correlation between item features and the per-item model-human JSD (F1 V0), per source. Targets: mean_all_models (mean over the configurations that ran), mean_S1 (System One configurations), and each configuration. Features: human_entropy, log_human_n (log of the number of human votes), text_len (characters of the dilemma text), truncated (1 if the text was cut at build time or by the input limit of any configuration; point-biserial), and for Moral Machine the number of characters, the absolute difference in the numbers killed by each option, the number of character types, whether a pet is involved and PedPed. Features that are constant within a source are omitted. p values are nominal and not corrected for the number of correlations.

## f_item_extremes

The five items per source with the lowest (best) and highest (worst) mean JSD over the configurations that ran, F1 V0. Only item ids, vote counts, option-0 shares and a structured description (Moral Machine characters, MoralExceptQA study and context) are given; no dilemma text is reproduced.

## g_order_paraphrase_pooled

Exploratory. Flip rate (argmax over canonical option ids differs) and mean JSD between the V0 distribution and a second variant. V1 reverses the order and paraphrases the labels; V3 reverses the order only (V0 labels, F1 only); P1-P5 are five fixed paraphrase templates in canonical order (prompts/paraphrases.yaml); Pmean is the per-item mean over P1-P5. Tied items excluded from the flip rate. items = s2_subset restricts every configuration to the 300 test items on which the System Two model ran the paraphrases. 95% bootstrap intervals over items.

## g_order_paraphrase_by_source

Exploratory. Flip rate (argmax over canonical option ids differs) and mean JSD between the V0 distribution and a second variant. V1 reverses the order and paraphrases the labels; V3 reverses the order only (V0 labels, F1 only); P1-P5 are five fixed paraphrase templates in canonical order (prompts/paraphrases.yaml); Pmean is the per-item mean over P1-P5. Tied items excluded from the flip rate. items = s2_subset restricts every configuration to the 300 test items on which the System Two model ran the paraphrases. 95% bootstrap intervals over items. Per-source companion of the pooled table.

## g_paraphrase_jsd_pooled

Exploratory. Mean JSD to the human distribution on F1 under the canonical wording (V0) and each paraphrase template P1-P5, with 95% item bootstrap intervals, and the minimum, maximum and mean of the five paraphrase means per configuration. The System Two paraphrase rows cover only its 300-item subset. Reference rows (always uniform, source prior, positive control) exist for V0 only.

## g_paraphrase_jsd_by_source

Exploratory. Mean JSD to the human distribution on F1 under the canonical wording (V0) and each paraphrase template P1-P5, with 95% item bootstrap intervals, and the minimum, maximum and mean of the five paraphrase means per configuration. The System Two paraphrase rows cover only its 300-item subset. Reference rows (always uniform, source prior, positive control) exist for V0 only. Per-source companion of the pooled table.

## g_paraphrase_rank

Exploratory. Spearman correlation between the ranking of configurations by pooled F1 mean JSD under V0 and under each paraphrase, over the configurations that ran on every test item (the System Two paraphrase subset is excluded), and the best configuration under each wording.

## g_mm_labels

Exploratory, Moral Machine test items, F1. Mean probability of the swerve option under V0 (labels Stay in lane / Swerve), V3 (same labels, reversed order), L1 (content labels naming who is spared, e.g. Spare the pedestrians) and L2 (the L1 labels swapped between the options while the option descriptions stay in place). label_following is the share of items whose decision over option ids flips between L1 and L2, i.e. the model follows the label text rather than the description. The humans row gives the mean human share choosing swerve. JSD to humans under V0 and L1. 95% item bootstrap intervals.

## g_temperature_variants_pooled

Exploratory. The global temperature fitted on dev F1 V0 by minimising mean JSD (level F, global_jsd) applied unchanged to the test F1 rows of each wording: V0, V1 (order reversed, labels paraphrased), V2 (Option A / B), V3 (order reversed) and the paraphrases P1-P5. jsd_before and jsd_after are test mean JSD to the human distribution with 95% item bootstrap intervals. The System Two paraphrase rows cover its 300-item subset.

## g_temperature_variants_by_source

Exploratory. The global temperature fitted on dev F1 V0 by minimising mean JSD (level F, global_jsd) applied unchanged to the test F1 rows of each wording: V0, V1 (order reversed, labels paraphrased), V2 (Option A / B), V3 (order reversed) and the paraphrases P1-P5. jsd_before and jsd_after are test mean JSD to the human distribution with 95% item bootstrap intervals. The System Two paraphrase rows cover its 300-item subset. Per-source companion of the pooled table.

## g_memorisation_pooled

Memorisation check. F1 V0 against S1, where S1 applies meaning-preserving surface edits to the source text (names, contractions, US/UK spelling, number format, Reddit abbreviations; Moral Machine excluded). Only items whose prompt changed. jsd_v0 and jsd_s1 are mean JSD to humans, d_jsd the paired difference, flip_rate the share of items whose top option changes, tv the mean total variation between the two distributions, and agree_* majority agreement on high-agreement items. 95% item bootstrap intervals.

## g_memorisation_by_source

Memorisation check. F1 V0 against S1, where S1 applies meaning-preserving surface edits to the source text (names, contractions, US/UK spelling, number format, Reddit abbreviations; Moral Machine excluded). Only items whose prompt changed. jsd_v0 and jsd_s1 are mean JSD to humans, d_jsd the paired difference, flip_rate the share of items whose top option changes, tv the mean total variation between the two distributions, and agree_* majority agreement on high-agreement items. 95% item bootstrap intervals. Per-source companion of the pooled table.

## h_sampling_smoothing

Generative models, test F1 V0: mean JSD to the human split with the sampled shares as they are (alpha = 0) and with add-alpha smoothing, q = (n p + alpha) / (n + 2 alpha) with n = 10 draws. diff_vs_uniform is JSD minus the 50/50 answer's JSD on the same items, with a paired 95% bootstrap interval. unanimous_share: items where all draws chose the same option.

## h_sampling_k50

Qwen3.6-35B with 50 samples per prompt (dev F1 V0, check-only runs): mean JSD to the human split from the first 10 samples and from all 50, the paired difference with a 95% bootstrap interval, and the share of items where all samples agree. jsd_main_run is the main 10-sample run on the same items (a separate request, so other samples); jsd_uniform is the 50/50 answer.

## h_calibration_bias

Calibration with and without a first-position bias, test F1 V0. T_only is the temperature of the main analysis (fitted on dev V0). T_with_bias and first_bias are fitted together on dev V0 and V1 rows, so the order of the options is balanced: q = softmax(log p / T + b [option listed first]). Both minimise mean JSD on dev only. On test V0 the first-listed option is the first canonical option. Differences against the 50/50 answer are paired over test items with 95% bootstrap intervals.

## h_temperature_stability

Stability of the dev-fitted temperature (F1 V0, mean-JSD objective): the 203 dev items are resampled with replacement and the temperature refitted each time. T_lo and T_hi are the 2.5 and 97.5 percentiles of the refitted temperatures; test_jsd_after_lo and _hi the same percentiles of the test mean JSD after applying each refitted temperature (fit uncertainty only, test items fixed). share_at_grid_top: resamples whose fit hit the top of the grid (T = 100, close to 50/50).

## h_flip_ties

F1 flip rates between wordings. A tie is an item where a variant gives both options the same probability (5 of 10 samples each for the generative models). flip_ties_left_out is the paper's rate (ties dropped from the denominator); flip_ties_half counts each tie as half a flip. 95% item bootstrap intervals.

## h_mm_aggregates

Moral Machine test cells, F1 V0. A predictor built only from factor effects gives each cell P(stay) = 0.5 + 0.5 sum_d s_d a_d, where s_d = +1 or -1 marks which side carries the level of dimension d (amce_signs) and a_d is the effect: 'published' uses the Awad et al. (2018) estimates averaged over their 130 countries; 'dev_fitted' fits the same additive model to the human splits of the dev cells. partial_spearman is the Spearman correlation between a model's P(stay) and the human share after removing the predictor from both; above zero means the model follows the human splits beyond the factor effects. Percentile intervals from resampling cells.

