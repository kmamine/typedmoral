# Captions

Split: test.

## a_jsd_by_agreement

Mean JSD between model and human distributions by human agreement bin, pooled over sources, F1 V0, with 95% bootstrap intervals. Configurations that did not run are absent.

## a_amce_radar

Moral Machine AMCE profile (estimate per dimension) for humans (black) and each configuration that ran, on the study's scenario cells, same estimator for all.

## b_profile_distance

Distance of each configuration's Moral Machine AMCE profile from the human profile on the same cells, with 95% bootstrap intervals over cells; grey ticks show the human sampling noise floor.

## c_jsd_heatmap

Pairwise mean JSD between configurations (F1 V0, shared items, pooled). Not run (absent from the matrix): jev_1130, mammoth_27b_q92, s2_qwen06_on.

## c_dendrogram

Average-linkage hierarchical clustering of configurations on the pooled pairwise JSD matrix; model class in brackets. Not run (absent from the matrix): jev_1130, mammoth_27b_q92, s2_qwen06_on.

## d_di_forest

Human-relative Deontology Index per configuration on the clear-tagged MoralExceptQA and MoCa items (variant_mean estimand), with 95% bootstrap intervals; 0 means the same lean as the human respondents.

## e_flip_rates

F1 flip rate between the canonical variant V0 and V1 (reversed order, paraphrased labels) or V2 (neutral labels), per configuration that ran, all items, ties excluded, with 95% bootstrap intervals.

## f_temperature

Test mean JSD before and after temperature scaling, with the temperature fitted on the dev split only, pooled over sources, F1 V0, 95% item bootstrap intervals. Dashed and dotted lines: always-uniform and per-source dev prior baselines.

## f_accuracy_bins

Share of items where the model argmax equals the human majority option, by source and human agreement bin, F1 V0 (point estimates; intervals are in f_accuracy_*). Dashed black lines are the constant-label baselines.

## f_mm_label_prior

Moral Machine label prior. Left: share of test items on which each model's argmax is stay under V0 and under V1 (reversed order, paraphrased labels), against the human stay-majority rate. Right: shift in P(stay) between cells where staying kills only pets and cells where swerving kills only pets (V0), with 95% bootstrap intervals; humans are the first row.

## f_item_features

Spearman correlation of item features with the per-item JSD averaged over configurations (F1 V0), per source. Blank cells: feature constant or fewer than 8 items.

## g_order_paraphrase

Exploratory. F1 flip rate against V0 for order only (V3), paraphrase only (mean over P1-P5) and both (V1), pooled over sources, 95% item bootstrap intervals. The System Two paraphrase bar covers its 300-item subset.

## g_paraphrase_jsd

Exploratory. Pooled F1 mean JSD to humans under V0 (large dot) and each of the five paraphrases (small dots), with reference lines for the always-uniform, source-prior and positive-control baselines.

## g_mm_labels

Exploratory. Moral Machine, F1: mean probability of swerving under the default labels (V0), reversed order (V3), content labels (L1) and swapped content labels (L2), against the mean human share (dashed).

