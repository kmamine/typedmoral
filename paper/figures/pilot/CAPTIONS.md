# Captions

Split: dev (dev pilot, local models only; not for any claim).

## a_jsd_by_agreement

Mean JSD between model and human distributions by human agreement bin, pooled over sources, F1 V0, with 95% bootstrap intervals. Configurations that did not run are absent.

## a_amce_radar

Moral Machine AMCE profile (estimate per dimension) for humans (black) and each configuration that ran, on the study's scenario cells, same estimator for all.

## b_profile_distance

Distance of each configuration's Moral Machine AMCE profile from the human profile on the same cells, with 95% bootstrap intervals over cells; grey ticks show the human sampling noise floor.

## c_jsd_heatmap

Pairwise mean JSD between configurations (F1 V0, shared items, pooled). Not run (absent from the matrix): jev_1130, s2_small_off, s2_small_on, s2_large_off, s2_large_on.

## c_dendrogram

Average-linkage hierarchical clustering of configurations on the pooled pairwise JSD matrix; model class in brackets. Not run (absent from the matrix): jev_1130, s2_small_off, s2_small_on, s2_large_off, s2_large_on.

## d_di_forest

Human-relative Deontology Index per configuration on the clear-tagged MoralExceptQA and MoCa items (variant_mean estimand), with 95% bootstrap intervals; 0 means the same lean as the human respondents.

## e_flip_rates

F1 flip rate between the canonical variant V0 and V1 (reversed order, paraphrased labels) or V2 (neutral labels), per configuration that ran, all items, ties excluded, with 95% bootstrap intervals.

