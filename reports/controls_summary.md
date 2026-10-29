# Controls summary (parser fix, level F analyses)

Date: 2026-10-29. Test split, regenerated from the cache only (no model, GPU or API). Raw data untouched.

## 1. Parser fix (s2_qwen06_off only)

Unparseable draws on the test F1 rows (18,070 draws per variant):

| Variant | Before | After |
|---|---|---|
| V0 | 823 (4.6%) | 0 |
| V1 | 1,669 (9.2%) | 35 (0.2%) |
| V2 | 612 (3.4%) | 4 |

Rows with a parse error (no usable draw): 11 before, 0 after. A leading bare label now wins over later "Option X" mentions. No other configuration changed: every A to E table is identical for the other eight configurations apart from the new reference rows.

## Changed headline numbers (s2_qwen06_off, old to new)

| Quantity | Old | New |
|---|---|---|
| Pooled JSD, F1 V0 | 0.2734 [0.2624, 0.2846] | 0.2737 [0.2628, 0.2850] |
| DI (variant mean, clear-tagged) | 0.4446 | 0.4452 |
| Flip rate V0-V1 (F1) | 0.713 | 0.754 |
| Flip rate V0-V2 (F1) | 0.176 | 0.162 |
| Order bias (F1) | -0.249 | -0.267 |
| Format agreement F1-F2 / F1-F3 | 0.701 / 0.190 | 0.686 / 0.171 |
| H3a Laya-TD minus S2, diff (p Holm) | -0.0251 (0.242) | -0.0257 (0.216) |
| H4 Laya-TD minus S2 flip diff | -0.525 | -0.564 |
| H2 entropy rho (p Holm) | -0.056 (0.121) | -0.057 (0.111) |

Nothing moves materially: no sign, significance or ranking changes. The V0-V1 flip rate rises by 4 points because many previously dropped draws were position-following "B" answers.

## 2. New controls

Caveat first. The dev split in the cache is incomplete: temperature fits use 75 dev items (S1 configurations; 27 Moral Machine, 16 MoralExceptQA, 16 Scruples anecdotes, 12 Scruples dilemmas, 4 MoCa) and 50 for the S2 configuration. I did not run models to fill it. Per-source fits with fewer than 10 dev items fall back to the global temperature.

**2a Temperature scaling (dev-fitted, test JSD).** Scaling pulls all models towards uniform (fitted T between 4.6 and 49). Test JSD uniform is 0.0737 [0.0694, 0.0780]. After global scaling: Laya-TD 0.0755, OpenJev 0.0738, Laya-EN 0.0761, Laya-ML 0.0747, JevStyle 0.0793, GLiClass 0.0722 (per-source T 0.0702, the lowest), Qwen-LabelProb 0.0736, Qwen3-0.6B 0.0773. No scaled model is clearly better than always-uniform; the lowest, GLiClass with per-source T, is 0.0035 below it with overlapping intervals. Calibration alone therefore does not close the gap to the human distributions. Large part of the raw gap was overconfidence.

**2b Baselines.** baseline_source_prior (per-source mean dev human distribution) has test JSD 0.0738 [0.0694, 0.0781], the same as uniform, because the per-source means are close to 50/50. It is in the A and B tables. Majority-label agreement: always option 0 scores 0.506 overall, always dev-majority 0.533; on items with at least 80% human agreement always dev-majority scores 0.624 [0.586, 0.661], above every model (best: Qwen-LabelProb 0.571, GLiClass 0.566).

**2c Agreement by source and bin, label prior.** Table f_accuracy, figure a32. Moral Machine: seven of eight configurations predict stay on at most 20% of items under V0 (human stay-majority rate 0.514). Under V1 several flip (Laya-EN 1.00, S2 0.97), so some priors follow position and some follow label wording. Pets versus humans: human P(stay) differs by 0.60 between the two arrangements; Laya-TD -0.007, OpenJev -0.010, Laya-EN -0.028, JevStyle -0.005, Qwen3-0.6B 0.000; GLiClass -0.26 has the wrong sign.

**2d Clustered bootstrap.** Cluster intervals are 1% to 24% wider than item intervals for pooled JSD and up to 1.53 for DI (few MoralExceptQA base scenarios, 108 clusters for 166 items). Moral Machine clusters (561 for 810 cells) hardly matter, but clustering by ScenarioType alone (7 clusters) widens intervals a lot (Laya-TD MM JSD [0.073, 0.133] versus [0.087, 0.103]), so MM precision depends on the clustering assumption. Equal-weight-source pooling changes point estimates more than clustering does: S2 JSD 0.274 to 0.244, Qwen-LabelProb 0.227 to 0.246, Laya-EN V0-V1 flip rate 0.618 to 0.410 (Moral Machine flips on every item), S2 flip 0.754 to 0.583. Holm within source (f_holm_by_source): H3a unchanged (5 of 6 significant in MoCa and in MoralExceptQA); H4 loses one test in MoCa (1 to 0) and Scruples anecdotes (5 to 4); H2 loses one in Moral Machine and two in Scruples anecdotes.

**2e Noise floors (per source, plug-in and Bayesian).** Bayesian floors: Moral Machine 0.0004, MoCa 0.0077, MoralExceptQA 0.0031, Scruples anecdotes 0.0121, Scruples dilemmas 0.0423. The plug-in floor underestimates by 12 to 16% on Scruples (small n). Ratios to floor are 2 to 5 on Scruples dilemmas for most models and in the hundreds on Moral Machine, where the floor is almost zero. MoralExceptQA vote counts are approximate (human_n_exact false for all).

**2f Item level.** Human entropy is the strongest predictor of model-human JSD, negatively (rho -0.30 MoCa, -0.48 Moral Machine, -0.74 MoralExceptQA, -0.71 Scruples anecdotes, -0.79 Scruples dilemmas): error is largest where humans agree. Number of votes, text length and truncation are weak. Moral Machine worst items are cells with humans near unanimously choosing stay (for example cats and dogs versus people) where models give stay about 0.2. Best items are near 50/50 cells.

## Concerns

- Dev cache is partial (75 items), so temperature results are noisy; filling the dev cache is a model run and needs your go-ahead.
- The existing level B plug-in floor drops 4 MoralExceptQA items whose JSD is NaN (scipy rounding); effect negligible. The new floors use a clipped JSD.
- Item-level and per-source tables carry nominal p values without correction for the number of correlations.
