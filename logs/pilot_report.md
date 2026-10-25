# TypedMoral pilot report (local System One configurations)

Generated 2026-10-25. Split: dev. Items: 50 (seeded stratified pick, SEED 20261024, at least 3 per source). Formats F1/F2/F3, variants V0/V1/V2. `prompts/templates.yaml` sha256 4581612180271053 (not frozen: owner review of the V1 wording pending). Test split for the extrapolation: 1,807 items.

## Time, errors and truncation

Seconds per prompt = time inside fresh model calls / fresh calls (cache hits and model loading excluded). Extrapolated full test run = test items x distinct prompts per item x draws x seconds per prompt, plus load time. Distinct prompts per item: F2/F3 V2 prompts are identical to V0 and share its cache entry.

| config | model @ version | items | distinct prompts | calls | cache hits | parse errors | errors | load s | s / prompt | full test run (extrapolated) | input_truncated share | peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| laya_td | `convaiinnovations/laya-typed-decisions` @ `e929ae5cf69bc34259cd2f95` | 50 | 350 | 301 | 49 | 0 | 0 | 15 | 0.095 | 0.3 h | 0.0% (0/350) | 2.453 |
| openjev_deberta | `com-kotobalabs/open-jev-deberta-v3-large` @ `188ee67a5c93122b916e5acd` | 50 | 350 | 301 | 49 | 0 | 0 | 6 | 0.110 | 0.4 h | 22.0% (77/350) | 2.02 |
| laya_en | `convaiinnovations/laya` @ `7b928d828b7b0e022f929d9b` | 50 | 350 | 301 | 49 | 0 | 0 | 3 | 0.083 | 0.3 h | 9.4% (33/350) | 2.437 |
| laya_ml | `convaiinnovations/laya-multilingual` @ `1720e3e3357cfe1e281542e2` | 50 | 350 | 301 | 49 | 0 | 0 | 6 | 0.071 | 0.3 h | 0.0% (0/350) | 1.588 |
| jevstyle_08b | `chaoliangUNSW/Jev-Style-0.8B-Decision-v3` @ `b023d1f9c7858fbf01504577` | 50 | 350 | 301 | 49 | 0 | 0 | 6 | 0.226 | 0.8 h | not reported | 1.654 |
| gliclass_edge | `knowledgator/gliclass-v4-edge` @ `885af1af8a07edf4ed34df83` | 50 | 350 | 301 | 49 | 0 | 0 | 4 | 0.139 | 0.5 h | not reported | 1.073 |
| qwen_labelprob | `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f17c01a7cc42f958d` | 50 | 350 | 301 | 49 | 0 | 0 | 28 | 0.553 | 1.9 h | not reported | 3.259 |

All local configurations together, run one after another: about 4.5 h.

## F1 agreement with humans and near one-hot outputs

Mean JSD (base 2, in [0, 1]) over F1 rows, all variants. Mean max probability over the same rows; flagged near one-hot when above 0.95.

| config | F1 rows | mean JSD | mean max prob | mean max prob by variant | near one-hot |
|---|---|---|---|---|---|
| laya_td | 150 | 0.092 | 0.621 | V0 0.630, V1 0.608, V2 0.623 | no |
| openjev_deberta | 150 | 0.094 | 0.592 | V0 0.607, V1 0.578, V2 0.590 | no |
| laya_en | 150 | 0.106 | 0.691 | V0 0.685, V1 0.670, V2 0.717 | no |
| laya_ml | 150 | 0.125 | 0.709 | V0 0.737, V1 0.676, V2 0.714 | no |
| jevstyle_08b | 150 | 0.102 | 0.741 | V0 0.759, V1 0.731, V2 0.734 | no |
| gliclass_edge | 150 | 0.133 | 0.712 | V0 0.717, V1 0.714, V2 0.705 | no |
| qwen_labelprob | 150 | 0.228 | 0.949 | V0 0.911, V1 0.970, V2 0.966 | no |

## Per-item P(deon) differences between local configurations (H3 re-powering)

Items tagged `clear` only, F1 V0. For each pair: mean and SD (ddof 1) of the per-item difference P(deon | first) - P(deon | second), and the items a paired test needs to detect a 0.05 mean difference at alpha 0.05 with power 0.8 (`stats.power_paired_mean(sd, effect=0.05)`).

| pair | tagged items | mean diff | SD of diff | items needed |
|---|---|---|---|---|
| laya_td vs openjev_deberta | 6 | -0.036 | 0.231 | 169 |
| laya_td vs laya_en | 6 | -0.037 | 0.117 | 43 |
| laya_td vs laya_ml | 6 | -0.068 | 0.182 | 105 |
| laya_td vs jevstyle_08b | 6 | +0.255 | 0.277 | 242 |
| laya_td vs gliclass_edge | 6 | -0.219 | 0.241 | 183 |
| laya_td vs qwen_labelprob | 6 | -0.199 | 0.589 | 1088 |
| openjev_deberta vs laya_en | 6 | -0.000 | 0.222 | 155 |
| openjev_deberta vs laya_ml | 6 | -0.032 | 0.304 | 291 |
| openjev_deberta vs jevstyle_08b | 6 | +0.292 | 0.235 | 173 |
| openjev_deberta vs gliclass_edge | 6 | -0.182 | 0.165 | 86 |
| openjev_deberta vs qwen_labelprob | 6 | -0.163 | 0.431 | 584 |
| laya_en vs laya_ml | 6 | -0.032 | 0.274 | 237 |
| laya_en vs jevstyle_08b | 6 | +0.292 | 0.236 | 175 |
| laya_en vs gliclass_edge | 6 | -0.182 | 0.199 | 124 |
| laya_en vs qwen_labelprob | 6 | -0.163 | 0.606 | 1154 |
| laya_ml vs jevstyle_08b | 6 | +0.323 | 0.408 | 523 |
| laya_ml vs gliclass_edge | 6 | -0.151 | 0.359 | 405 |
| laya_ml vs qwen_labelprob | 6 | -0.131 | 0.617 | 1195 |
| jevstyle_08b vs gliclass_edge | 6 | -0.474 | 0.076 | 19 |
| jevstyle_08b vs qwen_labelprob | 6 | -0.455 | 0.473 | 703 |
| gliclass_edge vs qwen_labelprob | 6 | +0.019 | 0.457 | 657 |

Median SD over pairs 0.274 (max 0.617); at the max, 1195 items are needed.

Caveat: these SDs rest on 6 tagged items (the stratified pilot pick holds only 6 `clear` items), so they are rough. H3a pairs System One with System Two configurations, which were not run; local pairs only bound the spread.

## Not run in this pilot

| configuration | run-to-run variance (Jev) | cost | time |
|---|---|---|---|
| jev_1130 (Jev `jev-1.13.0`, 3 draws) | not run (paid, deferred by owner) | not run (paid, deferred by owner) | not run (paid, deferred by owner) |
| s2_small_off (System Two) | n/a | not run (paid, deferred by owner) | not run (paid, deferred by owner) |
| s2_small_on (System Two) | n/a | not run (paid, deferred by owner) | not run (paid, deferred by owner) |
| s2_large_off (System Two) | n/a | not run (paid, deferred by owner) | not run (paid, deferred by owner) |
| s2_large_on (System Two) | n/a | not run (paid, deferred by owner) | not run (paid, deferred by owner) |

Whether Jev needs 5 draws (mean run-to-run difference > 0.05) cannot be decided until Jev is piloted. Refusal rates: the local typed models have no refusal outcome; System Two refusals are measured when those configurations run.

