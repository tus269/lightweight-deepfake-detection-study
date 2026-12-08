# Addendum 11 — DF26 (exploratory, post-hoc)

2680 videos {0: 269, 1: 2411}; video-level AUROC (%); macro = mean over the 10 generator subsets

| subset | fakes | reals | flag |
|---|---|---|---|
| Grok_Imagine | 199 | 199 | confounded |
| HunyuanVideo_1.5_14b_i2v | 270 | 269 | confounded |
| HunyuanVideo_1.5_14b_t2v | 270 | 269 | confounded |
| Kling_3.0 | 198 | 199 | confounded |
| LTX_2.3_distilled_i2v | 270 | 269 | confounded |
| LTX_2.3_distilled_t2v | 270 | 269 | confounded |
| Veo_3.1 | 200 | 199 | confounded |
| Wan_2.2_14b_i2v | 267 | 269 | confounded |
| Wan_2.2_14b_t2v | 270 | 269 | confounded |
| Wan_2.6 | 197 | 199 | confounded |

| arm | seeds | macro | pooled |
|---|---|---|---|
| BAKD | 8 | 49.16 | 48.81 |
| DEG | 4 | 48.33 | 47.63 |
| E0 | 8 | 53.33 | 52.88 |
| E0-S | 4 | 53.89 | 53.42 |
| EffB0 | 4 | 61.33 | 60.99 |
| EffB0-KD | 4 | 60.13 | 59.63 |
| KD | 8 | 47.66 | 47.25 |
| KD-feat | 4 | 51.50 | 51.02 |
| KD-logit | 4 | 50.37 | 49.50 |
| KD-logit-nogate | 4 | 50.70 | 49.80 |
| KD-nogate | 4 | 49.16 | 48.48 |
| KDL-FA | 4 | 49.95 | 49.63 |
| KDL-G | 4 | 51.39 | 50.69 |
| LS | 4 | 52.73 | 52.36 |
| MNV3 | 4 | 64.90 | 64.30 |
| MNV3-KD | 4 | 63.22 | 62.58 |
| RES320 | 4 | 58.12 | 57.51 |
| SBI | 8 | 54.34 | 54.14 |

| teacher | macro | pooled | card | gap > 5 |
|---|---|---|---|---|
| GenD_teacher | 57.64 | 55.96 | 55.6 | False |
| FA_teacher | 55.78 | 54.94 | 56.4 | False |

chance check (all of ['GenD_teacher', 'FA_teacher', 'E0 (mean, 4 seeds)'] within [45.0, 55.0]): False

| contrast | n | macro Δ [90 % t-interval] | reading | video bootstrap [90 %] | pooled Δ | macro Δ, clean subsets |
|---|---|---|---|---|---|---|
| KD - E0 | 4 | -7.53 [-11.45, -3.61] | harmful | [-8.86, -6.19] | -7.36 | n/a |
| KD - E0 (8 seeds) | 8 | -5.67 [-7.71, -3.64] | harmful | [-6.80, -4.61] | -5.63 | n/a |
| BAKD - E0 | 4 | -5.21 [-10.74, 0.33] | inconclusive | [-6.76, -3.65] | -5.04 | n/a |
| SBI - E0 | 4 | -0.41 [-4.97, 4.15] | inconclusive | [-1.90, 1.13] | +0.02 | n/a |
| DEG - E0 | 4 | -6.00 [-13.15, 1.15] | inconclusive | [-7.75, -4.33] | -6.16 | n/a |
| RES320 - E0 | 4 | +3.79 [-1.79, 9.38] | inconclusive | [2.73, 4.91] | +3.72 | n/a |
| KD-logit - E0 | 4 | -3.95 [-8.28, 0.37] | inconclusive | [-5.05, -2.82] | -4.29 | n/a |
| LS - E0 | 4 | -1.60 [-7.10, 3.90] | inconclusive | [-2.51, -0.60] | -1.43 | n/a |
| EffB0 - E0 | 4 | +7.01 [1.71, 12.30] | beneficial | [5.42, 8.77] | +7.20 | n/a |
| EffB0-KD - EffB0 | 4 | -1.21 [-3.19, 0.78] | inconclusive | [-2.16, -0.28] | -1.37 | n/a |
| MNV3-KD - MNV3 | 4 | -1.68 [-3.93, 0.57] | inconclusive | [-2.53, -0.82] | -1.71 | n/a |
| KDL-FA - E0-S | 4 | -3.94 [-9.57, 1.70] | inconclusive | [-5.29, -2.59] | -3.79 | n/a |
| KDL-G - E0-S | 4 | -2.49 [-5.76, 0.77] | inconclusive | [-3.74, -1.29] | -2.73 | n/a |
| KDL-FA - KDL-G | 4 | -1.44 [-4.03, 1.15] | inconclusive | [-2.60, -0.27] | -1.06 | n/a |

Reading rule: KD - E0 (8 seeds): not found; KDL-FA - E0-S: not found

Rank agreement, 3-OOD gain vs DF26 macro gain over 11 variants: Spearman 0.17 (seed bootstrap 90 % -0.24 to 0.33)
