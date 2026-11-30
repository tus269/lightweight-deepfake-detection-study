# Addendum 3b — UADFV (exploratory)

98 videos {0: 49, 1: 49}; video-level AUROC (%), mean over seeds

| arm | mean AUROC |
|---|---|
| BAKD | 92.77 |
| DEG | 95.37 |
| E0 | 89.94 |
| EffB0 | 87.45 |
| EffB0-KD | 91.91 |
| KD | 90.33 |
| KD-feat | 89.80 |
| KD-logit | 92.92 |
| KD-nogate | 92.97 |
| LS | 90.09 |
| RES320 | 87.45 |
| SBI | 91.73 |

teacher AUROC: 99.16701374427322
saturation (E0 ≥ 97): False

| contrast | n | Δ points [90 % t-interval] | reading | bootstrap over videos [90 %] |
|---|---|---|---|---|
| KD - E0 | 4 | +0.39 [-3.22, 3.99] | crosses margin | [-1.93, 2.66] |
| BAKD - E0 | 4 | +2.83 [1.17, 4.50] | crosses margin | [0.77, 5.12] |
| SBI - E0 | 4 | +1.79 [-0.90, 4.48] | crosses margin | [-0.17, 4.00] |
| DEG - E0 | 4 | +5.42 [2.17, 8.68] | above margin | [2.61, 8.54] |
| RES320 - E0 | 4 | -2.49 [-8.89, 3.91] | crosses margin | [-5.41, 0.33] |
| KD-logit - E0 | 4 | +2.98 [-0.08, 6.04] | crosses margin | [1.08, 5.06] |
| KD-feat - E0 | 4 | -0.15 [-4.90, 4.61] | crosses margin | [-2.11, 1.80] |
| KD-nogate - E0 | 4 | +3.03 [1.09, 4.97] | crosses margin | [0.91, 5.38] |
| LS - E0 | 4 | +0.15 [-3.38, 3.67] | crosses margin | [-1.40, 1.70] |
| EffB0 - E0 | 4 | -2.49 [-6.73, 1.75] | crosses margin | [-6.00, 0.78] |
| EffB0-KD - E0 | 4 | +1.97 [-1.74, 5.67] | crosses margin | [-0.65, 4.77] |
| KD - LS | 4 | +0.24 [-4.10, 4.58] | crosses margin | [-1.94, 2.54] |
| KD-logit - KD | 4 | +2.59 [-0.76, 5.94] | crosses margin | [0.94, 4.51] |
| KD-nogate - KD | 4 | +2.64 [-0.26, 5.55] | crosses margin | [1.03, 4.50] |
| EffB0-KD - EffB0 | 4 | +4.46 [1.25, 7.67] | crosses margin | [1.44, 7.75] |
| KD - EffB0 | 4 | +2.87 [-0.07, 5.81] | crosses margin | [-0.98, 7.12] |
