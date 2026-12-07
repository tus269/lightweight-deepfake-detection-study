# Addendum 7 — eight seeds for E0, KD, BAKD and SBI (exploratory)

Primary readings (8 seeds, 3-OOD, ±1.5 rule): **KD - E0: inconclusive**; **BAKD - E0: inconclusive**; **SBI - E0: inconclusive**

| contrast (3-OOD AUROC, best-val) | all 8 seeds | 4 new seeds | 4 confirmatory seeds |
|---|---|---|---|
| KD - E0 | +2.10 [0.91, 3.30] (inconclusive, n=8) | +0.79 [-0.94, 2.53] (inconclusive, n=4) | +3.41 [2.46, 4.37] (beneficial, n=4) |
| BAKD - E0 | +1.17 [-0.03, 2.36] (inconclusive, n=8) | -0.17 [-1.80, 1.46] (inconclusive, n=4) | +2.50 [1.50, 3.50] (inconclusive, n=4) |
| SBI - E0 | +0.86 [-0.09, 1.82] (inconclusive, n=8) | +0.01 [-1.71, 1.73] (inconclusive, n=4) | +1.72 [0.77, 2.67] (inconclusive, n=4) |
| KD - BAKD | +0.94 [0.25, 1.62] (inconclusive, n=8) | +0.96 [0.18, 1.74] (inconclusive, n=4) | +0.91 [-0.76, 2.58] (inconclusive, n=4) |

| contrast (DFDC + DFDCP, no CDF) | all 8 seeds | 4 new seeds | 4 confirmatory seeds |
|---|---|---|---|
| KD - E0 | +0.90 [-0.35, 2.16] (inconclusive, n=8) | +0.08 [-2.64, 2.79] (inconclusive, n=4) | +1.73 [0.53, 2.94] (inconclusive, n=4) |
| BAKD - E0 | +0.61 [-0.47, 1.70] (inconclusive, n=8) | -0.52 [-2.29, 1.26] (inconclusive, n=4) | +1.74 [0.96, 2.53] (inconclusive, n=4) |
| SBI - E0 | +0.01 [-0.93, 0.94] (equivalent, n=8) | -0.44 [-2.64, 1.76] (inconclusive, n=4) | +0.45 [-0.40, 1.31] (equivalent, n=4) |
| KD - BAKD | +0.29 [-0.36, 0.95] (equivalent, n=8) | +0.59 [-0.56, 1.75] (inconclusive, n=4) | -0.01 [-1.19, 1.17] (equivalent, n=4) |

| arm | mean 3-OOD (8) | mean (new) | mean (confirmatory) | seed SD (8) | seed SD (confirmatory) |
|---|---|---|---|---|---|
| E0 | 76.35 | 77.34 | 75.37 | 1.18 | 0.45 |
| KD | 78.46 | 78.13 | 78.78 | 0.82 | 0.74 |
| BAKD | 77.52 | 77.17 | 77.87 | 0.84 | 0.88 |
| SBI | 77.22 | 77.35 | 77.09 | 1.09 | 0.59 |

## Per development set (AUROC, all seeds)

| contrast | FFpp_test | CelebDFv2 | DFDC | DFDCP |
|---|---|---|---|---|
| KD - E0 | +0.14 [-0.05, 0.33] (equivalent, n=8) | +4.50 [2.54, 6.46] (beneficial, n=8) | +1.74 [0.85, 2.62] (inconclusive, n=8) | +0.07 [-2.29, 2.44] (inconclusive, n=8) |
| BAKD - E0 | -0.50 [-0.78, -0.23] (equivalent, n=8) | +2.27 [0.35, 4.19] (inconclusive, n=8) | +2.06 [1.28, 2.84] (inconclusive, n=8) | -0.83 [-2.95, 1.29] (inconclusive, n=8) |
| SBI - E0 | -0.25 [-0.58, 0.08] (equivalent, n=8) | +2.57 [0.76, 4.39] (inconclusive, n=8) | +1.46 [0.57, 2.34] (inconclusive, n=8) | -1.44 [-3.49, 0.61] (inconclusive, n=8) |
| KD - BAKD | +0.64 [0.32, 0.97] (equivalent, n=8) | +2.22 [0.74, 3.71] (inconclusive, n=8) | -0.32 [-1.04, 0.40] (equivalent, n=8) | +0.91 [-0.16, 1.98] (inconclusive, n=8) |

## Final epoch (3-OOD AUROC)

- KD - E0: all +1.65 [1.10, 2.20] (inconclusive, n=8); new +0.91 [0.63, 1.19] (equivalent, n=4)
- BAKD - E0: all +0.85 [0.04, 1.67] (inconclusive, n=8); new +0.25 [-0.86, 1.36] (equivalent, n=4)
- SBI - E0: all +0.61 [-0.08, 1.29] (equivalent, n=8); new +0.14 [-1.21, 1.49] (equivalent, n=4)
- KD - BAKD: all +0.80 [0.09, 1.50] (inconclusive, n=8); new +0.66 [-0.32, 1.63] (inconclusive, n=4)

## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)

- **DFD** means {"BAKD": 88.23, "E0": 88.78, "KD": 88.58, "SBI": 88.51}
  - KD - E0: all -0.20 [-1.16, 0.75] (equivalent, n=8); new -1.09 [-2.74, 0.56] (inconclusive, n=4)
  - BAKD - E0: all -0.55 [-1.70, 0.60] (inconclusive, n=8); new -1.66 [-3.55, 0.22] (inconclusive, n=4)
  - SBI - E0: all -0.27 [-1.22, 0.68] (equivalent, n=8); new -1.19 [-2.54, 0.15] (inconclusive, n=4)
- **WildDF** means {"BAKD": 70.79, "E0": 68.72, "KD": 69.73, "SBI": 70.7}
  - KD - E0: all +1.00 [-1.35, 3.35] (inconclusive, n=8); new -0.85 [-4.74, 3.05] (inconclusive, n=4)
  - BAKD - E0: all +2.07 [-0.22, 4.36] (inconclusive, n=8); new +0.34 [-2.87, 3.54] (inconclusive, n=4)
  - SBI - E0: all +1.98 [-0.46, 4.41] (inconclusive, n=8); new +0.38 [-3.14, 3.90] (inconclusive, n=4)
- **DF40** means {"BAKD": 66.05, "E0": 60.69, "KD": 67.95, "SBI": 63.54}
  - KD - E0: all +7.27 [5.11, 9.42] (beneficial, n=8); new +5.22 [2.81, 7.63] (beneficial, n=4)
  - BAKD - E0: all +5.37 [2.59, 8.15] (beneficial, n=8); new +2.40 [-1.62, 6.42] (inconclusive, n=4)
  - SBI - E0: all +2.86 [0.80, 4.92] (inconclusive, n=8); new +1.77 [-0.91, 4.46] (inconclusive, n=4)
