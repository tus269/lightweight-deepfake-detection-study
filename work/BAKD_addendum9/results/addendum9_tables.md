# Addendum 9 — a high-frequency (SRM) stream without and with distillation (exploratory)

Primary reading (SRM - E0, 3-OOD, ±1.5 rule): **inconclusive**
Primary reading (SRM-KD - SRM, 3-OOD, ±1.5 rule): **inconclusive**

| contrast (3-OOD AUROC, best-val) | Δ [90 % CI] |
|---|---|
| SRM - E0 | +1.02 [0.35, 1.69] (inconclusive, n=4) |
| SRM-KD - SRM | +1.77 [0.56, 2.97] (inconclusive, n=4) |
| KD - SRM | +2.39 [0.96, 3.82] (inconclusive, n=4) |
| SRM-KD - KD | -0.62 [-1.69, 0.45] (inconclusive, n=4) |
| SRM-KD - E0 | +2.79 [1.91, 3.67] (beneficial, n=4) |
| KD - E0 | +3.41 [2.46, 4.37] (beneficial, n=4) |
| (SRM-KD − SRM) − (KD − E0) | -1.64 [-2.72, -0.57] (inconclusive, n=4) |

| arm | mean 3-OOD AUROC |
|---|---|
| BAKD | 77.87 |
| DEG | 75.20 |
| E0 | 75.37 |
| EffB0 | 78.80 |
| EffB0-KD | 79.13 |
| KD | 78.78 |
| KD-feat | 76.29 |
| KD-logit | 78.44 |
| KD-nogate | 79.27 |
| LS | 76.51 |
| RES320 | 76.81 |
| SBI | 77.09 |
| SRM | 76.39 |
| SRM-KD | 78.16 |

## Per development set (AUROC)

| contrast | FFpp_test | CelebDFv2 | DFDC | DFDCP |
|---|---|---|---|---|
| SRM - E0 | +0.12 [-0.45, 0.68] (equivalent, n=4) | +1.78 [-0.80, 4.35] (inconclusive, n=4) | +1.01 [0.37, 1.64] (inconclusive, n=4) | +0.28 [-3.12, 3.68] (inconclusive, n=4) |
| SRM-KD - SRM | -0.17 [-0.34, -0.01] (equivalent, n=4) | +3.67 [2.74, 4.60] (beneficial, n=4) | +1.05 [-0.12, 2.23] (inconclusive, n=4) | +0.58 [-1.89, 3.05] (inconclusive, n=4) |
| KD - SRM | -0.01 [-0.48, 0.46] (equivalent, n=4) | +4.99 [3.37, 6.60] (beneficial, n=4) | +1.41 [0.37, 2.46] (inconclusive, n=4) | +0.77 [-1.48, 3.02] (inconclusive, n=4) |
| SRM-KD - KD | -0.16 [-0.55, 0.22] (equivalent, n=4) | -1.32 [-2.73, 0.09] (inconclusive, n=4) | -0.36 [-1.40, 0.68] (equivalent, n=4) | -0.19 [-2.53, 2.15] (inconclusive, n=4) |
| SRM-KD - E0 | -0.05 [-0.59, 0.48] (equivalent, n=4) | +5.45 [2.56, 8.33] (beneficial, n=4) | +2.06 [0.56, 3.56] (inconclusive, n=4) | +0.86 [-0.78, 2.49] (inconclusive, n=4) |
| KD - E0 | +0.11 [-0.10, 0.32] (equivalent, n=4) | +6.77 [4.16, 9.38] (beneficial, n=4) | +2.42 [0.79, 4.05] (inconclusive, n=4) | +1.05 [-2.01, 4.11] (inconclusive, n=4) |

## Calibration (best-val; ECE 15 bins and Brier, x100)

- ECE SRM - E0: CelebDFv2 +3.53 [-2.07, 9.13] (inconclusive, n=4); DFDC -1.15 [-3.23, 0.93] (inconclusive, n=4); DFDCP -0.57 [-5.36, 4.21] (inconclusive, n=4); 3-OOD +0.60 [-3.27, 4.47] (inconclusive, n=4)
- ECE SRM-KD - SRM: CelebDFv2 +1.16 [-3.35, 5.67] (inconclusive, n=4); DFDC -4.33 [-4.66, -3.99] (harmful, n=4); DFDCP -5.37 [-8.95, -1.79] (harmful, n=4); 3-OOD -2.85 [-5.14, -0.55] (inconclusive, n=4)
- Brier SRM - E0: CelebDFv2 +0.70 [-1.58, 2.99] (inconclusive, n=4); DFDC -0.71 [-1.46, 0.04] (equivalent, n=4); DFDCP +0.02 [-2.49, 2.54] (inconclusive, n=4); 3-OOD +0.01 [-1.54, 1.56] (inconclusive, n=4)
- Brier SRM-KD - SRM: CelebDFv2 -0.96 [-2.71, 0.80] (inconclusive, n=4); DFDC -1.53 [-1.97, -1.09] (inconclusive, n=4); DFDCP -2.11 [-4.28, 0.06] (inconclusive, n=4); 3-OOD -1.53 [-2.59, -0.47] (inconclusive, n=4)

## Final epoch (3-OOD AUROC)

- SRM - E0: +0.41 [-1.60, 2.42] (inconclusive, n=4)
- SRM-KD - SRM: +1.50 [-0.26, 3.27] (inconclusive, n=4)
- KD - SRM: +1.98 [-0.03, 3.99] (inconclusive, n=4)
- SRM-KD - KD: -0.47 [-1.25, 0.30] (equivalent, n=4)
- SRM-KD - E0: +1.91 [1.27, 2.56] (inconclusive, n=4)
- KD - E0: +2.39 [2.14, 2.63] (beneficial, n=4)

## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)

- **DFD** means {"E0": 87.99, "KD": 88.67, "SRM": 90.33, "SRM-KD": 89.79}
  - SRM - E0: +2.34 [1.65, 3.03] (beneficial, n=4)
  - SRM-KD - SRM: -0.55 [-1.29, 0.20] (equivalent, n=4)
  - KD - SRM: -1.66 [-2.79, -0.53] (inconclusive, n=4)
  - SRM-KD - E0: +1.80 [0.82, 2.77] (inconclusive, n=4)
  - KD - E0: +0.68 [-0.28, 1.65] (inconclusive, n=4)
- **WildDF** means {"E0": 67.25, "KD": 70.11, "SRM": 68.87, "SRM-KD": 69.41}
  - SRM - E0: +1.62 [-2.83, 6.06] (inconclusive, n=4)
  - SRM-KD - SRM: +0.54 [-3.24, 4.31] (inconclusive, n=4)
  - KD - SRM: +1.24 [-2.80, 5.27] (inconclusive, n=4)
  - SRM-KD - E0: +2.15 [-1.76, 6.06] (inconclusive, n=4)
  - KD - E0: +2.85 [-0.60, 6.31] (inconclusive, n=4)
- **DF40** means {"E0": 59.12, "KD": 68.43, "SRM": 58.96, "SRM-KD": 66.35}
  - SRM - E0: -0.15 [-5.38, 5.07] (inconclusive, n=4)
  - SRM-KD - SRM: +7.38 [4.74, 10.02] (beneficial, n=4)
  - KD - SRM: +9.46 [6.69, 12.24] (beneficial, n=4)
  - SRM-KD - E0: +7.23 [3.69, 10.76] (beneficial, n=4)
  - KD - E0: +9.31 [5.82, 12.80] (beneficial, n=4)
