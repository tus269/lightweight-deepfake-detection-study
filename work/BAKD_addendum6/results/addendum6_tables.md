# Addendum 6 — MobileNetV3-Large without and with distillation (exploratory)

Primary reading (MNV3-KD − MNV3, 3-OOD, ±1.5 rule): **inconclusive**

| contrast (3-OOD AUROC, best-val) | Δ [90 % CI] |
|---|---|
| MNV3-KD - MNV3 | +1.70 [0.57, 2.83] (inconclusive, n=4) |
| MNV3 - E0 | -0.14 [-1.19, 0.90] (equivalent, n=4) |
| MNV3-KD - E0 | +1.56 [0.43, 2.69] (inconclusive, n=4) |
| MNV3 - EffB0 | -3.57 [-4.82, -2.33] (harmful, n=4) |
| MNV3-KD - KD | -1.85 [-3.62, -0.09] (inconclusive, n=4) |
| KD - E0 | +3.41 [2.46, 4.37] (beneficial, n=4) |
| EffB0-KD - EffB0 | +0.33 [-0.32, 0.98] (equivalent, n=4) |
| EffB0 - E0 | +3.43 [3.15, 3.71] (beneficial, n=4) |
| (MNV3-KD − MNV3) − (KD − E0) | -1.71 [-3.77, 0.35] (inconclusive, n=4) |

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
| MNV3 | 75.22 |
| MNV3-KD | 76.93 |
| RES320 | 76.81 |
| SBI | 77.09 |

## Per development set (AUROC)

| contrast | FFpp_test | CelebDFv2 | DFDC | DFDCP |
|---|---|---|---|---|
| MNV3-KD - MNV3 | +0.01 [-0.30, 0.33] (equivalent, n=4) | +1.35 [-1.48, 4.18] (inconclusive, n=4) | +0.67 [0.11, 1.23] (equivalent, n=4) | +3.08 [-0.67, 6.84] (inconclusive, n=4) |
| MNV3 - E0 | +0.11 [-0.16, 0.39] (equivalent, n=4) | -0.53 [-5.15, 4.10] (inconclusive, n=4) | +1.09 [-0.96, 3.13] (inconclusive, n=4) | -0.99 [-5.20, 3.22] (inconclusive, n=4) |
| MNV3-KD - E0 | +0.12 [-0.16, 0.41] (equivalent, n=4) | +0.82 [-2.63, 4.27] (inconclusive, n=4) | +1.76 [0.17, 3.35] (inconclusive, n=4) | +2.09 [-0.21, 4.40] (inconclusive, n=4) |
| MNV3 - EffB0 | -0.16 [-0.43, 0.11] (equivalent, n=4) | -5.64 [-8.79, -2.49] (harmful, n=4) | -2.41 [-3.63, -1.18] (inconclusive, n=4) | -2.67 [-5.08, -0.26] (inconclusive, n=4) |
| MNV3-KD - KD | +0.02 [-0.30, 0.33] (equivalent, n=4) | -5.95 [-8.44, -3.45] (harmful, n=4) | -0.66 [-2.27, 0.95] (inconclusive, n=4) | +1.05 [-1.14, 3.23] (inconclusive, n=4) |
| KD - E0 | +0.11 [-0.10, 0.32] (equivalent, n=4) | +6.77 [4.16, 9.38] (beneficial, n=4) | +2.42 [0.79, 4.05] (inconclusive, n=4) | +1.05 [-2.01, 4.11] (inconclusive, n=4) |
| EffB0-KD - EffB0 | -0.23 [-0.55, 0.09] (equivalent, n=4) | -1.77 [-2.70, -0.84] (inconclusive, n=4) | -0.08 [-0.86, 0.71] (equivalent, n=4) | +2.84 [1.36, 4.31] (inconclusive, n=4) |
| EffB0 - E0 | +0.27 [-0.11, 0.66] (equivalent, n=4) | +5.11 [3.56, 6.67] (beneficial, n=4) | +3.49 [2.66, 4.33] (beneficial, n=4) | +1.68 [-1.08, 4.44] (inconclusive, n=4) |

## Calibration (best-val; ECE 15 bins and Brier, x100)

- ECE MNV3-KD - MNV3: CelebDFv2 -1.53 [-7.69, 4.63] (inconclusive, n=4); DFDC -1.34 [-3.32, 0.65] (inconclusive, n=4); DFDCP -3.08 [-7.27, 1.12] (inconclusive, n=4); 3-OOD -1.98 [-5.52, 1.56] (inconclusive, n=4)
- ECE MNV3 - E0: CelebDFv2 +8.68 [2.53, 14.84] (beneficial, n=4); DFDC +1.11 [-2.67, 4.89] (inconclusive, n=4); DFDCP -2.51 [-4.95, -0.07] (inconclusive, n=4); 3-OOD +2.43 [-0.31, 5.17] (inconclusive, n=4)
- Brier MNV3-KD - MNV3: CelebDFv2 -0.32 [-2.51, 1.88] (inconclusive, n=4); DFDC -0.82 [-1.54, -0.09] (inconclusive, n=4); DFDCP -2.09 [-4.56, 0.38] (inconclusive, n=4); 3-OOD -1.08 [-2.68, 0.53] (inconclusive, n=4)
- Brier MNV3 - E0: CelebDFv2 +2.21 [-0.69, 5.11] (inconclusive, n=4); DFDC +0.39 [-1.69, 2.47] (inconclusive, n=4); DFDCP -1.18 [-2.95, 0.59] (inconclusive, n=4); 3-OOD +0.47 [-0.76, 1.70] (inconclusive, n=4)

## Final epoch (3-OOD AUROC)

- MNV3-KD - MNV3: +1.74 [0.94, 2.54] (inconclusive, n=4)
- MNV3 - E0: -0.44 [-0.81, -0.08] (equivalent, n=4)
- MNV3-KD - E0: +1.29 [0.25, 2.34] (inconclusive, n=4)
- MNV3 - EffB0: -2.49 [-3.11, -1.88] (harmful, n=4)
- MNV3-KD - KD: -1.09 [-2.27, 0.08] (inconclusive, n=4)
- KD - E0: +2.39 [2.14, 2.63] (beneficial, n=4)
- EffB0-KD - EffB0: +0.54 [-0.29, 1.38] (equivalent, n=4)
- EffB0 - E0: +2.05 [1.07, 3.03] (inconclusive, n=4)

## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)

- **DFD** means {"E0": 87.99, "KD": 88.67, "EffB0": 88.81, "EffB0-KD": 89.21, "MNV3": 88.48, "MNV3-KD": 88.86}
  - MNV3-KD - MNV3: +0.38 [-0.92, 1.68] (inconclusive, n=4)
  - MNV3 - E0: +0.49 [-0.98, 1.95] (inconclusive, n=4)
  - MNV3-KD - E0: +0.87 [-0.50, 2.24] (inconclusive, n=4)
  - KD - E0: +0.68 [-0.28, 1.65] (inconclusive, n=4)
- **WildDF** means {"E0": 67.25, "KD": 70.11, "EffB0": 74.46, "EffB0-KD": 74.69, "MNV3": 73.83, "MNV3-KD": 74.88}
  - MNV3-KD - MNV3: +1.06 [-2.61, 4.72] (inconclusive, n=4)
  - MNV3 - E0: +6.57 [2.68, 10.47] (beneficial, n=4)
  - MNV3-KD - E0: +7.63 [4.54, 10.71] (beneficial, n=4)
  - KD - E0: +2.85 [-0.60, 6.31] (inconclusive, n=4)
- **DF40** means {"E0": 59.12, "KD": 68.43, "EffB0": 65.55, "EffB0-KD": 66.29, "MNV3": 63.93, "MNV3-KD": 67.06}
  - MNV3-KD - MNV3: +3.14 [0.90, 5.37] (inconclusive, n=4)
  - MNV3 - E0: +4.81 [-0.21, 9.83] (inconclusive, n=4)
  - MNV3-KD - E0: +7.95 [4.31, 11.58] (beneficial, n=4)
  - KD - E0: +9.31 [5.82, 12.80] (beneficial, n=4)
