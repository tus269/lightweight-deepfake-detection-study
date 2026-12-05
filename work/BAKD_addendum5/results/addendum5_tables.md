# Addendum 5 — logit-only distillation without the gate (exploratory)

Primary reading (KD-logit-nogate − KD-nogate, 3-OOD): **no added gain shown**

| contrast (3-OOD AUROC, best-val) | Δ [90 % CI] |
|---|---|
| KD-logit-nogate - KD-nogate | +0.74 [-0.10, 1.57] (crosses margin, n=4) |
| KD-logit-nogate - E0 | +4.64 [3.25, 6.03] (above margin, n=4) |
| KD-logit-nogate - KD | +1.23 [-0.06, 2.52] (crosses margin, n=4) |
| KD-logit-nogate - KD-logit | +1.57 [0.01, 3.12] (crosses margin, n=4) |
| KD-nogate - E0 | +3.90 [2.78, 5.03] (above margin, n=4) |
| KD-logit - E0 | +3.07 [2.06, 4.09] (above margin, n=4) |
| KD - E0 | +3.41 [2.46, 4.37] (above margin, n=4) |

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
| KD-logit-nogate | 80.01 |
| KD-nogate | 79.27 |
| LS | 76.51 |
| RES320 | 76.81 |
| SBI | 77.09 |

## Per development set (AUROC)

| contrast | FFpp_test | CelebDFv2 | DFDC | DFDCP |
|---|---|---|---|---|
| KD-logit-nogate - KD-nogate | +0.37 [0.25, 0.49] (within margin, n=4) | -0.22 [-1.80, 1.36] (crosses margin, n=4) | +0.04 [-0.47, 0.55] (within margin, n=4) | +2.39 [0.68, 4.09] (crosses margin, n=4) |
| KD-logit-nogate - E0 | -0.34 [-0.67, -0.01] (within margin, n=4) | +6.21 [2.17, 10.25] (above margin, n=4) | +3.20 [1.61, 4.80] (above margin, n=4) | +4.50 [1.90, 7.10] (above margin, n=4) |
| KD-logit-nogate - KD | -0.45 [-0.63, -0.26] (within margin, n=4) | -0.55 [-2.78, 1.67] (crosses margin, n=4) | +0.78 [-0.68, 2.25] (crosses margin, n=4) | +3.45 [1.58, 5.33] (above margin, n=4) |
| KD-logit-nogate - KD-logit | -0.54 [-0.91, -0.18] (within margin, n=4) | +1.32 [-0.78, 3.43] (crosses margin, n=4) | +1.32 [-0.67, 3.32] (crosses margin, n=4) | +2.06 [-0.24, 4.35] (crosses margin, n=4) |
| KD-nogate - E0 | -0.71 [-1.06, -0.36] (within margin, n=4) | +6.43 [2.98, 9.89] (above margin, n=4) | +3.16 [1.25, 5.08] (crosses margin, n=4) | +2.11 [0.21, 4.02] (crosses margin, n=4) |
| KD-logit - E0 | +0.20 [-0.29, 0.69] (within margin, n=4) | +4.89 [1.93, 7.85] (above margin, n=4) | +1.88 [0.07, 3.70] (crosses margin, n=4) | +2.45 [-0.32, 5.21] (crosses margin, n=4) |
| KD - E0 | +0.11 [-0.10, 0.32] (within margin, n=4) | +6.77 [4.16, 9.38] (above margin, n=4) | +2.42 [0.79, 4.05] (crosses margin, n=4) | +1.05 [-2.01, 4.11] (crosses margin, n=4) |

## Calibration (best-val; ECE 15 bins and Brier, x100)

- ECE KD-logit-nogate - E0: CelebDFv2 -1.96 [-5.05, 1.14] (crosses margin, n=4); DFDC -7.63 [-11.54, -3.72] (below -margin, n=4); DFDCP -9.02 [-10.53, -7.51] (below -margin, n=4); 3-OOD -6.20 [-6.86, -5.55] (below -margin, n=4)
- ECE KD-logit-nogate - KD-nogate: CelebDFv2 +1.53 [-1.12, 4.18] (crosses margin, n=4); DFDC -0.24 [-4.68, 4.20] (crosses margin, n=4); DFDCP -1.17 [-4.94, 2.61] (crosses margin, n=4); 3-OOD +0.04 [-2.35, 2.43] (crosses margin, n=4)
- Brier KD-logit-nogate - E0: CelebDFv2 -2.33 [-3.36, -1.30] (crosses margin, n=4); DFDC -3.03 [-4.19, -1.88] (below -margin, n=4); DFDCP -3.89 [-5.10, -2.68] (below -margin, n=4); 3-OOD -3.08 [-4.00, -2.17] (below -margin, n=4)
- Brier KD-logit-nogate - KD-nogate: CelebDFv2 +0.77 [-0.30, 1.83] (crosses margin, n=4); DFDC +0.09 [-0.82, 0.99] (within margin, n=4); DFDCP -0.96 [-2.64, 0.71] (crosses margin, n=4); 3-OOD -0.04 [-1.14, 1.07] (within margin, n=4)

## Final epoch (3-OOD AUROC)

- KD-logit-nogate - KD-nogate: +0.72 [-0.15, 1.59] (crosses margin, n=4)
- KD-logit-nogate - E0: +4.34 [4.00, 4.68] (above margin, n=4)
- KD-logit-nogate - KD: +1.95 [1.48, 2.43] (crosses margin, n=4)
- KD-logit-nogate - KD-logit: +2.17 [1.42, 2.92] (crosses margin, n=4)
- KD-nogate - E0: +3.62 [2.84, 4.40] (above margin, n=4)
- KD-logit - E0: +2.17 [1.40, 2.93] (crosses margin, n=4)
- KD - E0: +2.39 [2.14, 2.63] (above margin, n=4)

## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)

- **DFD** means {"E0": 87.99, "KD": 88.67, "KD-nogate": 88.59, "KD-logit-nogate": 89.09}
  - KD-logit-nogate - E0: +1.10 [-0.82, 3.02] (crosses margin, n=4)
  - KD-logit-nogate - KD-nogate: +0.50 [-1.09, 2.09] (crosses margin, n=4)
  - KD-nogate - E0: +0.59 [-1.05, 2.24] (crosses margin, n=4)
  - KD - E0: +0.68 [-0.28, 1.65] (crosses margin, n=4)
- **WildDF** means {"E0": 67.25, "KD": 70.11, "KD-nogate": 72.05, "KD-logit-nogate": 72.23}
  - KD-logit-nogate - E0: +4.98 [1.78, 8.18] (above margin, n=4)
  - KD-logit-nogate - KD-nogate: +0.18 [-1.37, 1.74] (crosses margin, n=4)
  - KD-nogate - E0: +4.79 [3.10, 6.49] (above margin, n=4)
  - KD - E0: +2.85 [-0.60, 6.31] (crosses margin, n=4)
- **DF40** means {"E0": 59.12, "KD": 68.43, "KD-nogate": 69.63, "KD-logit-nogate": 68.09}
  - KD-logit-nogate - E0: +8.98 [4.41, 13.54] (above margin, n=4)
  - KD-logit-nogate - KD-nogate: -1.54 [-4.95, 1.88] (crosses margin, n=4)
  - KD-nogate - E0: +10.51 [7.66, 13.37] (above margin, n=4)
  - KD - E0: +9.31 [5.82, 12.80] (above margin, n=4)
