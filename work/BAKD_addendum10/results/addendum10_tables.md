# Addendum 10 — Forensics Adapter as a second teacher, with a same-session baseline (exploratory)

Primary reading (KDL-FA - E0-S, 3-OOD, ±1.5 rule): **beneficial**
Primary reading (KDL-FA - KDL-G, 3-OOD, ±1.5 rule): **inconclusive**

| contrast (3-OOD AUROC, best-val) | Δ [90 % CI] |
|---|---|
| KDL-FA - E0-S | +3.21 [1.84, 4.58] (beneficial, n=4) |
| KDL-FA - KDL-G | +0.86 [-0.61, 2.33] (inconclusive, n=4) |
| KDL-G - E0-S | +2.35 [1.62, 3.08] (beneficial, n=4) |

| arm | mean 3-OOD AUROC |
|---|---|
| BAKD | 77.87 |
| DEG | 75.20 |
| E0 | 75.37 |
| E0-S | 76.51 |
| EffB0 | 78.80 |
| EffB0-KD | 79.13 |
| KD | 78.78 |
| KD-feat | 76.29 |
| KD-logit | 78.44 |
| KD-nogate | 79.27 |
| KDL-FA | 79.72 |
| KDL-G | 78.86 |
| LS | 76.51 |
| RES320 | 76.81 |
| SBI | 77.09 |

## Teachers (video AUROC)

| teacher | FFpp_test | CelebDFv2 | DFDC | DFDCP | 3-OOD |
|---|---|---|---|---|---|
| GenD_teacher | 97.50 | 95.34 | 86.79 | 90.96 | 91.03 |
| FA_teacher | 96.78 | 95.67 | 87.21 | 92.84 | 91.91 |

## Per development set (AUROC)

| contrast | FFpp_test | CelebDFv2 | DFDC | DFDCP |
|---|---|---|---|---|
| KDL-FA - E0-S | -0.43 [-1.28, 0.43] (equivalent, n=4) | +4.58 [1.61, 7.55] (beneficial, n=4) | +1.59 [-0.49, 3.67] (inconclusive, n=4) | +3.46 [-2.09, 9.02] (inconclusive, n=4) |
| KDL-FA - KDL-G | -0.63 [-1.46, 0.19] (equivalent, n=4) | +2.09 [-0.64, 4.81] (inconclusive, n=4) | +0.08 [-1.32, 1.49] (equivalent, n=4) | +0.41 [-1.54, 2.36] (inconclusive, n=4) |
| KDL-G - E0-S | +0.21 [-0.01, 0.43] (equivalent, n=4) | +2.49 [-2.07, 7.05] (inconclusive, n=4) | +1.51 [0.48, 2.53] (inconclusive, n=4) | +3.05 [-1.00, 7.10] (inconclusive, n=4) |

## Where the gain sits (descriptive)

- GenD: CDF +2.49 [-2.07, 7.05] (inconclusive, n=4); 2-OOD +2.28 [0.40, 4.16] (inconclusive, n=4); 3-OOD +2.35 [1.62, 3.08] (beneficial, n=4); CDF share of the 3-OOD gain 0.35
- Forensics Adapter: CDF +4.58 [1.61, 7.55] (beneficial, n=4); 2-OOD +2.53 [-0.87, 5.93] (inconclusive, n=4); 3-OOD +3.21 [1.84, 4.58] (beneficial, n=4); CDF share of the 3-OOD gain 0.48
- KDL-FA - KDL-G on 2-OOD: +0.25 [-1.43, 1.92] (inconclusive, n=4)

## Session drift (3-OOD; this session minus the paper / addendum-1 runs)

- E0-S - E0: +1.14 [0.36, 1.93] (inconclusive, n=4)
- KDL-G - KD-logit: +0.42 [-1.04, 1.88] (inconclusive, n=4)

## Final epoch (3-OOD AUROC)

- KDL-FA - E0-S: +2.95 [1.20, 4.69] (inconclusive, n=4)
- KDL-FA - KDL-G: +0.69 [-0.72, 2.10] (inconclusive, n=4)
- KDL-G - E0-S: +2.26 [1.50, 3.02] (inconclusive, n=4)

## Calibration (best-val; ECE 15 bins and Brier, x100)

- ECE KDL-FA - E0-S: CelebDFv2 +3.16 [-1.51, 7.83] (inconclusive, n=4); DFDC -4.81 [-7.11, -2.51] (harmful, n=4); DFDCP -10.13 [-13.90, -6.36] (harmful, n=4); 3-OOD -3.93 [-5.34, -2.51] (harmful, n=4)
- ECE KDL-FA - KDL-G: CelebDFv2 +1.10 [-0.43, 2.64] (inconclusive, n=4); DFDC +0.30 [-3.46, 4.06] (inconclusive, n=4); DFDCP +2.47 [1.09, 3.84] (inconclusive, n=4); 3-OOD +1.29 [-0.05, 2.63] (inconclusive, n=4)
- ECE KDL-G - E0-S: CelebDFv2 +2.05 [-1.28, 5.38] (inconclusive, n=4); DFDC -5.10 [-7.19, -3.02] (harmful, n=4); DFDCP -12.59 [-15.41, -9.77] (harmful, n=4); 3-OOD -5.22 [-6.00, -4.43] (harmful, n=4)
- Brier KDL-FA - E0-S: CelebDFv2 -0.02 [-1.10, 1.06] (equivalent, n=4); DFDC -1.89 [-3.03, -0.76] (inconclusive, n=4); DFDCP -4.65 [-6.66, -2.65] (harmful, n=4); 3-OOD -2.19 [-3.04, -1.34] (inconclusive, n=4)
- Brier KDL-FA - KDL-G: CelebDFv2 -0.31 [-1.62, 1.00] (inconclusive, n=4); DFDC +0.29 [-0.78, 1.36] (equivalent, n=4); DFDCP +0.21 [-0.16, 0.58] (equivalent, n=4); 3-OOD +0.06 [-0.83, 0.95] (equivalent, n=4)
- Brier KDL-G - E0-S: CelebDFv2 +0.29 [-1.32, 1.91] (inconclusive, n=4); DFDC -2.18 [-3.10, -1.26] (inconclusive, n=4); DFDCP -4.86 [-6.57, -3.15] (harmful, n=4); 3-OOD -2.25 [-2.47, -2.03] (harmful, n=4)

## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)

- **DFD** means {"E0": 87.99, "KD-logit": 88.52, "E0-S": 89.29, "KDL-FA": 89.49, "KDL-G": 89.05}
  - KDL-FA - E0-S: +0.20 [-0.57, 0.97] (equivalent, n=4)
  - KDL-FA - KDL-G: +0.43 [-0.46, 1.33] (equivalent, n=4)
  - KDL-G - E0-S: -0.23 [-1.13, 0.66] (equivalent, n=4)
- **WildDF** means {"E0": 67.25, "KD-logit": 70.88, "E0-S": 69.59, "KDL-FA": 74.78, "KDL-G": 72.26}
  - KDL-FA - E0-S: +5.19 [0.37, 10.02] (inconclusive, n=4)
  - KDL-FA - KDL-G: +2.52 [-0.28, 5.33] (inconclusive, n=4)
  - KDL-G - E0-S: +2.67 [-0.70, 6.03] (inconclusive, n=4)
- **DF40** means {"E0": 59.12, "KD-logit": 64.8, "E0-S": 60.12, "KDL-FA": 63.62, "KDL-G": 66.83}
  - KDL-FA - E0-S: +3.50 [1.37, 5.62] (inconclusive, n=4)
  - KDL-FA - KDL-G: -3.22 [-7.89, 1.45] (inconclusive, n=4)
  - KDL-G - E0-S: +6.71 [2.80, 10.63] (beneficial, n=4)
