# Addendum 8 — weight averaging and an unlabelled FFHQ transfer set (exploratory)

## Primary contrasts (3-OOD AUROC, ±1.5 rule)

| contrast | Δ [90 % CI] |
|---|---|
| KD-W - E0-W @swa | +1.56 [0.08, 3.04] (inconclusive, n=4) |
| KD-W - E0-W @ema | +0.83 [-0.97, 2.64] (inconclusive, n=4) |
| KD-FFHQ - KD-W @best | +0.10 [-0.36, 0.56] (equivalent, n=4) |

## Averaging within each arm (3-OOD)

| contrast | Δ [90 % CI] |
|---|---|
| E0-W ema - best | +0.53 [-0.14, 1.21] (equivalent, n=4) |
| E0-W emabest - best | +0.88 [0.30, 1.46] (equivalent, n=4) |
| E0-W swa - best | -0.92 [-1.66, -0.18] (inconclusive, n=4) |
| E0-W swa - final | -1.34 [-1.90, -0.78] (inconclusive, n=4) |
| E0-W final - best | +0.43 [-0.38, 1.23] (equivalent, n=4) |
| KD-W ema - best | +0.35 [0.06, 0.65] (equivalent, n=4) |
| KD-W emabest - best | +1.44 [0.93, 1.95] (inconclusive, n=4) |
| KD-W swa - best | -0.37 [-0.80, 0.05] (equivalent, n=4) |
| KD-W swa - final | -0.64 [-0.90, -0.38] (equivalent, n=4) |
| KD-W final - best | +0.27 [-0.05, 0.58] (equivalent, n=4) |

## Distillation gain by checkpoint (3-OOD)

| contrast | Δ [90 % CI] |
|---|---|
| KD-W - E0-W @best | +1.01 [-0.69, 2.72] (inconclusive, n=4) |
| KD-W - E0-W @final | +0.85 [-1.14, 2.85] (inconclusive, n=4) |
| KD-W - E0-W @ema | +0.83 [-0.97, 2.64] (inconclusive, n=4) |
| KD-W - E0-W @emabest | +1.58 [0.30, 2.85] (inconclusive, n=4) |
| KD-W - E0-W @swa | +1.56 [0.08, 3.04] (inconclusive, n=4) |

## Reproducibility against the paper runs (3-OOD)

| contrast | Δ [90 % CI] |
|---|---|
| E0-W - E0 @best | +1.83 [0.83, 2.83] (inconclusive, n=4) |
| KD-W - KD @best | -0.57 [-1.45, 0.32] (equivalent, n=4) |
| KD - E0 @best (paper) | +3.41 [2.46, 4.37] (beneficial, n=4) |

## Unlabelled FFHQ transfer set (3-OOD)

| contrast | Δ [90 % CI] |
|---|---|
| KD-FFHQ - KD-W @best | +0.10 [-0.36, 0.56] (equivalent, n=4) |
| KD-FFHQ - KD-W @final | -0.03 [-0.28, 0.22] (equivalent, n=4) |
| KD-FFHQ - KD @best | -0.47 [-1.62, 0.69] (inconclusive, n=4) |
| KD-FFHQ - E0 @best | +2.95 [2.16, 3.73] (beneficial, n=4) |

## Unlabelled FFHQ transfer set (DFDC + DFDCP, no CDF)

| contrast | Δ [90 % CI] |
|---|---|
| KD-FFHQ - KD-W @best | +0.33 [-0.68, 1.34] (equivalent, n=4) |
| KD-FFHQ - KD-W @final | +0.05 [-1.01, 1.10] (equivalent, n=4) |
| KD-FFHQ - KD @best | +0.06 [-1.62, 1.73] (inconclusive, n=4) |
| KD-FFHQ - E0 @best | +1.79 [1.24, 2.34] (inconclusive, n=4) |

## Mean 3-OOD AUROC and seed SD

| arm@checkpoint | mean | seed SD |
|---|---|---|
| E0@best | 75.37 | 0.45 |
| E0-W@best | 77.20 | 1.20 |
| E0-W@ema | 77.73 | 1.26 |
| E0-W@emabest | 78.08 | 0.93 |
| E0-W@final | 77.62 | 1.28 |
| E0-W@swa | 76.28 | 1.08 |
| KD@best | 78.78 | 0.74 |
| KD-FFHQ@best | 78.31 | 0.29 |
| KD-FFHQ@final | 78.45 | 0.65 |
| KD-W@best | 78.21 | 0.41 |
| KD-W@ema | 78.56 | 0.40 |
| KD-W@emabest | 79.65 | 0.65 |
| KD-W@final | 78.48 | 0.48 |
| KD-W@swa | 77.84 | 0.42 |

## Per development set

- **FFpp_test**: KD-W - E0-W @swa -0.44 [-0.65, -0.22] (equivalent, n=4); KD-W - E0-W @ema -0.30 [-0.52, -0.07] (equivalent, n=4); KD-FFHQ - KD-W @best +0.13 [-0.53, 0.78] (equivalent, n=4); KD-W - E0-W @best -0.17 [-0.40, 0.06] (equivalent, n=4); KD-W - E0-W @final -0.30 [-0.50, -0.10] (equivalent, n=4); KD-W - E0-W @emabest -0.25 [-0.52, 0.03] (equivalent, n=4); KD-FFHQ - KD-W @final +0.26 [-0.22, 0.74] (equivalent, n=4); KD-FFHQ - KD @best -0.05 [-0.20, 0.09] (equivalent, n=4); KD-FFHQ - E0 @best +0.05 [-0.20, 0.30] (equivalent, n=4)
- **CelebDFv2**: KD-W - E0-W @swa +0.80 [-1.11, 2.72] (inconclusive, n=4); KD-W - E0-W @ema +0.10 [-1.97, 2.17] (inconclusive, n=4); KD-FFHQ - KD-W @best -0.36 [-2.31, 1.58] (inconclusive, n=4); KD-W - E0-W @best +1.07 [-1.88, 4.02] (inconclusive, n=4); KD-W - E0-W @final +0.35 [-1.67, 2.37] (inconclusive, n=4); KD-W - E0-W @emabest +1.01 [-0.24, 2.25] (inconclusive, n=4); KD-FFHQ - KD-W @final -0.18 [-2.12, 1.77] (inconclusive, n=4); KD-FFHQ - KD @best -1.51 [-3.14, 0.13] (inconclusive, n=4); KD-FFHQ - E0 @best +5.26 [4.00, 6.52] (beneficial, n=4)
- **DFDC**: KD-W - E0-W @swa +1.21 [-0.73, 3.16] (inconclusive, n=4); KD-W - E0-W @ema +0.65 [-0.76, 2.06] (inconclusive, n=4); KD-FFHQ - KD-W @best +0.15 [-1.35, 1.64] (inconclusive, n=4); KD-W - E0-W @best +0.52 [-0.93, 1.97] (inconclusive, n=4); KD-W - E0-W @final +0.62 [-0.99, 2.23] (inconclusive, n=4); KD-W - E0-W @emabest +0.68 [-0.81, 2.16] (inconclusive, n=4); KD-FFHQ - KD-W @final +0.03 [-1.29, 1.36] (equivalent, n=4); KD-FFHQ - KD @best -0.02 [-1.27, 1.23] (equivalent, n=4); KD-FFHQ - E0 @best +2.40 [0.56, 4.24] (inconclusive, n=4)
- **DFDCP**: KD-W - E0-W @swa +2.66 [-0.43, 5.76] (inconclusive, n=4); KD-W - E0-W @ema +1.75 [-2.29, 5.80] (inconclusive, n=4); KD-FFHQ - KD-W @best +0.52 [-0.74, 1.77] (inconclusive, n=4); KD-W - E0-W @best +1.45 [-3.17, 6.07] (inconclusive, n=4); KD-W - E0-W @final +1.59 [-2.77, 5.95] (inconclusive, n=4); KD-W - E0-W @emabest +3.05 [-0.77, 6.86] (inconclusive, n=4); KD-FFHQ - KD-W @final +0.06 [-0.98, 1.09] (equivalent, n=4); KD-FFHQ - KD @best +0.13 [-2.46, 2.71] (inconclusive, n=4); KD-FFHQ - E0 @best +1.18 [0.30, 2.06] (inconclusive, n=4)

## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)

- **DFD** means {"E0@best": 87.99, "E0-W@best": 90.4, "E0-W@ema": 89.81, "E0-W@swa": 88.07, "KD@best": 88.67, "KD-FFHQ@best": 86.69, "KD-W@best": 87.82, "KD-W@ema": 87.93, "KD-W@swa": 85.89}
  - KD-W - E0-W @best: -2.58 [-4.61, -0.55] (inconclusive, n=4)
  - KD-W - E0-W @ema: -1.87 [-2.95, -0.80] (inconclusive, n=4)
  - KD-W - E0-W @swa: -2.17 [-3.64, -0.70] (inconclusive, n=4)
  - KD-FFHQ - KD-W @best: -1.12 [-3.02, 0.77] (inconclusive, n=4)
  - KD-FFHQ - E0 @best: -1.30 [-2.80, 0.21] (inconclusive, n=4)
- **WildDF** means {"E0@best": 67.25, "E0-W@best": 69.67, "E0-W@ema": 69.8, "E0-W@swa": 72.48, "KD@best": 70.11, "KD-FFHQ@best": 69.68, "KD-W@best": 72.0, "KD-W@ema": 71.84, "KD-W@swa": 74.07}
  - KD-W - E0-W @best: +2.33 [-0.49, 5.15] (inconclusive, n=4)
  - KD-W - E0-W @ema: +2.04 [-0.15, 4.23] (inconclusive, n=4)
  - KD-W - E0-W @swa: +1.59 [-0.70, 3.87] (inconclusive, n=4)
  - KD-FFHQ - KD-W @best: -2.33 [-3.54, -1.11] (inconclusive, n=4)
  - KD-FFHQ - E0 @best: +2.42 [-0.64, 5.48] (inconclusive, n=4)
- **DF40** means {"E0@best": 59.12, "E0-W@best": 61.6, "E0-W@ema": 62.57, "E0-W@swa": 63.16, "KD@best": 68.43, "KD-FFHQ@best": 66.54, "KD-W@best": 67.55, "KD-W@ema": 67.87, "KD-W@swa": 68.03}
  - KD-W - E0-W @best: +5.94 [2.42, 9.46] (beneficial, n=4)
  - KD-W - E0-W @ema: +5.30 [4.03, 6.58] (beneficial, n=4)
  - KD-W - E0-W @swa: +4.88 [3.91, 5.85] (beneficial, n=4)
  - KD-FFHQ - KD-W @best: -1.00 [-2.67, 0.67] (inconclusive, n=4)
  - KD-FFHQ - E0 @best: +7.43 [3.90, 10.96] (beneficial, n=4)
