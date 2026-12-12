"""Post-hoc (review response): TPR at low FPR on the three development sets.

Video score = mean of frame scores (same pooling as the paper's video AUROC).
TPR@FPR=x: interpolated ROC value at false-positive rate x (sklearn roc_curve).
Seed-paired differences to E0 with 90% t-intervals; 3-OOD = mean over CDF, DFDC, DFDCP.
Input: frame-score exports (a7_eval/{CelebDFv2,DFDC,DFDCP}.csv.gz) copied from Drive.
"""
import json, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve, roc_auc_score

SRC = sys.argv[1] if len(sys.argv) > 1 else '.'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'lowfpr.json'
SETS = {'CDF': 'CelebDFv2', 'DFDC': 'DFDC', 'DFDCP': 'DFDCP'}
FPRS = [0.01, 0.05]
S1 = [123, 456, 789, 2026]
S6 = [101, 202, 303, 404]
ARMS_S1 = ['E0', 'KD', 'BAKD', 'KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']
ARMS_S6 = ['E0', 'KD', 'BAKD']


def tpr_at(y, s, f):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(f, fpr, tpr)) * 100


def ci90(d):
    d = np.asarray(d, float); n = len(d); m = d.mean()
    h = stats.t.ppf(0.95, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return [round(m, 2), round(m - h, 2), round(m + h, 2)]


vid = {}
for k, f in SETS.items():
    df = pd.read_csv(f'{SRC}/{f}.csv.gz')
    cols = [c for c in df.columns if '#s' in c and c.endswith('@best')] + ['GenD_teacher']
    vid[k] = df.groupby('video').agg({'label': 'first', **{c: 'mean' for c in cols}})

res = {'note': 'post hoc; video = mean frame score; best-validation checkpoints', 'n_real_fake': {}, 'teacher': {}, 'sessions': {}}
for k, v in vid.items():
    res['n_real_fake'][k] = [int((v.label == 0).sum()), int((v.label == 1).sum())]
    res['teacher'][k] = {f'tpr@{f}': round(tpr_at(v.label, v['GenD_teacher'], f), 2) for f in FPRS}

for sess, seeds, arms in [('S1/S2', S1, ARMS_S1), ('S6', S6, ARMS_S6)]:
    out = {}
    for f in FPRS:
        per = {}  # arm -> seed -> 3-OOD mean TPR
        for a in arms:
            per[a] = {}
            for sd in seeds:
                c = f'{a}#s{sd}@best'
                if all(c in vid[k] for k in vid):
                    per[a][sd] = np.mean([tpr_at(vid[k].label, vid[k][c], f) for k in vid])
        e0 = per['E0']
        row = {}
        for a in arms:
            common = [s for s in per[a] if s in e0]
            if len(common) < 2:
                continue
            row[a] = {'n_seeds': len(common),
                      'mean_tpr': round(float(np.mean([per[a][s] for s in common])), 2),
                      'delta_vs_E0': None if a == 'E0' else ci90([per[a][s] - e0[s] for s in common])}
        out[f'tpr@{f}'] = row
    res['sessions'][sess] = out

# Pooled threshold: one ROC over the three development sets together (one threshold, not one per set)
pooled = {}
allv = pd.concat(vid.values())
for sess, seeds, arms in [('S1/S2', S1, ARMS_S1), ('S6', S6, ARMS_S6)]:
    pooled[sess] = {}
    for f in FPRS:
        per = {a: {sd: tpr_at(allv.label, allv[f'{a}#s{sd}@best'], f) for sd in seeds if f'{a}#s{sd}@best' in allv} for a in arms}
        pooled[sess][f'tpr@{f}'] = {a: {'mean_tpr': round(float(np.mean(list(per[a].values()))), 2),
                                        'delta_vs_E0': None if a == 'E0' else ci90([per[a][s] - per['E0'][s] for s in per[a]])}
                                    for a in arms if len(per[a]) >= 2}
res['pooled_threshold'] = pooled

# AUROC sanity check against the paper (S1 E0 / KD 3-OOD means)
chk = {}
for a in ['E0', 'KD']:
    chk[a] = round(float(np.mean([np.mean([roc_auc_score(vid[k].label, vid[k][f'{a}#s{s}@best']) * 100 for k in vid]) for s in S1])), 2)
res['auroc_check_S1'] = chk
json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps(res, indent=1))
