"""Addendum 8 (exploratory) analysis — input/ideas/lightweight-negative-analysis-addendum-8.md.

Reads frame-level prediction files (member, video, label, [method], <arm>#s<seed>@<ckpt> columns, ckpt in best, final,
ema, emabest, swa) of the development sets and, optionally, the held-out sets; writes addendum8_results.json and
addendum8_tables.md. Video score = mean frame probability; contrasts are paired by seed (90 % t-intervals, AUROC points).
Run: python addendum8_stats.py --pred-dir <eval dir> [--heldout-dir <dir>] --out <dir>
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ARMS8 = ['E0-W', 'KD-W', 'KD-FFHQ']
PAPER = ['E0', 'KD']
CKPTS = ['best', 'final', 'ema', 'emabest', 'swa']
OOD = ['CelebDFv2', 'DFDC', 'DFDCP']
NOCDF = ['DFDC', 'DFDCP']
SETS = ['FFpp_test'] + OOD
HELDOUT = ['DFD', 'WildDF', 'DF40']
MARGIN = 1.5
COL = re.compile(r'^(?P<arm>[^#@]+)#s(?P<seed>\d+)@(?P<ck>best|final|ema|emabest|swa)$')

# (label, (arm a, ckpt a), (arm b, ckpt b)): a - b paired by seed
PRIMARY = [('KD-W - E0-W @swa', ('KD-W', 'swa'), ('E0-W', 'swa')),
           ('KD-W - E0-W @ema', ('KD-W', 'ema'), ('E0-W', 'ema')),
           ('KD-FFHQ - KD-W @best', ('KD-FFHQ', 'best'), ('KD-W', 'best'))]
WITHIN = [(f'{a} {c} - {d}', (a, c), (a, d)) for a in ('E0-W', 'KD-W')
          for c, d in (('ema', 'best'), ('emabest', 'best'), ('swa', 'best'), ('swa', 'final'), ('final', 'best'))]
KD_GAIN = [(f'KD-W - E0-W @{c}', ('KD-W', c), ('E0-W', c)) for c in CKPTS]
REPRO = [('E0-W - E0 @best', ('E0-W', 'best'), ('E0', 'best')), ('KD-W - KD @best', ('KD-W', 'best'), ('KD', 'best')),
         ('KD - E0 @best (paper)', ('KD', 'best'), ('E0', 'best'))]
FFHQ = [('KD-FFHQ - KD-W @best', ('KD-FFHQ', 'best'), ('KD-W', 'best')),
        ('KD-FFHQ - KD-W @final', ('KD-FFHQ', 'final'), ('KD-W', 'final')),
        ('KD-FFHQ - KD @best', ('KD-FFHQ', 'best'), ('KD', 'best')),
        ('KD-FFHQ - E0 @best', ('KD-FFHQ', 'best'), ('E0', 'best'))]
HELD = [*(f for f in KD_GAIN if f[1][1] in ('best', 'ema', 'swa')), FFHQ[0], FFHQ[3]]
ALL = PRIMARY + WITHIN + KD_GAIN + REPRO + FFHQ


def vt(frame):
    cols = [c for c in frame.columns if COL.match(c) and COL.match(c)['arm'] in ARMS8 + PAPER]
    v = frame.groupby(['video', 'label'], as_index=False)[cols].mean()
    assert v.video.nunique() == len(v), 'a video has two labels'
    return v, cols


def scores(v, cols):
    y = v.label.to_numpy()
    return {c: 100 * roc_auc_score(y, v[c].to_numpy(float)) for c in cols}


def table(per_col):
    """{(arm, ckpt): {seed: AUROC}}"""
    d = {}
    for c, m in per_col.items():
        g = COL.match(c)
        d.setdefault((g['arm'], g['ck']), {})[int(g['seed'])] = m
    return d


def summarise(x, ss):
    x = np.asarray(x, float)
    m = float(x.mean()); h = float(stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    lo, hi = m - h, m + h
    reading = ('beneficial' if lo > MARGIN else 'equivalent' if (lo > -MARGIN and hi < MARGIN)
               else 'harmful' if hi < -MARGIN else 'inconclusive')
    return dict(seeds=list(ss), mean=m, ci90=[lo, hi], excludes_zero=bool(lo > 0 or hi < 0), reading=reading,
                per_seed=[float(v) for v in x])


def paired(d, a, b):
    if a not in d or b not in d:
        return None
    ss = sorted(set(d[a]) & set(d[b]))
    if len(ss) < 2:
        return None
    return summarise([d[a][s] - d[b][s] for s in ss], ss)


def set_mean(per_set, sets):
    tabs = [table(per_set[ds]) for ds in sets]
    out = {}
    for k in set.intersection(*(set(t) for t in tabs)):
        seeds = set.intersection(*(set(t[k]) for t in tabs))
        out[k] = {s: float(np.mean([t[k][s] for t in tabs])) for s in seeds}
    return out


def contrasts(d, spec):
    return {lab: paired(d, a, b) for lab, a, b in spec}


def analyse(pred_dir, heldout_dir=None):
    per_set = {}
    for ds in SETS:
        f = Path(pred_dir)/f'{ds}.csv.gz'
        if f.is_file():
            per_set[ds] = scores(*vt(pd.read_csv(f)))
    res = dict(note='exploratory (addendum 8); paired by seed; AUROC in points (x100), video level')
    s3, s2 = set_mean(per_set, OOD), set_mean(per_set, NOCDF)
    res['mean_3ood_auroc'] = {f'{a}@{c}': float(np.mean(list(v.values()))) for (a, c), v in sorted(s3.items())}
    res['seed_sd_3ood'] = {f'{a}@{c}': float(np.std(list(v.values()), ddof=1)) for (a, c), v in sorted(s3.items()) if len(v) > 1}
    res['primary'] = contrasts(s3, PRIMARY)
    res['primary_readings'] = {k: (None if v is None else v['reading']) for k, v in res['primary'].items()}
    res['within_arm_3ood'] = contrasts(s3, WITHIN)
    res['kd_gain_by_checkpoint_3ood'] = contrasts(s3, KD_GAIN)
    res['reproducibility_3ood'] = contrasts(s3, REPRO)
    res['ffhq_3ood'] = contrasts(s3, FFHQ)
    res['ffhq_2ood_no_cdf'] = contrasts(s2, FFHQ)
    res['per_set'] = {ds: contrasts(table(per_set[ds]), PRIMARY + KD_GAIN + FFHQ) for ds in per_set}
    if heldout_dir and all((Path(heldout_dir)/f'{n}.csv.gz').is_file() for n in HELDOUT):
        ho = {}
        for n in HELDOUT:
            fr = pd.read_csv(Path(heldout_dir)/f'{n}.csv.gz')
            v, cols = vt(fr)
            if n == 'DF40':
                fr['method'] = fr['method'].fillna('real')
                v = fr.groupby(['video', 'label', 'method'], as_index=False)[cols].mean()
                reals = v[v.label == 0]
                sc = {c: 100 * float(np.mean([roc_auc_score(np.r_[np.zeros(len(reals)), np.ones(len(g))], np.r_[reals[c], g[c]])
                                              for _, g in v[v.label == 1].groupby('method')])) for c in cols}
            else:
                sc = scores(v, cols)
            d = table(sc)
            ho[n] = contrasts(d, HELD)
            ho[n]['mean_auroc'] = {f'{a}@{c}': float(np.mean(list(x.values()))) for (a, c), x in sorted(d.items())}
        res['heldout'] = ho
    return res


def fmt(r):
    return '—' if not r else f'{r["mean"]:+.2f} [{r["ci90"][0]:.2f}, {r["ci90"][1]:.2f}] ({r["reading"]}, n={len(r["seeds"])})'


def tables(res):
    md = ['# Addendum 8 — weight averaging and an unlabelled FFHQ transfer set (exploratory)', '',
          '## Primary contrasts (3-OOD AUROC, ±1.5 rule)', '', '| contrast | Δ [90 % CI] |', '|---|---|']
    md += [f'| {k} | {fmt(v)} |' for k, v in res['primary'].items()]
    for title, key in (('Averaging within each arm (3-OOD)', 'within_arm_3ood'),
                       ('Distillation gain by checkpoint (3-OOD)', 'kd_gain_by_checkpoint_3ood'),
                       ('Reproducibility against the paper runs (3-OOD)', 'reproducibility_3ood'),
                       ('Unlabelled FFHQ transfer set (3-OOD)', 'ffhq_3ood'),
                       ('Unlabelled FFHQ transfer set (DFDC + DFDCP, no CDF)', 'ffhq_2ood_no_cdf')):
        md += ['', f'## {title}', '', '| contrast | Δ [90 % CI] |', '|---|---|'] + [f'| {k} | {fmt(v)} |' for k, v in res[key].items()]
    md += ['', '## Mean 3-OOD AUROC and seed SD', '', '| arm@checkpoint | mean | seed SD |', '|---|---|---|']
    md += [f'| {k} | {v:.2f} | {res["seed_sd_3ood"].get(k, float("nan")):.2f} |' for k, v in res['mean_3ood_auroc'].items()]
    md += ['', '## Per development set', '']
    for ds, d in res['per_set'].items():
        md.append(f'- **{ds}**: ' + '; '.join(f'{k} {fmt(v)}' for k, v in d.items() if v))
    if 'heldout' in res:
        md += ['', '## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)', '']
        for n, d in res['heldout'].items():
            md.append(f'- **{n}** means {json.dumps({a: round(v, 2) for a, v in d["mean_auroc"].items()})}')
            md += [f'  - {k}: {fmt(v)}' for k, v in d.items() if k != 'mean_auroc']
    return '\n'.join(md) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--pred-dir', required=True); p.add_argument('--heldout-dir'); p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    res = analyse(a.pred_dir, a.heldout_dir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'addendum8_results.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    (out/'addendum8_tables.md').write_text(tables(res), encoding='utf-8')
    print(tables(res))


if __name__ == '__main__':
    main()
