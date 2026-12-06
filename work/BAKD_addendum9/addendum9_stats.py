"""Addendum 9 (exploratory) analysis — input/ideas/lightweight-negative-analysis-addendum-9.md.

Reads frame-level prediction files (member, video, label, [method], <arm>#s<seed>@best|@final columns) of the development
sets and, optionally, the held-out sets and the addendum-4 final-epoch files; writes addendum9_results.json and
addendum9_tables.md. Video score = mean frame probability; contrasts are paired by seed (90 % t-intervals, AUROC points).
Run: python addendum9_stats.py --pred-dir <eval dir> [--heldout-dir <dir>] [--final-dir <addendum-4 dir>] --out <dir>
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

NEW = ['SRM', 'SRM-KD']
OOD = ['CelebDFv2', 'DFDC', 'DFDCP']
SETS = ['FFpp_test'] + OOD
HELDOUT = ['DFD', 'WildDF', 'DF40']
MARGIN = 1.5
COL = re.compile(r'^(?P<arm>[^#@]+)#s(?P<seed>\d+)@(?P<ck>best|final)$')
PRIMARY = [('SRM', 'E0'), ('SRM-KD', 'SRM')]
CONTRASTS = [*PRIMARY, ('KD', 'SRM'), ('SRM-KD', 'KD'), ('SRM-KD', 'E0'), ('KD', 'E0')]
HELDOUT_CONTRASTS = [('SRM', 'E0'), ('SRM-KD', 'SRM'), ('KD', 'SRM'), ('SRM-KD', 'E0'), ('KD', 'E0')]


def vt(frame):
    cols = [c for c in frame.columns if COL.match(c)]
    v = frame.groupby(['video', 'label'], as_index=False)[cols].mean()
    assert v.video.nunique() == len(v), 'a video has two labels'
    return v, cols


def ece(y, p, bins=15):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in np.unique(b)))


def scores(v, cols):
    y = v.label.to_numpy()
    out = {}
    for c in cols:
        p = v[c].to_numpy(float)
        out[c] = dict(AUROC=100 * roc_auc_score(y, p), ECE=100 * ece(y, p), Brier=100 * float(np.mean((p - y) ** 2)))
    return out


def by_arm(per_col, metric, ck='best'):
    d = {}
    for c, m in per_col.items():
        g = COL.match(c)
        if g and g['ck'] == ck:
            d.setdefault(g['arm'], {})[int(g['seed'])] = m[metric]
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


def interaction(d):
    """(SRM-KD - SRM) - (KD - E0), paired by seed: does the distillation gain change with the frequency stream?"""
    arms = ('SRM-KD', 'SRM', 'KD', 'E0')
    if not all(a in d for a in arms):
        return None
    ss = sorted(set.intersection(*(set(d[a]) for a in arms)))
    if len(ss) < 2:
        return None
    return summarise([(d['SRM-KD'][s] - d['SRM'][s]) - (d['KD'][s] - d['E0'][s]) for s in ss], ss)


def ood_mean(per_set, metric, ck='best'):
    arms = [by_arm(per_set[ds], metric, ck) for ds in OOD]
    out = {}
    for a in set.intersection(*(set(x) for x in arms)):
        seeds = set.intersection(*(set(x[a]) for x in arms))
        out[a] = {s: float(np.mean([x[a][s] for x in arms])) for s in seeds}
    return out


def analyse(pred_dir, heldout_dir=None, final_dir=None):
    per_set = {}
    for ds in SETS:
        f = Path(pred_dir)/f'{ds}.csv.gz'
        if f.is_file():
            per_set[ds] = scores(*vt(pd.read_csv(f)))
    res = dict(note='exploratory (addendum 9); paired by seed; AUROC/ECE/Brier in points (x100), video level', new_arms=NEW)
    s3 = {m: ood_mean(per_set, m) for m in ('AUROC', 'ECE', 'Brier')}
    res['mean_3ood_auroc'] = {a: float(np.mean(list(v.values()))) for a, v in s3['AUROC'].items()}
    res['mean_auroc_per_set'] = {ds: {a: float(np.mean(list(v.values()))) for a, v in by_arm(per_set[ds], 'AUROC').items()}
                                 for ds in per_set}
    res['contrasts_3ood'] = {f'{a} - {b}': paired(s3['AUROC'], a, b) for a, b in CONTRASTS}
    res['contrasts_per_set'] = {ds: {f'{a} - {b}': paired(by_arm(per_set[ds], 'AUROC'), a, b) for a, b in CONTRASTS}
                                for ds in per_set}
    res['kd_gain_difference_3ood'] = interaction(s3['AUROC'])
    res['calibration'] = {m: {f'{a} - {b}': {**{ds: paired(by_arm(per_set[ds], m), a, b) for ds in OOD if ds in per_set},
                                             '3-OOD': paired(s3[m], a, b)}
                              for a, b in PRIMARY} for m in ('ECE', 'Brier')}
    res['primary_readings'] = {f'{a} - {b}': (None if res['contrasts_3ood'][f'{a} - {b}'] is None
                                              else res['contrasts_3ood'][f'{a} - {b}']['reading']) for a, b in PRIMARY}
    # final epoch: the new arms' @final columns against the addendum-4 final-epoch files of every other run
    if final_dir and all((Path(final_dir)/f'{ds}_final.csv.gz').is_file() for ds in OOD):
        fin = {}
        for ds in OOD:
            new = pd.read_csv(Path(pred_dir)/f'{ds}.csv.gz')
            old = pd.read_csv(Path(final_dir)/f'{ds}_final.csv.gz')
            assert list(new.member) == list(old.member), f'{ds}: final-epoch files use another frame list'
            keep = [c for c in new.columns if COL.match(c) and COL.match(c)['ck'] == 'final' and COL.match(c)['arm'] in NEW]
            fin[ds] = scores(*vt(pd.concat([old, new[keep]], axis=1)))
        f3 = ood_mean(fin, 'AUROC', 'final')
        res['final_epoch_3ood'] = {f'{a} - {b}': paired(f3, a, b) for a, b in CONTRASTS}
    # held-out cohorts (DF40: mean AUROC over forgery methods against the shared reals, flagged by the file-size audit)
    if heldout_dir and all((Path(heldout_dir)/f'{n}.csv.gz').is_file() for n in HELDOUT):
        ho = {}
        for n in HELDOUT:
            v, cols = vt(pd.read_csv(Path(heldout_dir)/f'{n}.csv.gz'))
            if n == 'DF40':
                fr = pd.read_csv(Path(heldout_dir)/f'{n}.csv.gz')
                fr['method'] = fr['method'].fillna('real')
                v = fr.groupby(['video', 'label', 'method'], as_index=False)[cols].mean()
                reals = v[v.label == 0]
                sc = {c: dict(AUROC=100 * float(np.mean([roc_auc_score(np.r_[np.zeros(len(reals)), np.ones(len(g))], np.r_[reals[c], g[c]])
                                                        for _, g in v[v.label == 1].groupby('method')]))) for c in cols}
            else:
                sc = {c: dict(AUROC=m['AUROC']) for c, m in scores(v, cols).items()}
            d = by_arm(sc, 'AUROC')
            ho[n] = {f'{a} - {b}': paired(d, a, b) for a, b in HELDOUT_CONTRASTS}
            ho[n]['mean_auroc'] = {a: float(np.mean(list(x.values()))) for a, x in d.items() if a in (*NEW, 'E0', 'KD')}
        res['heldout'] = ho
    return res


def fmt(r):
    return '—' if not r else f'{r["mean"]:+.2f} [{r["ci90"][0]:.2f}, {r["ci90"][1]:.2f}] ({r["reading"]}, n={len(r["seeds"])})'


def tables(res):
    md = ['# Addendum 9 — a high-frequency (SRM) stream without and with distillation (exploratory)', '']
    md += [f'Primary reading ({k}, 3-OOD, ±{MARGIN} rule): **{v}**' for k, v in res['primary_readings'].items()]
    md += ['',
          '| contrast (3-OOD AUROC, best-val) | Δ [90 % CI] |', '|---|---|']
    md += [f'| {k} | {fmt(v)} |' for k, v in res['contrasts_3ood'].items()]
    md += [f'| (SRM-KD − SRM) − (KD − E0) | {fmt(res["kd_gain_difference_3ood"])} |']
    md += ['', '| arm | mean 3-OOD AUROC |', '|---|---|'] + [f'| {a} | {v:.2f} |' for a, v in sorted(res['mean_3ood_auroc'].items())]
    md += ['', '## Per development set (AUROC)', '', '| contrast | ' + ' | '.join(res['contrasts_per_set']) + ' |',
           '|---' * (len(res['contrasts_per_set']) + 1) + '|']
    for k in res['contrasts_3ood']:
        md.append(f'| {k} | ' + ' | '.join(fmt(res['contrasts_per_set'][ds][k]) for ds in res['contrasts_per_set']) + ' |')
    md += ['', '## Calibration (best-val; ECE 15 bins and Brier, x100)', '']
    for m, d in res['calibration'].items():
        for k, v in d.items():
            md.append(f'- {m} {k}: ' + '; '.join(f'{ds} {fmt(r)}' for ds, r in v.items()))
    if 'final_epoch_3ood' in res:
        md += ['', '## Final epoch (3-OOD AUROC)', ''] + [f'- {k}: {fmt(v)}' for k, v in res['final_epoch_3ood'].items()]
    if 'heldout' in res:
        md += ['', '## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)', '']
        for n, d in res['heldout'].items():
            md.append(f'- **{n}** means {json.dumps({a: round(v, 2) for a, v in d["mean_auroc"].items()})}')
            md += [f'  - {k}: {fmt(v)}' for k, v in d.items() if k != 'mean_auroc']
    return '\n'.join(md) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--pred-dir', required=True); p.add_argument('--heldout-dir'); p.add_argument('--final-dir')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    res = analyse(a.pred_dir, a.heldout_dir, a.final_dir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'addendum9_results.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    (out/'addendum9_tables.md').write_text(tables(res), encoding='utf-8')
    print(tables(res))


if __name__ == '__main__':
    main()
