"""Addendum 7 (exploratory) analysis — input/ideas/lightweight-negative-analysis-addendum-7.md.

Reads frame-level prediction files (member, video, label, [method], <arm>#s<seed>@best|@final columns) of the development
sets and, optionally, the held-out sets and the addendum-4 final-epoch files; writes addendum7_results.json and
addendum7_tables.md. Video score = mean frame probability; contrasts are paired by seed (90 % t-intervals, AUROC points),
over all eight seeds, the four new seeds and the four confirmatory seeds.
Run: python addendum7_stats.py --pred-dir <eval dir> [--heldout-dir <dir>] [--final-dir <addendum-4 dir>] --out <dir>
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ARMS7 = ['E0', 'KD', 'BAKD', 'SBI']
OLD_SEEDS = (123, 456, 789, 2026)
NEW_SEEDS = (101, 202, 303, 404)
OOD = ['CelebDFv2', 'DFDC', 'DFDCP']
NOCDF = ['DFDC', 'DFDCP']
SETS = ['FFpp_test'] + OOD
HELDOUT = ['DFD', 'WildDF', 'DF40']
MARGIN = 1.5
COL = re.compile(r'^(?P<arm>[^#@]+)#s(?P<seed>\d+)@(?P<ck>best|final)$')
PRIMARY = [('KD', 'E0'), ('BAKD', 'E0'), ('SBI', 'E0')]
CONTRASTS = PRIMARY + [('KD', 'BAKD')]
SUBSETS = {'all': OLD_SEEDS + NEW_SEEDS, 'new': NEW_SEEDS, 'confirmatory': OLD_SEEDS}


def vt(frame):
    cols = [c for c in frame.columns if COL.match(c) and COL.match(c)['arm'] in ARMS7]
    v = frame.groupby(['video', 'label'], as_index=False)[cols].mean()
    assert v.video.nunique() == len(v), 'a video has two labels'
    return v, cols


def scores(v, cols):
    y = v.label.to_numpy()
    return {c: dict(AUROC=100 * roc_auc_score(y, v[c].to_numpy(float))) for c in cols}


def by_arm(per_col, ck='best'):
    d = {}
    for c, m in per_col.items():
        g = COL.match(c)
        if g and g['ck'] == ck:
            d.setdefault(g['arm'], {})[int(g['seed'])] = m['AUROC']
    return d


def summarise(x, ss):
    x = np.asarray(x, float)
    m = float(x.mean()); h = float(stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    lo, hi = m - h, m + h
    reading = ('beneficial' if lo > MARGIN else 'equivalent' if (lo > -MARGIN and hi < MARGIN)
               else 'harmful' if hi < -MARGIN else 'inconclusive')
    return dict(seeds=list(ss), mean=m, ci90=[lo, hi], half_width=h, excludes_zero=bool(lo > 0 or hi < 0),
                reading=reading, per_seed=[float(v) for v in x])


def paired(d, a, b, seeds=None):
    if a not in d or b not in d:
        return None
    ss = sorted(set(d[a]) & set(d[b]) & set(seeds if seeds is not None else d[a]))
    if len(ss) < 2:
        return None
    return summarise([d[a][s] - d[b][s] for s in ss], ss)


def set_mean(per_set, sets, ck='best'):
    arms = [by_arm(per_set[ds], ck) for ds in sets]
    out = {}
    for a in set.intersection(*(set(x) for x in arms)):
        seeds = set.intersection(*(set(x[a]) for x in arms))
        out[a] = {s: float(np.mean([x[a][s] for x in arms])) for s in seeds}
    return out


def by_subset(d, pairs):
    return {f'{a} - {b}': {k: paired(d, a, b, ss) for k, ss in SUBSETS.items()} for a, b in pairs}


def spread(d):
    out = {}
    for a in ARMS7:
        if a in d:
            out[a] = {k: (float(np.std([d[a][s] for s in ss if s in d[a]], ddof=1))
                          if sum(s in d[a] for s in ss) > 1 else None) for k, ss in SUBSETS.items()}
            out[a]['n_seeds'] = len(d[a])
    return out


def analyse(pred_dir, heldout_dir=None, final_dir=None):
    per_set = {}
    for ds in SETS:
        f = Path(pred_dir)/f'{ds}.csv.gz'
        if f.is_file():
            per_set[ds] = scores(*vt(pd.read_csv(f)))
    res = dict(note='exploratory (addendum 7); paired by seed; AUROC in points (x100), video level',
               arms=ARMS7, old_seeds=list(OLD_SEEDS), new_seeds=list(NEW_SEEDS))
    s3 = set_mean(per_set, OOD)
    s2 = set_mean(per_set, NOCDF)
    res['mean_3ood_auroc'] = {a: {k: (float(np.mean([v[s] for s in ss if s in v])) if any(s in v for s in ss) else None)
                                  for k, ss in SUBSETS.items()} for a, v in s3.items()}
    res['seed_sd_3ood'] = spread(s3)
    res['contrasts_3ood'] = by_subset(s3, CONTRASTS)
    res['contrasts_2ood_no_cdf'] = by_subset(s2, CONTRASTS)
    res['contrasts_per_set'] = {ds: {f'{a} - {b}': paired(by_arm(per_set[ds]), a, b) for a, b in CONTRASTS}
                                for ds in per_set}
    res['primary_readings'] = {f'{a} - {b}': (lambda r: None if r is None else r['reading'])(res['contrasts_3ood'][f'{a} - {b}']['all'])
                               for a, b in PRIMARY}
    # final epoch: the new seeds' @final columns next to the addendum-4 final-epoch columns of the confirmatory seeds
    if final_dir and all((Path(final_dir)/f'{ds}_final.csv.gz').is_file() for ds in OOD):
        fin = {}
        for ds in OOD:
            new = pd.read_csv(Path(pred_dir)/f'{ds}.csv.gz')
            old = pd.read_csv(Path(final_dir)/f'{ds}_final.csv.gz')
            assert list(new.member) == list(old.member), f'{ds}: final-epoch files use another frame list'
            keep = [c for c in new.columns if COL.match(c) and COL.match(c)['ck'] == 'final'
                    and int(COL.match(c)['seed']) in NEW_SEEDS and c not in old.columns]
            fin[ds] = scores(*vt(pd.concat([old, new[keep]], axis=1)))
        res['final_epoch_3ood'] = by_subset(set_mean(fin, OOD, 'final'), CONTRASTS)
    # held-out cohorts (DF40: mean AUROC over forgery methods against the shared reals, flagged by the file-size audit)
    if heldout_dir and all((Path(heldout_dir)/f'{n}.csv.gz').is_file() for n in HELDOUT):
        ho = {}
        for n in HELDOUT:
            fr = pd.read_csv(Path(heldout_dir)/f'{n}.csv.gz')
            v, cols = vt(fr)
            if n == 'DF40':
                fr['method'] = fr['method'].fillna('real')
                v = fr.groupby(['video', 'label', 'method'], as_index=False)[cols].mean()
                reals = v[v.label == 0]
                sc = {c: dict(AUROC=100 * float(np.mean([roc_auc_score(np.r_[np.zeros(len(reals)), np.ones(len(g))], np.r_[reals[c], g[c]])
                                                        for _, g in v[v.label == 1].groupby('method')]))) for c in cols}
            else:
                sc = scores(v, cols)
            d = by_arm(sc)
            ho[n] = by_subset(d, PRIMARY)
            ho[n]['mean_auroc'] = {a: float(np.mean(list(x.values()))) for a, x in d.items()}
        res['heldout'] = ho
    return res


def fmt(r):
    return '—' if not r else f'{r["mean"]:+.2f} [{r["ci90"][0]:.2f}, {r["ci90"][1]:.2f}] ({r["reading"]}, n={len(r["seeds"])})'


def tables(res):
    md = ['# Addendum 7 — eight seeds for E0, KD, BAKD and SBI (exploratory)', '',
          'Primary readings (8 seeds, 3-OOD, ±1.5 rule): '
          + '; '.join(f'**{k}: {v}**' for k, v in res['primary_readings'].items()), '',
          '| contrast (3-OOD AUROC, best-val) | all 8 seeds | 4 new seeds | 4 confirmatory seeds |', '|---|---|---|---|']
    md += [f'| {k} | {fmt(v["all"])} | {fmt(v["new"])} | {fmt(v["confirmatory"])} |' for k, v in res['contrasts_3ood'].items()]
    md += ['', '| contrast (DFDC + DFDCP, no CDF) | all 8 seeds | 4 new seeds | 4 confirmatory seeds |', '|---|---|---|---|']
    md += [f'| {k} | {fmt(v["all"])} | {fmt(v["new"])} | {fmt(v["confirmatory"])} |' for k, v in res['contrasts_2ood_no_cdf'].items()]
    md += ['', '| arm | mean 3-OOD (8) | mean (new) | mean (confirmatory) | seed SD (8) | seed SD (confirmatory) |',
           '|---|---|---|---|---|---|']
    f2 = lambda x: '—' if x is None else f'{x:.2f}'
    for a in ARMS7:
        if a in res['mean_3ood_auroc']:
            m, s = res['mean_3ood_auroc'][a], res['seed_sd_3ood'][a]
            md.append(f'| {a} | {f2(m["all"])} | {f2(m["new"])} | {f2(m["confirmatory"])} | {f2(s["all"])} | {f2(s["confirmatory"])} |')
    md += ['', '## Per development set (AUROC, all seeds)', '', '| contrast | ' + ' | '.join(res['contrasts_per_set']) + ' |',
           '|---' * (len(res['contrasts_per_set']) + 1) + '|']
    for k in res['contrasts_3ood']:
        md.append(f'| {k} | ' + ' | '.join(fmt(res['contrasts_per_set'][ds][k]) for ds in res['contrasts_per_set']) + ' |')
    if 'final_epoch_3ood' in res:
        md += ['', '## Final epoch (3-OOD AUROC)', ''] + [f'- {k}: all {fmt(v["all"])}; new {fmt(v["new"])}'
                                                          for k, v in res['final_epoch_3ood'].items()]
    if 'heldout' in res:
        md += ['', '## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)', '']
        for n, d in res['heldout'].items():
            md.append(f'- **{n}** means {json.dumps({a: round(v, 2) for a, v in d["mean_auroc"].items()})}')
            md += [f'  - {k}: all {fmt(v["all"])}; new {fmt(v["new"])}' for k, v in d.items() if k != 'mean_auroc']
    return '\n'.join(md) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--pred-dir', required=True); p.add_argument('--heldout-dir'); p.add_argument('--final-dir')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    res = analyse(a.pred_dir, a.heldout_dir, a.final_dir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'addendum7_results.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    (out/'addendum7_tables.md').write_text(tables(res), encoding='utf-8')
    print(tables(res))


if __name__ == '__main__':
    main()
