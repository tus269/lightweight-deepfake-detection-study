"""Addendum 12 (exploratory) analysis — input/ideas/lightweight-negative-analysis-addendum-12.md.

Reads frame-level prediction files (member, video, label, [method], <arm>#s<seed>@best|@final columns) of the development
sets and the held-out sets; writes addendum12_results.json and addendum12_tables.md. Video score = mean frame probability;
contrasts are paired by seed (90 % t-intervals, points). TPR at a false-positive rate x = interpolated ROC value at x; the
thresholds are set on the test reals (oracle operating points). Run:
  python addendum12_stats.py --pred-dir <eval dir> --heldout-dir <dir> [--extra-heldout-dir <dir> ...] --out <dir>
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

NEW = ['E0-D', 'KD-D', 'E0-DR', 'KDL-G-D', 'KDL-TA-D', 'KD-CV-D']
OOD = ['CelebDFv2', 'DFDC', 'DFDCP']
SETS = ['FFpp_test'] + OOD
HELDOUT = ['DFD', 'WildDF', 'DF40']
COHORT_TPR = ['DFD', 'WildDF']            # no TPR on DF40 (file-size confound)
FPRS = (0.01, 0.05)
MARGIN = 1.5
COL = re.compile(r'^(?P<arm>[^#@]+)#s(?P<seed>\d+)@(?P<ck>best|final)$')
PRIMARY = [('KD-D', 'E0-D'), ('KDL-TA-D', 'KDL-G-D'), ('KD-CV-D', 'KD-D')]
SECONDARY = [('KDL-G-D', 'E0-D'), ('KDL-TA-D', 'E0-D'), ('KD-CV-D', 'E0-D')]
CONTRASTS = PRIMARY + SECONDARY
DRIFT = [('E0-D', 'E0'), ('KD-D', 'KD')]
SESSIONS = {'S1': (123, 456, 789, 2026), 'S6': (101, 202, 303, 404)}
OLD_COHORT = [('KD', 'E0'), ('BAKD', 'E0')]          # per session (S1; S6 when its held-out files are given)
S2_COHORT = [('KD-logit', 'E0'), ('KD-nogate', 'E0'), ('EffB0', 'E0'), ('EffB0-KD', 'E0')]   # S2 against the S1 baseline


def vt(frame):
    cols = [c for c in frame.columns if COL.match(c)]
    v = frame.groupby(['video', 'label'], as_index=False)[cols].mean()
    assert v.video.nunique() == len(v), 'a video has two labels'
    return v, cols


def tpr_at(y, s, f):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(f, fpr, tpr)) * 100


def summarise(x, ss, reading=True):
    x = np.asarray(x, float)
    m = float(x.mean()); h = float(stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    lo, hi = m - h, m + h
    out = dict(seeds=list(ss), mean=m, ci90=[lo, hi], excludes_zero=bool(lo > 0 or hi < 0), per_seed=[float(v) for v in x])
    if reading:
        out['reading'] = ('beneficial' if lo > MARGIN else 'equivalent' if (lo > -MARGIN and hi < MARGIN)
                          else 'harmful' if hi < -MARGIN else 'inconclusive')
    return out


def by_arm(per_col, ck='best'):
    d = {}
    for c, val in per_col.items():
        g = COL.match(c)
        if g and g['ck'] == ck:
            d.setdefault(g['arm'], {})[int(g['seed'])] = val
    return d


def paired(d, a, b, seeds=None, reading=True):
    if a not in d or b not in d:
        return None
    ss = sorted(set(d[a]) & set(d[b]) & (set(seeds) if seeds else set(d[a])))
    if len(ss) < 2:
        return None
    return summarise([d[a][s] - d[b][s] for s in ss], ss, reading)


def mean_over(dicts):
    """Per arm and seed, the mean over a list of {arm: {seed: value}} (only arm/seed pairs present in all)."""
    out = {}
    for a in set.intersection(*(set(x) for x in dicts)):
        seeds = set.intersection(*(set(x[a]) for x in dicts))
        out[a] = {s: float(np.mean([x[a][s] for x in dicts])) for s in seeds}
    return out


def determinism(frames):
    """E0-DR against E0-D (seed 123): frame-level identity of the predictions on every development set."""
    out = {}
    for ck in ('best', 'final'):
        a, b = f'E0-DR#s123@{ck}', f'E0-D#s123@{ck}'
        diffs, n = [], 0
        for ds, fr in frames.items():
            if a in fr and b in fr:
                d = np.abs(fr[a].to_numpy(float) - fr[b].to_numpy(float)); diffs.append(d.max()); n += len(d)
        if diffs:
            out[ck] = dict(frames=n, max_abs_diff=float(max(diffs)), identical=bool(max(diffs) == 0))
    return out


def analyse(pred_dir, heldout_dir=None, extra_heldout=()):
    frames = {ds: pd.read_csv(Path(pred_dir)/f'{ds}.csv.gz') for ds in SETS if (Path(pred_dir)/f'{ds}.csv.gz').is_file()}
    vids = {ds: vt(fr) for ds, fr in frames.items()}
    auc = {ck: {ds: by_arm({c: 100 * roc_auc_score(v.label, v[c]) for c in cols}, ck) for ds, (v, cols) in vids.items()}
           for ck in ('best', 'final')}
    res = dict(note='exploratory (addendum 12); paired by seed; AUROC and TPR in points, video level; TPR thresholds are '
                    'oracle thresholds on the test reals', new_arms=NEW)
    s3 = {ck: mean_over([auc[ck][ds] for ds in OOD]) if all(ds in auc[ck] for ds in OOD) else {} for ck in auc}
    res['mean_3ood_auroc'] = {a: float(np.mean(list(v.values()))) for a, v in s3['best'].items() if a in NEW + ['E0', 'KD']}
    res['contrasts_3ood'] = {f'{a} - {b}': paired(s3['best'], a, b) for a, b in CONTRASTS}
    res['primary_readings'] = {f'{a} - {b}': (res['contrasts_3ood'][f'{a} - {b}'] or {}).get('reading') for a, b in PRIMARY}
    res['contrasts_per_set'] = {ds: {f'{a} - {b}': paired(auc['best'][ds], a, b) for a, b in CONTRASTS} for ds in auc['best']}
    res['final_epoch_3ood'] = {f'{a} - {b}': paired(s3['final'], a, b) for a, b in CONTRASTS}
    res['session_drift_3ood'] = {f'{a} - {b}': paired(s3['best'], a, b) for a, b in DRIFT}
    res['determinism'] = determinism(frames)
    # low FPR on the development sets: per-set thresholds (mean TPR over the three OOD sets) and one pooled threshold
    if all(ds in vids for ds in OOD):
        low = {}
        for f in FPRS:
            per = mean_over([by_arm({c: tpr_at(vids[ds][0].label, vids[ds][0][c], f) for c in vids[ds][1]}) for ds in OOD])
            pool = pd.concat([vids[ds][0] for ds in OOD], ignore_index=True)
            cols = set.intersection(*(set(vids[ds][1]) for ds in OOD))
            pooled = by_arm({c: tpr_at(pool.label, pool[c], f) for c in cols})
            key = f'tpr@{f:g}'
            low[key] = dict(per_set={f'{a} - {b}': paired(per, a, b, reading=False) for a, b in CONTRASTS},
                            pooled={f'{a} - {b}': paired(pooled, a, b, reading=False) for a, b in CONTRASTS},
                            mean_per_set={a: float(np.mean(list(v.values()))) for a, v in per.items() if a in NEW},
                            mean_pooled={a: float(np.mean(list(v.values()))) for a, v in pooled.items() if a in NEW})
        res['low_fpr_dev'] = low
    # held-out cohorts: AUROC contrasts (DF40 = mean over forgery methods), TPR at low FPR on DFD and WildDeepfake
    if heldout_dir and all((Path(heldout_dir)/f'{n}.csv.gz').is_file() for n in HELDOUT):
        ho, tpr = {}, {}
        for n in HELDOUT:
            fr = pd.read_csv(Path(heldout_dir)/f'{n}.csv.gz')
            for x in extra_heldout:                    # other sessions' columns on the same frames (read only)
                p = Path(x)/f'{n}.csv.gz'
                if p.is_file():
                    ex = pd.read_csv(p)
                    assert set(ex.member) == set(fr.member), f'{p}: other frames'
                    new = [c for c in ex.columns if COL.match(c) and c not in fr.columns]
                    fr = fr.merge(ex[['member', *new]], on='member', how='left', validate='one_to_one')
            v, cols = vt(fr)
            if n == 'DF40':
                fr['method'] = fr['method'].fillna('real')
                vm = fr.groupby(['video', 'label', 'method'], as_index=False)[cols].mean()
                reals = vm[vm.label == 0]
                a_ = {c: 100 * float(np.mean([roc_auc_score(np.r_[np.zeros(len(reals)), np.ones(len(g))], np.r_[reals[c], g[c]])
                                              for _, g in vm[vm.label == 1].groupby('method')])) for c in cols}
            else:
                a_ = {c: 100 * roc_auc_score(v.label, v[c]) for c in cols}
            d = by_arm(a_)
            ho[n] = {f'{a} - {b}': paired(d, a, b) for a, b in CONTRASTS}
            ho[n]['mean_auroc'] = {a: float(np.mean(list(x.values()))) for a, x in d.items() if a in (*NEW, 'E0', 'KD')}
            if n in COHORT_TPR:
                t = dict(n_real=int((v.label == 0).sum()), n_fake=int((v.label == 1).sum()))
                for f in FPRS:
                    dt = by_arm({c: tpr_at(v.label, v[c], f) for c in cols})
                    rows = {f'{a} - {b} ({s})': paired(dt, a, b, SESSIONS[s], reading=False)
                            for s in SESSIONS for a, b in OLD_COHORT}
                    rows.update({f'{a} - {b} (S2 vs S1)': paired(dt, a, b, SESSIONS['S1'], reading=False) for a, b in S2_COHORT})
                    rows.update({f'{a} - {b}': paired(dt, a, b, reading=False) for a, b in CONTRASTS})
                    t[f'tpr@{f:g}'] = dict(contrasts={k: r for k, r in rows.items() if r},
                                           mean={f'{a} ({s})': float(np.mean([dt[a][x] for x in SESSIONS[s] if x in dt[a]]))
                                                 for a in dt for s in SESSIONS if any(x in dt[a] for x in SESSIONS[s])})
                tpr[n] = t
        res['heldout'] = ho
        res['cohort_tpr'] = tpr
    return res


def fmt(r):
    if not r:
        return '—'
    rd = f'{r["reading"]}, ' if 'reading' in r else ''
    return f'{r["mean"]:+.2f} [{r["ci90"][0]:.2f}, {r["ci90"][1]:.2f}] ({rd}n={len(r["seeds"])})'


def tables(res):
    md = ['# Addendum 12 — deterministic reruns, a teacher assistant and consistent-view distillation (exploratory)', '']
    md += [f'Primary reading ({k}, 3-OOD, ±{MARGIN} rule): **{v}**' for k, v in res['primary_readings'].items()]
    md += ['', '| contrast (3-OOD AUROC, best-val) | Δ [90 % CI] |', '|---|---|']
    md += [f'| {k} | {fmt(v)} |' for k, v in res['contrasts_3ood'].items()]
    md += ['', '| arm | mean 3-OOD AUROC |', '|---|---|'] + [f'| {a} | {v:.2f} |' for a, v in sorted(res['mean_3ood_auroc'].items())]
    md += ['', '## Determinism (E0-DR against E0-D, seed 123, all development frames)', '']
    md += [f'- {ck}: {d["frames"]} frames, max |Δp| = {d["max_abs_diff"]:.3g}, identical: {d["identical"]}'
           for ck, d in res['determinism'].items()] or ['- not available']
    md += ['', '## Per development set (AUROC)', '', '| contrast | ' + ' | '.join(res['contrasts_per_set']) + ' |',
           '|---' * (len(res['contrasts_per_set']) + 1) + '|']
    for k in res['contrasts_3ood']:
        md.append(f'| {k} | ' + ' | '.join(fmt(res['contrasts_per_set'][ds][k]) for ds in res['contrasts_per_set']) + ' |')
    md += ['', '## Session drift (3-OOD; this session minus the paper S1 runs of the same seeds)', '']
    md += [f'- {k}: {fmt(v)}' for k, v in res['session_drift_3ood'].items()]
    md += ['', '## Final epoch (3-OOD AUROC)', ''] + [f'- {k}: {fmt(v)}' for k, v in res['final_epoch_3ood'].items()]
    if 'low_fpr_dev' in res:
        md += ['', '## TPR at low FPR, development sets (oracle thresholds on the test reals)', '',
               '| contrast | rule | ' + ' | '.join(res['low_fpr_dev']) + ' |', '|---|---|' + '---|' * len(res['low_fpr_dev'])]
        for k in res['contrasts_3ood']:
            for rule in ('per_set', 'pooled'):
                md.append(f'| {k} | {rule} | ' + ' | '.join(fmt(res['low_fpr_dev'][f][rule][k]) for f in res['low_fpr_dev']) + ' |')
    if 'heldout' in res:
        md += ['', '## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)', '']
        for n, d in res['heldout'].items():
            md.append(f'- **{n}** means {json.dumps({a: round(v, 2) for a, v in d["mean_auroc"].items()})}')
            md += [f'  - {k}: {fmt(v)}' for k, v in d.items() if k != 'mean_auroc']
        md += ['', '## TPR at low FPR on the independent cohorts (threshold on each cohort\'s reals)', '']
        for n, t in res['cohort_tpr'].items():
            md.append(f'- **{n}** ({t["n_real"]} real, {t["n_fake"]} fake videos)')
            for f in [k for k in t if k.startswith('tpr@')]:
                md.append(f'  - {f}: ' + '; '.join(f'{k} {fmt(r)}' for k, r in t[f]['contrasts'].items()))
    return '\n'.join(md) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--pred-dir', required=True); p.add_argument('--heldout-dir')
    p.add_argument('--extra-heldout-dir', action='append', default=[])
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    res = analyse(a.pred_dir, a.heldout_dir, a.extra_heldout_dir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'addendum12_results.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    (out/'addendum12_tables.md').write_text(tables(res), encoding='utf-8')
    print(tables(res))


if __name__ == '__main__':
    main()
