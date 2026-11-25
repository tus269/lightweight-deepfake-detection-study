"""Addendum 1 (exploratory) analyses — input/ideas/lightweight-negative-analysis-addendum-1.md.

Reads frame-level prediction files (columns: member, video, label, [method], <model columns>, GenD_teacher) for the
out-of-domain test sets and, optionally, the held-out sets; writes addendum_results.json and addendum_tables.md.
Everything is descriptive: paired by seed, mean and 90 % t-interval in AUROC points, read against +/-1.5.
Run: python addendum_stats.py --pred-dir <eval dir> [--heldout-dir <dir>] --out <dir>
"""
import argparse, json, math, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

OOD = ['CelebDFv2', 'DFDC', 'DFDCP']
HELDOUT = ['DFD', 'WildDF', 'DF40']
SEEDS = [123, 456, 789, 2026]
CONFIRM3 = [123, 456, 789]
NEW = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']
DISTILLED = ('KD', 'BAKD', 'SBI+KD', 'KD-logit', 'KD-feat', 'KD-nogate', 'EffB0-KD')
FOURTH = ['SBI', 'DEG', 'RES320']
MARGIN = 1.5
COL = re.compile(r'^(?P<arm>[^#@]+)#s(?P<seed>\d+)@best$')


def col(arm, seed):
    return f'{arm}#s{seed}@best'


def video_table(path):
    f = pd.read_csv(path)
    keys = ['video', 'label'] + (['method'] if 'method' in f.columns else [])
    cols = [c for c in f.columns if c == 'GenD_teacher' or COL.match(c)]
    return f.groupby(keys, as_index=False)[cols].mean()


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float('nan')


def aucs(tab):
    return {c: auc(tab.label, tab[c]) for c in tab.columns if c == 'GenD_teacher' or COL.match(c)}


def interval(d):
    d = np.asarray(d, float); n = len(d)
    if n < 2:
        return dict(mean=float(d.mean()) if n else None, ci90=None, n=n, per_seed=d.tolist())
    m, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(n))
    h = float(stats.t.ppf(0.95, n - 1) * se)
    lo, hi = m - h, m + h
    reading = ('above margin' if lo > MARGIN else 'below -margin' if hi < -MARGIN else
               'within margin' if (lo > -MARGIN and hi < MARGIN) else 'crosses margin')
    return dict(mean=m, ci90=[lo, hi], n=n, per_seed=d.tolist(), excludes_zero=bool(lo > 0 or hi < 0), reading=reading)


def paired(score, a, b, seeds):
    """score: {column: AUROC in [0,1]}; returns a − b in points over the seeds where both exist."""
    d = [100 * (score[col(a, s)] - score[col(b, s)]) for s in seeds
         if col(a, s) in score and col(b, s) in score and not math.isnan(score[col(a, s)]) and not math.isnan(score[col(b, s)])]
    return interval(d)


def ood3(per_set):
    cols = set.intersection(*(set(v) for v in per_set.values()))
    return {c: float(np.mean([per_set[ds][c] for ds in per_set])) for c in cols}


def eer_correct(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    t = thr[int(np.nanargmin(np.abs(fpr - (1 - tpr))))]
    return (s >= t) == (y == 1)


def h4_rates(tabs):
    """Student-wrong/teacher-right share (%), own-EER thresholds, equal weight per set (as h4h5_stats.py)."""
    common = set.intersection(*(set(c for c in t.columns if COL.match(c)) for t in tabs.values()))
    out = {}
    for c in sorted(common):
        r = []
        for t in tabs.values():
            y = t.label.to_numpy(); st = eer_correct(y, t[c].to_numpy()); tc = eer_correct(y, t['GenD_teacher'].to_numpy())
            r.append(100 * np.mean(~st & tc))
        out[c] = float(np.mean(r))
    return out


def arms_in(score):
    return sorted({COL.match(c)['arm'] for c in score if COL.match(c)})


def analyse(pred_dir, heldout_dir=None):
    tabs = {ds: video_table(Path(pred_dir)/f'{ds}.csv.gz') for ds in OOD}
    frames = {ds: pd.read_csv(Path(pred_dir)/f'{ds}.csv.gz') for ds in OOD}
    per_set = {ds: aucs(t) for ds, t in tabs.items()}
    s3 = ood3(per_set)
    res = dict(note='exploratory (addendum 1); paired by seed; mean and 90 % t-interval in AUROC points',
               arms_present=arms_in(s3), auc_3ood={c: 100 * v for c, v in s3.items()})
    # 1-2. KD components and soft-label control
    comp = {}
    for a in ('KD-logit', 'KD-feat', 'KD-nogate'):
        comp[f'{a} - KD'] = paired(s3, a, 'KD', SEEDS)
        comp[f'{a} - E0'] = paired(s3, a, 'E0', SEEDS)
    comp['LS - E0'] = paired(s3, 'LS', 'E0', SEEDS)
    comp['KD - LS'] = paired(s3, 'KD', 'LS', SEEDS)
    comp['KD - E0'] = paired(s3, 'KD', 'E0', SEEDS)
    kl, le = comp['KD - LS'], comp['LS - E0']
    if kl.get('ci90') and le.get('ci90'):
        if kl['ci90'][0] > 0 and le['reading'] == 'within margin':
            reading = "KD's gain is not explained by generic label smoothing (eps = 0.1)"
        elif kl['ci90'][0] <= 0 <= kl['ci90'][1]:
            reading = 'label smoothing explains a comparable gain'
        else:
            reading = 'unresolved'
    else:
        reading = 'not available'
    res['kd_components'] = comp
    res['soft_label_reading'] = reading
    # 3. same-pipeline reference
    res['effb0'] = {'3-OOD': paired(s3, 'EffB0', 'E0', SEEDS),
                    **{ds: paired(per_set[ds], 'EffB0', 'E0', SEEDS) for ds in OOD},
                    'mean_auc': {ds: _mean(per_set[ds], 'EffB0') for ds in OOD}}
    # 7. second backbone: does KD help EfficientNet-b0 too?
    res['second_backbone'] = {'EffB0-KD - EffB0 (3-OOD)': paired(s3, 'EffB0-KD', 'EffB0', SEEDS),
                              **{f'EffB0-KD - EffB0 ({ds})': paired(per_set[ds], 'EffB0-KD', 'EffB0', SEEDS) for ds in OOD},
                              'KD - E0 (3-OOD, MobileNetV4)': paired(s3, 'KD', 'E0', SEEDS)}
    # 8. frame-level AUROC (mean over seeds, points) per arm and set
    fl = {}
    for ds, f in frames.items():
        for c in f.columns:
            if COL.match(c):
                fl.setdefault(COL.match(c)['arm'], {}).setdefault(ds, []).append(100 * auc(f.label, f[c]))
    res['frame_level'] = {a: {**{ds: float(np.mean(v)) for ds, v in d.items()},
                              '3-OOD': float(np.mean([np.mean(d[ds]) for ds in OOD])) if all(ds in d for ds in OOD) else None}
                          for a, d in fl.items()}
    # 4. four-seed sensitivity
    res['four_seed'] = {a: dict(seeds4=paired(s3, a, 'E0', SEEDS), seeds3_confirmatory=paired(s3, a, 'E0', CONFIRM3))
                        for a in FOURTH}
    # 5. H4-style control for every arm
    rates = h4_rates(tabs)
    arms = arms_in(rates)
    dr, da = {}, {}
    for a in arms:
        if a == 'E0':
            continue
        dr[a] = paired({c: v / 100 for c, v in rates.items()}, a, 'E0', SEEDS)
        da[a] = paired(s3, a, 'E0', SEEDS)
    non_kd = [a for a in dr if a not in DISTILLED and dr[a]['mean'] is not None
              and da[a]['mean'] is not None]
    pts = [(x, y) for a in non_kd for x, y in zip(da[a]['per_seed'], dr[a]['per_seed'])]
    slope = None
    if len(pts) >= 3:
        x, y = np.array(pts).T
        slope = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else None
    kd_pred = None
    if slope is not None and 'KD' in da and da['KD']['mean'] is not None:
        inter = float(np.mean(np.array(pts)[:, 1]) - slope * np.mean(np.array(pts)[:, 0]))
        kd_pred = dict(predicted=inter + slope * da['KD']['mean'], observed=dr['KD']['mean'])
    res['h4_control'] = dict(rate_pp={c: v for c, v in rates.items()}, rate_change_vs_E0=dr, auc_change_vs_E0=da,
                             non_distilled_arms=non_kd, slope_rate_per_auc_point=slope, kd_vs_prediction=kd_pred,
                             rule='KD teacher-specific only if its rate reduction lies clearly below the non-distilled prediction')
    # 6. held-out
    if heldout_dir and all((Path(heldout_dir)/f'{n}.csv.gz').is_file() for n in HELDOUT):
        ho = {}
        for n in HELDOUT:
            t = video_table(Path(heldout_dir)/f'{n}.csv.gz')
            if n == 'DF40':
                reals = t[t.label == 0]
                cols = [c for c in t.columns if c == 'GenD_teacher' or COL.match(c)]
                per_m = {m: {c: auc(np.r_[np.zeros(len(reals)), np.ones(len(g))], np.r_[reals[c], g[c]]) for c in cols}
                         for m, g in t[t.label == 1].groupby('method')}
                sc = {c: float(np.mean([per_m[m][c] for m in per_m])) for c in cols}
            else:
                sc = aucs(t)
            ho[n] = {a: paired(sc, a, 'E0', SEEDS) for a in NEW + FOURTH + ['KD']}
            ho[n]['teacher'] = 100 * sc.get('GenD_teacher', float('nan'))
        res['heldout'] = ho
    return res


def _mean(score, arm):
    v = [score[col(arm, s)] for s in SEEDS if col(arm, s) in score]
    return 100 * float(np.mean(v)) if v else None


def fmt(r):
    if not r or r.get('mean') is None:
        return 'n/a'
    if not r.get('ci90'):
        return f"{r['mean']:+.2f} (n={r['n']})"
    return f"{r['mean']:+.2f} [{r['ci90'][0]:.2f}, {r['ci90'][1]:.2f}] (n={r['n']}, {r['reading']})"


def tables(res):
    md = ['# Addendum 1 — exploratory results', '', res['note'], '', '## KD components and soft-label control (3-OOD)', '']
    md += [f'- {k}: {fmt(v)}' for k, v in res['kd_components'].items()]
    md += ['', f"**Soft-label reading (pre-specified rule):** {res['soft_label_reading']}", '',
           '## Same-pipeline EfficientNet-b0 (EffB0 − E0)', '']
    md += [f'- {k}: {fmt(v)}' for k, v in res['effb0'].items() if k != 'mean_auc']
    md += [f"- EffB0 mean AUROC: {res['effb0']['mean_auc']}", '', '## Four-seed sensitivity (arm − E0, 3-OOD)', '']
    md += [f"- {a}: 4 seeds {fmt(v['seeds4'])}; confirmatory 3 seeds {fmt(v['seeds3_confirmatory'])}"
           for a, v in res['four_seed'].items()]
    h = res['h4_control']
    md += ['', '## Second backbone (EfficientNet-b0)', ''] + [f'- {k}: {fmt(v)}' for k, v in res['second_backbone'].items()]
    md += ['', '## Frame-level AUROC (mean over seeds)', ''] + [f'- {a}: ' + ', '.join(f'{k} {v:.2f}' for k, v in d.items() if v is not None)
                                                              for a, d in sorted(res['frame_level'].items())]
    md += ['', '## H4-style control', '', f"- slope (rate pp per AUROC point, non-distilled arms): {h['slope_rate_per_auc_point']}",
           f"- KD observed vs predicted: {h['kd_vs_prediction']}"]
    md += [f'- {a}: rate {fmt(h["rate_change_vs_E0"][a])}; AUROC {fmt(h["auc_change_vs_E0"][a])}' for a in h['rate_change_vs_E0']]
    if 'heldout' in res:
        md += ['', '## Held-out (arm − E0; DF40 = mean over methods, secondary)', '']
        for n, v in res['heldout'].items():
            md += [f"### {n} (teacher {v['teacher']:.2f})"] + [f'- {a}: {fmt(r)}' for a, r in v.items() if a != 'teacher']
    return '\n'.join(md) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--pred-dir', required=True); p.add_argument('--heldout-dir'); p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    res = analyse(a.pred_dir, a.heldout_dir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'addendum_results.json').write_text(json.dumps(res, indent=2, default=float), encoding='utf-8')
    (out/'addendum_tables.md').write_text(tables(res), encoding='utf-8')
    print(tables(res))


if __name__ == '__main__':
    main()
