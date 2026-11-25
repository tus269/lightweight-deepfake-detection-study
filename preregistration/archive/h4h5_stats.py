"""H4 and H5 of input/ideas/lightweight-negative-analysis-plan.md (pre-registered; thresholds not to be changed).

H4 — KD mechanism: per confirmatory seed, rate of OOD videos where the student is wrong and the teacher (GenD_teacher
column) is right, each model thresholded at its own EER on that dataset (D4 protocol, here on the full eval cohorts and
all scored frames). Δ = rate(arm) − rate(E0) in percentage points, mean over CelebDFv2/DFDC/DFDCP, paired by seed.
  confirmed  : one-sided 95% t lower bound of Δ > −2  (arm does not reduce the rate by more than 2 pp)
  refuted    : one-sided 95% t upper bound of Δ < −2
  inconclusive otherwise. Overall H4: refuted if KD or BAKD refuted; confirmed if both confirmed.
H5 — SBI redundancy: mean over confirmatory E0 seeds of video AUROC real-vs-SBI (FF++ val, both classes JPEG Q75)
  from <h5-dir>/E0_s<seed>.json; confirmed if mean >= 0.85, refuted otherwise.
Missing planned seeds -> "not yet available" (provisional verdict stored separately); nothing is imputed.

Usage: python h4h5_stats.py --pred-dir <eval dir> --h5-dir <dir> --out <results dir> [--allow-mixed-provenance]
"""
import argparse, json, math, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

OOD = ['CelebDFv2', 'DFDC', 'DFDCP']
SEEDS = [123, 456, 789, 2026]                 # confirmatory seeds for E0 / KD / BAKD (Stop Criterion)
H4_MARGIN_PP, H5_MIN = -2.0, 0.85
COL = re.compile(r'^(?P<arm>[^#@]+)(?:#s(?P<seed>\d+))?@(?P<ck>best|final)$')


def colname(arm, seed):
    return f'{arm}@best' if seed == 42 else f'{arm}#s{seed}@best'


def eer_correct(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    t = thr[int(np.nanargmin(np.abs(fpr - (1 - tpr))))]
    return (s >= t) == (y == 1)


def video_frame(path):
    f = pd.read_csv(path)
    cols = [c for c in f.columns if c not in ('member', 'video', 'label')]
    return f.groupby(['video', 'label'], as_index=False)[cols].mean()


def one_sided(d):
    d = np.asarray(d, float); n = len(d)
    if n < 2:
        return float(d.mean()) if n else float('nan'), float('nan'), float('nan')
    se = d.std(ddof=1) / math.sqrt(n); t = stats.t.ppf(0.95, n - 1)
    return float(d.mean()), float(d.mean() - t * se), float(d.mean() + t * se)


def check_provenance(pred_dir, cols, allow):
    problems = []
    for ds in OOD:
        mp = Path(pred_dir)/f'{ds}.meta.json'
        if not mp.is_file():
            problems.append(f'{ds}: no {mp.name} sidecar (provenance unknown)')
            continue
        meta = json.loads(mp.read_text(encoding='utf-8'))
        absent = [c for c in cols if c not in meta]
        if absent:
            problems.append(f'{ds}: columns missing from sidecar: {absent}')
        used = [c for c in cols if c in meta]
        for key in ('decode',):
            vals = {meta[c].get(key) for c in used}
            if len(vals) > 1:
                problems.append(f'{ds}: {key} differs across {used}')
        for c in used:
            if c != 'GenD_teacher' and (meta[c].get('legacy_unverified') or str(meta[c].get('code_sha', '')).startswith('legacy')):
                problems.append(f'{ds}: confirmatory column {c} is legacy/unverified')
        shas = {meta[c].get('code_sha') for c in used if c != 'GenD_teacher'}
        if len(shas) > 1:
            problems.append(f'{ds}: code_sha differs: {sorted(map(str, shas))}')
    if problems and not allow:
        sys.exit('PROVENANCE ERROR (rerun with --allow-mixed-provenance to mark exploratory):\n' + '\n'.join(problems))
    return problems


def h4(pred_dir, allow):
    tabs = {}
    for ds in OOD:
        p = Path(pred_dir)/f'{ds}.csv.gz'
        if not p.is_file():
            return dict(status='not yet available', reason=f'missing {p.name}')
        tabs[ds] = video_frame(p)
    if any('GenD_teacher' not in t.columns for t in tabs.values()):
        return dict(status='not yet available', reason='GenD_teacher column missing (TEACHER_ON_TEST)')
    rates, avail, secondary = {}, {}, {}
    for arm in ('E0', 'KD', 'BAKD'):
        for s in SEEDS:
            c = colname(arm, s)
            if all(c in t.columns and t[c].notna().all() for t in tabs.values()):
                r, cond, excess = [], [], []
                for ds, t in tabs.items():
                    y = t.label.to_numpy()
                    st, tc = eer_correct(y, t[c].to_numpy()), eer_correct(y, t['GenD_teacher'].to_numpy())
                    r.append(100 * np.mean(~st & tc))
                    # Secondary (NOT pre-registered): separate "student got better" from "student learned what the
                    # teacher knows". cond = P(student wrong | teacher right); excess = observed joint rate minus the
                    # rate expected if student and teacher errors were independent.
                    cond.append(100 * np.mean(~st[tc]) if tc.any() else float('nan'))
                    excess.append(100 * (np.mean(~st & tc) - np.mean(~st) * np.mean(tc)))
                rates[(arm, s)] = float(np.mean(r))          # equal weight per dataset (not pooled over videos)
                secondary[(arm, s)] = dict(p_student_wrong_given_teacher_right=float(np.nanmean(cond)),
                                           excess_over_independence=float(np.mean(excess)))
        avail[arm] = [s for s in SEEDS if (arm, s) in rates]
    used = [colname(a, s) for (a, s) in rates] + ['GenD_teacher']
    problems = check_provenance(pred_dir, used, allow)
    out = dict(rates_pp={f'{a}#s{s}': v for (a, s), v in rates.items()}, per_arm={}, provenance_problems=problems,
               secondary_not_preregistered={f'{a}#s{s}': v for (a, s), v in secondary.items()},
               note='rate averaged over CelebDFv2/DFDC/DFDCP with equal weight; EER thresholds set on test labels (descriptive)')
    verdicts = []
    for arm in ('KD', 'BAKD'):
        seeds = [s for s in avail[arm] if s in avail['E0']]
        d = [rates[(arm, s)] - rates[('E0', s)] for s in seeds]
        mean, lo, hi = one_sided(d)
        v = ('refuted' if hi < H4_MARGIN_PP else 'confirmed' if lo > H4_MARGIN_PP else 'inconclusive') if len(d) >= 2 else 'not yet available'
        complete = seeds == SEEDS
        out['per_arm'][arm] = dict(seeds=seeds, delta_pp=d, mean=mean, lower95=lo, upper95=hi,
                                   verdict=v if complete else 'not yet available', provisional_verdict=v)
        verdicts.append(out['per_arm'][arm]['verdict'])
    out['verdict'] = ('refuted' if 'refuted' in verdicts else 'confirmed' if all(v == 'confirmed' for v in verdicts)
                      else 'not yet available' if 'not yet available' in verdicts else 'inconclusive')
    out['analysis_status'] = 'exploratory (mixed provenance)' if problems else 'confirmatory'
    return out


def h5(h5_dir):
    vals = {}
    for s in SEEDS:
        p = Path(h5_dir)/f'E0_s{s}.json'
        if p.is_file():
            vals[s] = json.loads(p.read_text(encoding='utf-8'))['auc_video']
    if not vals:
        return dict(status='not yet available', reason='no E0 H5 probe files')
    mean = float(np.mean(list(vals.values())))
    v = 'confirmed' if mean >= H5_MIN else 'refuted'
    complete = sorted(vals) == SEEDS
    return dict(per_seed=vals, mean=mean, threshold=H5_MIN, verdict=v if complete else 'not yet available',
                provisional_verdict=v, seeds_missing=[s for s in SEEDS if s not in vals])


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding='utf-8')     # Windows console defaults to cp1252
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', required=True); ap.add_argument('--h5-dir', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--allow-mixed-provenance', action='store_true')
    a = ap.parse_args(argv)
    res = dict(H4=h4(a.pred_dir, a.allow_mixed_provenance), H5=h5(a.h5_dir))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'h4h5.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    md = ['# H4 / H5 (pre-registered)', '', f"**H4:** {res['H4'].get('verdict', res['H4'].get('status'))}"]
    for arm, r in res['H4'].get('per_arm', {}).items():
        md.append(f"- {arm} - E0: Δ = {r['mean']:.2f} pp, one-sided 95% [{r['lower95']:.2f}, {r['upper95']:.2f}], seeds {r['seeds']} → {r['verdict']} (provisional {r['provisional_verdict']})")
    h = res['H5']
    md += ['', f"**H5:** {h.get('verdict', h.get('status'))}" + (f" — mean AUROC {h['mean']:.3f} vs {H5_MIN} (provisional {h['provisional_verdict']})" if 'mean' in h else '')]
    (out/'h4h5.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))
    return res


if __name__ == '__main__':
    main()
