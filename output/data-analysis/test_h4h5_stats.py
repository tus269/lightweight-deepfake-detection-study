"""Synthetic validation of h4h5_stats.py: planted effects must give the pre-registered verdicts."""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import h4h5_stats as H

rng = np.random.default_rng(3)


def make(dir_, kd_extra_wrong, bakd_extra_wrong, seeds=H.SEEDS, h5=0.9):
    """Teacher strong; student E0 wrong on ~20% of teacher-right videos; KD/BAKD shift that by planted pp."""
    dir_.mkdir(parents=True, exist_ok=True); (dir_/'h5').mkdir(exist_ok=True)
    for ds in H.OOD:
        n = 400; y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int)
        teacher = y * 2.0 + rng.normal(0, 0.6, n)
        cols = {'GenD_teacher': teacher}
        for s in seeds:
            base = y * 1.0 + rng.normal(0, 0.8, n)
            cols[H.colname('E0', s)] = base
            for arm, extra in (('KD', kd_extra_wrong), ('BAKD', bakd_extra_wrong)):
                sc = base.copy()
                k = int(abs(extra) / 100 * n)
                flip = rng.choice(n, k, replace=False)
                sc[flip] = (1 - y[flip]) * 1.5 - 0.2 if extra > 0 else y[flip] * 1.5 - 0.2
                cols[H.colname(arm, s)] = sc + rng.normal(0, 0.01, n)
        rows = []
        for i in range(n):
            for f in range(2):
                rows.append(dict(member=f'{ds}/v{i}/{f:03d}.png', video=f'v{i}', label=y[i], **{c: v[i] for c, v in cols.items()}))
        pd.DataFrame(rows).to_csv(dir_/f'{ds}.csv.gz', index=False)
        meta = {c: dict(decode='PIL-bilinear-direct', code_sha='abc123') for c in cols}
        meta['GenD_teacher'] = dict(decode='PIL-bilinear-direct', code_sha='teacher')
        (dir_/f'{ds}.meta.json').write_text(json.dumps(meta))
    for s in seeds:
        (dir_/'h5'/f'E0_s{s}.json').write_text(json.dumps(dict(auc_video=h5 + rng.normal(0, 0.005))))


def run(d):
    return H.main(['--pred-dir', str(d), '--h5-dir', str(d/'h5'), '--out', str(d/'out')])


def main():
    base = Path(tempfile.mkdtemp())
    r = run(make_and(base/'a', 0, 0)); assert r['H4']['verdict'] == 'confirmed', r['H4']; assert r['H5']['verdict'] == 'confirmed'
    print('PASS no KD effect -> H4 confirmed; H5 0.90 -> confirmed')
    r = run(make_and(base/'b', -40, 0)); assert r['H4']['per_arm']['KD']['verdict'] == 'refuted' and r['H4']['verdict'] == 'refuted', r['H4']
    print('PASS KD fixes ~40% of videos (rate drop well beyond 2 pp) -> H4 refuted')
    r = run(make_and(base/'c', 0, 0, h5=0.80)); assert r['H5']['verdict'] == 'refuted'
    print('PASS H5 0.80 -> refuted')
    r = run(make_and(base/'d', 0, 0, seeds=[123, 456])); assert r['H4']['verdict'] == 'not yet available' and r['H5']['verdict'] == 'not yet available'
    assert r['H4']['per_arm']['KD']['provisional_verdict'] in ('confirmed', 'inconclusive')
    print('PASS 2 of 4 seeds -> not yet available, provisional kept')
    assert 'secondary_not_preregistered' in r['H4'] and r['H4']['secondary_not_preregistered']
    print('PASS secondary (not pre-registered) H4 metrics reported')
    e = make_and(base/'e', 0, 0); (e/'DFDC.meta.json').unlink()
    try:
        run(e); raise AssertionError('missing sidecar did not fail')
    except SystemExit as x:
        assert 'no DFDC.meta.json' in str(x)
    r = H.main(['--pred-dir', str(e), '--h5-dir', str(e/'h5'), '--out', str(e/'out'), '--allow-mixed-provenance'])
    assert r['H4']['analysis_status'].startswith('exploratory')
    print('PASS missing sidecar -> hard fail; with override -> exploratory')
    print('ALL H4/H5 CHECKS PASSED')


def make_and(d, kd, bakd, seeds=H.SEEDS, h5=0.9):
    make(d, kd, bakd, seeds, h5); return d


if __name__ == '__main__':
    main()
