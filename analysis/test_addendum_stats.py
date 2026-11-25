"""CPU tests for addendum_stats.py on synthetic predictions with planted effects. Run: python test_addendum_stats.py"""
import sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import addendum_stats as A

ARMS = ['E0', 'KD', 'BAKD', 'KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD', 'SBI', 'DEG', 'RES320']


def make(d, strength, n_vid=1500, frames=2, seed=0, heldout=False):
    """strength: arm -> signal (higher = better AUROC); per-seed noise added."""
    rng = np.random.default_rng(seed)
    sets = A.HELDOUT if heldout else A.OOD
    for ds in sets:
        rows = []
        for v in range(n_vid):
            lab = v % 2
            meth = ('real' if lab == 0 else f'm{v % 3}') if ds == 'DF40' else None
            latent = rng.normal()
            for f in range(frames):
                r = dict(member=f'{ds}/{v}/{f}.png', video=f'{ds}/{v}', label=lab)
                if meth:
                    r['method'] = meth
                r['GenD_teacher'] = 1 / (1 + np.exp(-(3.0 * (2 * lab - 1) + latent + rng.normal())))
                shared = 1.2 * rng.normal()          # same frame -> correlated scores across checkpoints
                for a in ARMS:
                    for s in A.SEEDS:
                        sig = strength[a] + 0.004 * ((s * 7) % 5 - 2)
                        r[A.col(a, s)] = 1 / (1 + np.exp(-(sig * (2 * lab - 1) + latent + shared + 0.3 * rng.normal())))
                rows.append(r)
        pd.DataFrame(rows).to_csv(Path(d)/f'{ds}.csv.gz', index=False)


def run(strength):
    d = Path(tempfile.mkdtemp())
    (d/'ev').mkdir(); (d/'ho').mkdir()
    make(d/'ev', strength); make(d/'ho', strength, heldout=True, seed=1)
    A.main(['--pred-dir', str(d/'ev'), '--heldout-dir', str(d/'ho'), '--out', str(d/'out')])
    import json
    return json.loads((d/'out/addendum_results.json').read_text(encoding='utf-8'))


def test_kd_not_label_smoothing():
    s = {a: 0.6 for a in ARMS}; s.update(KD=1.6, **{'KD-logit': 1.5, 'KD-feat': 0.7, 'KD-nogate': 1.6})
    r = run(s)
    assert r['kd_components']['KD - E0']['ci90'][0] > 1.5, r['kd_components']['KD - E0']
    assert r['soft_label_reading'].startswith("KD's gain is not explained"), r['soft_label_reading']
    assert r['kd_components']['KD-feat - KD']['mean'] < -3
    assert set(r['heldout']) == {'DFD', 'WildDF', 'DF40'} and r['heldout']['DFD']['KD']['mean'] > 0


def test_label_smoothing_explains():
    s = {a: 0.6 for a in ARMS}; s.update(KD=1.6, LS=1.6)
    r = run(s)
    assert r['soft_label_reading'] == 'label smoothing explains a comparable gain', r['soft_label_reading']


def test_four_seed_and_h4_slope():
    s = {a: 0.6 for a in ARMS}; s.update(SBI=1.0, DEG=0.4, RES320=1.2, KD=1.6)
    r = run(s)
    fs = r['four_seed']['SBI']
    assert fs['seeds4']['n'] == 4 and fs['seeds3_confirmatory']['n'] == 3
    h = r['h4_control']
    assert h['slope_rate_per_auc_point'] is not None and h['slope_rate_per_auc_point'] < 0
    assert 'KD' in h['rate_change_vs_E0'] and h['kd_vs_prediction'] is not None
    assert 'EffB0-KD' not in h['non_distilled_arms'] and 'EffB0' in h['non_distilled_arms']


def test_second_backbone_and_frame_level():
    s = {a: 0.6 for a in ARMS}; s.update(EffB0=0.8, **{'EffB0-KD': 1.8})
    r = run(s)
    sb = r['second_backbone']['EffB0-KD - EffB0 (3-OOD)']
    assert sb['ci90'][0] > 1.5, sb
    fl = r['frame_level']
    assert fl['EffB0-KD']['3-OOD'] > fl['EffB0']['3-OOD'] > fl['E0']['3-OOD']


if __name__ == '__main__':
    import contextlib, io
    for t in (test_kd_not_label_smoothing, test_label_smoothing_explains, test_four_seed_and_h4_slope,
              test_second_backbone_and_frame_level):
        with contextlib.redirect_stdout(io.StringIO()):
            t()
        print('PASS', t.__name__)
