"""CPU test of the addendum-2 cells (pre-flight, frozen copy, analyses) on synthetic prediction files.
Run: python work/BAKD_rerun42/test_rerun42.py"""
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

here = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding='utf-8')                  # the cell prints '−' (Colab is UTF-8; Windows consoles are not)
sys.path.insert(0, str(here.parent/'BAKD_pilot'))
from bakd_core import video_table, auc                    # the notebook's own helpers

CELLS = {}
for block in (here/'rerun_cells.py').read_text(encoding='utf-8').split('# %% ')[1:]:
    head, _, body = block.partition('\n')
    kind, name = head.split()
    if kind == 'code':
        CELLS[name] = body
SIG = '68cc3de2c292'
SHA = 'a8a43503f700ca32ce804651b9166df3e993e689a65ed879300bc6a2526b97ee'
TEST_SETS, OOD = ['FFpp_test', 'CelebDFv2', 'DFDC', 'DFDCP'], ['CelebDFv2', 'DFDC', 'DFDCP']


def frames(rng, n_vid, quality):
    """Synthetic frame table: per column, scores separate the classes with a controllable strength."""
    vids = np.repeat(np.arange(n_vid), 4); lab = (vids % 2).astype(int)
    df = pd.DataFrame(dict(member=[f'v{v}/{k}.png' for v, k in zip(vids, np.tile(range(4), n_vid))], video=vids, label=lab))
    for col, q in quality.items():
        df[col] = 1 / (1 + np.exp(-(q * (2 * lab - 1) + rng.normal(0, 1, len(df)))))
    return df


def setup(tmp, quality):
    rng = np.random.default_rng(0)
    ev, work = tmp/'BAKD_eval', tmp/'BAKD_rerun42'
    for arm in ('E0', 'KD', 'SBI+KD'):
        d = ev/'runs'/f'{arm}_s42_abcdef1234'; d.mkdir(parents=True); (d/'best.pt').write_bytes(b'x'); (d/'final.pt').write_bytes(b'x')
    (ev/'teacher_cache').mkdir(parents=True); (ev/'teacher_cache'/'t.pt').write_bytes(b'x')
    fz = ev/'eval'/SIG; fz.mkdir(parents=True)
    for ds in TEST_SETS:
        frames(rng, 60, quality).to_csv(fz/f'{ds}.csv.gz', index=False)
        (fz/f'{ds}.meta.json').write_text('{}')
    work.mkdir()
    return ev, work


def env(ev, work, dry=False):
    def copy_atomic(a, b):
        shutil.copyfile(a, b)
    def atomic_json(p, v):
        Path(p).write_text(json.dumps(v, default=str))
    return dict(time=__import__('time'), np=np, pd=pd, json=json, EVAL_WORK=ev, WORK=work, DRY_RUN=dry, CODE_SIG=SIG + 'ffff',
                FROZEN_CODE_SIG=SIG, TRAIN_CODE_SHA=SHA, FROZEN_TRAIN_CODE_SHA=SHA, TEST_SETS=TEST_SETS, OOD=OOD,
                RUNS=[(42, 'E0-cur'), (42, 'KD-cur')], RERUN_ARMS=['E0-cur', 'KD-cur'], OLD_ARMS=['E0-old', 'KD-old'],
                copy_atomic=copy_atomic, atomic_json=atomic_json, video_table=video_table, auc=auc, display=lambda x: None)


def frozen_quality():
    q = {'E0@best': 1.6, 'KD@best': 1.6, 'E0@final': 1.5, 'KD@final': 1.5, 'GenD_teacher': 3.0}
    for s, (e, k) in {123: (1.0, 1.4), 456: (1.0, 1.5), 789: (1.1, 1.4), 2026: (1.0, 1.45)}.items():
        q[f'E0#s{s}@best'], q[f'KD#s{s}@best'] = e, k
    return q


def test_preflight_ok_and_old_run_unique():
    with tempfile.TemporaryDirectory() as t:
        ev, work = setup(Path(t), frozen_quality()); g = env(ev, work)
        exec(CELLS['preflight'], g)
        assert g['old_run']('KD').name == 'KD_s42_abcdef1234'           # 'SBI+KD_s42_*' must not match
    print('PASS test_preflight_ok_and_old_run_unique')


def test_preflight_fails_on_changed_code():
    with tempfile.TemporaryDirectory() as t:
        ev, work = setup(Path(t), frozen_quality()); g = env(ev, work); g['TRAIN_CODE_SHA'] = 'other'
        try:
            exec(CELLS['preflight'], g)
        except SystemExit:
            print('PASS test_preflight_fails_on_changed_code'); return
        raise AssertionError('pre-flight should stop')


def test_analyses():
    with tempfile.TemporaryDirectory() as t:
        ev, work = setup(Path(t), frozen_quality()); g = env(ev, work)
        exec(CELLS['preflight'], g); exec(CELLS['seed_eval'], g)
        ed = g['EVAL_DIR']
        assert all((ed/f'{ds}.csv.gz').is_file() for ds in TEST_SETS)
        rng = np.random.default_rng(1)
        for ds in TEST_SETS:                               # what the eval cell appends: old re-scored + new runs
            f = pd.read_csv(ed/f'{ds}.csv.gz')
            new = frames(rng, 60, {'E0-old@best': 1.6, 'KD-old@best': 1.6, 'E0-old@final': 1.5, 'KD-old@final': 1.5,
                                   'E0-cur@best': 1.0, 'KD-cur@best': 1.45, 'E0-cur@final': 1.0, 'KD-cur@final': 1.4})
            for c in [c for c in new.columns if '@' in c]:
                f[c] = new[c].values
            f.to_csv(ed/f'{ds}.csv.gz', index=False)
        exec(CELLS['rerun_stats'], g)
        R = json.loads((work/'results_rerun42'/'rerun42_results.json').read_text())
        assert R['five_seed_kd_minus_e0']['n'] == 5 and R['four_seed_kd_minus_e0']['n'] == 4
        assert R['code_effect_reading'] is not None
        assert set(R['kd_gain_confirmatory_per_seed']) == {'123', '456', '789', '2026'}
        assert (work/'results_rerun42'/'rerun42_tables.md').is_file()
        # values recomputed independently
        def vauc(ds, col):
            f = pd.read_csv(ed/f'{ds}.csv.gz'); v = f.groupby(['video', 'label'], as_index=False)[col].mean()
            return 100 * auc(v.label, v[col])
        exp = np.mean([vauc(ds, 'KD-cur@best') for ds in OOD]) - np.mean([vauc(ds, 'E0-cur@best') for ds in OOD])
        assert abs(R['kd_gain_seed42_current'] - exp) < 1e-9
        assert ev.joinpath('eval', SIG, 'DFDC.csv.gz').stat().st_size > 0                        # frozen file untouched
        assert 'E0-cur@best' not in pd.read_csv(ev/'eval'/SIG/'DFDC.csv.gz', nrows=0).columns
    print('PASS test_analyses')


if __name__ == '__main__':
    test_preflight_ok_and_old_run_unique()
    test_preflight_fails_on_changed_code()
    test_analyses()
