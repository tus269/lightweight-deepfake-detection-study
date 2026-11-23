"""CPU check (Task 4 of lightweight-negative-analysis-plan): seed-42 run directories must not change.

Recomputes run_dir() from notebook_cells.py for every arm at seed 42 and compares with the legacy formula used when
those runs were trained ({arm}_s42_{digest([CODE_SIG, arm] | [CODE_SIG, arm, ARMS[arm], EXTRA_CFG])[:10]}), using the
CODE_SIG of the eval-v1 run (from BAKD_diag/diagnosis.json). Also checks that other seeds get distinct directories.
Run: python test_seed_dirs.py
"""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_SIG_EVAL_V1 = '68cc3de2c29202ab05be3e866cbfa25f1f6b8740f381906200fa3ea0108f97cc'
LEGACY_DIR_E0 = 'E0_s42_f28c361f51'          # observed when verified on 2026-11-23
# Frozen copy of CFG as recorded in the eval-v1 verdict.json (seed-42 runs). CODE_SIG hashes CFG, so any change here
# would silently orphan every seed-42 run directory.
CFG_EVAL_V1 = dict(
    version='eval-v1', seed=42, epochs=15, batch=64, lr=2e-4, weight_decay=0.05, warmup_epochs=1, grad_clip=1.0,
    train_frames=8, val_frames=8, test_frames=32, sbi_bank=4, bank_seed=7,
    train_size=256, test_size=224, crop_scale=(0.80, 1.0), jpeg_p=0.3, jpeg_q=(40, 100),
    loss=dict(T=2.0, alpha=1.0, beta=0.5, tau=0.7, lam_sbi=0.25),
    selection='max val_ff_video_auc (FF++ val, 8 frame); hoà -> epoch sớm hơn',
    teacher_batch=128, eval_batch=256, bootstrap=1000, decode_threads=4,
    smoke_caps=dict(train=(16, 4), val=(8, 2), test=(10, 10)))


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def load(mode='full'):
    src = (HERE/'notebook_cells.py').read_text(encoding='utf-8')
    setup = src.split('# %% code setup\n')[1].split('\n# %% ')[0]
    g = dict(Path=Path, ROOT=Path('R'))
    exec(setup[setup.index("MODE = 'full'"):setup.index('LOCAL = ')].replace("MODE = 'full'", f'MODE = {mode!r}'), g)
    exec(setup[setup.index('SMOKE = DRY_RUN'):setup.index('TCFG = dict(')], g)
    stu = src.split('# %% code student\n')[1].split('\n# %% ')[0]
    all_arms = dict(g['ARMS_BASE'], DEG=dict(sbi=False, kd=False, gate='none', deg=True),
                    RES256=dict(sbi=False, kd=False, gate='none', res=256), RES320=dict(sbi=False, kd=False, gate='none', res=320))
    h = dict(g, digest=digest, CODE_SIG=CODE_SIG_EVAL_V1, WORK=Path('W'), ARMS=all_arms)
    exec(stu[stu.index('def model_name'):stu.index('def degrade_cpu')], h)
    return g, h, all_arms


def test_seed42_unchanged():
    g, h, arms = load()
    for a in arms:
        key = [CODE_SIG_EVAL_V1, a] if a in g['ARMS_BASE'] else [CODE_SIG_EVAL_V1, a, arms[a], g['EXTRA_CFG']]
        assert h['run_dir'](a).name == f'{a}_s42_{digest(key)[:10]}', a
        assert h['run_dir'](a, 42) == h['run_dir'](a)
    assert h['run_dir']('E0').name == LEGACY_DIR_E0


def test_new_seeds_distinct():
    g, h, arms = load()
    for a in arms:
        dirs = {h['run_dir'](a, s) for s in (42, 123, 456, 789, 2026)}
        assert len(dirs) == 5, a
    assert h['model_name']('E0', 42) == 'E0' and h['model_name']('E0', 123) == 'E0#s123'


def test_run_plan_matches_stop_criterion():
    g, _, _ = load()
    rp = g['RUN_PLAN']
    for s in (123, 456, 789):
        assert set(rp[s]) == {'E0', 'KD', 'BAKD', 'SBI', 'DEG', 'RES320'}, s
    assert set(rp[2026]) == {'E0', 'KD', 'BAKD'}


def test_modes_isolated():
    gf, _, _ = load('full'); gd, _, _ = load('dryrun')
    assert gf['WORK'] != gd['WORK'] and str(gd['WORK']).endswith('BAKD_dryrun') and str(gf['WORK']).endswith('BAKD_eval')
    assert not gf['SMOKE'] and gd['SMOKE'] and gf['HELDOUT_CAPS'] is None and gd['HELDOUT_CAPS']
    assert gf['CFG'] == CFG_EVAL_V1, 'CFG bản full khác cấu hình eval-v1 đã chạy -> chữ ký seed 42 sẽ đổi'
    assert gd['SESSION_SEEDS'] == [123, 456]


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('PASS', n)
