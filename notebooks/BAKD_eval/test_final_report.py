"""CPU test of the final-report cell (section 11) with stub inputs: bundle, manifest, completion marker, write-once.
Run: python test_final_report.py
"""
import contextlib, hashlib, json, shutil, sys, tempfile, time, types
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SRC = (HERE/'notebook_cells.py').read_text(encoding='utf-8')
CELL = SRC.split('# %% code verdict\n')[1]


def file_hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic_json(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True); Path(p).write_text(json.dumps(v, default=str), encoding='utf-8')


def env(mode='full', with_heldout=True):
    root = Path(tempfile.mkdtemp()); work = root/'work'; res = work/'results'; ho = work/'heldout'; ev = work/'eval/sig'
    for d in (res, ho, ev):
        d.mkdir(parents=True)
    atomic_json(res/'seed_stats.json', dict(verdicts_primary=dict(H1='refuted', H2='inconclusive', H3='refuted')))
    atomic_json(res/'h4h5.json', dict(H4=dict(verdict='confirmed'), H5=dict(verdict='confirmed')))
    (res/'tables.md').write_text('# t', encoding='utf-8')
    if with_heldout:
        atomic_json(ho/'heldout_results.json', dict(lock_sha='ab' * 32, pipeline_confounded=['DF40'],
                                                    per_arm_confirmatory={'E0': {'DFD': dict(mean=0.8)}}))
        (ho/'DFD.csv.gz').write_bytes(b'x')
    (ev/'CelebDFv2.csv.gz').write_bytes(b'y')
    lock = work/'heldout_lock.json'; atomic_json(lock, dict(WildDF_sequences=806))
    inv = work/'heldout_inventory.json'; atomic_json(inv, {})
    run_plan = {123: ['E0', 'KD'], 42: ['E0']}
    runs = [(s, a) for s in (123, 42) for a in run_plan[s]]
    def run_dir(a, s):
        d = work/'runs'/f'{a}_{s}'; d.mkdir(parents=True, exist_ok=True); return d
    for s, a in runs:
        atomic_json(run_dir(a, s)/'completed.json', dict(train_min=1.0)); (run_dir(a, s)/'best.pt').write_bytes(b'w')
        pd.DataFrame(dict(epoch=[1])).to_csv(run_dir(a, s)/'history.csv', index=False)
    vid = pd.DataFrame({'FFpp_test': [0.95, 0.97, 0.9]}, index=['E0#s123@best', 'KD#s123@best', 'E0@best'])
    mlf = types.SimpleNamespace(start_run=lambda **k: contextlib.nullcontext(), log_dict=lambda *a, **k: None,
                                log_metrics=lambda *a, **k: None, log_artifacts=lambda *a, **k: None)
    return dict(json=json, time=time, shutil=shutil, Path=Path, pd=pd, np=np, mlflow=mlf, display=print,
                WORK=work, RES_DIR=res, HO_DIR=ho, EVAL_DIR=ev, LOCK_PATH=lock, INV_PATH=inv, RUN_PLAN=run_plan, RUNS=runs,
                run_dir=run_dir, model_name=lambda a, s: a if s == 42 else f'{a}#s{s}', VID=vid, FRM=vid, MET=vid.reset_index(),
                DELTA=pd.DataFrame(), DIAG=pd.DataFrame(), PREMISE_AUC=0.95, EFF=dict(gmacs_224=0.18), CFG={}, ENV={},
                CODE_SIG='c', TRAIN_CODE_SHA='t', STATS_SHA={'s': 'h'}, H5_DIR=work/'h5', DATA_SIG='d', TCFG={}, MODE=mode, DRY_RUN=mode == 'dryrun',
                PARENT_ID='p', mlkey=lambda k: k, sync_mlflow=lambda: None, file_hash=file_hash, atomic_json=atomic_json)


def test_complete_run_writes_bundle_once():
    g = env(); exec(CELL, g)
    w = g['WORK']; done = json.loads((w/'PAPER_RUN_COMPLETE.json').read_text())
    assert done['verdicts'] == dict(H1='refuted', H2='inconclusive', H3='refuted', H4='confirmed', H5='confirmed')
    man = json.loads((w/'paper_results/MANIFEST.json').read_text())
    assert 'eval/sig/CelebDFv2.csv.gz' in man and 'runs/E0_123/best.pt' in man and 'heldout/DFD.csv.gz' in man
    assert 'paper_results/report.json' in man and done['manifest_sha256'] == file_hash(w/'paper_results/MANIFEST.json')
    rep = json.loads((w/'paper_results/report.json').read_text())
    assert set(rep['sanity']['ffpp_test_video_auc_ge_0_90']) == {'E0#s123@best', 'KD#s123@best'}   # seed 42 excluded
    assert rep['heldout_pipeline_confounded'] == ['DF40']
    mt = (w/'paper_results/MANIFEST.json').stat().st_mtime_ns
    exec(CELL, g)                                                     # write-once after completion
    assert (w/'paper_results/MANIFEST.json').stat().st_mtime_ns == mt


def test_no_marker_without_heldout_or_in_dryrun():
    for g in (env(with_heldout=False), env(mode='dryrun')):
        exec(CELL, g)
        assert (g['WORK']/'paper_results/report.json').is_file() and not (g['WORK']/'PAPER_RUN_COMPLETE.json').is_file()


def test_drive_retry_remounts_and_retries():
    src = SRC.split('# %% code utils\n')[1]
    snip = src[src.index('DRIVE_ERRNO'):src.index('def free_gb')]
    calls = dict(n=0, mounts=0)
    g = dict(time=types.SimpleNamespace(sleep=lambda s: None),
             drive=types.SimpleNamespace(mount=lambda *a, **k: calls.__setitem__('mounts', calls['mounts'] + 1)))
    exec(snip, g)
    def flaky():
        calls['n'] += 1
        if calls['n'] < 3:
            raise OSError(107, 'Transport endpoint is not connected')
        return 'ok'
    assert g['drive_retry'](flaky, 'x') == 'ok' and calls == dict(n=3, mounts=2)
    try:
        g['drive_retry'](lambda: (_ for _ in ()).throw(OSError(2, 'missing')), 'y'); raise RuntimeError('should raise')
    except OSError as e:
        assert e.errno == 2                                    # non-Drive errors are not retried


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    with contextlib.redirect_stdout(open('nul' if sys.platform == 'win32' else '/dev/null', 'w')):
        test_complete_run_writes_bundle_once(); test_no_marker_without_heldout_or_in_dryrun(); test_drive_retry_remounts_and_retries()
    print('PASS test_complete_run_writes_bundle_once\nPASS test_no_marker_without_heldout_or_in_dryrun')
