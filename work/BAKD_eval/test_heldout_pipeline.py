"""CPU integration test for the held-out pipeline cells of notebook_cells.py:
Phase A (heldout_check) -> Phase B (heldout_lock) -> Task 8 scorer (heldout_score), on synthetic archives with stub models.
Checks: DF40 cdf-only + mask filtering, bytes recorded, lock write-once, mode/caps/inventory checks, complete-checkpoint
assertion, full-mode LOCK_SHA + settled-hypotheses gating, per-archive resume, write-once results, tamper detection,
per-method DF40 AUROC and the trivial file-size baseline.
Run: python test_heldout_pipeline.py
"""
import collections, concurrent.futures, hashlib, io, json, sys, tarfile, tempfile, time, zipfile
from pathlib import Path, PurePosixPath
import numpy as np, pandas as pd, torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'BAKD_pilot'))
from bakd_core import auc, even_frames, frame_index  # noqa: E402

SRC = (HERE/'notebook_cells.py').read_text(encoding='utf-8')
cell = lambda n: SRC.split(f'# %% code {n}\n')[1].split('\n# %% ')[0]
UTILS = cell('utils')
A, B, S = cell('heldout_check'), cell('heldout_lock'), cell('heldout_score')


def png(v, size=40):
    b = io.BytesIO(); Image.fromarray(np.full((size, size, 3), v, np.uint8)).save(b, 'PNG'); return b.getvalue()


def make_root():
    root = Path(tempfile.mkdtemp())/'newResearch'
    (root/'rgb').mkdir(parents=True)
    with zipfile.ZipFile(root/'rgb/FaceForensics++.zip', 'w') as z:
        for v in range(2):
            for f in range(4):
                z.writestr(f'FF/original_sequences/actors/c23/frames/0{v}_s/{f:03d}.png', png(60))
        for f in range(4):
            z.writestr(f'FF/manipulated_sequences/DeepFakeDetection/c23/frames/01_02__s/{f:03d}.png', png(190))
        z.writestr('FF/original_sequences/youtube/c23/frames/000/000.png', png(60))
    with zipfile.ZipFile(root/'rgb/Celeb-DF-v2.zip', 'w') as z:
        for v in range(2):
            for f in range(3):
                z.writestr(f'CDF/Celeb-real/frames/id0_000{v}/{f:03d}.png', png(60))
    w = root/'WildDeepfake/deepfake_in_the_wild'
    for g, val in (('real_test', 60), ('fake_test', 190)):
        (w/g).mkdir(parents=True)
        with tarfile.open(w/g/'1.tar.gz', 'w:gz') as tf:
            for f in range(3):
                d = png(val); info = tarfile.TarInfo(f'{g}/0/{f}.png'); info.size = len(d); tf.addfile(info, io.BytesIO(d))
    # Real layout (seen 2026-11-23): df40_videos/test/<m>.zip holds raw .mp4 only; DF40/<m>.zip holds cropped frames
    # cdf/frames/<video>/<frame>.png + landmarks .npy (+ __MACOSX junk in some zips).
    d40v = root/'df40_videos/test'; d40v.mkdir(parents=True); d40 = root/'DF40'; d40.mkdir()
    for m in ('simswap', 'one_shot', 'heygen', 'mobileswap'):
        with zipfile.ZipFile(d40v/f'{m}.zip', 'w') as z:
            z.writestr(f'{m}/cdf/id0_id1_0000.mp4', b'x')
    for m in ('simswap', 'one_shot_free'):
        with zipfile.ZipFile(d40/f'{m}.zip', 'w') as z:
            for v in range(2):
                for f in range(3):
                    z.writestr(f'cdf/frames/id{v}_id9_000{v}/{f:03d}.png', png(190, 64))
                    z.writestr(f'cdf/landmarks/id{v}_id9_000{v}/{f:03d}.npy', b'x')
            z.writestr('ff/frames/000_003/000.png', png(190))
            z.writestr('cdf/masks/id0/000.png', png(0))                                 # must be ignored
            z.writestr('__MACOSX/cdf/frames/._x.png', b'x')                              # must be ignored
    with zipfile.ZipFile(d40/'heygen.zip', 'w') as z:                                    # no cdf domain -> excluded
        z.writestr('heygen/frames/v0/000.png', png(190))
    (d40/'StyleGAN2.zip').write_bytes(open(d40/'heygen.zip', 'rb').read())               # not a swap/reenact method
    # nested layout seen 2026-11-23 for mobileswap: method zip holds cdf/frames.zip and ff/frames.zip, no images directly
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, 'w') as zi:
        for v in range(2):
            for f in range(3):
                zi.writestr(f'frames/mv{v}/{f:03d}.png' if v == 0 else f'frames/mv{v}/img_{"abc"[f]}.png', png(150, 64))
    ff_inner = io.BytesIO()
    with zipfile.ZipFile(ff_inner, 'w') as zi:
        zi.writestr('frames/000_003/000.png', png(150))
    with zipfile.ZipFile(d40/'mobileswap.zip', 'w') as z:
        z.writestr('mobileswap/cdf/frames.zip', inner.getvalue())
        z.writestr('mobileswap/ff/frames.zip', ff_inner.getvalue())
    return root


def globals_for(root, mode, run_plan, completed=True):
    work = root/('work/BAKD_dryrun' if mode == 'dryrun' else 'work/BAKD_eval'); work.mkdir(parents=True, exist_ok=True)
    local = root.parent/'local'; local.mkdir(exist_ok=True)
    runs = root.parent/'runs'; runs.mkdir(exist_ok=True)
    for s, arms in run_plan.items():
        for a in arms:
            d = runs/f'{a}_{s}'; d.mkdir(exist_ok=True)
            if completed:
                (d/'completed.json').write_text(json.dumps(dict(train_code_sha='x', mode=mode)))
            torch.save({}, d/'best.pt')
    fh = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    SEL = {'train': [dict(member='FF/original_sequences/youtube/c23/frames/000/000.png', video='youtube/000', label=0)],
           'CelebDFv2': [dict(member=f'CDF/Celeb-real/frames/id0_000{v}/{f:03d}.png', video=f'Celeb-real/id0_000{v}',
                              label=0, method='Celeb-real') for v in range(2) for f in range(3)]}

    class D:
        def to(self, *a, **k): return self
        def eval(self): return self

    def score_batch(batches, models, with_teacher):
        x = batches[224].reshape(len(batches[224]), -1).mean(1) / 255.0
        return {**{k: x for k in models}, 'GenD_teacher': x}

    g = dict(json=json, io=io, np=np, pd=pd, Image=Image, collections=collections, Path=Path, PurePosixPath=PurePosixPath,
             zipfile=zipfile, shutil=__import__('shutil'), os=__import__('os'), drive_retry=lambda fn, what, tries=4: fn(), hashlib=hashlib, TRAIN_CODE_SHA='t'*16, STATS_SCRIPTS={'seed_stats.py': 'x'}, STATS_SHA={'seed_stats.py': hashlib.sha256(b'x').hexdigest()}, time=time, torch=torch, gc=__import__('gc'), tqdm=lambda it, **k: it,
             ThreadPoolExecutor=concurrent.futures.ThreadPoolExecutor, ROOT=root, WORK=work, LOCAL=local, SEL=SEL,
             MODE=mode, DRY_RUN=mode == 'dryrun', SMOKE=mode == 'dryrun', STAGE_ZIPS=False, free_gb=lambda: 999,
             HELDOUT_CAPS=dict(DFD_videos=4, WildDF_sequences=6, DF40_zips=2, DF40_videos=3) if mode == 'dryrun' else None,
             ARCHIVES={'FFpp': root/'rgb/FaceForensics++.zip', 'CelebDFv2': root/'rgb/Celeb-DF-v2.zip'},
             atomic_json=lambda p, v: (Path(p).parent.mkdir(parents=True, exist_ok=True),
                                       Path(p).write_text(json.dumps(v, ensure_ascii=False), encoding='utf-8')),
             copy_atomic=lambda a, b: (Path(b).parent.mkdir(parents=True, exist_ok=True), Path(b).write_bytes(Path(a).read_bytes())),
             file_hash=fh, digest=lambda v: hashlib.sha256(json.dumps(v, sort_keys=True, default=str).encode()).hexdigest(),
             even_frames=even_frames, frame_index=frame_index, auc=auc, RUN_PLAN=run_plan, MODEL_SIZE={}, SCORE=object(), DEVICE='cpu',
             CFG=dict(eval_batch=4, decode_threads=2), score_batch=score_batch, Deploy=lambda sd: D(),
             model_name=lambda a, s: a if s == 42 else f'{a}#s{s}', run_dir=lambda a, s: runs/f'{a}_{s}',
             train_provenance=lambda c: dict(seed=0), DECODE_TAG='PIL-bilinear-direct', TCFG=dict(weight_sha='w'),
             check_landmarks=None, landmark_member=None)
    exec(UTILS[UTILS.index('def decoded'):], g)
    return g


def run_cells(g, *cells, **overrides):
    if 'HELDOUT_CAPS' in overrides:
        g['HELDOUT_CAPS'] = overrides.pop('HELDOUT_CAPS')
    for c in cells:
        for k, v in overrides.items():          # the cells assign these themselves; override the assignment text
            c = (c.replace(f'{k} = DRY_RUN', f'{k} = {v!r}').replace(f'{k} = False', f'{k} = {v!r}')
                  .replace(f'{k} = True ', f'{k} = {v!r} '))
        exec(c, g)


def test_dryrun_end_to_end():
    root = make_root()
    g = globals_for(root, 'dryrun', {123: ['E0', 'KD']})
    run_cells(g, A, B, S, HELDOUT_CAPS=dict(DFD_videos=4, WildDF_sequences=6, DF40_zips=4, DF40_videos=3))
    lock = json.loads((g['WORK']/'heldout_lock.json').read_text(encoding='utf-8'))
    assert set(lock['sets']) == {'DFD', 'WildDF', 'DF40'} and lock['mode'] == 'dryrun'
    assert set(lock['DF40']['methods']) == {'simswap', 'one_shot', 'mobileswap'} and 'heygen' in lock['DF40']['excluded'], lock['DF40']
    inv = json.loads((g['WORK']/'heldout_inventory.json').read_text(encoding='utf-8'))
    assert [m for m, *_ in inv['DF40_frame_zips_used']] == ['heygen', 'mobileswap', 'one_shot', 'simswap']
    rows = json.loads((g['WORK']/'heldout_rows_DF40.json').read_text(encoding='utf-8'))
    assert all('bytes' in r for r in rows) and all(r['member'].endswith('.png') for r in rows)
    assert not any(r['member'].startswith(('ff/', '__MACOSX')) or 'masks' in r['member'] for r in rows if r['label'] == 1)
    assert {r['archive'] for r in rows if r['label'] == 1} == {'DF40/simswap.zip', 'DF40/one_shot_free.zip', 'DF40/mobileswap.zip::mobileswap/cdf/frames.zip'}
    res = json.loads((g['WORK']/'heldout/heldout_results.json').read_text(encoding='utf-8'))
    assert res['results']['DF40']['E0#s123@best'] == 1.0 and set(res['results']['DF40_per_method']) == {'simswap', 'one_shot', 'mobileswap'}
    assert 'DF40' in res['trivial_baseline'] and res['per_arm_confirmatory']['E0']['DF40']['n_seeds'] == 1
    # pipeline audit: CDF reals are 40x40, DF40 fakes 64x64 -> DF40 flagged; sizes read for first+last frame per video
    aud = lock['sets']['DF40']['pipeline_audit']
    assert aud['area_sep'] == 1.0 and aud['confound_flag'] and aud['sizes_top5']['0'][0][0] == '40x40', aud
    assert set(lock['sets']['DF40']['pipeline_audit_per_method']) == {'simswap', 'one_shot', 'mobileswap'}
    assert lock['sets']['WildDF']['pipeline_audit']['n_sized'] == lock['sets']['WildDF']['frames']   # tar: every frame
    assert 'DF40' in res['pipeline_confounded'] and 'pipeline_rule' in lock
    sized = [r for r in rows if r.get('wh')]
    assert len(sized) == 2 * len({r['video'] for r in rows}), (len(sized), len({r['video'] for r in rows}))
    # write-once: a second run does nothing
    mt = (g['WORK']/'heldout/heldout_results.json').stat().st_mtime_ns
    run_cells(g, S)
    assert (g['WORK']/'heldout/heldout_results.json').stat().st_mtime_ns == mt
    # resume: drop final outputs, keep parts -> identical results from cached parts
    (g['WORK']/'heldout/heldout_results.json').unlink()
    real_score = g['score_batch']
    g['score_batch'] = lambda *a, **k: (_ for _ in ()).throw(AssertionError('rescored instead of resuming'))
    run_cells(g, S)
    res2 = json.loads((g['WORK']/'heldout/heldout_results.json').read_text(encoding='utf-8'))
    assert res2['results'] == res['results']
    # dryrun re-lock when an old lock lacks the audit -> old dryrun scores are cleared and rescored
    lk = g['WORK']/'heldout_lock.json'; old = json.loads(lk.read_text(encoding='utf-8')); old.pop('pipeline_rule')
    lk.write_text(json.dumps(old), encoding='utf-8')
    g['score_batch'] = real_score
    run_cells(g, B, S)
    assert 'pipeline_rule' in json.loads(lk.read_text(encoding='utf-8'))
    assert json.loads((g['WORK']/'heldout/heldout_results.json').read_text(encoding='utf-8'))['lock_sha'] == g['file_hash'](lk)
    # tamper: edited rows file must be rejected
    (g['WORK']/'heldout/heldout_results.json').unlink()
    p = g['WORK']/'heldout_rows_DFD.json'; p.write_text(p.read_text(encoding='utf-8')[:-2] + ']', encoding='utf-8')
    try:
        run_cells(g, S); raise RuntimeError('tamper not detected')
    except (AssertionError, json.JSONDecodeError) as e:
        assert 'tamper' not in str(e)


def test_full_mode_gates():
    root = make_root()
    g = globals_for(root, 'full', {123: ['E0']}, completed=False)
    run_cells(g, A, B)                                   # full mode locks automatically; tiny WildDF != 806 is recorded
    lock = json.loads((g['WORK']/'heldout_lock.json').read_text(encoding='utf-8'))
    receipt = json.loads((g['WORK']/'heldout_lock_receipt.json').read_text(encoding='utf-8'))
    assert lock['WildDF_matches_806'] is False and receipt['lock_sha'] == g['file_hash'](g['WORK']/'heldout_lock.json')
    try:
        run_cells(g, S); raise RuntimeError('ran without checkpoints')
    except AssertionError as e:
        assert 'Not trained yet' in str(e), e
    g2 = globals_for(root, 'full', {123: ['E0']}, completed=True)
    rp = g2['WORK']/'heldout_lock_receipt.json'
    rp.write_text(json.dumps(dict(receipt, lock_sha='0' * 64)), encoding='utf-8')          # tampered receipt
    try:
        run_cells(g2, A, B, S); raise RuntimeError('ran with a wrong LOCK_SHA')
    except AssertionError as e:
        assert 'LOCK_SHA' in str(e), e
    rp.write_text(json.dumps(receipt), encoding='utf-8')
    try:
        run_cells(g2, A, B, S); raise RuntimeError('ran before H1-H5 settled')
    except (AssertionError, FileNotFoundError) as e:
        assert 'H1' in str(e) or 'seed_stats.json' in str(e), e
    assert not (g2['WORK']/'heldout/heldout_results.json').is_file()
    # settled verdicts -> gate opens, verdicts frozen before scoring, results written once
    res_dir = g2['WORK']/'results'; res_dir.mkdir(exist_ok=True)
    (res_dir/'seed_stats.json').write_text(json.dumps(dict(verdicts_primary=dict(H1='refuted', H2='inconclusive', H3='refuted'))), encoding='utf-8')
    (res_dir/'h4h5.json').write_text(json.dumps(dict(H4=dict(verdict='confirmed'), H5=dict(verdict='refuted'))), encoding='utf-8')
    run_cells(g2, A, B, S)
    gate = json.loads((g2['WORK']/'heldout/verdicts_at_gate.json').read_text(encoding='utf-8'))
    out = json.loads((g2['WORK']/'heldout/heldout_results.json').read_text(encoding='utf-8'))
    assert gate['verdicts']['H5'] == 'refuted' and gate['lock_sha'] == out['lock_sha'] == receipt['lock_sha']
    assert set(gate['results_sha']) == {'seed_stats.json', 'h4h5.json'} and out['mode'] == 'full'


def test_full_wild_count_guard():
    root = make_root()
    g = globals_for(root, 'full', {123: ['E0']})
    try:
        run_cells(g, A, B, LOCK_HELDOUT=True, ACCEPT_WILD_COUNT=False); raise RuntimeError('806 guard missing')
    except AssertionError as e:
        assert '806' in str(e)
    assert not (g['WORK']/'heldout_lock.json').is_file()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('PASS', n)
