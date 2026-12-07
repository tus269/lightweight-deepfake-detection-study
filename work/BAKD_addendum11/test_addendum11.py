"""CPU tests of the addendum-11 notebooks and statistics (no Drive, no GPU, no downloads, no dlib).
A synthetic DF26.tar (tiny mp4 videos with a red patch as the 'face') and a stub face detector stand in for the real
data and dlib. Covered: pre-flight stop on wrong counts (nothing written), frame plan (0.5 s skip), detection mapping,
borrowed boxes, exclusion and the 5 % rule, shards, lock + receipt and their re-check, audit, scoring against an
independent computation, resume, the dry-run random weights, and every statistic against sklearn / scipy.
Run: python work/BAKD_addendum11/test_addendum11.py"""
import io, json, sys, tarfile, tempfile, zipfile
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, timm
from PIL import Image
from scipy import stats as st
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import addendum11_stats as S  # noqa: E402

MNV4 = 'mobilenetv4_conv_small.e2400_r224_in1k'


def cells(nbfile):
    nbj = json.loads((HERE/nbfile).read_text(encoding='utf-8'))
    out = {}
    for c in nbj['cells']:
        if c['cell_type'] == 'code':
            src = ''.join(c['source'])
            out[c['id'].split('-', 3)[-1]] = '\n'.join(l for l in src.splitlines() if not l.lstrip().startswith('%'))
    return out


# ------------------------------------------------------------------ synthetic world
PATCH = (20, 12, 44, 36)       # red 'face' in full-resolution pixels (l, t, r, b)


def write_video(path, n=40, fps=25, face=lambda i: True, seed=0):
    rng = np.random.default_rng(seed)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (64, 48))
    for i in range(n):
        fr = rng.integers(60, 120, (48, 64, 3), dtype=np.uint8)
        if face(i):
            l, t, r, b = PATCH
            fr[t:b, l:r] = (0, 0, 255)                         # BGR red
        w.write(fr)
    w.release()


def stub_detector(img):
    m = (img[..., 0] > 150) & (img[..., 1] < 100) & (img[..., 2] < 100)
    if m.sum() < 4:
        return []
    ys, xs = np.nonzero(m)
    return [(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)]


VIDEO_SPEC = {   # key -> face(i)
    'real/scA/r0.mp4': lambda i: False,                       # no face at all -> excluded
    'real/scA/r1.mp4': lambda i: True, 'real/scA/r2.mp4': lambda i: i % 3 != 0,   # some frames borrow a box
    'real/scA/r3.mp4': lambda i: True,
    'real/scB/r0.mp4': lambda i: True, 'real/scB/r1.mp4': lambda i: True, 'real/scB/r2.mp4': lambda i: i < 30,
    'fake/scA/genX/f0.mp4': lambda i: True, 'fake/scA/genX/f1.mp4': lambda i: True, 'fake/scA/genX/f2.mp4': lambda i: i > 20,
    'fake/scB/genY/f0.mp4': lambda i: True, 'fake/scB/genY/f1.mp4': lambda i: True, 'fake/scB/genY/f2.mp4': lambda i: True,
    'fake/scA/genY/f3.mp4': lambda i: True}


def make_world(tmp):
    root = tmp/'newResearch'
    (root/'work/BAKD_eval/eval/68cc3de2c292').mkdir(parents=True)
    vids = tmp/'src'
    for k, (key, face) in enumerate(VIDEO_SPEC.items()):
        p = vids/'DF26'/key; p.parent.mkdir(parents=True, exist_ok=True)
        write_video(p, face=face, seed=k)
    (vids/'DF26/frames/real/scA').mkdir(parents=True)
    Image.new('RGB', (8, 8)).save(vids/'DF26/frames/real/scA/r1_000.jpg')   # keyframes: ignored
    (vids/'DF26/README.md').write_text('card')
    (root/'heldout_new').mkdir()
    with tarfile.open(root/'heldout_new/DF26.tar', 'w') as t:
        t.add(vids/'DF26', arcname='DF26')
    runs = [('BAKD_eval', 'E0', MNV4, (123, 456)), ('BAKD_eval', 'KD', MNV4, (123, 456)), ('BAKD_eval', 'RES320', MNV4, (123, 456)),
            ('BAKD_addendum', 'EffB0', 'efficientnet_b0', (123, 456)), ('BAKD_addendum6', 'MNV3', 'mobilenetv3_large_100', (123, 456)),
            ('BAKD_addendum7', 'E0', MNV4, (101,)), ('BAKD_addendum7', 'KD', MNV4, (101,))]
    states = {}
    for folder, arm, arch, seeds in runs:
        for s in seeds:
            torch.manual_seed(len(arm) * 1000 + s)
            m = timm.create_model(arch, pretrained=False, num_classes=1)
            d = root/'work'/folder/'runs'/f'{arm}_s{s}_abc123'; d.mkdir(parents=True)
            torch.save(m.state_dict(), d/'best.pt'); (d/'completed.json').write_text('{}')
            states[f'{arm}#s{s}@best'] = (arch, m.state_dict())
    res = root/'work/BAKD_addendum/results_addendum'; res.mkdir(parents=True)
    json.dump(dict(auc_3ood={'E0#s123@best': 0.75, 'KD#s123@best': 0.78, 'EffB0#s123@best': 0.80}), open(res/'addendum_results.json', 'w'))
    return root, states


PLAN = [('E0', (123, 456), 'paper'), ('KD', (123, 456), 'paper'), ('RES320', (123, 456), 'paper'),
        ('EffB0', (123, 456), 'addendum'), ('MNV3', (123, 456), 'addendum6'),
        ('E0', (101,), 'addendum7'), ('KD', (101,), 'addendum7'), ('KDL-FA', (123,), 'addendum10')]


def globs(root, tmp, **kw):
    g = dict(ROOT=root, WORK=root/'work/BAKD_addendum11', LOCAL=tmp/'local', WITH_TEACHERS=False, DETECTOR=stub_detector,
             GEND_DATE='2025-05-01', MIN_FREE_GB=0, ALLOW_CPU_SCORING=True, BOOT_DRAWS=30, PLAN=PLAN,
             CFG_OVERRIDE=dict(crop_workers=1, shard_videos=5, batch=16, score_group=4),
             DF26_OVERRIDE=dict(bytes=(root/'heldout_new/DF26.tar').stat().st_size, expect=dict(real=7, fake=7, generators=2)))
    g.update(kw)
    return g


# ------------------------------------------------------------------ tests
def test_preflight_stops_on_wrong_counts():
    c = cells('MobileNetV4_addendum11.ipynb')
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t); root, _ = make_world(tmp)
        g = globs(root, tmp, DF26_OVERRIDE=dict(bytes=(root/'heldout_new/DF26.tar').stat().st_size))   # expects 271/2420/10
        exec(c['setup'], g); exec(c['models'], g)
        try:
            exec(c['preflight'], g)
        except SystemExit as e:
            assert 'paste this output' in str(e)
        else:
            raise AssertionError('pre-flight should stop on wrong counts')
        assert not (g['WORK']/'df26_lock.json').exists() and not (g['WORK']/'crops').exists()
    print('PASS test_preflight_stops_on_wrong_counts')


def test_full_pipeline():
    c = cells('MobileNetV4_addendum11.ipynb')
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t); root, states = make_world(tmp)
        g = globs(root, tmp)
        for name in ('setup', 'models'):
            exec(c[name], g)
        assert not g['A10_COMPLETE'] and not any(v[3] == 'addendum10' for v in g['RUNS'].values()), 'incomplete A10 must be dropped'
        assert len(g['RUNS']) == 12
        exec(c['preflight'], g)
        assert len(g['VIDEOS']) == 14 and all(v['key'].startswith(('real/', 'fake/')) for v in g['VIDEOS'])
        exec(c['crop'], g)
        W = g['WORK']
        lock = json.loads((W/'df26_lock.json').read_text())
        rec = json.loads((W/'df26_lock_receipt.json').read_text())
        assert rec['lock_sha'] == g['file_hash'](W/'df26_lock.json') and len(lock['shards']) == 3
        V = {v['key']: v for v in lock['videos']}
        assert lock['exclusions']['excluded'] == ['real/scA/r0.mp4']
        assert sorted(lock['exclusions']['unreliable']) == ['genX', 'genY']        # 1 of 7 and 1 of 11 > 5 %
        v = V['real/scA/r1.mp4']
        assert v['n_frames'] == 40 and v['fps'] == 25 and v['indices'] == list(range(13, 40)), v['indices']   # skip t < 0.5 s
        l, t_, r, b = v['boxes'][0]
        assert abs(l - PATCH[0]) <= 2 and abs(t_ - PATCH[1]) <= 2 and abs(r - PATCH[2]) <= 2 and abs(b - PATCH[3]) <= 2, v['boxes'][0]
        v2 = V['real/scA/r2.mp4']
        nd = [j for j, ok in enumerate(v2['detected']) if not ok]
        assert nd and all(v2['indices'][j] % 3 == 0 for j in nd)
        for j in nd:                                                   # borrowed from the nearest detected frame
            near = min((h for h, ok in enumerate(v2['detected']) if ok), key=lambda h: (abs(h - j), h))
            assert v2['boxes'][j] == v2['boxes'][near]
        v3 = V['fake/scA/genX/f2.mp4']
        assert not v3['detected'][0] and v3['boxes'][0] == v3['boxes'][v3['detected'].index(True)]
        # crop = 1.3 x box side, clipped, resized to 256 px PNG; the locked SHA is the stored PNG
        with zipfile.ZipFile(W/'crops'/f'{V["real/scA/r1.mp4"]["shard"]}.zip') as z:
            png = z.read('real/scA/r1.mp4/00.png')
        assert Image.open(io.BytesIO(png)).size == (256, 256)
        import hashlib
        assert hashlib.sha256(png).hexdigest() == v['crop_sha256'][0]
        x0, y0, x1, y1 = v['crop_boxes'][0]
        side = 1.3 * max(r - l, b - t_)
        assert abs((x1 - x0) - min(side, 64)) <= 2 and x0 >= 0 and y0 >= 0 and x1 <= 64 and y1 <= 48
        exec(c['audit'], g)
        A = json.loads((W/'df26_audit.json').read_text())
        assert set(A['generators']) == {'genX', 'genY'} and len(A['resolution_not_1280x720']) == 14
        assert A['lock_sha'] == rec['lock_sha']
        exec(c['score'], g)
        groups = sorted((W/'scores').glob('g*.csv.gz'))
        assert len(groups) == 3, groups                               # 12 students in groups of 4, no teachers
        fr = pd.concat([pd.read_csv(f) for f in groups], axis=1)
        rows = g['ROWS']
        assert len(rows) == 13 * 27 and list(fr.member.iloc[:, 0]) == [r_['member'] for r_ in rows]
        # independent check: crop PNG -> PIL bilinear to the model size -> ImageNet normalisation -> sigmoid
        for col, size in (('E0#s123@best', 224), ('RES320#s456@best', 320), ('EffB0#s123@best', 224), ('MNV3#s456@best', 224)):
            arch, state = states[col]
            m = timm.create_model(arch, pretrained=False, num_classes=1).eval(); m.load_state_dict(state)
            for i in (0, 50, len(rows) - 1):
                zf = W/'crops'/f'{rows[i]["shard"]}.zip'
                with zipfile.ZipFile(zf) as z:
                    im = Image.open(io.BytesIO(z.read(rows[i]['member']))).convert('RGB').resize((size, size), Image.BILINEAR)
                x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255
                x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                with torch.no_grad():
                    ref = float(torch.sigmoid(m(x)).flatten()[0])
                got = float(fr[col].iloc[i])
                assert abs(ref - got) < 2e-3, (col, i, ref, got)
        exec(c['stats'], g)
        R = json.loads((W/'results_addendum11/addendum11_results.json').read_text())
        assert R['videos'] == 13 and R['videos_per_class'] == {'0': 6, '1': 7}
        assert {'KD - E0', 'KD - E0 (8 seeds)', 'EffB0 - E0', 'RES320 - E0'} <= set(R['contrasts']) and 'MNV3-KD - MNV3' not in R['contrasts']
        assert R['contrasts']['KD - E0 (8 seeds)']['seeds'] == [123, 456, 101]
        VT = g['VT']
        for gen in ('genX', 'genY'):                                  # macro pieces against sklearn
            fk = VT[(VT.label == 1) & (VT.generator == gen)]
            rl = VT[(VT.label == 0) & VT.scenario.isin(set(fk.scenario))]
            d = pd.concat([fk, rl])
            assert abs(R['per_checkpoint']['KD#s123@best']['per_generator'][gen] - 100 * roc_auc_score(d.label, d['KD#s123@best'])) < 1e-9
        assert R['kd_reading']['KDL-FA - E0-S'] == 'not available' and R['provenance']['addendum10_complete'] is False
        assert (W/'results_addendum11/df26_lock.json').is_file()
        # resume: nothing is recomputed, lock unchanged
        before = (W/'df26_lock.json').read_bytes()
        for name in ('preflight', 'crop', 'audit', 'score'):
            exec(c[name], g)
        assert len(list((W/'scores').glob('g*.csv.gz'))) == 3 and (W/'df26_lock.json').read_bytes() == before
        # a changed shard (or lock) is refused
        sm = W/'crops/shard_000.json'; meta = json.loads(sm.read_text()); meta['sha256'] = '0' * 64; sm.write_text(json.dumps(meta))
        try:
            exec(c['crop'], g)
        except AssertionError as e:
            assert 'shards differ' in str(e)
        else:
            raise AssertionError('changed shard accepted')
        meta['sha256'] = lock['shards']['shard_000']; sm.write_text(json.dumps(meta))
        (W/'df26_lock.json').write_bytes(before + b' ')
        try:
            exec(c['crop'], g)
        except AssertionError as e:
            assert 'receipt' in str(e)
        else:
            raise AssertionError('changed lock accepted')
    print('PASS test_full_pipeline')


def test_dryrun_random_weights():
    c = cells('MobileNetV4_addendum11_dryrun.ipynb')
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t); root, states = make_world(tmp)
        g = globs(root, tmp, WORK=None, PLAN=[('E0', (123, 456), 'paper'), ('KD', (123, 456), 'paper')])
        for name in ('setup', 'models', 'preflight', 'crop', 'audit', 'score', 'stats'):
            exec(c[name], g)
        assert g['DRY_RUN'] and g['WORK'].name == 'BAKD_addendum11_dryrun'
        assert len(g['VIDEOS']) == 7 + 2 + 2                              # 12 reals max (7 exist), 2 per generator
        fr = pd.read_csv(next((g['WORK']/'scores').glob('g*.csv.gz')))
        state = states['E0#s123@best'][1]
        assert np.isfinite(fr.drop(columns='member').values).all()
        md = (g['WORK']/'results_addendum11/addendum11_tables.md').read_text(encoding='utf-8')
        assert md.startswith('**DRY RUN')
        p = g['load_student']('E0#s123@best')
        assert not torch.allclose(next(p.parameters()).detach().cpu(), next(iter(state.values())).float())
    print('PASS test_dryrun_random_weights')


def synth_vt(rng, n_real=40, gens=('a', 'b', 'c'), n_fake=15, arms=None):
    rows = []
    for k in range(n_real):
        rows.append(dict(video=f'r{k}', label=0, scenario='s1' if k % 2 else 's2', generator=''))
    for gi, gname in enumerate(gens):
        for k in range(n_fake):
            rows.append(dict(video=f'{gname}{k}', label=1, scenario='s1' if gi == 0 else ('s2' if gi == 1 else ['s1', 's2'][k % 2]), generator=gname))
    VT = pd.DataFrame(rows)
    y = VT.label.values
    for a, shift in (arms or {}).items():
        for s in S.SEEDS8:
            VT[S.col(a, s)] = rng.normal(size=len(VT)) + shift * y + 0.1 * rng.normal()
    return VT


def test_stats():
    rng = np.random.default_rng(1)
    VT = synth_vt(rng, arms={'E0': 0.2, 'KD': 1.5, 'BAKD': 0.2})
    sub = S.subsets(VT)
    assert set(sub) == {'a', 'b', 'c'} and len(sub['a'][1]) == 20 and len(sub['c'][1]) == 40
    # auc_rows against sklearn, also with repeated indices (bootstrap)
    Sm = VT[['E0#s123@best', 'KD#s123@best']].to_numpy().T
    f, r = sub['c']
    pos, neg = rng.choice(f, len(f)), rng.choice(r, len(r))
    yy = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    for k in range(2):
        ref = 100 * roc_auc_score(yy, np.r_[Sm[k, pos], Sm[k, neg]])
        assert abs(S.auc_rows(Sm, pos, neg)[k] - ref) < 1e-9
    R, md = S.analyse(VT, dict(unreliable=['b']), dev=None, draws=200)
    pc = R['per_checkpoint']['KD#s123@best']
    assert abs(pc['macro'] - np.mean(list(pc['per_generator'].values()))) < 1e-12
    assert abs(pc['pooled'] - 100 * roc_auc_score(VT.label, VT['KD#s123@best'])) < 1e-9
    assert abs(R['macro_clean']['KD#s123@best'] - np.mean([pc['per_generator']['a'], pc['per_generator']['c']])) < 1e-12
    kd = R['contrasts']['KD - E0 (8 seeds)']
    d = [R['per_checkpoint'][S.col('KD', s)]['macro'] - R['per_checkpoint'][S.col('E0', s)]['macro'] for s in S.SEEDS8]
    h = st.t.ppf(0.95, 7) * np.std(d, ddof=1) / np.sqrt(8)
    assert abs(kd['mean'] - np.mean(d)) < 1e-9 and abs(kd['ci90'][0] - (np.mean(d) - h)) < 1e-9
    assert kd['reading'] == 'beneficial' and R['kd_reading']['KD - E0 (8 seeds)'] == 'found'
    assert kd['video_bootstrap_ci90'][0] > 0 and kd['video_bootstrap_ci90'][0] < kd['mean'] < kd['video_bootstrap_ci90'][1]
    assert R['contrasts']['BAKD - E0']['reading'] in ('equivalent', 'inconclusive')
    assert R['kd_reading']['KDL-FA - E0-S'] == 'not available'
    # bootstrap is reproducible (seed 6211)
    a = S.boot_macro(VT, ['KD#s123@best'], ['E0#s123@best'], sub, 50); b = S.boot_macro(VT, ['KD#s123@best'], ['E0#s123@best'], sub, 50)
    assert a == b
    # chance check: teachers and E0 within 45-55 -> no statement
    VT2 = synth_vt(rng, arms={'E0': 0.0, 'KD': 1.5})
    VT2['GenD_teacher'] = rng.normal(size=len(VT2)); VT2['FA_teacher'] = rng.normal(size=len(VT2))
    R2, _ = S.analyse(VT2, draws=50)
    if R2['chance']['at_chance']:
        assert R2['kd_reading']['KD - E0 (8 seeds)'] == 'no statement (chance level)'
    assert R2['teachers']['GenD_teacher']['card'] == 55.6
    chk = all(45 <= v <= 55 for v in R2['chance']['values'].values())
    assert R2['chance']['at_chance'] == chk
    # rank agreement: identical orderings -> rho = 1
    dev, df = {}, {}
    for k, a in enumerate(S.COHORT):
        for s in S.SEEDS4:
            dev[S.col(a, s)] = 70 + k + 0.0001 * s; df[S.col(a, s)] = 50 + 2 * k
    for s in S.SEEDS4:
        dev[S.col('E0', s)] = 70; df[S.col('E0', s)] = 50
    ra = S.rank_agreement(dev, df, B=200)
    assert ra['n'] == 11 and abs(ra['rho'] - 1) < 1e-12 and ra['ci90'][0] > 0.9
    assert S.rank_agreement({k: v for k, v in dev.items() if k.startswith(('E0', 'KD#'))}, df) is None
    assert any('KD - E0' in l for l in md)
    print('PASS test_stats')


if __name__ == '__main__':
    test_stats()
    test_preflight_stops_on_wrong_counts()
    test_full_pipeline()
    test_dryrun_random_weights()
