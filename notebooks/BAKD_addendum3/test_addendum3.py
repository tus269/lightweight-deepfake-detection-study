"""CPU tests of the addendum-3 notebooks (no Drive, no GPU, no downloads).
  latency notebook: ONNX export, ORT/torch agreement, measurement loop, report, in QUICK mode
  fresh notebook  : pre-flight, frame-list lock (and its re-check), scoring against an independent computation,
                    resume, statistics
Run: python work/BAKD_addendum3/test_addendum3.py"""
import io, json, os, sys, tempfile, zipfile
from pathlib import Path
import numpy as np, pandas as pd, torch, timm
from PIL import Image

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent


def cells(nbfile):
    nb = json.loads((HERE/nbfile).read_text(encoding='utf-8'))
    out = {}
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            src = ''.join(c['source'])
            out[c['id'].split('-', 3)[-1]] = '\n'.join(l for l in src.splitlines() if not l.lstrip().startswith('%'))
    return out


def test_latency():
    c = cells('MobileNetV4_latency.ipynb')
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as t:
        os.chdir(t); os.environ['LATENCY_QUICK'] = '1'
        try:
            g = {'__name__': 'nb'}
            for name in ('setup', 'build', 'measure', 'report'):
                exec(c[name], g)
            files = sorted(Path('BAKD_latency').glob('latency_results_*.json'))
            assert files, 'no result file'
            r = json.loads(files[-1].read_text(encoding='utf-8'))
            assert set(r['ratio_effb0_over_mnv4_224']) >= {'torch-cpu', 'onnxruntime-cpu'}
            for k, v in r['results'].items():
                assert v['median_ms'] > 0 and len(v['round_medians_ms']) == 2, k
            ratio = r['ratio_effb0_over_mnv4_224']['onnxruntime-cpu']['median']
            assert 0.5 < ratio < 20, ratio
            assert abs(r['params_M']['EfficientNet-b0 @224'] - 4.009) < 0.01 and abs(r['params_M']['MobileNetV4-Conv-Small @224'] - 2.494) < 0.01
            print('  ratio EffB0/MNV4 (ORT, quick mode):', round(ratio, 2))
        finally:
            os.chdir(old); os.environ.pop('LATENCY_QUICK', None)
    print('PASS test_latency')


def png(rng, size=256):
    buf = io.BytesIO(); Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(buf, format='PNG'); return buf.getvalue()


def make_world(tmp):
    rng = np.random.default_rng(0)
    root = tmp/'newResearch'
    (root/'rgb').mkdir(parents=True)
    with zipfile.ZipFile(root/'rgb'/'UADFV.zip', 'w') as z:
        for lab, tag in ((0, 'real'), (1, 'fake')):
            for v in range(3):
                for k in range(12):
                    z.writestr(f'UADFV/{tag}/frames/{v:04d}/{k:03d}.png', png(rng))
                z.writestr(f'UADFV/{tag}/masks/{v:04d}/000.png', png(rng))       # must be ignored
                z.writestr(f'UADFV/{tag}/landmarks/{v:04d}/000.npy', b'xx')       # must be ignored
    runs = {('paper', 'E0'): 'mobilenetv4_conv_small.e2400_r224_in1k', ('paper', 'KD'): 'mobilenetv4_conv_small.e2400_r224_in1k',
            ('paper', 'RES320'): 'mobilenetv4_conv_small.e2400_r224_in1k',
            ('addendum', 'LS'): 'mobilenetv4_conv_small.e2400_r224_in1k', ('addendum', 'EffB0'): 'efficientnet_b0'}
    states = {}
    for (where, arm), arch in runs.items():
        for s in (123, 456):
            torch.manual_seed(hash((arm, s)) % 10000)
            m = timm.create_model(arch, pretrained=False, num_classes=1)
            d = (root/'work'/('BAKD_eval' if where == 'paper' else 'BAKD_addendum')/'runs'/f'{arm}_s{s}_abc123')
            d.mkdir(parents=True)
            torch.save(m.state_dict(), d/'best.pt'); (d/'completed.json').write_text('{}')
            states[(arm, s)] = (arch, m.state_dict())
    return root, states


def test_fresh():
    c = cells('MobileNetV4_fresh_uadfv.ipynb')
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t); root, states = make_world(tmp)
        plan = [('E0', (123, 456), 'paper'), ('KD', (123, 456), 'paper'), ('RES320', (123, 456), 'paper'),
                ('LS', (123, 456), 'addendum'), ('EffB0', (123, 456), 'addendum')]
        g = dict(ROOT=root, WORK=root/'work'/'BAKD_fresh', LOCAL=tmp/'local', WITH_TEACHER=False, BOOT_DRAWS=40, PLAN=plan,
                 FRESH=dict(name='UADFV', archive='rgb/UADFV.zip', frames=8, expect_videos={0: 3, 1: 3}))
        for name in ('setup', 'models', 'preflight'):
            exec(c[name], g)
        lock = json.loads((g['WORK']/'fresh_lock.json').read_text())
        assert lock['videos'] == 6 and lock['frames'] == 48 and lock['videos_per_class'] == {'0': 3, '1': 3}, lock
        assert all('/masks/' not in r['member'] and '/landmarks/' not in r['member'] for r in g['ROWS'])
        assert sorted({r['label'] for r in g['ROWS']}) == [0, 1]
        exec(c['score'], g)
        csv = pd.read_csv(g['WORK']/'UADFV.csv.gz')
        assert len(csv) == 48 and {'E0#s123@best', 'KD#s456@best', 'RES320#s123@best', 'LS#s456@best', 'EffB0#s123@best'} <= set(csv.columns)
        # independent check of preprocessing and row order: one frame, one model per input size / backbone
        rows = g['ROWS']
        with zipfile.ZipFile(root/'rgb'/'UADFV.zip') as z:
            for col, (arm, s), size in (('E0#s123@best', ('E0', 123), 224), ('RES320#s456@best', ('RES320', 456), 320),
                                        ('EffB0#s123@best', ('EffB0', 123), 224)):
                for i in (0, 17, 47):
                    im = Image.open(io.BytesIO(z.read(rows[i]['member']))).convert('RGB').resize((size, size), Image.BILINEAR)
                    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255
                    x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                    arch, state = states[(arm, s)]
                    m = timm.create_model(arch, pretrained=False, num_classes=1).eval(); m.load_state_dict(state)
                    with torch.no_grad():
                        ref = float(torch.sigmoid(m(x)).flatten()[0])
                    assert abs(ref - csv[col].iloc[i]) < 2e-3, (col, i, ref, csv[col].iloc[i])
        # resume and lock re-check
        exec(c['preflight'], g); exec(c['score'], g)
        assert len(pd.read_csv(g['WORK']/'UADFV.csv.gz').columns) == len(csv.columns)
        exec(c['stats'], g)
        R = json.loads((g['WORK']/'fresh_results.json').read_text())
        assert 'KD - E0' in R['contrasts'] and 'EffB0 - E0' in R['contrasts'] and 'KD - LS' in R['contrasts']
        v = g['VT']
        exp = 100 * (g['auc'](v.label, v['KD#s123@best']) - g['auc'](v.label, v['E0#s123@best']))
        assert abs(R['contrasts']['KD - E0']['per_seed'][0] - exp) < 1e-9
        assert len(R['contrasts']['KD - E0']['video_bootstrap_ci90']) == 2 and R['videos'] == 6
        assert (g['WORK']/'fresh_tables.md').is_file()
        # a changed archive must be refused by the lock
        (root/'rgb'/'UADFV.zip').write_bytes((root/'rgb'/'UADFV.zip').read_bytes() + b'0')
        try:
            exec(c['preflight'], g)
        except (AssertionError, zipfile.BadZipFile):
            pass
        else:
            raise AssertionError('changed archive was accepted')
    print('PASS test_fresh')


def test_preflight_stops_on_wrong_counts():
    c = cells('MobileNetV4_fresh_uadfv.ipynb')
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t); root, _ = make_world(tmp)
        g = dict(ROOT=root, WORK=root/'work'/'BAKD_fresh', LOCAL=tmp/'local', WITH_TEACHER=False,
                 PLAN=[('E0', (123, 456), 'paper')], FRESH=dict(name='UADFV', archive='rgb/UADFV.zip', frames=8, expect_videos={0: 49, 1: 49}))
        exec(c['setup'], g); exec(c['models'], g)
        try:
            exec(c['preflight'], g)
        except SystemExit as e:
            assert 'paste this output' in str(e)
        else:
            raise AssertionError('pre-flight should stop on wrong video counts')
        assert not (g['WORK']/'fresh_lock.json').exists(), 'lock must not be written when pre-flight fails'
    print('PASS test_preflight_stops_on_wrong_counts')


if __name__ == '__main__':
    test_preflight_stops_on_wrong_counts()
    test_fresh()
    test_latency()
