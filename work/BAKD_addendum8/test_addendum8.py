"""CPU tests of addendum 8 (no Drive, no GPU).
  1. arms and plan: E0-W/KD-W = registered E0/KD plus averaging, KD-FFHQ = registered KD plus the FFHQ term; SWA epochs
     11-15 of 15; seeds 123/456/789/2026; training order E0-W, KD-W, KD-FFHQ
  2. the patches: read-only sources, outputs to work/BAKD_addendum8, checkpoints scored, FFHQ cell after the teacher,
     preflight covers the new components, the FF++ stream of KD-FFHQ is that of KD (own FFHQ generators)
  3. helpers: EMA (against a hand computation), SWA running average, BN recompute, ffhq_kd_loss, ffhq_batch
  4. the FFHQ image function: manifest SHA check, centre crop, 256 px output
  5. addendum8_stats.py on synthetic predictions against an independent computation
Run: python work/BAKD_addendum8/test_addendum8.py"""
import io, hashlib, json, re, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
nbk = json.loads((HERE/'MobileNetV4_addendum8.ipynb').read_text(encoding='utf-8'))
cell = lambda n, book=nbk: ''.join(next(c for c in book['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
ARMS8 = ['E0-W', 'KD-W', 'KD-FFHQ']
SEEDS = (123, 456, 789, 2026)
setup = cell('setup')
g = {}
i, j = setup.index('CFG = dict('), setup.index('TCFG = dict(')
exec('DRY_RUN = False\nSMOKE = False\nARMS_TO_RUN = None\n' + setup[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), g)
CFG, ARMS = g['CFG'], g['ARMS']


def test_plan():
    assert g['AVG_CFG']['swa_epochs'] == (11, 12, 13, 14, 15) and g['AVG_CFG']['ema_decay'] == 0.999
    strip = lambda d: {k: v for k, v in d.items() if k not in ('avg', 'ffhq')}
    assert strip(ARMS['E0-W']) == ARMS['E0'] and strip(ARMS['KD-W']) == ARMS['KD'] and strip(ARMS['KD-FFHQ']) == ARMS['KD']
    assert ARMS['E0-W']['avg'] == g['AVG_CFG'] and ARMS['KD-FFHQ']['ffhq'] == g['FFHQ_CFG'] and 'avg' not in ARMS['KD-FFHQ']
    fc = g['FFHQ_CFG']
    assert fc['n_zips'] * fc['per_zip'] == 20000 and fc['batch'] == 32 and fc['manifest_sha'].startswith('23d31b54')
    assert g['CKPT_LIST']('KD-W', 123) == ('best', 'final', 'ema', 'emabest', 'swa') and g['CKPT_LIST']('KD-FFHQ', 1) == ('best', 'final')
    assert g['HO_CKPTS']('E0-W') == ('best', 'ema', 'swa') and g['HO_CKPTS']('KD-FFHQ') == ('best',)
    plan = {}
    a, b = setup.index('ADD_ARMS = ['), setup.index('ARMS_TO_RUN =')
    exec('DRY_RUN = False\n' + setup[a:b], plan)
    assert plan['RUN_PLAN'] == {s: ARMS8 for s in SEEDS}
    assert [r[1] for r in plan['RUNS']] == ['E0-W'] * 4 + ['KD-W'] * 4 + ['KD-FFHQ'] * 4
    dry = {}
    exec('DRY_RUN = True\n' + setup[a:b], dry)
    assert dry['RUN_PLAN'] == {123: ['E0', 'KD', *ARMS8], 456: ['E0', 'KD', *ARMS8]}
    d2 = {}
    exec('DRY_RUN = True\nSMOKE = True\nARMS_TO_RUN = None\n' + setup[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), d2)
    assert d2['AVG_CFG']['swa_epochs'] == (2,) and d2['FFHQ_CFG']['n_zips'] * d2['FFHQ_CFG']['per_zip'] == 256
    print('PASS test_plan')


def test_patches():
    s = setup
    assert "WORK = ROOT / ('work/BAKD_addendum8_dryrun' if DRY_RUN else 'work/BAKD_addendum8')" in s and "ADD_WORK = ROOT / 'work/BAKD_addendum'" in s
    assert "src = ADD_WORK/'eval'/FROZEN_CODE_SIG" in cell('seed_eval')
    ho = cell('heldout_add')
    assert "base = pd.read_csv(ADD_WORK/'heldout'" in ho and 'HO_CKPTS(arm)' in ho and "f'{which}.pt'" in ho
    assert "CKPT_LIST(arm, seed) if arm in ADD_ARMS" in cell('eval')
    st = cell('stats_add')
    assert 'ADDENDUM8_STATS' in st and 'ADDENDUM 8 COMPLETE' in st and 'COST' not in st and "crop_fraction=FFHQ['crop']" in st
    pf = cell('preflight')
    assert 'FFHQ pack missing' in pf and 'transfer term inactive' in pf and 'EMA/SWA Deploy round trip' in pf
    assert 'lacks E0/KD columns' in pf
    stu = cell('student')
    for k in ('ema.update(model.net, step)', "swa = swa_add(swa, model.net)", "out/'emabest.pt'", "out/'ema.pt'", "out/'swa.pt'",
              "ema.load(st['ema'])", 'ema=ema.export(), swa=swa, best_ema=best_ema', 'gen_f = torch.Generator',
              'model(torch.cat([x, xf]))', "jpeg_cpu(FFHQ['x'][fi], f_rng), True, gen_f, res)"):
        assert k in stu, k
    # the FF++ batch still uses the run's own rng and gen, exactly as in KD
    assert "x = gpu_view((degrade_cpu if cfg.get('deg') else jpeg_cpu)(TRAIN['x'][idx], rng), True, gen, res)" in stu
    ids = [c['id'] for c in nbk['cells']]
    assert ids.index(next(x for x in ids if x.endswith('-ffhq'))) > ids.index(next(x for x in ids if x.endswith('-teacher')))
    assert not any(x.endswith('-cost') for x in ids)
    assert "EXPERIMENT = 'BAKD-addendum8'" in cell('mlflow')
    dry = json.loads((HERE/'MobileNetV4_addendum8_dryrun.ipynb').read_text(encoding='utf-8'))
    assert "MODE = 'addendum8_dryrun'" in cell('setup', dry) and "MODE = 'addendum8'" in s
    a1 = json.loads((HERE.parent/'BAKD_addendum/MobileNetV4_addendum.ipynb').read_text(encoding='utf-8'))
    assert cell('core') == cell('core', a1) and cell('data') == cell('data', a1)
    print('PASS test_patches')


def helpers_ns():
    student, core = cell('student'), cell('core')
    ns = dict(torch=torch, nn=nn, F=F, np=np, timm=timm, Path=Path, LOCAL=Path(tempfile.mkdtemp()), hf_hub_download=None,
              MODEL_NAME='mobilenetv4_conv_small.e2400_r224_in1k', EFFB0=g['EFFB0'], file_hash=None, DEVICE='cpu',
              AMP_DTYPE=torch.bfloat16, CFG=dict(CFG, batch=8), AVG_CFG=dict(g['AVG_CFG'], bn_frames=16, bn_size=64),
              FFHQ_CFG=g['FFHQ_CFG'])
    mn = timm.create_model(ns['MODEL_NAME'], pretrained=False, num_classes=1000)
    ns['INIT'] = dict(model=mn.state_dict(), preprocess=dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                      model_name=ns['MODEL_NAME'])
    exec(core, ns)
    a, b = student.index('_ARCH_STATE = {}'), student.index('INFER_PARAMS')
    exec(student[a:b], ns)
    h0, h1 = student.index('# ---- addendum 8'), student.index('def train_arm')
    exec(student[h0:h1], ns)
    return ns


def test_helpers():
    ns = helpers_ns()
    torch.manual_seed(0)
    m = ns['Student'](123)
    ema = ns['EmaState'](m.net, 0.999)
    w0 = {k: v.clone() for k, v in m.net.state_dict().items()}
    with torch.no_grad():
        for p in m.net.parameters():
            p.add_(1.0)
    ema.update(m.net, 5)
    d = min(0.999, 6 / 15)
    k = next(k for k, v in w0.items() if v.is_floating_point() and 'weight' in k)
    assert torch.allclose(ema.state[k], d * w0[k] + (1 - d) * m.net.state_dict()[k], atol=1e-6)
    ex = ema.export(); e2 = ns['EmaState'](m.net, 0.999); e2.load(ex)
    assert all(torch.equal(e2.state[q], ex[q]) for q in ex)
    # SWA: equal average of three states
    swa = dict(n=0, state=None); snaps = []
    for t in range(3):
        with torch.no_grad():
            for p in m.net.parameters():
                p.mul_(0.5).add_(t)
        snaps.append({q: v.detach().float().clone() for q, v in m.net.state_dict().items()})
        swa = ns['swa_add'](swa, m.net)
    assert swa['n'] == 3 and torch.allclose(swa['state'][k], sum(s[k] for s in snaps) / 3, atol=1e-5)
    # BN recompute: running stats change, Deploy accepts the state
    ns['TRAIN'] = dict(x=np.random.default_rng(0).integers(0, 255, (40, 3, 64, 64), dtype=np.uint8))
    ns['epoch_indices'] = lambda arm, e: np.arange(40)
    ns['gpu_view'] = lambda x, train, gen=None, size=224: torch.as_tensor(x).float().div(255)
    bn_key = next(q for q in swa['state'] if q.endswith('running_mean'))
    out = ns['swa_bn'](swa['state'], 'E0-W', 123)
    assert not torch.allclose(out[bn_key], swa['state'][bn_key]) and ns['Deploy'](out) is not None
    # FFHQ term: ungated KL + (1 - cos), against a hand computation
    cfg = dict(ARMS['KD-FFHQ'], **CFG['loss'])
    s, t = torch.randn(6), torch.randn(6) * 3
    ps, tf = torch.randn(6, 1024), F.normalize(torch.randn(6, 1024), dim=1)
    l, kd, feat = ns['ffhq_kd_loss'](s, ps, t, tf, cfg)
    T = cfg['T']; pt = torch.sigmoid(t / T)
    kl = pt * (F.logsigmoid(t / T) - F.logsigmoid(s / T)) + (1 - pt) * (F.logsigmoid(-t / T) - F.logsigmoid(-s / T))
    want = cfg['alpha'] * (T ** 2 * kl).mean() + cfg['beta'] * (1 - F.cosine_similarity(ps, tf, dim=1)).mean()
    assert torch.allclose(l, want, atol=1e-6) and float(kd) > 0 and float(feat) > 0
    perm = np.random.default_rng(0).permutation(70)
    b0, b2 = ns['ffhq_batch'](perm, 0), ns['ffhq_batch'](perm, 2)
    assert len(b0) == 32 and len(b2) == 32 and set(b2) == set(perm[np.arange(64, 96) % 70]) and (np.diff(b0) > 0).all()
    print('PASS test_helpers')


def test_ffhq_image():
    code = cell('ffhq')
    src = re.search(r'    def _ffhq_img\(b, name\):\n(?:        .*\n)+', code).group(0)
    src = '\n'.join(l[4:] for l in src.splitlines())
    img = np.zeros((100, 100, 3), np.uint8); img[40:60, 40:60] = 255       # white centre square
    buf = io.BytesIO(); Image.fromarray(img).save(buf, format='PNG'); b = buf.getvalue()
    ns = dict(hashlib=hashlib, Image=Image, io=io, np=np, CROP_F=0.6, _S=32,
              FMAN=dict(images={'a.png': dict(sha256=hashlib.sha256(b).hexdigest())}))
    exec(src, ns)
    out = ns['_ffhq_img'](b, 'a.png')
    assert out.shape == (3, 32, 32) and out[:, 16, 16].min() == 255 and out[:, 0, 0].max() == 0
    # crop fraction 0.6 of 100 px = 60 px around the centre -> the 20 px square covers about a third of the side
    assert 8 <= (out[0, 16] > 128).sum() <= 13
    try:
        ns['_ffhq_img'](b + b'x', 'a.png'); raise AssertionError('SHA mismatch not caught')
    except IOError:
        pass
    print('PASS test_ffhq_image')


def test_stats():
    sys.path.insert(0, str(HERE))
    import addendum8_stats as st
    rng = np.random.default_rng(1)
    eff = {('E0', 'best'): 0.0, ('KD', 'best'): 0.6}
    for a in ('E0-W', 'KD-W'):
        for c in st.CKPTS:
            eff[(a, c)] = (0.6 if a == 'KD-W' else 0.0) + (0.2 if c in ('ema', 'swa') else 0.0)
    eff[('KD-FFHQ', 'best')] = 0.7; eff[('KD-FFHQ', 'final')] = 0.65
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); pred, ho, out = t/'pred', t/'ho', t/'out'
        for d in (pred, ho):
            d.mkdir()
        for ds in st.SETS + st.HELDOUT:
            nv = 40
            rows = pd.DataFrame(dict(member=[f'{ds}/{v}/{k}.png' for v in range(nv) for k in range(3)],
                                     video=[f'{ds}/{v}' for v in range(nv) for _ in range(3)],
                                     label=np.repeat(np.repeat([0, 1], nv // 2), 3)))
            if ds == 'DF40':
                rows['method'] = np.where(rows.label == 1, np.where(np.arange(len(rows)) % 2, 'a', 'b'), None)
            for (a, c), e in eff.items():
                for s in SEEDS:
                    rows[f'{a}#s{s}@{c}'] = 1 / (1 + np.exp(-(rng.normal(size=len(rows)) + e * rows.label)))
            rows['LS#s123@best'] = 0.5
            rows.to_csv((ho if ds in st.HELDOUT else pred)/f'{ds}.csv.gz', index=False)
        st.main(['--pred-dir', str(pred), '--heldout-dir', str(ho), '--out', str(out)])
        R = json.loads((out/'addendum8_results.json').read_text(encoding='utf-8'))

        def v(col, sets):
            vals = []
            for ds in sets:
                f = pd.read_csv(pred/f'{ds}.csv.gz')
                w = f.groupby(['video', 'label'], as_index=False)[col].mean()
                vals.append(100 * roc_auc_score(w.label, w[col]))
            return np.mean(vals)
        p = R['primary']['KD-W - E0-W @swa']
        assert p['seeds'] == list(SEEDS) and abs(p['per_seed'][1] - (v('KD-W#s456@swa', st.OOD) - v('E0-W#s456@swa', st.OOD))) < 1e-9
        w = R['within_arm_3ood']['E0-W swa - best']
        assert abs(w['per_seed'][0] - (v('E0-W#s123@swa', st.OOD) - v('E0-W#s123@best', st.OOD))) < 1e-9
        f = R['ffhq_2ood_no_cdf']['KD-FFHQ - KD @best']
        assert abs(f['per_seed'][3] - (v('KD-FFHQ#s2026@best', st.NOCDF) - v('KD#s2026@best', st.NOCDF))) < 1e-9
        sd = R['seed_sd_3ood']['KD-W@ema']
        assert abs(sd - np.std([v(f'KD-W#s{s}@ema', st.OOD) for s in SEEDS], ddof=1)) < 1e-9
        assert set(R['primary_readings']) == {'KD-W - E0-W @swa', 'KD-W - E0-W @ema', 'KD-FFHQ - KD-W @best'}
        assert not any(k.startswith('LS') for k in R['mean_3ood_auroc'])
        assert set(R['heldout']) == set(st.HELDOUT) and R['heldout']['DF40']['KD-W - E0-W @swa']['seeds'] == list(SEEDS)
        assert 'KD-FFHQ - E0 @best' in R['heldout']['WildDF'] and (out/'addendum8_tables.md').is_file()
        assert st.summarise([2.0, 2.1, 1.9, 2.0], SEEDS)['reading'] == 'beneficial'
        assert st.summarise([0.1, -0.1, 0.2, 0.0], SEEDS)['reading'] == 'equivalent'
        assert st.summarise([3.0, -1.0, 2.0, 0.0], SEEDS)['reading'] == 'inconclusive'
    print('PASS test_stats')


if __name__ == '__main__':
    test_plan()
    test_patches()
    test_ffhq_image()
    test_stats()
    test_helpers()
