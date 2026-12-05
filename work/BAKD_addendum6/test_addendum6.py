"""CPU tests of addendum 6 (no Drive, no GPU).
  1. the arm table and run plan: MNV3 = E0 recipe on mobilenetv3_large_100, MNV3-KD = registered KD recipe on it;
     only the two new arms are trained, on the four confirmatory seeds
  2. the patched student cell: the pinned MobileNetV3-Large weights download and match their SHA-256 (22 MB, once),
     both arms take optimisation steps with the exact loss config, Deploy round-trips, 4.20M inference parameters;
     EfficientNet-B0 still loads through the same pin table
  3. the patches: read-only sources, outputs to work/BAKD_addendum6, final epoch scored, cost cell times three backbones
  4. addendum6_stats.py on synthetic predictions against an independent computation
Run: python work/BAKD_addendum6/test_addendum6.py"""
import hashlib, json, math, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
nbk = json.loads((HERE/'MobileNetV4_addendum6.ipynb').read_text(encoding='utf-8'))
cell = lambda n: ''.join(next(c for c in nbk['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
NEW = ['MNV3', 'MNV3-KD']
ARCH = 'mobilenetv3_large_100'
setup = cell('setup')
g = {}
i, j = setup.index('CFG = dict('), setup.index('TCFG = dict(')
exec('DRY_RUN = False\nSMOKE = False\nARMS_TO_RUN = None\n' + setup[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), g)
CFG, ARMS = g['CFG'], g['ARMS']


def test_arms_and_plan():
    assert ARMS['MNV3'] == dict(sbi=False, kd=False, gate='none', model=ARCH), ARMS['MNV3']
    assert ARMS['MNV3-KD'] == dict(sbi=False, kd=True, gate='c', model=ARCH), ARMS['MNV3-KD']
    # same recipe as the EfficientNet-B0 pair apart from the backbone
    assert {k: v for k, v in ARMS['EffB0'].items() if k != 'model'} == {k: v for k, v in ARMS['MNV3'].items() if k != 'model'}
    assert {k: v for k, v in ARMS['EffB0-KD'].items() if k != 'model'} == {k: v for k, v in ARMS['MNV3-KD'].items() if k != 'model'}
    plan = {}
    exec(setup[setup.index('ADD_ARMS = ['):setup.index('assert sorted(SESSION_SEEDS)')].replace('if DRY_RUN:', 'if False:'), plan)
    assert plan['RUN_PLAN'] == {s: NEW for s in (123, 456, 789, 2026)}, plan['RUN_PLAN']
    print('PASS test_arms_and_plan')


def test_student_mnv3():
    student, core = cell('student'), cell('core')
    ns = dict(torch=torch, nn=nn, np=np, timm=timm, Path=Path, hf_hub_download=hf_hub_download, LOCAL=Path(tempfile.mkdtemp()),
              MODEL_NAME='mobilenetv4_conv_small.e2400_r224_in1k', EFFB0=g['EFFB0'], MNV3=g['MNV3'],
              file_hash=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
    mn = timm.create_model(ns['MODEL_NAME'], pretrained=False, num_classes=1000)
    ns['INIT'] = dict(model=mn.state_dict(), preprocess=dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                      model_name=ns['MODEL_NAME'])
    a, b = student.index('_ARCH_STATE = {}'), student.index('INFER_PARAMS')
    exec(student[a:b], ns)
    exec(core, ns)
    # the pinned file is the ImageNet-1k checkpoint: its backbone weights are loaded unchanged
    sd = ns['arch_state'](ARCH)
    m0 = ns['Student'](123, ARCH)
    assert all(torch.equal(m0.net.state_dict()[k], v) for k, v in sd.items())
    assert float(m0.net.get_classifier().weight.abs().sum()) == 0
    torch.manual_seed(0)
    x = torch.randn(8, 3, 224, 224); y = torch.tensor([0., 1.] * 4); kind = torch.tensor([0, 1] * 4)
    tl = torch.randn(8) * 3; tf = nn.functional.normalize(torch.randn(8, 1024), dim=1)
    for arm in NEW:
        cfg = dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})
        m = ns['Student'](123, ARCH); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for _ in range(2):
            s, p = m(x)
            loss, parts = ns['bakd_loss'](s, p, y, tl, tf, kind, cfg)
            assert torch.isfinite(loss), arm
            opt.zero_grad(); loss.backward(); opt.step()
        if arm == 'MNV3':
            assert float(parts['kd']) == 0 and float(parts['feat']) == 0
        else:
            assert float(parts['kd']) > 0 and float(parts['feat']) > 0
        m.eval(); d = ns['Deploy'](m.net.state_dict(), ARCH).eval()
        with torch.no_grad():
            assert torch.allclose(d(x[:2]), m(x[:2])[0], atol=1e-5), arm
        n = sum(q.numel() for q in d.parameters()) / 1e6
        assert math.isclose(n, 4.203, abs_tol=0.01), n
        print(f'  {arm:8s} params {n:.3f}M loss {float(loss):.3f}')
    assert ns['Student'](0, 'efficientnet_b0').net.head_hidden_size == 1280
    print('PASS test_student_mnv3 (MobileNetV3-Large weights SHA-256 verified)')


def test_patches():
    s = setup
    assert "WORK = ROOT / ('work/BAKD_addendum6_dryrun' if DRY_RUN else 'work/BAKD_addendum6')" in s
    assert "ADD_WORK = ROOT / 'work/BAKD_addendum'" in s
    assert "src = ADD_WORK/'eval'/FROZEN_CODE_SIG" in cell('seed_eval')
    assert "base = pd.read_csv(ADD_WORK/'heldout'" in cell('heldout_add')
    assert "or arm in ADD_ARMS else ('best',)" in cell('eval')
    assert "ADDENDUM6_STATS" in cell('stats_add') and "--final-dir" in cell('stats_add') and 'ADDENDUM 6 COMPLETE' in cell('stats_add')
    assert "lacks E0/KD/EffB0/EffB0-KD columns" in cell('preflight') and 'addendum-4 final-epoch files missing' in cell('preflight')
    assert f"('MNV3', {ARCH!r})" in cell('cost') and "('EffB0', 'efficientnet_b0')" in cell('cost')
    assert "EXPERIMENT = 'BAKD-addendum6'" in cell('mlflow')
    dry = json.loads((HERE/'MobileNetV4_addendum6_dryrun.ipynb').read_text(encoding='utf-8'))
    dsetup = ''.join(next(c for c in dry['cells'] if c['id'].endswith('-setup') and c['cell_type'] == 'code')['source'])
    assert "MODE = 'addendum6_dryrun'" in dsetup and "MODE = 'addendum6'" in s
    print('PASS test_patches')


def test_stats():
    sys.path.insert(0, str(HERE))
    import addendum6_stats as st
    rng = np.random.default_rng(1)
    seeds = (123, 456, 789, 2026)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); pred, fin, ho, out = t/'pred', t/'fin', t/'ho', t/'out'
        for d in (pred, fin, ho):
            d.mkdir()
        arms = {'E0': 0.0, 'KD': 0.6, 'EffB0': 0.6, 'EffB0-KD': 0.65, 'MNV3': 0.5, 'MNV3-KD': 0.8}
        for ds in st.SETS + st.HELDOUT:
            nv = 40
            lab = np.repeat([0, 1], nv // 2)
            rows = pd.DataFrame(dict(member=[f'{ds}/{v}/{k}.png' for v in range(nv) for k in range(3)],
                                     video=[f'{ds}/{v}' for v in range(nv) for _ in range(3)], label=np.repeat(lab, 3)))
            if ds == 'DF40':
                rows['method'] = np.where(rows.label == 1, np.where(np.arange(len(rows)) % 2, 'a', 'b'), None)
            for a, eff in arms.items():
                for s in seeds:
                    rows[f'{a}#s{s}@best'] = 1 / (1 + np.exp(-(rng.normal(size=len(rows)) + eff * rows.label)))
            if ds in st.OOD:
                f = pd.DataFrame({c: rows[c] for c in ('member', 'video', 'label')})
                for a in arms:
                    if a not in NEW:
                        for s in seeds:
                            f[f'{a}#s{s}@final'] = rng.random(len(rows))
                f.to_csv(fin/f'{ds}_final.csv.gz', index=False)
                for a in NEW:
                    for s in seeds:
                        rows[f'{a}#s{s}@final'] = rng.random(len(rows))
            rows.to_csv((ho if ds in st.HELDOUT else pred)/f'{ds}.csv.gz', index=False)
        st.main(['--pred-dir', str(pred), '--heldout-dir', str(ho), '--final-dir', str(fin), '--out', str(out)])
        R = json.loads((out/'addendum6_results.json').read_text(encoding='utf-8'))

        def v3(a, s, ck='best'):
            vals = []
            for ds in st.OOD:
                f = pd.read_csv(pred/f'{ds}.csv.gz') if ck == 'best' else pd.concat(
                    [pd.read_csv(fin/f'{ds}_final.csv.gz'), pd.read_csv(pred/f'{ds}.csv.gz').filter(like='@final')], axis=1)
                v = f.groupby(['video', 'label'], as_index=False)[f'{a}#s{s}@{ck}'].mean()
                vals.append(100 * roc_auc_score(v.label, v[f'{a}#s{s}@{ck}']))
            return np.mean(vals)
        p = R['contrasts_3ood']['MNV3-KD - MNV3']
        assert p['seeds'] == list(seeds) and abs(p['per_seed'][0] - (v3('MNV3-KD', 123) - v3('MNV3', 123))) < 1e-9
        it = R['kd_gain_difference_3ood']
        want = (v3('MNV3-KD', 456) - v3('MNV3', 456)) - (v3('KD', 456) - v3('E0', 456))
        assert abs(it['per_seed'][1] - want) < 1e-9
        f = R['final_epoch_3ood']['MNV3 - E0']
        assert abs(f['per_seed'][2] - (v3('MNV3', 789, 'final') - v3('E0', 789, 'final'))) < 1e-9
        assert R['primary_reading'] in ('beneficial', 'equivalent', 'harmful', 'inconclusive')
        assert set(R['heldout']) == set(st.HELDOUT) and R['heldout']['DF40']['MNV3-KD - MNV3']['seeds'] == list(seeds)
        assert 'CelebDFv2' in R['calibration']['ECE']['MNV3-KD - MNV3'] and (out/'addendum6_tables.md').is_file()
        # the ±1.5 rule
        r = st.summarise([2.0, 2.1, 1.9, 2.0], seeds); assert r['reading'] == 'beneficial'
        r = st.summarise([0.1, -0.1, 0.2, 0.0], seeds); assert r['reading'] == 'equivalent'
        r = st.summarise([-2.0, -2.1, -1.9, -2.0], seeds); assert r['reading'] == 'harmful'
        r = st.summarise([3.0, -1.0, 2.0, 0.0], seeds); assert r['reading'] == 'inconclusive'
    print('PASS test_stats')


if __name__ == '__main__':
    test_arms_and_plan()
    test_patches()
    test_stats()
    test_student_mnv3()
