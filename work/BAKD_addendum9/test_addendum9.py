"""CPU tests of addendum 9 (no Drive, no GPU).
  1. the arm table and run plan: SRM = E0 recipe on the SRM network, SRM-KD = registered KD recipe on it; only the two
     new arms are trained, on the four confirmatory seeds
  2. the SRM network: starts exactly as MobileNetV4 of the same seed (same head and projector, same output), loads the
     MobileNetV4 weights into the RGB path, 864 extra parameters, the filters are the three SRM kernels, the stream
     learns, both arms take optimisation steps, Deploy round-trips
  3. the patches: read-only sources, outputs to work/BAKD_addendum9, final epoch scored, cost cell times both networks,
     pre-flight checks the start state
  4. addendum9_stats.py on synthetic predictions against an independent computation
Run: python work/BAKD_addendum9/test_addendum9.py"""
import json, math, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
nbk = json.loads((HERE/'MobileNetV4_addendum9.ipynb').read_text(encoding='utf-8'))
cell = lambda n: ''.join(next(c for c in nbk['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
NEW = ['SRM', 'SRM-KD']
ARCH = 'mnv4s_srm'
MODEL_NAME = 'mobilenetv4_conv_small.e2400_r224_in1k'
setup = cell('setup')
g = {}
i, j = setup.index('CFG = dict('), setup.index('TCFG = dict(')
exec('DRY_RUN = False\nSMOKE = False\nARMS_TO_RUN = None\n' + setup[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), g)
CFG, ARMS = g['CFG'], g['ARMS']


def test_arms_and_plan():
    assert ARMS['SRM'] == dict(sbi=False, kd=False, gate='none', model=ARCH), ARMS['SRM']
    assert ARMS['SRM-KD'] == dict(sbi=False, kd=True, gate='c', model=ARCH), ARMS['SRM-KD']
    # same recipe as the paper's E0 and KD apart from the network
    assert {k: v for k, v in ARMS['SRM'].items() if k != 'model'} == ARMS['E0']
    assert {k: v for k, v in ARMS['SRM-KD'].items() if k != 'model'} == ARMS['KD']
    plan = {}
    exec(setup[setup.index('ADD_ARMS = ['):setup.index('assert sorted(SESSION_SEEDS)')].replace('if DRY_RUN:', 'if False:'), plan)
    assert plan['RUN_PLAN'] == {s: NEW for s in (123, 456, 789, 2026)}, plan['RUN_PLAN']
    print('PASS test_arms_and_plan')


def student_ns():
    student, core = cell('student'), cell('core')
    ns = dict(torch=torch, nn=nn, np=np, timm=timm, Path=Path, hf_hub_download=None, LOCAL=Path(tempfile.mkdtemp()),
              MODEL_NAME=MODEL_NAME, EFFB0=g['EFFB0'], file_hash=None)
    torch.manual_seed(7)
    mn = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1000)
    ns['INIT'] = dict(model=mn.state_dict(), preprocess=dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                      model_name=MODEL_NAME)
    a, b = student.index('_ARCH_STATE = {}'), student.index('INFER_PARAMS')
    exec(student[a:b], ns)
    exec(core, ns)
    return ns


def test_student_srm():
    ns = student_ns()
    torch.manual_seed(0)
    x = torch.randn(4, 3, 224, 224)
    m0, m1 = ns['Student'](123).eval(), ns['Student'](123, ARCH).eval()
    # starts as the baseline: MobileNetV4 weights in the RGB path, zero stream, same head and projector, same outputs
    sd0, sd1 = m0.state_dict(), m1.state_dict()
    assert torch.equal(sd1['net.conv_stem.rgb.weight'], sd0['net.conv_stem.weight'])
    assert float(sd1['net.conv_stem.hf.weight'].abs().sum()) == 0
    assert all(torch.equal(sd1[k], v) for k, v in sd0.items() if k != 'net.conv_stem.weight')
    with torch.no_grad():
        (s0, p0), (s1, p1) = m0(x), m1(x)
    assert torch.allclose(s0, s1, atol=1e-6) and torch.allclose(p0, p1, atol=1e-6)
    n0 = sum(q.numel() for q in m0.net.parameters()); n1 = sum(q.numel() for q in m1.net.parameters())
    assert n1 - n0 == 864 and 'net.conv_stem.srm' not in sd1, n1 - n0
    # the three SRM kernels, each summing to zero (high-pass), the same for every colour channel
    k = m1.net.conv_stem.srm
    assert k.shape == (3, 3, 5, 5) and torch.allclose(k.sum((2, 3)), torch.zeros(3, 3), atol=1e-6)
    assert torch.equal(k[:, 0], k[:, 1]) and torch.equal(k[:, 1], k[:, 2])
    assert float(k[0, 0, 2, 2]) == -1.0 and float(k[1, 0, 2, 2]) == -1.0 and float(k[2, 0, 2, 2]) == -1.0
    # a flat image has no residual
    with torch.no_grad():
        r = nn.functional.conv2d(torch.full((1, 3, 32, 32), 0.7), k)
    assert float(r.abs().max()) < 1e-5
    y = torch.tensor([0., 1.] * 2); kind = torch.tensor([0, 1] * 2)
    tl = torch.randn(4) * 3; tf = nn.functional.normalize(torch.randn(4, 1024), dim=1)
    for arm in NEW:
        cfg = dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})
        m = ns['Student'](123, ARCH).train(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for _ in range(2):
            s, p = m(x)
            loss, parts = ns['bakd_loss'](s, p, y, tl, tf, kind, cfg)
            assert torch.isfinite(loss), arm
            opt.zero_grad(); loss.backward(); opt.step()
        assert float(m.net.conv_stem.hf.weight.abs().sum()) > 0, 'the stream does not learn'
        if arm == 'SRM':
            assert float(parts['kd']) == 0 and float(parts['feat']) == 0
        else:
            assert float(parts['kd']) > 0 and float(parts['feat']) > 0
        m.eval(); d = ns['Deploy'](m.net.state_dict(), ARCH).eval()
        with torch.no_grad():
            assert torch.allclose(d(x[:2]), m(x[:2])[0], atol=1e-5), arm
        n = sum(q.numel() for q in d.parameters()) / 1e6
        print(f'  {arm:7s} params {n:.4f}M loss {float(loss):.3f}')
    assert math.isclose(n1 / 1e6, n0 / 1e6 + 0.000864, abs_tol=1e-9)
    print('PASS test_student_srm')


def test_patches():
    s = setup
    assert "WORK = ROOT / ('work/BAKD_addendum9_dryrun' if DRY_RUN else 'work/BAKD_addendum9')" in s
    assert "ADD_WORK = ROOT / 'work/BAKD_addendum'" in s
    assert "src = ADD_WORK/'eval'/FROZEN_CODE_SIG" in cell('seed_eval')
    assert "base = pd.read_csv(ADD_WORK/'heldout'" in cell('heldout_add')
    assert "or arm in ADD_ARMS else ('best',)" in cell('eval')
    st = cell('stats_add')
    assert "ADDENDUM9_STATS" in st and "--final-dir" in st and 'ADDENDUM 9 COMPLETE' in st and "results_addendum9" in st
    pf = cell('preflight')
    assert "lacks E0/KD columns" in pf and 'addendum-4 final-epoch files missing' in pf
    assert 'SRM network does not start as the baseline' in pf and 'is not 864' in pf
    assert "(('E0', MODEL_NAME), ('SRM', SRM_ARCH))" in cell('cost')
    assert "EXPERIMENT = 'BAKD-addendum9'" in cell('mlflow')
    assert "'SRM': 27, 'SRM-KD': 29" in cell('run')
    dry = json.loads((HERE/'MobileNetV4_addendum9_dryrun.ipynb').read_text(encoding='utf-8'))
    dsetup = ''.join(next(c for c in dry['cells'] if c['id'].endswith('-setup') and c['cell_type'] == 'code')['source'])
    assert "MODE = 'addendum9_dryrun'" in dsetup and "MODE = 'addendum9'" in s
    a1 = json.loads((HERE.parent/'BAKD_addendum/MobileNetV4_addendum.ipynb').read_text(encoding='utf-8'))
    a1c = lambda n: ''.join(next(c for c in a1['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
    assert cell('core') == a1c('core') and cell('data') == a1c('data')
    print('PASS test_patches')


def test_stats():
    sys.path.insert(0, str(HERE))
    import addendum9_stats as st
    rng = np.random.default_rng(1)
    seeds = (123, 456, 789, 2026)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); pred, fin, ho, out = t/'pred', t/'fin', t/'ho', t/'out'
        for d in (pred, fin, ho):
            d.mkdir()
        arms = {'E0': 0.0, 'KD': 0.6, 'SRM': 0.3, 'SRM-KD': 0.8}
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
        R = json.loads((out/'addendum9_results.json').read_text(encoding='utf-8'))

        def v3(a, s, ck='best'):
            vals = []
            for ds in st.OOD:
                f = pd.read_csv(pred/f'{ds}.csv.gz') if ck == 'best' else pd.concat(
                    [pd.read_csv(fin/f'{ds}_final.csv.gz'), pd.read_csv(pred/f'{ds}.csv.gz').filter(like='@final')], axis=1)
                v = f.groupby(['video', 'label'], as_index=False)[f'{a}#s{s}@{ck}'].mean()
                vals.append(100 * roc_auc_score(v.label, v[f'{a}#s{s}@{ck}']))
            return np.mean(vals)
        p = R['contrasts_3ood']['SRM-KD - SRM']
        assert p['seeds'] == list(seeds) and abs(p['per_seed'][0] - (v3('SRM-KD', 123) - v3('SRM', 123))) < 1e-9
        q = R['contrasts_3ood']['KD - SRM']
        assert abs(q['per_seed'][3] - (v3('KD', 2026) - v3('SRM', 2026))) < 1e-9
        it = R['kd_gain_difference_3ood']
        want = (v3('SRM-KD', 456) - v3('SRM', 456)) - (v3('KD', 456) - v3('E0', 456))
        assert abs(it['per_seed'][1] - want) < 1e-9
        f = R['final_epoch_3ood']['SRM - E0']
        assert abs(f['per_seed'][2] - (v3('SRM', 789, 'final') - v3('E0', 789, 'final'))) < 1e-9
        assert set(R['primary_readings']) == {'SRM - E0', 'SRM-KD - SRM'}
        assert all(v in ('beneficial', 'equivalent', 'harmful', 'inconclusive') for v in R['primary_readings'].values())
        assert set(R['heldout']) == set(st.HELDOUT) and R['heldout']['DF40']['SRM-KD - SRM']['seeds'] == list(seeds)
        assert 'CelebDFv2' in R['calibration']['ECE']['SRM-KD - SRM'] and (out/'addendum9_tables.md').is_file()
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
    test_student_srm()
