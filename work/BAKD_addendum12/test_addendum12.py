"""CPU tests of addendum 12 (no Drive, no GPU).
  1. the arm table and run plan: E0-D/E0-DR = E0, KD-D = registered KD, KDL-G-D = logit-only KD, KDL-TA-D = KDL-G-D with
     the teacher-assistant logit, KD-CV-D = KD-D with the online teacher; block order; E0-DR on seed 123 only
  2. MeanPool: same outputs and state_dict as the timm models with AdaptiveAvgPool2d(1), for MobileNetV4-S and EfficientNet-B0
  3. the loss path: seed-matched teacher-assistant key; KDL-G-D and KDL-TA-D give the same loss for the same logit
  4. the patches: deterministic settings, read-only sources, T4 check, determinism pre-flight, replicate hashes, outputs
  5. addendum12_stats.py on synthetic predictions against an independent computation
Run: python work/BAKD_addendum12/test_addendum12.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from sklearn.metrics import roc_auc_score, roc_curve

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
nbk = json.loads((HERE/'MobileNetV4_addendum12.ipynb').read_text(encoding='utf-8'))
cell = lambda n: ''.join(next(c for c in nbk['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
NEW = ['E0-D', 'KD-D', 'E0-DR', 'KDL-G-D', 'KDL-TA-D', 'KD-CV-D']
SEEDS = (123, 456, 789, 2026)
setup = cell('setup')
g = {}
i, j = setup.index('CFG = dict('), setup.index('TCFG = dict(')
exec('DRY_RUN = False\nSMOKE = False\nARMS_TO_RUN = None\n' + setup[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), g)
CFG, ARMS = g['CFG'], g['ARMS']


def test_arms_and_plan():
    assert ARMS['E0-D'] == ARMS['E0-DR'] == ARMS['E0'] == dict(sbi=False, kd=False, gate='none')
    assert ARMS['KD-D'] == ARMS['KD'] == dict(sbi=False, kd=True, gate='c')
    assert ARMS['KDL-G-D'] == ARMS['KD-logit'] == dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0))
    assert ARMS['KDL-TA-D'] == dict(ARMS['KDL-G-D'], t_key='t_logit_ta')
    assert ARMS['KD-CV-D'] == dict(ARMS['KD'], online=True)
    assert CFG['loss'] == dict(T=2.0, alpha=1.0, beta=0.5, tau=0.7, lam_sbi=0.25)
    plan = {}
    a, b = setup.index('ADD_ARMS = ['), setup.index('ARMS_TO_RUN = list(')
    exec(setup[a:b].replace('if DRY_RUN:', 'if False:'), plan)
    assert plan['RUN_PLAN'][123] == NEW and all(plan['RUN_PLAN'][s] == [x for x in NEW if x != 'E0-DR'] for s in SEEDS[1:])
    runs = plan['RUNS']
    assert len(runs) == 21, len(runs)
    assert runs[:3] == [(123, 'E0-D'), (123, 'KD-D'), (123, 'E0-DR')], runs[:3]
    assert runs[3:9] == [(s, x) for s in SEEDS[1:] for x in ('E0-D', 'KD-D')]
    assert runs[9:17] == [(s, x) for s in SEEDS for x in ('KDL-G-D', 'KDL-TA-D')]
    assert runs[17:] == [(s, 'KD-CV-D') for s in SEEDS]
    dplan = {}
    exec(setup[a:b].replace('if DRY_RUN:', 'if True:'), dplan)
    assert dplan['RUN_PLAN'] == {123: ['E0', 'KD', *NEW], 456: ['E0', 'KD', *[x for x in NEW if x != 'E0-DR']]}
    assert dplan['RUNS'][:2] == [(123, 'E0'), (123, 'KD')]
    print('PASS test_arms_and_plan')


def test_mean_pool():
    st = cell('student')
    ns = dict(nn=nn, torch=torch)
    exec(st[st.index('class MeanPool'):st.index('_ARCH_STATE = {}')], ns)
    torch.manual_seed(0)
    for arch in ('mobilenetv4_conv_small.e2400_r224_in1k', 'efficientnet_b0'):
        ref = timm.create_model(arch, pretrained=False, num_classes=1).eval()
        det = ns['det_pool'](timm.create_model(arch, pretrained=False, num_classes=1)).eval()
        det.load_state_dict(ref.state_dict())
        assert list(det.state_dict()) == list(ref.state_dict())
        assert not any(isinstance(m, nn.AdaptiveAvgPool2d) for m in det.modules())
        assert sum(isinstance(m, ns['MeanPool']) for m in det.modules()) == 1
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            assert torch.allclose(det(x), ref(x), atol=1e-5), arch
            fr = ref.forward_head(ref.forward_features(x), pre_logits=True)
            fd = det.forward_head(det.forward_features(x), pre_logits=True)
        assert torch.allclose(fr, fd, atol=1e-5)
    print('PASS test_mean_pool')


def test_loss_path():
    ns = dict(torch=torch, nn=nn, np=np, timm=timm, Path=Path)
    exec(cell('core'), ns)
    st = cell('student')
    assert "tl, tf = ONLINE(x)" in st and "tl = TRAIN[t_key_for(cfg, seed)][idx].to(DEVICE)" in st
    assert "self.net = det_pool(timm.create_model(arch" in st
    tk = {}
    a12 = cell('a12_teachers')
    exec(a12[a12.index('def t_key_for'):a12.index('def ta_checkpoint')], tk)
    cfg_of = lambda arm: dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})
    assert tk['t_key_for'](cfg_of('KDL-TA-D'), 456) == 't_logit_ta_s456'
    assert tk['t_key_for'](cfg_of('KDL-G-D'), 456) == tk['t_key_for'](cfg_of('KD-D'), 456) == 't_logit'
    torch.manual_seed(0)
    n = 16
    s, p = torch.randn(n), nn.functional.normalize(torch.randn(n, 1024), dim=1)
    y = torch.tensor([0., 1.] * (n // 2)); kind = torch.tensor([0, 1] * (n // 2))
    tl_g, tl_ta = torch.randn(n) * 3, torch.randn(n) * 6
    tf = nn.functional.normalize(torch.randn(n, 1024), dim=1)
    L = lambda arm, tl: ns['bakd_loss'](s, p, y, tl, tf, kind, cfg_of(arm))
    assert float(L('KDL-G-D', tl_g)[0]) == float(L('KDL-TA-D', tl_g)[0])
    assert float(L('KDL-G-D', tl_g)[0]) != float(L('KDL-TA-D', tl_ta)[0])
    assert float(L('KDL-TA-D', tl_ta)[1]['feat']) == 0 and float(L('KD-CV-D', tl_g)[1]['feat']) > 0
    assert float(L('KD-CV-D', tl_g)[0]) == float(L('KD-D', tl_g)[0])     # same loss; only the teacher's input differs
    assert float(L('E0-D', tl_g)[1]['kd']) == 0
    print('PASS test_loss_path')


def test_patches():
    s = setup
    assert s.index("os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'") < s.index('import torch')
    assert 'torch.backends.cudnn.benchmark = False' in s and 'torch.backends.cudnn.benchmark = True' not in s
    assert 'torch.backends.cudnn.deterministic = True' in s and 'torch.use_deterministic_algorithms(True, warn_only=True)' in s
    assert 'AMP_DTYPE = torch.float16' in s
    assert "WORK = ROOT / ('work/BAKD_addendum12_dryrun' if DRY_RUN else 'work/BAKD_addendum12')" in s
    assert "ADD_WORK = ROOT / 'work/BAKD_addendum'" in s and "work/BAKD_addendum7/heldout" in s
    assert "src = ADD_WORK/'eval'/FROZEN_CODE_SIG" in cell('seed_eval')
    assert "base = pd.read_csv(ADD_WORK/'heldout'" in cell('heldout_add')
    ids = [c['id'].split('-', 3)[-1] for c in nbk['cells'] if c['cell_type'] == 'code']
    assert ids.index('student') + 1 == ids.index('a12_teachers') < ids.index('preflight') < ids.index('run'), ids
    a12 = cell('a12_teachers')
    assert "glob(f'EffB0-KD_s{seed}_*')" in a12 and "info.get('arm') != 'EffB0-KD'" in a12 and 'file_hash(ck)' in a12
    assert "'efficientnet_b0'" in a12 and 'with torch.no_grad():' in a12 and 'inference_mode' not in a12.split('def ONLINE')[1]
    pf = cell('preflight')
    assert "'T4' in ENV['gpu']" in pf and 'not bitwise reproducible' in pf and 'lacks E0/KD/EffB0-KD columns' in pf
    assert 'online GenD disagrees with its cache' in pf and "differs from KDL-G-D in more than the teacher" in pf
    assert "TA_DIAG[f'ta_s{_s}']['val_auc'] > 0.9" in pf and 'fused=True' in pf
    assert "or arm in ADD_ARMS else ('best',)" in cell('eval')
    st = cell('stats_add')
    assert 'ADDENDUM12_STATS' in st and 'ADDENDUM 12 COMPLETE' in st and 'results_addendum12' in st
    assert "replicate_s123" in st and "'--extra-heldout-dir'" in st and 'determinism=DETERMINISM' in st
    assert cell('cost').startswith('COST = {}') and "EXPERIMENT = 'BAKD-addendum12'" in cell('mlflow')
    assert "'KD-CV-D': 55" in cell('run')
    dry = json.loads((HERE/'MobileNetV4_addendum12_dryrun.ipynb').read_text(encoding='utf-8'))
    dsetup = ''.join(next(c for c in dry['cells'] if c['id'].endswith('-setup') and c['cell_type'] == 'code')['source'])
    assert "MODE = 'addendum12_dryrun'" in dsetup and "MODE = 'addendum12'" in s
    a1 = json.loads((HERE.parent/'BAKD_addendum/MobileNetV4_addendum.ipynb').read_text(encoding='utf-8'))
    a1c = lambda n: ''.join(next(c for c in a1['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
    assert cell('core') == a1c('core') and cell('data') == a1c('data')
    for nm in ('heldout_add',):
        assert cell(nm).split('ADDENDUM_STATS = None')[1].split('LOCK_PATH')[1] == a1c(nm).split('LOCK_PATH')[1].replace(
            "base = pd.read_csv(EVAL_WORK/'heldout'/f'{name}.csv.gz')\n",
            "base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n")
    print('PASS test_patches')


def test_stats():
    sys.path.insert(0, str(HERE))
    import addendum12_stats as st
    rng = np.random.default_rng(1)
    s6 = (101, 202, 303, 404)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); pred, ho, ho6, out = t/'pred', t/'ho', t/'ho6', t/'out'
        for d in (pred, ho, ho6):
            d.mkdir()
        arms = {'E0': 0.0, 'KD': 0.6, 'BAKD': 0.4, 'EffB0-KD': 0.9, 'E0-D': 0.2, 'KD-D': 0.7, 'KDL-G-D': 0.6,
                'KDL-TA-D': 0.8, 'KD-CV-D': 0.5}
        for ds in st.SETS + st.HELDOUT:
            nv = 60
            lab = np.repeat([0, 1], nv // 2)
            rows = pd.DataFrame(dict(member=[f'{ds}/{v}/{k}.png' for v in range(nv) for k in range(3)],
                                     video=[f'{ds}/{v}' for v in range(nv) for _ in range(3)], label=np.repeat(lab, 3)))
            if ds == 'DF40':
                rows['method'] = np.where(rows.label == 1, np.where(np.arange(len(rows)) % 2, 'a', 'b'), None)
            ex = rows[['member', 'video', 'label']].copy()
            for a, eff in arms.items():
                for s in SEEDS:
                    rows[f'{a}#s{s}@best'] = 1 / (1 + np.exp(-(rng.normal(size=len(rows)) + eff * rows.label)))
                    if a in NEW and ds not in st.HELDOUT:
                        rows[f'{a}#s{s}@final'] = rng.random(len(rows))
                if a in ('E0', 'KD', 'BAKD') and ds in st.HELDOUT:
                    for s in s6:
                        ex[f'{a}#s{s}@best'] = 1 / (1 + np.exp(-(rng.normal(size=len(rows)) + eff * rows.label)))
            if ds not in st.HELDOUT:                      # the repeat: identical to E0-D on seed 123
                rows['E0-DR#s123@best'] = rows['E0-D#s123@best']; rows['E0-DR#s123@final'] = rows['E0-D#s123@final']
            rows.to_csv((ho if ds in st.HELDOUT else pred)/f'{ds}.csv.gz', index=False)
            if ds in st.HELDOUT:
                ex.sample(frac=1, random_state=0).to_csv(ho6/f'{ds}.csv.gz', index=False)   # other row order on purpose
        st.main(['--pred-dir', str(pred), '--heldout-dir', str(ho), '--extra-heldout-dir', str(ho6), '--out', str(out)])
        R = json.loads((out/'addendum12_results.json').read_text(encoding='utf-8'))

        def vid(path, col):
            f = pd.read_csv(path)
            return f.groupby(['video', 'label'], as_index=False)[col].mean()
        va = lambda ds, col: (lambda v: 100 * roc_auc_score(v.label, v[col]))(vid(pred/f'{ds}.csv.gz', col))
        v3 = lambda a, s, ck='best': np.mean([va(ds, f'{a}#s{s}@{ck}') for ds in st.OOD])
        tp = lambda v, col, f: 100 * float(np.interp(f, *roc_curve(v.label, v[col])[:2]))
        p = R['contrasts_3ood']['KD-D - E0-D']
        assert p['seeds'] == list(SEEDS) and abs(p['per_seed'][0] - (v3('KD-D', 123) - v3('E0-D', 123))) < 1e-9
        q = R['contrasts_3ood']['KDL-TA-D - KDL-G-D']
        assert abs(q['per_seed'][3] - (v3('KDL-TA-D', 2026) - v3('KDL-G-D', 2026))) < 1e-9
        d = R['session_drift_3ood']['KD-D - KD']
        assert abs(d['per_seed'][1] - (v3('KD-D', 456) - v3('KD', 456))) < 1e-9
        f = R['final_epoch_3ood']['KD-CV-D - KD-D']
        assert abs(f['per_seed'][2] - (v3('KD-CV-D', 789, 'final') - v3('KD-D', 789, 'final'))) < 1e-9
        assert R['determinism']['best']['identical'] and R['determinism']['final']['max_abs_diff'] == 0
        assert set(R['primary_readings']) == {'KD-D - E0-D', 'KDL-TA-D - KDL-G-D', 'KD-CV-D - KD-D'}
        # low FPR, per set and pooled
        lp = R['low_fpr_dev']['tpr@0.05']
        per = lambda a, s: np.mean([tp(vid(pred/f'{ds}.csv.gz', f'{a}#s{s}@best'), f'{a}#s{s}@best', 0.05) for ds in st.OOD])
        assert abs(lp['per_set']['KD-D - E0-D']['per_seed'][0] - (per('KD-D', 123) - per('E0-D', 123))) < 1e-9
        pool = lambda a, s: tp(pd.concat([vid(pred/f'{ds}.csv.gz', f'{a}#s{s}@best') for ds in st.OOD]), f'{a}#s{s}@best', 0.05)
        assert abs(lp['pooled']['KD-CV-D - E0-D']['per_seed'][1] - (pool('KD-CV-D', 456) - pool('E0-D', 456))) < 1e-9
        assert 'reading' not in lp['pooled']['KD-CV-D - E0-D']
        # cohorts: S1 and S6 kept apart; S6 columns merged by member despite another row order
        c = R['cohort_tpr']['DFD']
        assert c['n_real'] == 30 and c['n_fake'] == 30
        k1, k6 = c['tpr@0.01']['contrasts']['KD - E0 (S1)'], c['tpr@0.01']['contrasts']['KD - E0 (S6)']
        assert k1['seeds'] == list(SEEDS) and k6['seeds'] == list(s6)
        ho_m = pd.read_csv(ho/'DFD.csv.gz').merge(pd.read_csv(ho6/'DFD.csv.gz').drop(columns=['video', 'label']), on='member')
        vv = ho_m.groupby(['video', 'label'], as_index=False)[['KD#s202@best', 'E0#s202@best']].mean()
        assert abs(k6['per_seed'][1] - (tp(vv, 'KD#s202@best', 0.01) - tp(vv, 'E0#s202@best', 0.01))) < 1e-9
        assert 'EffB0-KD - E0 (S2 vs S1)' in c['tpr@0.05']['contrasts'] and 'KD-D - E0-D' in c['tpr@0.05']['contrasts']
        assert set(R['cohort_tpr']) == {'DFD', 'WildDF'} and set(R['heldout']) == set(st.HELDOUT)
        assert R['heldout']['DF40']['KD-D - E0-D']['seeds'] == list(SEEDS) and (out/'addendum12_tables.md').is_file()
        r = st.summarise([2.0, 2.1, 1.9, 2.0], SEEDS); assert r['reading'] == 'beneficial'
        r = st.summarise([0.1, -0.1, 0.2, 0.0], SEEDS); assert r['reading'] == 'equivalent'
        r = st.summarise([-2.0, -2.1, -1.9, -2.0], SEEDS); assert r['reading'] == 'harmful'
    print('PASS test_stats')


if __name__ == '__main__':
    test_arms_and_plan()
    test_mean_pool()
    test_loss_path()
    test_patches()
    test_stats()
