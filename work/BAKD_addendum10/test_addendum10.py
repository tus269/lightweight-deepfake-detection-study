"""CPU tests of addendum 10 (no Drive, no GPU).
  1. the arm table and run plan: E0-S = E0 recipe, KDL-G = addendum-1 KD-logit recipe, KDL-FA = KDL-G with the
     Forensics Adapter logit; only the three new arms are trained, on the four confirmatory seeds, seed by seed
  2. the loss path: the teacher logit is taken from the arm's t_key, the feature term is off, KDL-G and KDL-FA give the
     same loss for the same teacher logit and different losses for different ones
  3. the patches: read-only sources, outputs to work/BAKD_addendum10, teacher pinned, final epoch and Forensics Adapter
     scored on the development sets, held-out only for the student checkpoints, pre-flight checks
  4. addendum10_stats.py on synthetic predictions against an independent computation
Run: python work/BAKD_addendum10/test_addendum10.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
nbk = json.loads((HERE/'MobileNetV4_addendum10.ipynb').read_text(encoding='utf-8'))
cell = lambda n: ''.join(next(c for c in nbk['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
NEW = ['E0-S', 'KDL-G', 'KDL-FA']
MODEL_NAME = 'mobilenetv4_conv_small.e2400_r224_in1k'
setup = cell('setup')
g = {}
i, j = setup.index('CFG = dict('), setup.index('TCFG = dict(')
exec('DRY_RUN = False\nSMOKE = False\nARMS_TO_RUN = None\n' + setup[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), g)
CFG, ARMS = g['CFG'], g['ARMS']


def test_arms_and_plan():
    assert ARMS['E0-S'] == ARMS['E0'] == dict(sbi=False, kd=False, gate='none')
    assert ARMS['KDL-G'] == ARMS['KD-logit'] == dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0))
    assert ARMS['KDL-FA'] == dict(ARMS['KDL-G'], t_key='t_logit_fa')
    assert g['FA']['sha256'] == '3d87f9bfabb2a4ab3ad5fa0c2bf43bd0b41377b7546fdad0a9b61a1d4adfbddb' and g['FA']['bytes'] == 962621690
    assert g['FA']['commit'] == 'a4cc94fa4255d2baa85cb26989fb884b098010e3' and g['FA']['path'] == 'ckpt_best.pth'
    plan = {}
    a, b = setup.index('ADD_ARMS = ['), setup.index('ARMS_TO_RUN = list(')
    exec(setup[a:b].replace('if DRY_RUN:', 'if False:'), plan)
    assert plan['RUN_PLAN'] == {s: NEW for s in (123, 456, 789, 2026)}, plan['RUN_PLAN']
    assert plan['RUNS'][:3] == [(123, 'E0-S'), (123, 'KDL-G'), (123, 'KDL-FA')] and len(plan['RUNS']) == 12, plan['RUNS']
    assert [s for s, _ in plan['RUNS']] == [s for s in (123, 456, 789, 2026) for _ in range(3)]
    dplan = {}
    exec(setup[a:b].replace('if DRY_RUN:', 'if True:'), dplan)
    assert dplan['RUN_PLAN'] == {s: ['E0', 'KD-logit', *NEW] for s in (123, 456)}
    print('PASS test_arms_and_plan')


def test_loss_path():
    ns = dict(torch=torch, nn=nn, np=np, timm=timm, Path=Path)
    exec(cell('core'), ns)
    st = cell('student')
    assert "tl = TRAIN[cfg.get('t_key', 't_logit')][idx].to(DEVICE)" in st
    torch.manual_seed(0)
    n = 16
    s, p = torch.randn(n), nn.functional.normalize(torch.randn(n, 1024), dim=1)
    y = torch.tensor([0., 1.] * (n // 2)); kind = torch.tensor([0, 1] * (n // 2))
    tl_g, tl_fa = torch.randn(n) * 3, torch.randn(n) * 6
    tf = nn.functional.normalize(torch.randn(n, 1024), dim=1)
    TRAIN = dict(t_logit=tl_g, t_logit_fa=tl_fa)
    out = {}
    for arm in ('E0-S', 'KDL-G', 'KDL-FA'):
        cfg = dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})
        tl = TRAIN[cfg.get('t_key', 't_logit')]
        loss, parts = ns['bakd_loss'](s, p, y, tl, tf, kind, cfg)
        assert torch.isfinite(loss) and float(parts['feat']) == 0, arm
        out[arm] = (float(loss), float(parts['kd']))
    assert out['E0-S'][1] == 0 and out['KDL-G'][1] > 0 and out['KDL-FA'][1] > 0
    assert out['KDL-G'] != out['KDL-FA']
    cfg_fa = dict(ARMS['KDL-FA'], **{**CFG['loss'], **ARMS['KDL-FA'].get('loss', {})})
    cfg_g = dict(ARMS['KDL-G'], **{**CFG['loss'], **ARMS['KDL-G'].get('loss', {})})
    same = [float(ns['bakd_loss'](s, p, y, tl_g, tf, kind, c)[0]) for c in (cfg_g, cfg_fa)]
    assert same[0] == same[1], same                 # the only difference between the two arms is the teacher logit
    print('PASS test_loss_path')


def test_patches():
    s = setup
    assert "WORK = ROOT / ('work/BAKD_addendum10_dryrun' if DRY_RUN else 'work/BAKD_addendum10')" in s
    assert "ADD_WORK = ROOT / 'work/BAKD_addendum'" in s
    assert "src = ADD_WORK/'eval'/FROZEN_CODE_SIG" in cell('seed_eval')
    assert "base = pd.read_csv(ADD_WORK/'heldout'" in cell('heldout_add')
    fa = cell('fa_teacher')
    assert "file_hash(path) != FA['sha256']" in fa and "res.missing_keys or res.unexpected_keys" in fa
    assert "fa_clip.load = _load" in fa and "'if_boundary': torch.ones(n, (R // 16) ** 2" in fa
    assert "TRAIN['t_logit_fa'], VAL['t_logit_fa'] = FA_OUT['train'], FA_OUT['val']" in fa
    ids = [c['id'].split('-', 3)[-1] for c in nbk['cells'] if c['cell_type'] == 'code']
    assert ids.index('teacher') + 1 == ids.index('fa_teacher') < ids.index('preflight') < ids.index('run'), ids
    ev = cell('eval')
    assert "or arm in ADD_ARMS else ('best',)" in ev and "ALL_MODELS['FA_teacher'] = _FAWrap()" in ev
    assert "MODEL_SIZE['FA_teacher'] = 256" in ev and "if c == 'FA_teacher' else train_provenance(c)" in ev
    assert "FA_teacher" not in cell('heldout_add').split('LOCK_PATH =')[1]
    pf = cell('preflight')
    assert "lacks E0/KD-logit columns" in pf and 'differs from KDL-G in more than the teacher' in pf
    assert "TRAIN[cfg.get('t_key', 't_logit')][_idx]" in pf and "> 0.9 or DRY_RUN" in pf and 'fp16 disagrees' in pf
    st = cell('stats_add')
    assert "ADDENDUM10_STATS" in st and 'ADDENDUM 10 COMPLETE' in st and "results_addendum10" in st and 'teacher_diag=' in st
    assert cell('cost').startswith('COST = {}')
    assert "EXPERIMENT = 'BAKD-addendum10'" in cell('mlflow')
    assert "'E0-S': 18, 'KDL-G': 23, 'KDL-FA': 23" in cell('run')
    dry = json.loads((HERE/'MobileNetV4_addendum10_dryrun.ipynb').read_text(encoding='utf-8'))
    dsetup = ''.join(next(c for c in dry['cells'] if c['id'].endswith('-setup') and c['cell_type'] == 'code')['source'])
    assert "MODE = 'addendum10_dryrun'" in dsetup and "MODE = 'addendum10'" in s
    a1 = json.loads((HERE.parent/'BAKD_addendum/MobileNetV4_addendum.ipynb').read_text(encoding='utf-8'))
    a1c = lambda n: ''.join(next(c for c in a1['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
    assert cell('core') == a1c('core') and cell('data') == a1c('data')
    assert cell('student').replace("TRAIN[cfg.get('t_key', 't_logit')]", "TRAIN['t_logit']") == a1c('student')
    print('PASS test_patches')


def test_stats():
    sys.path.insert(0, str(HERE))
    import addendum10_stats as st
    rng = np.random.default_rng(1)
    seeds = (123, 456, 789, 2026)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); pred, ho, out = t/'pred', t/'ho', t/'out'
        for d in (pred, ho):
            d.mkdir()
        arms = {'E0': 0.0, 'KD-logit': 0.6, 'E0-S': 0.2, 'KDL-G': 0.7, 'KDL-FA': 0.5}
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
                    if a in NEW and ds not in st.HELDOUT:
                        rows[f'{a}#s{s}@final'] = rng.random(len(rows))
            if ds not in st.HELDOUT:
                rows['GenD_teacher'] = 1 / (1 + np.exp(-(rng.normal(size=len(rows)) + 2 * rows.label)))
                rows['FA_teacher'] = 1 / (1 + np.exp(-(rng.normal(size=len(rows)) + 1.5 * rows.label)))
            rows.to_csv((ho if ds in st.HELDOUT else pred)/f'{ds}.csv.gz', index=False)
        st.main(['--pred-dir', str(pred), '--heldout-dir', str(ho), '--out', str(out)])
        R = json.loads((out/'addendum10_results.json').read_text(encoding='utf-8'))

        def va(ds, col):
            f = pd.read_csv(pred/f'{ds}.csv.gz')
            v = f.groupby(['video', 'label'], as_index=False)[col].mean()
            return 100 * roc_auc_score(v.label, v[col])
        v3 = lambda a, s, ck='best': np.mean([va(ds, f'{a}#s{s}@{ck}') for ds in st.OOD])
        v2 = lambda a, s: np.mean([va(ds, f'{a}#s{s}@best') for ds in st.OOD2])
        p = R['contrasts_3ood']['KDL-FA - KDL-G']
        assert p['seeds'] == list(seeds) and abs(p['per_seed'][0] - (v3('KDL-FA', 123) - v3('KDL-G', 123))) < 1e-9
        q = R['contrasts_3ood']['KDL-FA - E0-S']
        assert abs(q['per_seed'][3] - (v3('KDL-FA', 2026) - v3('E0-S', 2026))) < 1e-9
        d = R['session_drift_3ood']['KDL-G - KD-logit']
        assert abs(d['per_seed'][1] - (v3('KDL-G', 456) - v3('KD-logit', 456))) < 1e-9
        f = R['final_epoch_3ood']['KDL-G - E0-S']
        assert abs(f['per_seed'][2] - (v3('KDL-G', 789, 'final') - v3('E0-S', 789, 'final'))) < 1e-9
        gl = R['gain_location']['Forensics Adapter']
        cdf = [va('CelebDFv2', f'KDL-FA#s{s}@best') - va('CelebDFv2', f'E0-S#s{s}@best') for s in seeds]
        two = [v2('KDL-FA', s) - v2('E0-S', s) for s in seeds]
        three = [v3('KDL-FA', s) - v3('E0-S', s) for s in seeds]
        assert abs(gl['CelebDFv2']['mean'] - np.mean(cdf)) < 1e-9 and abs(gl['2-OOD']['mean'] - np.mean(two)) < 1e-9
        assert abs(gl['cdf_share_of_3ood_gain'] - np.mean(cdf) / 3 / np.mean(three)) < 1e-9
        assert abs(np.mean(cdf) / 3 + 2 * np.mean(two) / 3 - np.mean(three)) < 1e-9     # CDF + 2-OOD parts add up
        t3 = R['teacher_auroc']['FA_teacher']
        assert abs(t3['CelebDFv2'] - va('CelebDFv2', 'FA_teacher')) < 1e-9
        assert abs(t3['3-OOD'] - np.mean([va(ds, 'FA_teacher') for ds in st.OOD])) < 1e-9 and 'GenD_teacher' in R['teacher_auroc']
        assert 'FA_teacher' not in R['mean_3ood_auroc'] and set(R['mean_3ood_auroc']) == set(arms)
        assert set(R['primary_readings']) == {'KDL-FA - E0-S', 'KDL-FA - KDL-G'}
        assert all(v in ('beneficial', 'equivalent', 'harmful', 'inconclusive') for v in R['primary_readings'].values())
        assert set(R['heldout']) == set(st.HELDOUT) and R['heldout']['DF40']['KDL-FA - KDL-G']['seeds'] == list(seeds)
        assert 'CelebDFv2' in R['calibration']['ECE']['KDL-FA - E0-S'] and (out/'addendum10_tables.md').is_file()
        r = st.summarise([2.0, 2.1, 1.9, 2.0], seeds); assert r['reading'] == 'beneficial'
        r = st.summarise([0.1, -0.1, 0.2, 0.0], seeds); assert r['reading'] == 'equivalent'
        r = st.summarise([-2.0, -2.1, -1.9, -2.0], seeds); assert r['reading'] == 'harmful'
        r = st.summarise([3.0, -1.0, 2.0, 0.0], seeds); assert r['reading'] == 'inconclusive'
    print('PASS test_stats')


if __name__ == '__main__':
    test_arms_and_plan()
    test_patches()
    test_loss_path()
    test_stats()
