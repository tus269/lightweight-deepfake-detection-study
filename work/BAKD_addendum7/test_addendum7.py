"""CPU tests of addendum 7 (no Drive, no GPU).
  1. the run plan: E0, KD, BAKD and SBI on the four new seeds only, the registered recipes unchanged, E0 trained first
  2. the patches: read-only sources, outputs to work/BAKD_addendum7, final epoch scored, preflight checks the new seeds
     (not the arms) against the frozen files, no cost cell, final-epoch comparison only in full mode
  3. the four arms take optimisation steps through the exact loss config (KD/feature/SBI terms on or off as registered)
  4. addendum7_stats.py on synthetic predictions against an independent computation (8 seeds, subsets, final epoch)
Run: python work/BAKD_addendum7/test_addendum7.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
nbk = json.loads((HERE/'MobileNetV4_addendum7.ipynb').read_text(encoding='utf-8'))
cell = lambda n, book=nbk: ''.join(next(c for c in book['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
ARMS7 = ['E0', 'KD', 'BAKD', 'SBI']
NEW = (101, 202, 303, 404)
OLD = (123, 456, 789, 2026)
setup = cell('setup')
g = {}
i, j = setup.index('CFG = dict('), setup.index('TCFG = dict(')
exec('DRY_RUN = False\nSMOKE = False\nARMS_TO_RUN = None\n' + setup[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), g)
CFG, ARMS = g['CFG'], g['ARMS']


def test_plan():
    assert ARMS['E0'] == dict(sbi=False, kd=False, gate='none') and ARMS['KD'] == dict(sbi=False, kd=True, gate='c')
    assert ARMS['BAKD'] == dict(sbi=True, kd=True, gate='cw') and ARMS['SBI'] == dict(sbi=True, kd=False, gate='none')
    assert CFG['loss'] == dict(T=2.0, alpha=1.0, beta=0.5, tau=0.7, lam_sbi=0.25) and CFG['epochs'] == 15
    plan = {}
    a, b = setup.index('ADD_ARMS = ['), setup.index('ARMS_TO_RUN =')
    exec('DRY_RUN = False\n' + setup[a:b], plan)
    assert plan['RUN_PLAN'] == {s: ARMS7 for s in NEW}, plan['RUN_PLAN']
    assert plan['RUNS'][:4] == [(s, 'E0') for s in NEW] and plan['RUNS'][4:8] == [(s, 'KD') for s in NEW] and len(plan['RUNS']) == 16
    dry = {}
    exec('DRY_RUN = True\n' + setup[a:b], dry)
    assert dry['RUN_PLAN'] == {101: ARMS7, 202: ARMS7} and dry['SESSION_SEEDS'] == [101, 202]
    print('PASS test_plan')


def test_patches():
    s = setup
    assert "WORK = ROOT / ('work/BAKD_addendum7_dryrun' if DRY_RUN else 'work/BAKD_addendum7')" in s
    assert "ADD_WORK = ROOT / 'work/BAKD_addendum'" in s and "FROZEN_CODE_SIG = '68cc3de2c292'" in s
    assert "src = ADD_WORK/'eval'/FROZEN_CODE_SIG" in cell('seed_eval')
    assert "base = pd.read_csv(ADD_WORK/'heldout'" in cell('heldout_add')
    assert "or arm in ADD_ARMS else ('best',)" in cell('eval')
    pf = cell('preflight')
    assert 'in ADD_ARMS],' not in pf and 'already has columns of the new seeds' in pf
    assert 'lacks confirmatory E0/KD/BAKD/SBI columns' in pf and 'lacks confirmatory @final columns' in pf
    st = cell('stats_add')
    assert 'ADDENDUM7_STATS' in st and "[] if DRY_RUN else ['--final-dir'" in st and 'ADDENDUM 7 COMPLETE' in st and 'COST' not in st
    assert not any(c['id'].endswith('-cost') for c in nbk['cells'])
    assert "EXPERIMENT = 'BAKD-addendum7'" in cell('mlflow')
    # the training code is that of addendum 1 (which trained SBI seed 2026 and the other addendum-1 runs)
    a1 = json.loads((HERE.parent/'BAKD_addendum/MobileNetV4_addendum.ipynb').read_text(encoding='utf-8'))
    for n in ('core', 'data', 'student'):
        assert cell(n) == cell(n, a1), n
    dry = json.loads((HERE/'MobileNetV4_addendum7_dryrun.ipynb').read_text(encoding='utf-8'))
    assert "MODE = 'addendum7_dryrun'" in cell('setup', dry) and "MODE = 'addendum7'" in s
    # the preflight column test: frozen columns of the confirmatory seeds pass, a new-seed column is caught
    RUN_PLAN = {sd: ARMS7 for sd in NEW}
    bad = lambda cols: [c for c in cols if '#s' in c and int(c.split('#s')[1].split('@')[0]) in RUN_PLAN]
    assert bad(['member', 'GenD_teacher', 'E0#s123@best', 'KD#s2026@best', 'BAKD', 'SBI#s789@best']) == []
    assert bad(['E0#s123@best', 'KD#s101@best']) == ['KD#s101@best']
    print('PASS test_patches')


def test_steps():
    student, core = cell('student'), cell('core')
    ns = dict(torch=torch, nn=nn, np=np, timm=timm, Path=Path, LOCAL=Path(tempfile.mkdtemp()), hf_hub_download=None,
              MODEL_NAME='mobilenetv4_conv_small.e2400_r224_in1k', EFFB0=g['EFFB0'], file_hash=None)
    mn = timm.create_model(ns['MODEL_NAME'], pretrained=False, num_classes=1000)
    ns['INIT'] = dict(model=mn.state_dict(), preprocess=dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                      model_name=ns['MODEL_NAME'])
    a, b = student.index('_ARCH_STATE = {}'), student.index('INFER_PARAMS')
    exec(student[a:b], ns); exec(core, ns)
    torch.manual_seed(0)
    x = torch.randn(8, 3, 224, 224); y = torch.tensor([0., 1.] * 4)
    kind = torch.tensor([0, 1, 0, 2, 0, 1, 0, 2])          # real, FF++ fake, SBI fake
    tl = torch.randn(8) * 3; tf = nn.functional.normalize(torch.randn(8, 1024), dim=1)
    for arm in ARMS7:
        cfg = dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})
        m = ns['Student'](123); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for _ in range(2):
            s, p = m(x)
            loss, parts = ns['bakd_loss'](s, p, y, tl, tf, kind, cfg)
            assert torch.isfinite(loss), arm
            opt.zero_grad(); loss.backward(); opt.step()
        kd_on = float(parts['kd']) != 0
        assert kd_on == ARMS[arm]['kd'], (arm, parts)
        print(f'  {arm:5s} loss {float(loss):.3f} kd {float(parts["kd"]):.3f} feat {float(parts["feat"]):.3f}')
    print('PASS test_steps')


def test_stats():
    sys.path.insert(0, str(HERE))
    import addendum7_stats as st
    rng = np.random.default_rng(1)
    seeds = OLD + NEW
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); pred, fin, ho, out = t/'pred', t/'fin', t/'ho', t/'out'
        for d in (pred, fin, ho):
            d.mkdir()
        eff = {'E0': 0.0, 'KD': 0.6, 'BAKD': 0.55, 'SBI': 0.2, 'LS': 0.3}
        for ds in st.SETS + st.HELDOUT:
            nv = 40
            lab = np.repeat([0, 1], nv // 2)
            rows = pd.DataFrame(dict(member=[f'{ds}/{v}/{k}.png' for v in range(nv) for k in range(3)],
                                     video=[f'{ds}/{v}' for v in range(nv) for _ in range(3)], label=np.repeat(lab, 3)))
            if ds == 'DF40':
                rows['method'] = np.where(rows.label == 1, np.where(np.arange(len(rows)) % 2, 'a', 'b'), None)
            for a, e in eff.items():
                for s in (seeds if a != 'LS' else OLD):
                    rows[f'{a}#s{s}@best'] = 1 / (1 + np.exp(-(rng.normal(size=len(rows)) + e * rows.label)))
            if ds in st.OOD:
                f = pd.DataFrame({c: rows[c] for c in ('member', 'video', 'label')})
                for a in ARMS7:
                    for s in OLD:
                        f[f'{a}#s{s}@final'] = rng.random(len(rows))
                    for s in NEW:
                        rows[f'{a}#s{s}@final'] = rng.random(len(rows))
                f.to_csv(fin/f'{ds}_final.csv.gz', index=False)
            rows.to_csv((ho if ds in st.HELDOUT else pred)/f'{ds}.csv.gz', index=False)
        st.main(['--pred-dir', str(pred), '--heldout-dir', str(ho), '--final-dir', str(fin), '--out', str(out)])
        R = json.loads((out/'addendum7_results.json').read_text(encoding='utf-8'))

        def v(a, s, sets, ck='best'):
            vals = []
            for ds in sets:
                f = pd.read_csv(pred/f'{ds}.csv.gz') if ck == 'best' else pd.concat(
                    [pd.read_csv(fin/f'{ds}_final.csv.gz'), pd.read_csv(pred/f'{ds}.csv.gz').filter(like='@final')], axis=1)
                w = f.groupby(['video', 'label'], as_index=False)[f'{a}#s{s}@{ck}'].mean()
                vals.append(100 * roc_auc_score(w.label, w[f'{a}#s{s}@{ck}']))
            return np.mean(vals)
        c = R['contrasts_3ood']['KD - E0']
        assert c['all']['seeds'] == sorted(seeds) and c['new']['seeds'] == list(NEW) and c['confirmatory']['seeds'] == list(OLD)
        k = sorted(seeds).index(404)
        assert abs(c['all']['per_seed'][k] - (v('KD', 404, st.OOD) - v('E0', 404, st.OOD))) < 1e-9
        want = np.mean([v('KD', s, st.OOD) - v('E0', s, st.OOD) for s in NEW])
        assert abs(c['new']['mean'] - want) < 1e-9
        n2 = R['contrasts_2ood_no_cdf']['KD - BAKD']['all']
        assert abs(n2['per_seed'][0] - (v('KD', 101, st.NOCDF) - v('BAKD', 101, st.NOCDF))) < 1e-9
        f = R['final_epoch_3ood']['SBI - E0']['all']
        assert len(f['seeds']) == 8
        k = sorted(seeds).index(202)
        assert abs(f['per_seed'][k] - (v('SBI', 202, st.OOD, 'final') - v('E0', 202, st.OOD, 'final'))) < 1e-9
        sd = R['seed_sd_3ood']['E0']
        assert sd['n_seeds'] == 8 and abs(sd['all'] - np.std([v('E0', s, st.OOD) for s in seeds], ddof=1)) < 1e-9
        assert 'LS' not in R['mean_3ood_auroc']                 # only the four arms of the addendum
        assert set(R['primary_readings']) == {'KD - E0', 'BAKD - E0', 'SBI - E0'}
        assert set(R['heldout']) == set(st.HELDOUT) and R['heldout']['DF40']['KD - E0']['all']['seeds'] == sorted(seeds)
        assert (out/'addendum7_tables.md').is_file()
        # the ±1.5 rule
        assert st.summarise([2.0, 2.1, 1.9, 2.0], OLD)['reading'] == 'beneficial'
        assert st.summarise([0.1, -0.1, 0.2, 0.0], OLD)['reading'] == 'equivalent'
        assert st.summarise([-2.0, -2.1, -1.9, -2.0], OLD)['reading'] == 'harmful'
        assert st.summarise([3.0, -1.0, 2.0, 0.0], OLD)['reading'] == 'inconclusive'
        # without the final-epoch files (dry run) the analysis still completes
        st.main(['--pred-dir', str(pred), '--out', str(t/'out2')])
    print('PASS test_stats')


if __name__ == '__main__':
    test_plan()
    test_patches()
    test_stats()
    test_steps()
