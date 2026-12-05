"""CPU tests of addendum 5 (no Drive, no GPU, no downloads).
  1. the notebook's arm table: KD-logit-nogate = uniform gate, no feature term, same alpha/T as KD; the loss of the
     patched core has a logit term, no feature term and gate 1; the plan trains only the new arm on four seeds
  2. the patches: read-only sources point to work/BAKD_addendum, outputs to work/BAKD_addendum5, final epoch scored
  3. addendum5_stats.py on synthetic predictions against an independent computation
Run: python work/BAKD_addendum5/test_addendum5.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
nbk = json.loads((HERE/'MobileNetV4_addendum5.ipynb').read_text(encoding='utf-8'))
cell = lambda n: ''.join(next(c for c in nbk['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
NEW = 'KD-logit-nogate'


def test_arm_and_loss():
    setup, core = cell('setup'), cell('core')
    g = {}
    i, j = setup.index('CFG = dict('), setup.index('TCFG = dict(')
    exec('DRY_RUN = False\nSMOKE = False\nARMS_TO_RUN = None\n' + setup[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), g)
    A, CFG = g['ARMS'], g['CFG']
    assert A[NEW] == dict(sbi=False, kd=True, gate='uniform', loss=dict(beta=0.0)), A[NEW]
    assert A['KD-nogate']['gate'] == 'uniform' and A['KD-logit']['loss'] == dict(beta=0.0)
    cfg = dict(A[NEW], **{**CFG['loss'], **A[NEW].get('loss', {})})
    assert cfg['beta'] == 0.0 and cfg['alpha'] == CFG['loss']['alpha'] and cfg['T'] == CFG['loss']['T']
    k = {}
    exec(core, k)
    n = 16
    torch.manual_seed(0)
    s_logit, t_logit = torch.randn(n), torch.randn(n)
    y = (torch.rand(n) > 0.5).float(); kind = torch.zeros(n, dtype=torch.long)
    s_proj, t_feat = torch.randn(n, 8), torch.randn(n, 8)
    loss, parts = k['bakd_loss'](s_logit, s_proj, y, t_logit, t_feat, kind, cfg)
    assert float(parts['feat']) == 0 and abs(float(parts['gate_mean']) - 1) < 1e-6 and float(parts['kd']) > 0
    bce = F.binary_cross_entropy_with_logits(s_logit, y)
    kd = (cfg['T'] ** 2 * k['bernoulli_kl'](t_logit, s_logit, cfg['T'])).mean()
    assert abs(float(loss) - float(bce + cfg['alpha'] * kd)) < 1e-5
    # only the new arm is trained, on the four confirmatory seeds
    plan = {}
    exec(setup[setup.index('ADD_ARMS = ['):setup.index('assert sorted(SESSION_SEEDS)')].replace('if DRY_RUN:', 'if False:'), plan)
    assert plan['RUN_PLAN'] == {s: [NEW] for s in (123, 456, 789, 2026)}, plan['RUN_PLAN']
    print('PASS test_arm_and_loss')


def test_patches():
    setup = cell('setup')
    assert "WORK = ROOT / ('work/BAKD_addendum5_dryrun' if DRY_RUN else 'work/BAKD_addendum5')" in setup
    assert "ADD_WORK = ROOT / 'work/BAKD_addendum'" in setup
    assert "src = ADD_WORK/'eval'/FROZEN_CODE_SIG" in cell('seed_eval')
    assert "base = pd.read_csv(ADD_WORK/'heldout'" in cell('heldout_add')
    assert "or arm == ADD_ARMS[0] else ('best',)" in cell('eval')
    assert "ADDENDUM5_STATS" in cell('stats_add') and "--final-dir" in cell('stats_add')
    assert "KD-nogate'] if False" not in cell('preflight') and "lacks E0/KD/KD-logit/KD-nogate columns" in cell('preflight')
    print('PASS test_patches')


def test_stats():
    sys.path.insert(0, str(HERE))
    import addendum5_stats as st
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); pred, fin, ho, out = t/'pred', t/'fin', t/'ho', t/'out'
        for d in (pred, fin, ho):
            d.mkdir()
        arms = {'E0': 0.0, 'KD': 0.6, 'KD-logit': 0.5, 'KD-nogate': 0.8, NEW: 0.9}
        for ds in st.SETS + st.HELDOUT:
            nv = 40
            lab = np.repeat([0, 1], nv // 2)
            rows = pd.DataFrame(dict(member=[f'{ds}/{v}/{k}.png' for v in range(nv) for k in range(3)],
                                     video=[f'{ds}/{v}' for v in range(nv) for _ in range(3)], label=np.repeat(lab, 3)))
            if ds == 'DF40':
                rows['method'] = np.where(rows.label == 1, np.where(np.arange(len(rows)) % 2, 'a', 'b'), None)
            for a, eff in arms.items():
                for s in (123, 456, 789, 2026):
                    rows[f'{a}#s{s}@best'] = 1 / (1 + np.exp(-(rng.normal(size=len(rows)) + eff * rows.label)))
            if ds in st.OOD:
                f = pd.DataFrame({c: rows[c] for c in ('member', 'video', 'label')})
                for a in arms:
                    if a != NEW:
                        for s in (123, 456, 789, 2026):
                            f[f'{a}#s{s}@final'] = rng.random(len(rows))
                f.to_csv(fin/f'{ds}_final.csv.gz', index=False)
                for s in (123, 456, 789, 2026):
                    rows[f'{NEW}#s{s}@final'] = rng.random(len(rows))
            rows.to_csv((ho if ds in st.HELDOUT else pred)/f'{ds}.csv.gz', index=False)
        st.main(['--pred-dir', str(pred), '--heldout-dir', str(ho), '--final-dir', str(fin), '--out', str(out)])
        R = json.loads((out/'addendum5_results.json').read_text(encoding='utf-8'))
        # independent check of the primary contrast for seed 123
        def v3(a, s, ck='best', src=pred):
            vals = []
            for ds in st.OOD:
                f = pd.read_csv(src/f'{ds}.csv.gz') if ck == 'best' else pd.concat(
                    [pd.read_csv(fin/f'{ds}_final.csv.gz'), pd.read_csv(pred/f'{ds}.csv.gz').filter(like='@final')], axis=1)
                v = f.groupby(['video', 'label'], as_index=False)[f'{a}#s{s}@{ck}'].mean()
                vals.append(100 * roc_auc_score(v.label, v[f'{a}#s{s}@{ck}']))
            return np.mean(vals)
        p = R['contrasts_3ood'][f'{NEW} - KD-nogate']
        assert p['seeds'] == [123, 456, 789, 2026] and abs(p['per_seed'][0] - (v3(NEW, 123) - v3('KD-nogate', 123))) < 1e-9
        f = R['final_epoch_3ood'][f'{NEW} - E0']
        assert abs(f['per_seed'][1] - (v3(NEW, 456, 'final') - v3('E0', 456, 'final'))) < 1e-9
        assert R['primary_reading'] in ('adds to the ungated gain', 'equivalent to the ungated variant',
                                        'lower than the ungated variant', 'no added gain shown')
        assert set(R['heldout']) == set(st.HELDOUT) and R['heldout']['DF40'][f'{NEW} - E0']['seeds'] == [123, 456, 789, 2026]
        assert 'CelebDFv2' in R['calibration']['ECE'][f'{NEW} - E0'] and (out/'addendum5_tables.md').is_file()
    print('PASS test_stats')


if __name__ == '__main__':
    test_arm_and_loss()
    test_patches()
    test_stats()
