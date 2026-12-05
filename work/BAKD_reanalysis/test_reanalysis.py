"""CPU test of the addendum-4 notebook (no Drive, no GPU, no downloads): pre-flight and lock, scoring of final.pt on the
frozen frames and of best/final on FF++ validation against an independent computation, resume, a missing final.pt,
metrics and contrasts, and refusal after a checkpoint changes.
Run: python work/BAKD_reanalysis/test_reanalysis.py"""
import io, json, sys, tempfile, zipfile
from pathlib import Path
import numpy as np, pandas as pd, torch, timm, torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
MNV4 = 'mobilenetv4_conv_small.e2400_r224_in1k'
NORM = (torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))


def cells(nbfile):
    nb = json.loads((HERE/nbfile).read_text(encoding='utf-8'))
    return {c['id'].split('-', 3)[-1]: '\n'.join(l for l in ''.join(c['source']).splitlines() if not l.lstrip().startswith('%'))
            for c in nb['cells'] if c['cell_type'] == 'code'}


def png(rng, size=96):
    buf = io.BytesIO(); Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(buf, format='PNG')
    return buf.getvalue()


def make_world(tmp):
    rng = np.random.default_rng(0)
    root = tmp/'newResearch'
    (root/'rgb').mkdir(parents=True)
    man = root/'work/baseline_JPEGaug_CSS/manifests'; man.mkdir(parents=True)
    (man/'identities.json').write_text(json.dumps({'FFpp_val': 'abcdef1234567890'}))
    val, test, cdf = [], [], []
    with zipfile.ZipFile(root/'rgb/FaceForensics++.zip', 'w') as z:
        for split, out, n in (('val', val, 12), ('test', test, 5)):
            for lab, tag in ((0, 'youtube'), (1, 'Deepfakes')):
                for v in range(3):
                    vid = f'FF/{split}/{tag}/{v:03d}'
                    for k in range(n):
                        m = f'{vid}/frames/{k:03d}.png'; z.writestr(m, png(rng))
                        out.append(dict(member=m, video=vid, label=lab, method=tag))
    with zipfile.ZipFile(root/'rgb/Celeb-DF-v2.zip', 'w') as z:
        for lab, tag in ((0, 'real'), (1, 'fake')):
            for v in range(3):
                for k in range(4):
                    m = f'CDF/{tag}/{v:03d}/frames/{k:03d}.png'; z.writestr(m, png(rng))
                    cdf.append(dict(member=m, video=f'CDF/{tag}/{v:03d}', label=lab))
    (man/'FFpp_val_abcdef123456.json').write_text(json.dumps(val))
    runs = {('E0', 'paper'): MNV4, ('KD', 'paper'): MNV4, ('RES320', 'paper'): MNV4, ('EffB0', 'addendum'): 'efficientnet_b0'}
    states, names = {}, []
    for (arm, where), arch in runs.items():
        for s in (123, 456, 789):
            d = root/'work'/('BAKD_eval' if where == 'paper' else 'BAKD_addendum')/'runs'/f'{arm}_s{s}_abc123'
            d.mkdir(parents=True)
            for which in ('best', 'final'):
                torch.manual_seed(hash((arm, s, which)) % 10000)
                m = timm.create_model(arch, pretrained=False, num_classes=1)
                with torch.no_grad():                      # give the head a spread so scores differ between frames
                    m.get_classifier().weight.mul_(50)
                if not (arm == 'KD' and s == 789 and which == 'final'):          # one run without final.pt
                    torch.save(m.state_dict(), d/f'{which}.pt')
                states[(arm, s, which)] = (arch, m.state_dict())
            (d/'completed.json').write_text(json.dumps(dict(best_val_ff_auc=0.9, final_val_ff_auc=0.88)))
            names.append(f'{arm}#s{s}')
    fz = root/'work/BAKD_addendum/eval/68cc3de2c292'; fz.mkdir(parents=True)
    for ds, rows in (('FFpp_test', [r for r in test if int(r['member'][-7:-4]) % 2 == 0]), ('CelebDFv2', cdf)):
        df = pd.DataFrame(rows)[['member', 'video', 'label']]
        for n in names + ['E0#s42']:
            df[f'{n}@best'] = rng.random(len(df))
        df['GenD_teacher'] = rng.random(len(df))
        df.to_csv(fz/f'{ds}.csv.gz', index=False)
    return root, states


def ref_score(root, member, arch, state, size, decode=None):
    with zipfile.ZipFile(root/'rgb'/('Celeb-DF-v2.zip' if member.startswith('CDF') else 'FaceForensics++.zip')) as z:
        im = Image.open(io.BytesIO(z.read(member))).convert('RGB').resize((decode or size,) * 2, Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255
    if decode and decode != size:
        x = F.interpolate(x, size=(size, size), mode='bilinear', antialias=True, align_corners=False)
    m = timm.create_model(arch, pretrained=False, num_classes=1).eval(); m.load_state_dict(state)
    with torch.no_grad():
        return float(torch.sigmoid(m((x - NORM[0]) / NORM[1])).flatten()[0])


def test_reanalysis():
    c = cells('MobileNetV4_reanalysis.ipynb')
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t); root, states = make_world(tmp)
        plan = [('E0', (123, 456, 789), 'paper'), ('KD', (123, 456, 789), 'paper'), ('RES320', (123, 456, 789), 'paper'),
                ('EffB0', (123, 456, 789), 'addendum')]
        g = dict(ROOT=root, LOCAL=tmp/'local', PLAN=plan, SETS=['FFpp_test', 'CelebDFv2'])
        for name in ('setup', 'models', 'preflight'):
            exec(c[name], g)
        W = g['WORK']; assert W == root/'work/BAKD_reanalysis'
        lock = json.loads((W/'reanalysis_lock.json').read_text())
        assert lock['val']['frames'] == 6 * 8 and lock['val']['videos'] == 6, lock['val']
        assert lock['no_final'] == ['KD#s789'] and lock['checkpoints']['KD#s789']['final'] is None
        exec(c['score'], g)
        val = pd.read_csv(W/'FFpp_val.csv.gz'); fin = pd.read_csv(W/'CelebDFv2_final.csv.gz')
        assert len(val) == 48 and 'KD#s789@best' in val and 'KD#s789@final' not in val and 'E0#s123@final' in val
        assert len(fin) == 24 and 'KD#s789@final' not in fin and 'RES320#s456@final' in fin
        # independent check: development frames (direct resize) and validation frames (256 decode + GPU resize)
        for col, (arm, s), size in (('E0#s123@final', ('E0', 123), 224), ('RES320#s456@final', ('RES320', 456), 320),
                                    ('EffB0#s789@final', ('EffB0', 789), 224)):
            for i in (0, 11, 23):
                arch, st = states[(arm, s, 'final')]
                ref = ref_score(root, fin.member[i], arch, st, size)
                assert abs(ref - fin[col][i]) < 2e-3, (col, i, ref, fin[col][i])
        for col, key, size in (('E0#s456@best', ('E0', 456, 'best'), 224), ('RES320#s123@final', ('RES320', 123, 'final'), 320),
                               ('EffB0#s123@best', ('EffB0', 123, 'best'), 224)):
            for i in (0, 30, 47):
                arch, st = states[key]
                ref = ref_score(root, val.member[i], arch, st, size, decode=256)
                assert abs(ref - val[col][i]) < 2e-3, (col, i, ref, val[col][i])
        # validation uses 8 evenly spaced of 12 frames per video
        assert sorted({int(m[-7:-4]) for m in val.member}) == [0, 2, 3, 5, 6, 8, 9, 11], sorted({int(m[-7:-4]) for m in val.member})
        # resume: nothing re-scored, same columns
        exec(c['preflight'], g); exec(c['score'], g)
        assert list(pd.read_csv(W/'FFpp_val.csv.gz').columns) == list(val.columns)
        exec(c['metrics'], g)
        R = json.loads((W/'reanalysis_results.json').read_text())
        assert R['ood'] == ['CelebDFv2'] and R['no_final'] == ['KD#s789']
        kd_f = R['contrasts']['final']['KD - E0']['3-OOD']['AUROC']
        assert kd_f['seeds'] == [123, 456], kd_f
        # independent AUROC of one contrast at the final checkpoint
        vt = fin.groupby(['video', 'label'], as_index=False)[['KD#s123@final', 'E0#s123@final']].mean()
        exp = 100 * (roc_auc_score(vt.label, vt['KD#s123@final']) - roc_auc_score(vt.label, vt['E0#s123@final']))
        assert abs(kd_f['per_seed'][0] - exp) < 1e-9, (kd_f['per_seed'][0], exp)
        # best contrast uses the frozen @best columns
        fz = pd.read_csv(root/'work/BAKD_addendum/eval/68cc3de2c292/CelebDFv2.csv.gz')
        vb = fz.groupby(['video', 'label'], as_index=False)[['KD#s456@best', 'E0#s456@best']].mean()
        exp = 100 * (roc_auc_score(vb.label, vb['KD#s456@best']) - roc_auc_score(vb.label, vb['E0#s456@best']))
        assert abs(R['contrasts']['best']['KD - E0']['3-OOD']['AUROC']['per_seed'][1] - exp) < 1e-9
        # τ is the FF++ validation EER threshold of the same checkpoint; metrics are in percent
        M = pd.read_csv(W/'reanalysis_per_checkpoint.csv')
        r = M[(M.model == 'E0#s123') & (M.ckpt == 'best') & (M.set == 'CelebDFv2')].iloc[0]
        vv = val.groupby(['video', 'label'], as_index=False)['E0#s123@best'].mean()
        assert np.isclose(r.tau, g["tau_eer"](vv.label, vv["E0#s123@best"]), rtol=1e-9), (r.tau, g["tau_eer"](vv.label, vv["E0#s123@best"]))
        hit = vb.assign(p=fz.groupby(['video', 'label'])['E0#s123@best'].mean().values).p >= r.tau
        tp, fp = hit[vb.label == 1].mean(), hit[vb.label == 0].mean()
        assert abs(r.BalAcc - 100 * (tp + 1 - fp) / 2) < 1e-9 and 0 <= r.ECE <= 100 and 0 <= r.Brier <= 100
        assert set(R['final_epoch']) == {'KD', 'RES320', 'EffB0'} and set(R['calibration']) == {'KD', 'RES320', 'EffB0'}
        assert (W/'reanalysis_tables.md').read_text(encoding='utf-8').startswith('# Addendum 4')
        # a changed checkpoint must be refused by the lock
        p = root/'work/BAKD_eval/runs/E0_s123_abc123/final.pt'; p.write_bytes(p.read_bytes() + b'0')
        try:
            exec(c['preflight'], g)
        except AssertionError as e:
            assert 'changed since the lock' in str(e)
        else:
            raise AssertionError('changed checkpoint was accepted')
    print('PASS test_reanalysis')


def test_preflight_stops_on_missing_column():
    c = cells('MobileNetV4_reanalysis.ipynb')
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t); root, _ = make_world(tmp)
        f = root/'work/BAKD_addendum/eval/68cc3de2c292/CelebDFv2.csv.gz'
        pd.read_csv(f).drop(columns=['EffB0#s456@best']).to_csv(f, index=False)
        g = dict(ROOT=root, LOCAL=tmp/'local', SETS=['FFpp_test', 'CelebDFv2'],
                 PLAN=[('E0', (123, 456), 'paper'), ('EffB0', (123, 456), 'addendum')])
        exec(c['setup'], g); exec(c['models'], g)
        try:
            exec(c['preflight'], g)
        except SystemExit as e:
            assert 'paste this output' in str(e)
        else:
            raise AssertionError('pre-flight should stop on a missing @best column')
        assert not (g['WORK']/'reanalysis_lock.json').exists(), 'lock must not be written when pre-flight fails'
    print('PASS test_preflight_stops_on_missing_column')


if __name__ == '__main__':
    test_preflight_stops_on_missing_column()
    test_reanalysis()
