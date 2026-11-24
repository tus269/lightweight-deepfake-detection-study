"""CPU test of the patched student cell of MobileNetV4_addendum.ipynb: both backbones load, the pinned EfficientNet-b0
weights match their SHA-256, every addendum arm takes optimisation steps with the exact loss config, Deploy round-trips.
Run: python test_addendum_student.py   (downloads the pinned 21 MB EfficientNet-b0 file once into a temp folder)"""
import hashlib, json, math, tempfile
from pathlib import Path
import numpy as np, torch, torch.nn as nn, timm
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
nbk = json.loads((HERE/'MobileNetV4_addendum.ipynb').read_text(encoding='utf-8'))
cell = lambda n: ''.join(next(c for c in nbk['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])
setup, student, core = cell('setup'), cell('student'), cell('core')

# ARMS / EFFB0 / CFG from the setup cell (no Drive, no GPU)
g = {}
i = setup.index('CFG = dict('); j = setup.index('TCFG = dict(')
exec('DRY_RUN = False\nSMOKE = False\nARMS_TO_RUN = None\n' + setup[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), g)
CFG, ARMS, EFFB0 = g['CFG'], g['ARMS'], g['EFFB0']

ns = dict(torch=torch, nn=nn, np=np, timm=timm, Path=Path, hf_hub_download=hf_hub_download, LOCAL=Path(tempfile.mkdtemp()),
          MODEL_NAME='mobilenetv4_conv_small.e2400_r224_in1k', EFFB0=EFFB0,
          file_hash=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
mn = timm.create_model(ns['MODEL_NAME'], pretrained=False, num_classes=1000)
ns['INIT'] = dict(model=mn.state_dict(), preprocess=dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                  model_name=ns['MODEL_NAME'])
a, b = student.index('_ARCH_STATE = {}'), student.index('INFER_PARAMS')
exec(student[a:b], ns)
exec(core, ns)


def test_arms_train_and_roundtrip():
    torch.manual_seed(0)
    x = torch.randn(8, 3, 224, 224); y = torch.tensor([0., 1.] * 4); kind = torch.tensor([0, 1] * 4)
    tl = torch.randn(8) * 3; tf = nn.functional.normalize(torch.randn(8, 1024), dim=1)
    for arm in ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']:
        cfg = dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})
        arch = ARMS[arm].get('model', ns['MODEL_NAME'])
        m = ns['Student'](123, arch); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        yy = y * (1 - cfg['ls']) + cfg['ls'] / 2 if cfg.get('ls') else y
        for _ in range(2):
            s, p = m(x)
            loss, parts = ns['bakd_loss'](s, p, yy, tl, tf, kind, cfg)
            assert torch.isfinite(loss), arm
            opt.zero_grad(); loss.backward(); opt.step()
        if arm == 'KD-logit':
            assert float(parts['feat']) == 0
        if arm == 'LS':
            assert float(parts['kd']) == 0 and abs(float(yy.min()) - 0.05) < 1e-6
        m.eval(); d = ns["Deploy"](m.net.state_dict(), arch).eval()
        with torch.no_grad():
            assert torch.allclose(d(x[:2]), m(x[:2])[0], atol=1e-5), arm
        n = sum(q.numel() for q in d.parameters()) / 1e6
        print(f'{arm:9s} {arch:40s} params {n:.3f}M loss {float(loss):.3f}')
    assert math.isclose(sum(q.numel() for q in ns['Deploy'](ns['Student'](0, 'efficientnet_b0').net.state_dict(),
                                                              'efficientnet_b0').parameters()) / 1e6, 4.009, abs_tol=0.01)


if __name__ == '__main__':
    test_arms_train_and_roundtrip()
    print('PASS test_arms_train_and_roundtrip (EfficientNet-b0 weights SHA-256 verified)')
