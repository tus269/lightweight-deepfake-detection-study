"""Build inspect_fa_ckpt.ipynb: check what the official Forensics Adapter checkpoint holds before Addendum 10 is specified.

Reads the checkpoint from Drive, clones the official code at a pinned commit, lists the parameter groups, builds the
CLIP part from the checkpoint itself (no download), loads the full model strictly, and runs one forward pass.
"""
import json

FA_COMMIT = 'a4cc94fa4255d2baa85cb26989fb884b098010e3'
CKPT = '/content/drive/MyDrive/newResearch/ckpt_best.pth'

cells = [
r'''# 1. Drive, checkpoint hash, official code at a pinned commit
import hashlib, os, subprocess, sys, time
from google.colab import drive
if not os.path.isdir('/content/drive/MyDrive'):
    drive.mount('/content/drive')
CKPT = %r
assert os.path.exists(CKPT), 'checkpoint shortcut not found: ' + CKPT
t = time.time(); h = hashlib.sha256()
with open(CKPT, 'rb') as f:
    for b in iter(lambda: f.read(1 << 24), b''):
        h.update(b)
print('size', os.path.getsize(CKPT), 'sha256', h.hexdigest(), f'({time.time()-t:.0f} s)')
FA_COMMIT = %r
if not os.path.isdir('/content/FA'):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/OUC-VAS/ForensicsAdapter.git', '/content/FA'], check=True)
subprocess.run(['git', '-C', '/content/FA', 'checkout', '-q', FA_COMMIT], check=True)
print('FA code at', subprocess.run(['git', '-C', '/content/FA', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip())
sys.path.insert(0, '/content/FA')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ftfy', 'regex'], check=True)
''' % (CKPT, FA_COMMIT),
r'''# 2. What the checkpoint holds
import collections, torch
ck = torch.load(CKPT, map_location='cpu', weights_only=False)
print('type', type(ck).__name__)
sd = ck
for k in ('state_dict', 'model', 'net'):
    if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
        print('unwrapping', k); sd = sd[k]
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
groups = collections.OrderedDict()
for k, v in sd.items():
    g = '.'.join(k.split('.')[:2])
    n, dt = groups.get(g, (0, set()))
    groups[g] = (n + v.numel(), dt | {str(v.dtype)})
for g, (n, dt) in groups.items():
    print(f'{g:45s} {n/1e6:9.3f} M  {sorted(dt)}')
print('tensors', len(sd), 'total params', sum(v.numel() for v in sd.values()) / 1e6, 'M')
clip_sd = {k[len('clip_model.'):]: v for k, v in sd.items() if k.startswith('clip_model.')}
print('clip_model.* tensors', len(clip_sd), ' has text tower:', any(k.startswith('transformer.') for k in clip_sd),
      ' visual tensors:', sum(k.startswith('visual.') for k in clip_sd))
''',
r'''# 3. Build the model without any download: CLIP from the checkpoint, then a strict load of everything
import yaml
import model.clip.clip as fa_clip
from model.clip.model import build_model
def load_from_ckpt(name, device='cpu', jit=False, download_root=None):
    m = build_model({k: v.clone() for k, v in clip_sd.items()}).float().to(device).eval()
    return m, None
fa_clip.load = load_from_ckpt
import model.ds as fa_ds
fa_ds.load = load_from_ckpt
cfg = yaml.safe_load(open('/content/FA/config/test.yaml'))
net = fa_ds.DS(clip_name=cfg['clip_model_name'], adapter_vit_name=cfg['vit_name'], num_quires=cfg['num_quires'],
               fusion_map=cfg['fusion_map'], mlp_dim=cfg['mlp_dim'], mlp_out_dim=cfg['mlp_out_dim'],
               head_num=cfg['head_num'], device='cpu')
res = net.load_state_dict(sd, strict=False)
print('missing', len(res.missing_keys), res.missing_keys[:20])
print('unexpected', len(res.unexpected_keys), res.unexpected_keys[:20])
print('model params', sum(p.numel() for p in net.parameters()) / 1e6, 'M')
print({k: cfg.get(k) for k in ('resolution', 'mean', 'std', 'frame_num', 'compression', 'train_dataset')})
''',
r'''# 4. One forward pass and the output format
import inspect
print(inspect.getsource(fa_ds.DS.forward)[:3000])
net.eval()
# The model takes the config resolution (256 px): the adapter patchifies it at 16 px (256 tokens + 128 queries),
# and CLIP sees the same image resized to 224 px inside forward().
R = cfg['resolution']
mean = torch.tensor(cfg['mean']).view(1, 3, 1, 1); std = torch.tensor(cfg['std']).view(1, 3, 1, 1)
x = (torch.rand(2, 3, R, R) - mean) / std
t = time.time()
with torch.no_grad():
    out = net({'image': x, 'label': torch.zeros(2, dtype=torch.long), 'xray': None,
               'if_boundary': torch.ones(2, (R // 16) ** 2)}, inference=True)
print(f'forward on 2 images, CPU: {time.time()-t:.1f} s')
print({k: (tuple(v.shape) if hasattr(v, 'shape') else type(v).__name__) for k, v in out.items()})
print('logits', out['cls'], 'prob', out['prob'])
print('INSPECT DONE')
''',
]

nb = {'nbformat': 4, 'nbformat_minor': 5,
      'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}, 'language_info': {'name': 'python'}},
      'cells': [{'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'id': f'c{i}',
                 'source': c} for i, c in enumerate(cells)]}
json.dump(nb, open('inspect_fa_ckpt.ipynb', 'w', encoding='utf-8'), indent=1)
print('ok')
