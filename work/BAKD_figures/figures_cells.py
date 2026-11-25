# %% md setup
### 1. Setup (eval only — no training; exploratory figures for the paper)
Reads the frozen paper run in `newResearch/work/BAKD_eval` (checkpoints, histories) **read-only** and writes only to `newResearch/work/BAKD_figures`. Produces the data behind four exploratory figures: training curves, robustness to degradations, Grad-CAM, t-SNE. Use a T4 GPU and **Run all**; finished steps are skipped on a re-run.

# %% code setup
%pip -q install --no-cache-dir timm==1.0.31 transformers==4.56.2 scikit-learn
import io, os, re, json, time, glob, hashlib, zipfile, collections
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import timm
from PIL import Image, ImageFilter
from google.colab import drive
from sklearn.metrics import roc_auc_score

drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive/newResearch')
if not ROOT.is_dir():
    m = list(Path('/content/drive/MyDrive').glob('*/newResearch'))
    assert len(m) == 1, 'Put a newResearch shortcut in MyDrive or edit ROOT.'
    ROOT = m[0]
SRC = ROOT/'work/baseline_JPEGaug_CSS'
EVAL_WORK = ROOT/'work/BAKD_eval'             # frozen paper run: read only
WORK = ROOT/'work/BAKD_figures'; WORK.mkdir(parents=True, exist_ok=True)
LOCAL = Path('/content/bakd_figures'); LOCAL.mkdir(parents=True, exist_ok=True)
DEVICE = 'cuda'; assert torch.cuda.is_available(), 'Runtime > Change runtime type > GPU'
MODEL_NAME = 'mobilenetv4_conv_small.e2400_r224_in1k'
INIT = torch.load(SRC/'initialization/seed_42/imagenet.pt', map_location='cpu', weights_only=False)
assert INIT['model_name'] == MODEL_NAME
MEAN = torch.tensor(INIT['preprocess']['mean'], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor(INIT['preprocess']['std'], device=DEVICE).view(1, 3, 1, 1)
IDENTITIES = json.loads((SRC/'manifests/identities.json').read_text())
ZIPS = {'CelebDFv2': ROOT/'rgb/Celeb-DF-v2.zip', 'FFpp_test': ROOT/'rgb/FaceForensics++.zip'}
SEEDS = {'E0': [123, 456, 789, 2026], 'KD': [123, 456, 789, 2026], 'BAKD': [123, 456, 789, 2026],
         'SBI': [123, 456, 789], 'DEG': [123, 456, 789], 'RES320': [123, 456, 789]}
ROBUST_ARMS = ['E0', 'KD', 'DEG', 'RES320']          # robustness curves
SIZE = {'RES320': 320}                               # network input size per arm (others 224)
FRAMES = 8                                           # frames per video for these exploratory figures
LEVELS = [('clean', None), ('jpeg', 90), ('jpeg', 70), ('jpeg', 50), ('jpeg', 30),
          ('blur', 1.0), ('blur', 2.0), ('blur', 3.0), ('down', 0.5), ('down', 0.35), ('down', 0.25)]
CAM_PAIR = [('E0', 123), ('KD', 123)]                # Grad-CAM and t-SNE: same seed, with and without distillation
print('WORK =', WORK)

# %% code helpers
# FUNCS_INSERTED_BY_BUILDER

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEVICE).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEVICE).view(1, 3, 1, 1)
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import CLIPVisionConfig, CLIPVisionModel


def load_manifest(name):
    return json.loads((SRC/'manifests'/f'{name}_{IDENTITIES[name][:12]}.json').read_text())


def run_dir(arm, seed):
    """The single finished run folder of (arm, seed) in the frozen paper run."""
    c = [Path(p) for p in glob.glob(str(EVAL_WORK/'runs'/f'{arm}_s{seed}_*')) if (Path(p)/'completed.json').is_file()]
    assert len(c) == 1, f'{arm} seed {seed}: expected one finished run folder, found {c}'
    return c[0]


_STATE = {}
def student(arm, seed):
    if (arm, seed) not in _STATE:                    # read each checkpoint from Drive once
        _STATE[(arm, seed)] = torch.load(run_dir(arm, seed)/'best.pt', map_location='cpu', weights_only=True)
    net = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
    net.load_state_dict(_STATE[(arm, seed)])
    return net.to(DEVICE).eval()


def degrade(im, kind, level):
    """One degradation at native resolution (PIL RGB in, PIL RGB out)."""
    if kind == 'clean':
        return im
    if kind == 'jpeg':
        b = io.BytesIO(); im.save(b, format='JPEG', quality=int(level)); b.seek(0)
        return Image.open(b).convert('RGB')
    if kind == 'blur':
        return im.filter(ImageFilter.GaussianBlur(level))
    if kind == 'down':
        w, h = im.size
        return im.resize((max(8, int(w * level)), max(8, int(h * level))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    raise ValueError(kind)


def read_frames(name, k=FRAMES):
    rows = even_frames(load_manifest(name), k)
    with zipfile.ZipFile(ZIPS[name]) as z:
        ims = [Image.open(io.BytesIO(z.read(r['member']))).convert('RGB') for r in rows]
    return rows, ims


def to_batch(ims, size):
    return np.stack([np.asarray(im.resize((size, size), Image.BILINEAR)) for im in ims]).transpose(0, 3, 1, 2)


@torch.inference_mode()
def scores(net, x_u8, bs=256):
    out = []
    for i in range(0, len(x_u8), bs):
        x = torch.from_numpy(np.ascontiguousarray(x_u8[i:i + bs])).to(DEVICE).float().div_(255)
        with torch.autocast('cuda', dtype=torch.float16):
            out.append(net((x - MEAN) / STD).float().sigmoid().flatten().cpu())
    return torch.cat(out).numpy()


def video_auc(rows, p):
    v = pd.DataFrame(dict(video=[r['video'] for r in rows], label=[r['label'] for r in rows], p=p))
    v = v.groupby(['video', 'label'], as_index=False).p.mean()
    return float(roc_auc_score(v.label, v.p))

# %% md histories
### 2. Training histories of every confirmatory run (for the training-curve figure)

# %% code histories
out = WORK/'histories.csv'
if not out.is_file():
    parts = []
    for arm, seeds in SEEDS.items():
        for s in seeds:
            h = pd.read_csv(run_dir(arm, s)/'history.csv'); h.insert(0, 'seed', s); h.insert(0, 'arm', arm); parts.append(h)
    pd.concat(parts).to_csv(out, index=False)
print(pd.read_csv(out).groupby('arm').epoch.max())

# %% md robustness
### 3. Robustness to degradations on Celeb-DFv2 (8 frames / video, video-level AUROC)
Each degradation is applied at native resolution, then the frame is resized to the arm's input size, as in the paper's evaluation. Students: every confirmatory seed of E0, KD, DEG, RES320; plus the frozen teacher.

# %% code robustness
out = WORK/'robustness.json'
RES = json.loads(out.read_text()) if out.is_file() else {}
rows, ims = read_frames('CelebDFv2')
print(len(rows), 'frames,', len({r['video'] for r in rows}), 'videos')
TEACHER = None
for kind, level in LEVELS:
    key = f'{kind}:{level}'
    if key in RES:
        continue
    t0 = time.time()
    deg = [degrade(im, kind, level) for im in ims]
    batches = {s: to_batch(deg, s) for s in (224, 320)}
    res = {}
    for arm in ROBUST_ARMS:
        for s in SEEDS[arm]:
            net = student(arm, s)
            res[f'{arm}#s{s}'] = video_auc(rows, scores(net, batches[SIZE.get(arm, 224)]))
            del net
    if TEACHER is None:
        TEACHER = load_teacher()
    tz = np.concatenate([TEACHER(batches[224][i:i + 128])[0].numpy() for i in range(0, len(rows), 128)])
    res['GenD_teacher'] = video_auc(rows, tz)
    RES[key] = res
    out.write_text(json.dumps(RES, indent=1))
    print(key, f'{time.time() - t0:.0f}s', {k: round(v, 4) for k, v in res.items() if k.endswith('s123') or k == 'GenD_teacher'})
torch.cuda.empty_cache()

# %% md gradcam
### 4. Grad-CAM of E0 vs KD (same seed) on Celeb-DFv2 frames
Six fake and two real videos (first by sorted name), middle frame; Grad-CAM on the last convolutional stage (960 × 7 × 7), upsampled to 224 px.

# %% code gradcam
out = WORK/'gradcam.npz'
if not out.is_file():
    vids = sorted({(r['video'], r['label']) for r in rows})
    pick = [v for v in vids if v[1] == 1][:6] + [v for v in vids if v[1] == 0][:2]
    idx = []
    for v, _ in pick:
        f = [i for i, r in enumerate(rows) if r['video'] == v]
        idx.append(f[len(f) // 2])
    x_u8 = to_batch([ims[i] for i in idx], 224)
    cams, probs = {}, {}
    for arm, s in CAM_PAIR:
        net = student(arm, s); acts = {}
        hook = net.blocks[-1].register_forward_hook(lambda m, i, o: acts.__setitem__('a', o))
        x = (torch.from_numpy(x_u8).to(DEVICE).float() / 255 - MEAN) / STD
        x.requires_grad_(False)
        logit = net(x).flatten()
        a = acts['a']; g = torch.autograd.grad(logit.sum(), a)[0]
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).amax(1).clamp_min(1e-8).view(-1, 1, 1)
        cams[f'{arm}#s{s}'] = cam.detach().cpu().numpy().astype(np.float16)
        probs[f'{arm}#s{s}'] = logit.sigmoid().detach().cpu().numpy()
        hook.remove(); del net
    np.savez_compressed(out, images=x_u8.transpose(0, 2, 3, 1), labels=np.array([p[1] for p in pick]),
                        videos=np.array([p[0] for p in pick]), **{f'cam__{k}': v for k, v in cams.items()},
                        **{f'prob__{k}': v for k, v in probs.items()})
print('gradcam ->', out)

# %% md tsne
### 5. t-SNE of video-level features (E0 vs KD, same seed): FF++ test and Celeb-DFv2
Penultimate (1280-d) features averaged over 8 frames per video; t-SNE per model (perplexity 30, PCA init, seed 0). Silhouette score of real vs fake on Celeb-DFv2 in the original 1280-d space is saved alongside.

# %% code tsne
out = WORK/'tsne.npz'
if not out.is_file():
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    sets = {'CelebDFv2': (rows, ims), 'FFpp_test': read_frames('FFpp_test')}
    saved, sil = {}, {}
    for arm, s in CAM_PAIR:
        net = student(arm, s); feats, meta = [], []
        for name, (rr, ii) in sets.items():
            xb = to_batch(ii, 224)
            with torch.inference_mode():
                f = []
                for i in range(0, len(xb), 256):
                    x = (torch.from_numpy(xb[i:i + 256]).to(DEVICE).float() / 255 - MEAN) / STD
                    with torch.autocast('cuda', dtype=torch.float16):
                        f.append(net.forward_head(net.forward_features(x), pre_logits=True).float().cpu())
                f = torch.cat(f).numpy()
            df = pd.DataFrame(f); df['video'] = [r['video'] for r in rr]; df['label'] = [r['label'] for r in rr]
            g = df.groupby(['video', 'label'], as_index=False).mean()
            feats.append(g.drop(columns=['video', 'label']).to_numpy()); meta += [(name, int(l)) for l in g.label]
        X = np.concatenate(feats); dom = np.array([m[0] for m in meta]); lab = np.array([m[1] for m in meta])
        cdf = dom == 'CelebDFv2'
        sil[f'{arm}#s{s}'] = float(silhouette_score(X[cdf], lab[cdf]))
        saved[f'xy__{arm}#s{s}'] = TSNE(perplexity=30, init='pca', random_state=0).fit_transform(X).astype(np.float32)
        del net
    np.savez_compressed(out, domain=dom, label=lab, **saved)
    (WORK/'tsne_silhouette.json').write_text(json.dumps(sil, indent=1))
print('tsne ->', out, json.loads((WORK/'tsne_silhouette.json').read_text()))

# %% code done
(WORK/'FIGURES_COMPLETE.json').write_text(json.dumps(dict(
    time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), frames_per_video=FRAMES, levels=LEVELS, cam_pair=CAM_PAIR,
    runs={f'{a}#s{s}': str(run_dir(a, s).name) for a, ss in SEEDS.items() for s in ss},
    teacher=TCFG), indent=1, default=str))
print('FIGURES COMPLETE ->', WORK)
