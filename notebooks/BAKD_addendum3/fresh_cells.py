# %% md setup
### 1. Environment, Drive and configuration
Select a **T4 GPU** runtime and use **Run all**. The notebook only *scores* checkpoints that already exist (paper run and addendum 1); nothing is trained. It reads `work/BAKD_eval` and `work/BAKD_addendum` read-only and writes to `work/BAKD_fresh`.

# %% code setup
%pip -q install --no-cache-dir timm==1.0.31 transformers==4.56.2 scikit-learn
import os, io, re, gc, sys, json, math, time, random, shutil, hashlib, zipfile, collections, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import timm
from scipy import stats as _st
from sklearn.metrics import roc_auc_score

if 'ROOT' not in globals():                                   # Colab: Drive; tests define ROOT beforehand
    from google.colab import drive
    drive.mount('/content/drive')
    ROOT = Path('/content/drive/MyDrive/newResearch')
    if not ROOT.is_dir():
        found = list(Path('/content/drive/MyDrive').glob('*/newResearch'))
        assert found, 'newResearch folder not found on Drive'
        ROOT = found[0]
else:
    drive = None
DRIVE_ERRNO = {5, 103, 107, 110, 112}
EVAL_WORK, ADD_WORK = ROOT/'work/BAKD_eval', ROOT/'work/BAKD_addendum'      # read only
WORK = globals().get('WORK') or ROOT/'work/BAKD_fresh'                        # every output of this notebook
LOCAL = globals().get('LOCAL') or Path('/content/bakd_fresh')
for d in (WORK, LOCAL):
    d.mkdir(parents=True, exist_ok=True)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP_DTYPE = torch.float16
MODEL_NAME = 'mobilenetv4_conv_small.e2400_r224_in1k'
CFG = dict(decode_threads=4, teacher_batch=64)
FRESH = globals().get('FRESH') or dict(name='UADFV', archive='rgb/UADFV.zip', frames=32, expect_videos={0: 49, 1: 49})
WITH_TEACHER = globals().get('WITH_TEACHER', True)
ALLOW_PARTIAL = globals().get('ALLOW_PARTIAL', False)       # tests only: score whatever checkpoints exist
# TCFG_FROM_PAPER_NOTEBOOK
SEEDS4 = (123, 456, 789, 2026)
DEFAULT_PLAN = (                                            # (arm, seeds, where the run folder lives)
    [(a, SEEDS4, 'paper') for a in ('E0', 'KD', 'BAKD')]
    + [(a, (123, 456, 789), 'paper') for a in ('SBI', 'DEG', 'RES320')]
    + [(a, (2026,), 'addendum') for a in ('SBI', 'DEG', 'RES320')]
    + [(a, SEEDS4, 'addendum') for a in ('LS', 'EffB0', 'EffB0-KD', 'KD-logit', 'KD-feat', 'KD-nogate')])
PLAN = globals().get('PLAN') or DEFAULT_PLAN
ARCH = lambda arm: 'efficientnet_b0' if arm.startswith('EffB0') else MODEL_NAME
SIZE = lambda arm: 320 if arm == 'RES320' else 224          # RES320 upsamples the 256 px crops (as in training)
model_name = lambda arm, seed: f'{arm}#s{seed}'

# HELPERS_FROM_PAPER_NOTEBOOK
# CORE_INSERTED_BY_BUILDER

# %% md models
### 2. Models and preprocessing (same definitions as the paper run)

# %% code models
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)     # ImageNet statistics of both backbones
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
CROP = dict(crop_scale=(0.8, 1.0))                                               # unused here (train=False)
CFG.update(CROP)


class Deploy(nn.Module):
    """Inference model: backbone + binary head only (no projector)."""
    def __init__(self, state, arch=MODEL_NAME):
        super().__init__()
        self.net = timm.create_model(arch, pretrained=False, num_classes=1)
        self.net.load_state_dict(state)
    def forward(self, x):
        return self.net(x).flatten()


# GPU_VIEW_FROM_PAPER_NOTEBOOK

try:
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import CLIPVisionConfig, CLIPVisionModel
except ImportError:
    assert not WITH_TEACHER, 'huggingface_hub, safetensors and transformers are needed for the teacher'
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEVICE).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEVICE).view(1, 3, 1, 1)
# TEACHER_FROM_PAPER_NOTEBOOK


def find_run(arm, seed, where):
    base = EVAL_WORK if where == 'paper' else ADD_WORK
    found = [p for p in (base/'runs').glob(f'{arm}_s{seed}_*') if (p/'best.pt').is_file() and (p/'completed.json').is_file()]
    assert len(found) <= 1, f'{arm} seed {seed}: several finished runs in {base}: {[p.name for p in found]}'
    return found[0] if found else None


RUNS = {}                                                     # column name -> (arm, seed, folder)
MISSING = []
for arm, seeds, where in PLAN:
    for s in seeds:
        p = find_run(arm, s, where)
        (RUNS.__setitem__(f'{model_name(arm, s)}@best', (arm, s, p)) if p else MISSING.append(f'{arm} s{s} ({where})'))

# %% md preflight
### 3. Pre-flight and the UADFV frame list (written and hash-locked before any score exists)
Checks that every planned checkpoint and the UADFV archive are present, discovers the archive layout, and stops with a printed sample if the layout or the video counts differ from what the pre-specification expects (49 real, 49 fake videos). Then 32 evenly spaced frames per video are fixed in `fresh_UADFV_rows.json`; its SHA-256, the archive's SHA-256 and the counts go to `fresh_lock.json`. A later run re-checks the hashes and refuses to continue if anything changed.

# %% code preflight
problems = []
if MISSING and not ALLOW_PARTIAL:
    problems.append(f'{len(MISSING)} planned checkpoints missing: {MISSING[:8]}')
ZIP_REL = FRESH['archive']
ZIP_SRC = ROOT/ZIP_REL
if not ZIP_SRC.is_file():
    problems.append(f'archive missing on Drive: {ZIP_SRC}')


def discover(zip_path):
    """Frames of a DeepfakeBench-style archive: every image that is not a mask or a landmark file; the video is the
    folder holding the frames (or its parent when that folder is called 'frames'); label 1 if a path component says
    'fake', 0 if it says 'real'."""
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
    rows, unlabeled = [], []
    for n in names:
        low = n.lower()
        if not low.endswith(('.png', '.jpg', '.jpeg')) or '/masks/' in low or '/mask/' in low or '/landmarks/' in low:
            continue
        d = n.rsplit('/', 1)[0]
        video = d if PurePosixPath(d).name.lower() != 'frames' else d.rsplit('/', 1)[0]
        comps = low.split('/')[:-1]
        lab = 1 if any('fake' in c for c in comps) else 0 if any('real' in c for c in comps) else None
        if lab is None:
            unlabeled.append(n); continue
        rows.append(dict(archive=ZIP_REL, member=n, video=video, label=lab))
    return rows, unlabeled, names


ALL_ROWS = None
if ZIP_SRC.is_file():
    ALL_ROWS, unlabeled, names = discover(ZIP_SRC)
    cnt = pd.DataFrame(ALL_ROWS).groupby('label').video.nunique().to_dict() if ALL_ROWS else {}
    print(f'{ZIP_REL}: {len(names)} members, {len(ALL_ROWS)} frames, videos per class {cnt}; first members: {names[:4]}')
    if unlabeled:
        problems.append(f'{len(unlabeled)} images with no real/fake in their path, e.g. {unlabeled[:3]}')
    if cnt != FRESH['expect_videos']:
        problems.append(f'video counts {cnt} differ from the pre-specified {FRESH["expect_videos"]}')
if problems:
    print('PRE-FLIGHT FAILED:'); [print(' -', p) for p in problems]
    raise SystemExit('fix the items above (paste this output) before scoring')

ROWS = even_frames(ALL_ROWS, FRESH['frames'])
rows_text = json.dumps(ROWS, sort_keys=True, separators=(',', ':'))
rows_sha = hashlib.sha256(rows_text.encode()).hexdigest()
LOCK_PATH, ROWS_PATH = WORK/'fresh_lock.json', WORK/f'fresh_{FRESH["name"]}_rows.json'
zip_sha = file_hash(ZIP_SRC)
if LOCK_PATH.is_file():
    lock = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
    assert lock['rows_sha256'] == rows_sha and lock['archive_sha256'] == zip_sha, 'frame list or archive changed since the lock was written'
    print('lock re-checked:', rows_sha[:12])
else:
    atomic_json(ROWS_PATH, ROWS)
    lock = dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), dataset=FRESH['name'], archive=ZIP_REL, archive_sha256=zip_sha,
                rows_sha256=rows_sha, videos=int(pd.DataFrame(ROWS).video.nunique()), frames=len(ROWS),
                videos_per_class={int(k): int(v) for k, v in pd.DataFrame(ROWS).groupby('label').video.nunique().items()},
                frames_per_video=FRESH['frames'], checkpoints=sorted(RUNS))
    atomic_json(LOCK_PATH, lock)
    print('lock written before scoring:', json.dumps({k: v for k, v in lock.items() if k != 'checkpoints'}))
print(f'PRE-FLIGHT OK: {len(ROWS)} frames, {len(RUNS)} checkpoints' + (f' ({len(MISSING)} missing, partial mode)' if MISSING else ''))

# %% md score
### 4. Score every checkpoint (and the GenD teacher) on the locked frames
The archive is read once; every frame is decoded by a direct PIL bilinear resize to each model's own input size (224, or 320 for RES320), exactly as in the paper run's evaluation. Resumes: columns already in `UADFV.csv.gz` are skipped.

# %% code score
OUT_CSV = WORK/f'{FRESH["name"]}.csv.gz'
old = pd.read_csv(OUT_CSV) if OUT_CSV.is_file() else None
if old is not None:
    assert list(old.member) == [r['member'] for r in ROWS], 'existing prediction file uses another frame list'
todo = [c for c in sorted(RUNS) if old is None or c not in old.columns]
want_teacher = WITH_TEACHER and (old is None or 'GenD_teacher' not in old.columns)
print(f'scoring {len(todo)} checkpoints' + (' + teacher' if want_teacher else '') + f' (already scored: {0 if old is None else len(old.columns) - 3})')
if todo or want_teacher:
    local_zip = LOCAL/f'{FRESH["name"]}.zip'
    if not local_zip.is_file() or local_zip.stat().st_size != ZIP_SRC.stat().st_size:
        copy_atomic(ZIP_SRC, local_zip)
    MODELS = {}
    for c in todo:
        arm, seed, path = RUNS[c]
        MODELS[c] = Deploy(torch.load(path/'best.pt', map_location='cpu', weights_only=True), ARCH(arm)).to(DEVICE).to(
            memory_format=torch.channels_last).eval()
    SCORE = load_teacher() if want_teacher else None
    sizes = tuple(sorted({SIZE(RUNS[c][0]) for c in todo} | {224}))
    preds = {c: np.full(len(ROWS), np.nan, dtype=np.float32) for c in todo + (['GenD_teacher'] if want_teacher else [])}
    buf_i, buf_x = [], []

    @torch.inference_mode()
    def flush():
        if not buf_i:
            return
        batch = {s: np.stack([a[s] for a in buf_x]).transpose(0, 3, 1, 2) for s in sizes}
        with torch.autocast(DEVICE, dtype=AMP_DTYPE, enabled=DEVICE == 'cuda'):
            for c, m in MODELS.items():
                s = SIZE(RUNS[c][0])
                preds[c][buf_i] = m(gpu_view(batch[s], False, size=s)).float().sigmoid().cpu().numpy()
        if SCORE is not None:
            preds['GenD_teacher'][buf_i] = SCORE(batch[224])[0].sigmoid().numpy()
        buf_i.clear(); buf_x.clear()

    for i, arr, _ in decoded(local_zip, ROWS, sizes, False):
        buf_i.append(i); buf_x.append(arr)
        if len(buf_i) == 256:
            flush()
    flush()
    new = pd.DataFrame(preds)
    assert np.isfinite(new.values).all(), 'a prediction is missing or not finite'
    frame = pd.DataFrame(dict(member=[r['member'] for r in ROWS], video=[r['video'] for r in ROWS], label=[r['label'] for r in ROWS]))
    frame = pd.concat([frame, new], axis=1) if old is None else old.merge(pd.concat([frame, new], axis=1), on=['member', 'video', 'label'])
    tmp = LOCAL/'fresh_scores.csv.gz'; frame.to_csv(tmp, index=False); copy_atomic(tmp, OUT_CSV)
    print('wrote', OUT_CSV.name, frame.shape)
else:
    print('SKIP (fully scored)')

# %% md stats
### 5. Descriptive statistics (exploratory; rules in the addendum-3 pre-specification)
Video AUROC per checkpoint (mean frame probability over the 32 frames), then differences paired by seed with 90 % t-intervals read against the ±1.5-point margin, and — because UADFV has only 98 videos — a stratified bootstrap over videos (2,000 draws) of the difference between seed-averaged AUROCs. UADFV is old and often saturated; if E0 reaches 97 or more it is reported as unable to discriminate.

# %% code stats
FR = pd.read_csv(OUT_CSV)
COLS = [c for c in FR.columns if c not in ('member', 'video', 'label')]
VT = video_table(FR, COLS)
y = VT.label.values
AUC = {c: 100 * auc(y, VT[c].values) for c in COLS}
arm_seeds = lambda arm: sorted(int(c.split('#s')[1].split('@')[0]) for c in COLS if c.startswith(arm + '#s'))


def paired(a, b):
    ss = sorted(set(arm_seeds(a)) & set(arm_seeds(b)))
    if len(ss) < 2:
        return None
    d = np.array([AUC[f'{a}#s{s}@best'] - AUC[f'{b}#s{s}@best'] for s in ss])
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    h = float(_st.t.ppf(0.95, len(d) - 1) * se)
    lo, hi = m - h, m + h
    reading = 'above margin' if lo > 1.5 else 'within margin' if (lo > -1.5 and hi < 1.5) else 'below -margin' if hi < -1.5 else 'crosses margin'
    return dict(seeds=ss, mean=m, ci90=[lo, hi], excludes_zero=bool(lo > 0 or hi < 0), reading=reading, per_seed=[float(x) for x in d])


def boot(a, b, draws=None, seed=6207):
    draws = draws or globals().get('BOOT_DRAWS', 2000)           # tests lower this
    ss = sorted(set(arm_seeds(a)) & set(arm_seeds(b)))
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    A = np.stack([VT[f'{a}#s{s}@best'].values for s in ss]); B = np.stack([VT[f'{b}#s{s}@best'].values for s in ss])
    out = []
    for _ in range(draws):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        out.append(100 * (np.mean([roc_auc_score(y[idx], r[idx]) for r in A]) - np.mean([roc_auc_score(y[idx], r[idx]) for r in B])))
    return [float(np.percentile(out, 5)), float(np.percentile(out, 95))]


CONTRASTS = [('KD', 'E0'), ('BAKD', 'E0'), ('SBI', 'E0'), ('DEG', 'E0'), ('RES320', 'E0'), ('KD-logit', 'E0'), ('KD-feat', 'E0'),
             ('KD-nogate', 'E0'), ('LS', 'E0'), ('EffB0', 'E0'), ('EffB0-KD', 'E0'), ('KD', 'LS'), ('KD-logit', 'KD'),
             ('KD-nogate', 'KD'), ('EffB0-KD', 'EffB0'), ('KD', 'EffB0')]
R = dict(note='exploratory (addendum 3b); video-level AUROC in points on UADFV, 32 frames', dataset=FRESH['name'],
         videos=int(len(VT)), videos_per_class={int(k): int(v) for k, v in VT.groupby('label').size().items()},
         rows_sha256=lock['rows_sha256'], per_checkpoint={c: AUC[c] for c in COLS},
         mean_auc={a: float(np.mean([AUC[f'{a}#s{s}@best'] for s in arm_seeds(a)])) for a in sorted({c.split('#')[0] for c in COLS if '#s' in c})},
         teacher_auc=AUC.get('GenD_teacher'), contrasts={})
for a, b in CONTRASTS:
    r = paired(a, b)
    if r is not None:
        r['video_bootstrap_ci90'] = boot(a, b)
        R['contrasts'][f'{a} - {b}'] = r
e0 = R['mean_auc'].get('E0')
R['saturated'] = None if e0 is None else bool(e0 >= 97)
atomic_json(WORK/'fresh_results.json', R)
md = [f'# Addendum 3b — {FRESH["name"]} (exploratory)', '', f'{R["videos"]} videos {R["videos_per_class"]}; video-level AUROC (%), mean over seeds', '',
      '| arm | mean AUROC |', '|---|---|'] + [f'| {a} | {v:.2f} |' for a, v in R['mean_auc'].items()]
md += ['', f'teacher AUROC: {R["teacher_auc"]}', f'saturation (E0 ≥ 97): {R["saturated"]}', '',
       '| contrast | n | Δ points [90 % t-interval] | reading | bootstrap over videos [90 %] |', '|---|---|---|---|---|']
for k, v in R['contrasts'].items():
    md.append(f'| {k} | {len(v["seeds"])} | {v["mean"]:+.2f} [{v["ci90"][0]:.2f}, {v["ci90"][1]:.2f}] | {v["reading"]} | '
              f'[{v["video_bootstrap_ci90"][0]:.2f}, {v["video_bootstrap_ci90"][1]:.2f}] |')
(WORK/'fresh_tables.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print('\n'.join(md))
print('\nFRESH BENCHMARK COMPLETE')
