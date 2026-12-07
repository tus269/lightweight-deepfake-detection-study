# %% md setup
### 1. Environment, Drive and configuration
Nothing is trained. Stage 1 (pre-flight, face crops, lock, audit) needs only CPUs; stage 2 (scoring) needs a **T4 GPU**. On a CPU runtime the notebook stops cleanly after stage 1; rerun it on a T4 and it resumes at stage 2. It reads `work/BAKD_eval`, `work/BAKD_addendum`, `work/BAKD_addendum5`, `work/BAKD_addendum6`, `work/BAKD_addendum7`, `work/BAKD_addendum10`, `ckpt_best.pth` and `heldout_new/DF26.tar` read only and writes only to its own folder.

# %% code setup
%pip -q install --no-cache-dir timm==1.0.31 transformers==4.56.2 scikit-learn
import os, io, re, gc, sys, json, math, time, random, shutil, hashlib, zipfile, tarfile, collections, subprocess
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path, PurePosixPath
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import timm, cv2
from scipy import stats as _st
from sklearn.metrics import roc_auc_score

MODE = 'full'
DRY_RUN = MODE == 'addendum11_dryrun'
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
EVAL_WORK, ADD_WORK = ROOT/'work/BAKD_eval', ROOT/'work/BAKD_addendum'                      # read only
WHERE = dict(paper=EVAL_WORK, addendum=ADD_WORK, addendum5=ROOT/'work/BAKD_addendum5', addendum6=ROOT/'work/BAKD_addendum6',
             addendum7=ROOT/'work/BAKD_addendum7', addendum10=ROOT/'work/BAKD_addendum10')    # read only
WORK = globals().get('WORK') or ROOT/('work/BAKD_addendum11_dryrun' if DRY_RUN else 'work/BAKD_addendum11')
LOCAL = globals().get('LOCAL') or Path('/content/bakd_a11_dryrun' if DRY_RUN else '/content/bakd_a11')
for d in (WORK, LOCAL):
    d.mkdir(parents=True, exist_ok=True)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP_DTYPE = torch.float16
MODEL_NAME = 'mobilenetv4_conv_small.e2400_r224_in1k'
MNV3_ARCH = 'mobilenetv3_large_100'
FROZEN_CODE_SIG = '68cc3de2c292'                              # code signature of the paper run (its eval folder)
CFG = dict(decode_threads=4, teacher_batch=64, crop_workers=os.cpu_count() or 2, shard_videos=200, score_group=24, batch=256)
CFG.update(globals().get('CFG_OVERRIDE') or {})
# Pre-specification (frozen 2026-12-07): input/ideas/lightweight-negative-analysis-addendum-11.md
DF26 = dict(archive='heldout_new/DF26.tar', bytes=3576381440, revision='a0f2408b74048faf13b1a26e05be768789a2a29e',
            expect=dict(real=271, fake=2420, generators=10), first_release='2026-09-07')
DF26.update(globals().get('DF26_OVERRIDE') or {})
FRAMES, SKIP_S = 32, 0.5                                      # 32 evenly spaced frames after the first 0.5 s
CROP = dict(scale=1.3, size=256, downscale=2, upsample=1, resize='PIL bilinear', fmt='PNG', downscale_interp='cv2.INTER_AREA')
UNRELIABLE_FRAC, CONFOUND_SEP = 0.05, 0.75
DRY_VIDEOS = dict(fake_per_generator=2, real=12)               # dry run only
SEEDS4, SEEDS_A7 = (123, 456, 789, 2026), (101, 202, 303, 404)
DEFAULT_PLAN = (                                               # (arm, seeds, where the run folder lives); fixed before scoring
    [(a, SEEDS4, 'paper') for a in ('E0', 'KD', 'BAKD')]
    + [(a, (123, 456, 789), 'paper') for a in ('SBI', 'DEG', 'RES320')]
    + [(a, (2026,), 'addendum') for a in ('SBI', 'DEG', 'RES320')]
    + [(a, SEEDS4, 'addendum') for a in ('KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD')]
    + [('KD-logit-nogate', SEEDS4, 'addendum5')]
    + [(a, SEEDS4, 'addendum6') for a in ('MNV3', 'MNV3-KD')]
    + [(a, SEEDS_A7, 'addendum7') for a in ('E0', 'KD', 'BAKD', 'SBI')]
    + [(a, SEEDS4, 'addendum10') for a in ('E0-S', 'KDL-G', 'KDL-FA')])
OPTIONAL = {'addendum10'}                                      # scored only if all its runs are complete
DRY_PLAN = [('E0', (123, 456), 'paper'), ('KD', (123, 456), 'paper'), ('RES320', (123, 456), 'paper'),
            ('EffB0', (123, 456), 'addendum'), ('MNV3', (123, 456), 'addendum6')]
PLAN = globals().get('PLAN') or (DRY_PLAN if DRY_RUN else DEFAULT_PLAN)
WITH_TEACHERS = globals().get('WITH_TEACHERS', True)
ALLOW_PARTIAL = globals().get('ALLOW_PARTIAL', False)          # tests only
ARCH = lambda arm: 'efficientnet_b0' if arm.startswith('EffB0') else MNV3_ARCH if arm.startswith('MNV3') else MODEL_NAME
SIZE = lambda arm: 320 if arm == 'RES320' else 224             # RES320 upsamples the 256 px crops (as in training)
model_name = lambda arm, seed: f'{arm}#s{seed}'
BOOT_DRAWS = globals().get('BOOT_DRAWS', 2000)

# TCFG_FROM_PAPER_NOTEBOOK
# FA_DICT_FROM_ADDENDUM10
# HELPERS_FROM_PAPER_NOTEBOOK
# CORE_INSERTED_BY_BUILDER
A11_STATS_SRC = None   # A11_STATS_INSERTED_BY_BUILDER
STATS = {'__name__': 'addendum11_stats'}
exec(compile(A11_STATS_SRC, 'addendum11_stats.py', 'exec'), STATS)
VERSIONS = dict(python=sys.version.split()[0], torch=torch.__version__, timm=timm.__version__, cv2=cv2.__version__,
                PIL=Image.__version__, numpy=np.__version__, device=DEVICE)
print(MODE, VERSIONS)

# %% md models
### 2. Models and preprocessing (same definitions as the paper run)
Students: backbone + binary head, PIL bilinear resize of the 256 px crop to the model's input size, ImageNet normalisation. Teachers: GenD (pinned Hugging Face revision, as in the paper run) and Forensics Adapter (official checkpoint on Drive, official code at a pinned commit, as in addendum 10).

# %% code models
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
CFG.update(crop_scale=(0.8, 1.0))                              # unused here (train=False)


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
    assert not WITH_TEACHERS, 'huggingface_hub, safetensors and transformers are needed for the teachers'
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEVICE).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEVICE).view(1, 3, 1, 1)
# TEACHER_FROM_PAPER_NOTEBOOK
# FA_LOADER_FROM_ADDENDUM10


def find_runs(arm, seed, where):
    return sorted(p for p in (WHERE[where]/'runs').glob(f'{arm}_s{seed}_*')
                  if (p/'best.pt').is_file() and (p/'completed.json').is_file())


RUNS, MISSING, DUPES = {}, [], []                              # column name -> (arm, seed, folder)
for arm, seeds, where in PLAN:
    for s in seeds:
        found = find_runs(arm, s, where)
        if len(found) > 1:
            DUPES.append(f'{arm} s{s} ({where}): {[p.name for p in found]}')
        if found:
            RUNS[f'{model_name(arm, s)}@best'] = (arm, s, found[0], where)
        else:
            MISSING.append((arm, s, where))
A10_COMPLETE = not any(w == 'addendum10' for _, _, w in MISSING)
if not A10_COMPLETE:                                           # pre-specified: left out unless all its runs are complete
    RUNS = {k: v for k, v in RUNS.items() if v[3] != 'addendum10'}
print(f'{len(RUNS)} checkpoints planned; addendum 10 complete: {A10_COMPLETE}; missing: {len(MISSING)}')

# %% md preflight
### 3. Pre-flight (nothing is written to Drive if it fails)
Checks the paper run's code signature, every planned checkpoint, the DF26 archive (size; its SHA-256 goes into the lock), the face detector, the date of the pinned GenD revision, and Drive space. The archive is copied to the VM, its members are listed and counted (271 real and 2,420 fake videos from ten generators; the `frames/` keyframes are ignored), and the videos are extracted to local disk. It stops with a printed sample if anything differs.

# %% code preflight
problems = []
need = lambda ok, msg: ok or problems.append(msg)
need((EVAL_WORK/'eval'/FROZEN_CODE_SIG).is_dir(), f'paper-run code signature {FROZEN_CODE_SIG}: eval folder missing')
_req_missing = [f'{a} s{s} ({w})' for a, s, w in MISSING if w not in OPTIONAL]
need(not _req_missing or ALLOW_PARTIAL, f'{len(_req_missing)} planned checkpoints missing: {_req_missing[:8]}')
need(not DUPES, f'several finished runs for one arm and seed: {DUPES[:4]}')
TAR_SRC = ROOT/DF26['archive']
need(TAR_SRC.is_file() and TAR_SRC.stat().st_size == DF26['bytes'],
     f'{TAR_SRC} missing or not {DF26["bytes"]} bytes')
if WITH_TEACHERS:
    need((ROOT/FA['path']).is_file(), f'Forensics Adapter checkpoint missing: {ROOT/FA["path"]}')
if globals().get('DETECTOR') is None:                          # tests inject a stub; Colab uses dlib HOG (pip package)
    try:
        import dlib
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'dlib'], check=True)
        import dlib
    _hog = dlib.get_frontal_face_detector()
    def DETECTOR(img):                                         # RGB uint8 -> [(left, top, right, bottom)]
        return [(r.left(), r.top(), r.right(), r.bottom()) for r in _hog(img, CROP['upsample'])]
    VERSIONS['dlib'] = dlib.__version__
    DETECTOR_NAME = 'dlib.get_frontal_face_detector (HOG)'
else:
    DETECTOR_NAME = globals().get('DETECTOR_NAME', 'test stub')
# Independence: date of the pinned GenD revision against DF26's first release.
GEND_DATE = globals().get('GEND_DATE')
if GEND_DATE is None:
    try:
        from huggingface_hub import HfApi
        _c = next(c for c in HfApi().list_repo_commits(TCFG['id']) if c.commit_id == TCFG['revision'])
        GEND_DATE = _c.created_at.date().isoformat()
    except Exception as e:                                     # recorded as unknown, not a stop
        print('GenD revision date unavailable:', repr(e)[:200]); GEND_DATE = 'unknown'
GEND_INDEPENDENT = None if GEND_DATE == 'unknown' else GEND_DATE < DF26['first_release']
DRIVE_FREE_GB = shutil.disk_usage(WORK).free / 1024**3
need(DRIVE_FREE_GB > globals().get('MIN_FREE_GB', 2 if DRY_RUN else 15), f'Drive has {DRIVE_FREE_GB:.1f} GB free; the crops need about 12 GB')
if problems:
    print('PRE-FLIGHT FAILED:'); [print(' -', p) for p in problems]
    raise SystemExit('fix the items above (paste this output) before continuing')

LOCAL_TAR = LOCAL/'DF26.tar'
if not LOCAL_TAR.is_file() or LOCAL_TAR.stat().st_size != TAR_SRC.stat().st_size:
    t0 = time.time(); copy_atomic(TAR_SRC, LOCAL_TAR); print(f'copied DF26.tar in {(time.time() - t0) / 60:.1f} min')
ARCHIVE_SHA = file_hash(LOCAL_TAR)


def parse_member(name):
    """real/{scenario}/{video}.mp4 -> (0, scenario, ''); fake/{scenario}/{generator}/{video}.mp4 -> (1, scenario, generator).
    Anything else (keyframes under frames/, metadata) -> None. A leading folder (e.g. DF26/) is allowed."""
    comps = PurePosixPath(name).parts
    if not name.lower().endswith('.mp4') or 'frames' in comps or '..' in comps:
        return None
    for i, c in enumerate(comps):
        if c == 'real' and len(comps) - i == 3:
            return 0, comps[i + 1], '', '/'.join(comps[i:])
        if c == 'fake' and len(comps) - i == 4:
            return 1, comps[i + 1], comps[i + 2], '/'.join(comps[i:])
    return None


with tarfile.open(LOCAL_TAR) as _t:
    MEMBERS = [m for m in _t.getmembers() if m.isfile()]
VIDEOS, _odd = [], []
for m in MEMBERS:
    p = parse_member(m.name)
    if p is None:
        if m.name.lower().endswith('.mp4') and 'frames' not in PurePosixPath(m.name).parts:
            _odd.append(m.name)
        continue
    VIDEOS.append(dict(member=m.name, key=p[3], label=p[0], scenario=p[1], generator=p[2], bytes=int(m.size)))
VIDEOS.sort(key=lambda v: v['key'])
_cnt = dict(real=sum(v['label'] == 0 for v in VIDEOS), fake=sum(v['label'] == 1 for v in VIDEOS),
            generators=len({v['generator'] for v in VIDEOS if v['label'] == 1}))
print(f'DF26.tar: {len(MEMBERS)} files, {_cnt}; first members: {[m.name for m in MEMBERS[:4]]}')
print('per generator:', dict(collections.Counter(v['generator'] for v in VIDEOS if v['label'] == 1)))
need(_cnt == DF26['expect'], f'counts {_cnt} differ from the pre-specified {DF26["expect"]}')
need(not _odd, f'{len(_odd)} videos outside real/ and fake/: {_odd[:3]}')
need(len({v['key'] for v in VIDEOS}) == len(VIDEOS), 'duplicate video keys')
LOCK_PATH, RECEIPT = WORK/'df26_lock.json', WORK/'df26_lock_receipt.json'
if LOCK_PATH.is_file():
    need(json.loads(LOCK_PATH.read_text(encoding='utf-8'))['archive_sha256'] == ARCHIVE_SHA, 'DF26.tar differs from the locked archive')
if problems:
    print('PRE-FLIGHT FAILED:'); [print(' -', p) for p in problems]
    raise SystemExit('fix the items above (paste this output) before continuing')
if DRY_RUN:                                                    # a few videos per generator, never the full set
    _by = collections.defaultdict(list)
    for v in VIDEOS:
        _by[v['generator'] if v['label'] else 'real'].append(v)
    VIDEOS = sorted([v for g, vs in _by.items() for v in vs[:(DRY_VIDEOS['real'] if g == 'real' else DRY_VIDEOS['fake_per_generator'])]],
                    key=lambda v: v['key'])
VID_DIR = LOCAL/'videos'
with tarfile.open(LOCAL_TAR) as _t:
    for v in VIDEOS:
        dst = VID_DIR/v['key']
        if not (dst.is_file() and dst.stat().st_size == v['bytes']):
            dst.parent.mkdir(parents=True, exist_ok=True)
            with _t.extractfile(v['member']) as src, open(dst, 'wb') as out:
                shutil.copyfileobj(src, out)
print(f'PRE-FLIGHT OK: {len(VIDEOS)} videos, {len(RUNS)} checkpoints, archive SHA-256 {ARCHIVE_SHA[:16]}, '
      f'GenD revision {GEND_DATE} (independent of DF26: {GEND_INDEPENDENT}), Drive free {DRIVE_FREE_GB:.0f} GB')

# %% md crop
### 4. Face crops and the lock (written before any model is scored)
OpenCV decodes each video in order; frames in the first 0.5 s are skipped and 32 evenly spaced frames are kept. dlib's HOG detector (one upsampling) runs on the frame downscaled by 2; the largest face is kept and its box mapped back. Crop: a square of 1.3 times the larger box side around the box centre, clipped to the frame, PIL-bilinear resized to 256 px, PNG. A frame without a face borrows the box of the nearest frame with one; a video with no face is excluded. Crops go to Drive in shards of 200 videos (the cell resumes per shard). Then `df26_lock.json` records the archive SHA-256, the revision, every frame index, box, detected/borrowed flag and crop SHA-256, and the SHA-256 of each shard; its hash goes into the write-once `df26_lock_receipt.json`. A later session re-checks both and stops if anything changed.

# %% code crop
SHARD_DIR = WORK/'crops'


def frame_plan(n, fps):
    """Indices of the kept frames: skip t < SKIP_S, then FRAMES evenly spaced (the paper's even_frames rule)."""
    start = math.ceil(SKIP_S * fps - 1e-9)
    m = n - start
    if m <= 0:
        return []
    k = min(FRAMES, m)
    idx = [0] if k == 1 else sorted({round(i * (m - 1) / (k - 1)) for i in range(k)})
    return [start + i for i in idx]


def crop_box(box, W, H):
    l, t, r, b = box
    cx, cy, side = (l + r) / 2, (t + b) / 2, CROP['scale'] * max(r - l, b - t)
    x0, y0 = max(0, int(round(cx - side / 2))), max(0, int(round(cy - side / 2)))
    x1, y1 = min(W, int(round(cx + side / 2))), min(H, int(round(cy + side / 2)))
    return x0, y0, x1, y1


def crop_video(key):
    cv2.setNumThreads(1)
    path = str(VID_DIR/key)
    cap = cv2.VideoCapture(path)
    fps, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = 0
    while cap.grab():                                          # count by decoding in order (the header count can be off)
        n += 1
    cap.release()
    idx = frame_plan(n, fps)
    meta = dict(key=key, n_frames=n, fps=float(fps), width=W, height=H, indices=idx)
    if not idx:
        return dict(meta, excluded=True, reason='no frame after 0.5 s'), []
    want, frames, cap, i = set(idx), {}, cv2.VideoCapture(path), 0
    while i <= idx[-1] and cap.grab():
        if i in want:
            ok, fr = cap.retrieve()
            if not ok:
                raise IOError(f'{key}: frame {i} could not be decoded')
            frames[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    if len(frames) != len(idx):
        raise IOError(f'{key}: {len(frames)} of {len(idx)} frames decoded')
    d = CROP['downscale']
    raw = []
    for i in idx:
        small = cv2.resize(frames[i], (W // d, H // d), interpolation=cv2.INTER_AREA)
        faces = DETECTOR(small)
        if faces:
            l, t, r, b = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
            raw.append([int(l * d), int(t * d), int(r * d), int(b * d)])
        else:
            raw.append(None)
    detected = [b is not None for b in raw]
    if not any(detected):
        return dict(meta, excluded=True, reason='no face in any frame', detected=detected), []
    have = [j for j, ok in enumerate(detected) if ok]
    boxes = [raw[j] if raw[j] is not None else raw[min(have, key=lambda h: (abs(h - j), h))] for j in range(len(idx))]
    pngs, shas, crops = [], [], []
    for j, i in enumerate(idx):
        x0, y0, x1, y1 = crop_box(boxes[j], W, H)
        im = Image.fromarray(frames[i][y0:y1, x0:x1]).resize((CROP['size'], CROP['size']), Image.BILINEAR)
        buf = io.BytesIO(); im.save(buf, format='PNG'); b = buf.getvalue()
        pngs.append(b); shas.append(hashlib.sha256(b).hexdigest()); crops.append([x0, y0, x1, y1])
    return dict(meta, excluded=False, boxes=boxes, detected=detected, crop_boxes=crops, crop_sha256=shas,
                png_bytes=[len(b) for b in pngs]), pngs


def shard_name(k):
    return f'shard_{k:03d}'


KEYS = [v['key'] for v in VIDEOS]
SHARDS = [KEYS[i:i + CFG['shard_videos']] for i in range(0, len(KEYS), CFG['shard_videos'])]
t0 = time.time()
for k, keys in enumerate(SHARDS):
    zdst, mdst = SHARD_DIR/f'{shard_name(k)}.zip', SHARD_DIR/f'{shard_name(k)}.json'
    if zdst.is_file() and mdst.is_file():
        continue
    if LOCK_PATH.is_file():
        raise IOError(f'{zdst.name} is missing but the lock exists: the locked crops changed')
    zloc = LOCAL/'shards'/zdst.name; zloc.parent.mkdir(parents=True, exist_ok=True)
    metas = []
    pool = get_context('fork').Pool(CFG['crop_workers']) if CFG['crop_workers'] > 1 else None
    try:
        it = pool.imap(crop_video, keys) if pool else map(crop_video, keys)
        with zipfile.ZipFile(zloc, 'w', compression=zipfile.ZIP_STORED) as z:
            for meta, pngs in it:
                for j, b in enumerate(pngs):
                    z.writestr(f'{meta["key"]}/{j:02d}.png', b)
                metas.append(meta)
    finally:
        if pool:
            pool.close(); pool.join()
    copy_atomic(zloc, zdst)
    atomic_json(mdst, dict(shard=zdst.name, sha256=file_hash(zloc), videos=metas))
    print(f'{zdst.name}: {len(keys)} videos, {sum(not m["excluded"] for m in metas)} with faces, '
          f'{(time.time() - t0) / 60:.1f} min so far')

SHARD_META = {shard_name(k): json.loads((SHARD_DIR/f'{shard_name(k)}.json').read_text(encoding='utf-8')) for k in range(len(SHARDS))}
VMETA = {m['key']: dict(m, shard=s) for s, sm in SHARD_META.items() for m in sm['videos']}
assert sorted(VMETA) == sorted(KEYS), 'shard metadata does not cover the video list'


def exclusion_report(videos, vmeta):
    """Excluded videos per class and generator; a generator subset (its fakes + the reals of its scenarios) with more
    than UNRELIABLE_FRAC excluded is unreliable."""
    ex = {v['key'] for v in videos if vmeta[v['key']]['excluded']}
    by = collections.defaultdict(lambda: [0, 0])
    for v in videos:
        g = v['generator'] or 'real'
        by[g][0] += 1; by[g][1] += v['key'] in ex
    unreliable, frac = [], {}
    for g in sorted({v['generator'] for v in videos if v['label'] == 1}):
        scn = {v['scenario'] for v in videos if v['generator'] == g}
        mem = [v for v in videos if v['generator'] == g or (v['label'] == 0 and v['scenario'] in scn)]
        frac[g] = sum(v['key'] in ex for v in mem) / len(mem)
        if frac[g] > UNRELIABLE_FRAC:
            unreliable.append(g)
    return dict(excluded=sorted(ex), per_group={g: dict(videos=a, excluded=b) for g, (a, b) in sorted(by.items())},
                subset_excluded_fraction=frac, unreliable=unreliable)


EXCL = exclusion_report(VIDEOS, VMETA)
if LOCK_PATH.is_file():
    LOCK = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
    assert RECEIPT.is_file() and json.loads(RECEIPT.read_text(encoding='utf-8'))['lock_sha'] == file_hash(LOCK_PATH), \
        'df26_lock.json differs from its receipt'
    assert LOCK['archive_sha256'] == ARCHIVE_SHA, 'DF26.tar differs from the locked archive'
    assert {s: m['sha256'] for s, m in SHARD_META.items()} == LOCK['shards'], 'crop shards differ from the lock'
    assert [v['key'] for v in LOCK['videos']] == KEYS, 'video list differs from the lock'
    print('lock re-checked:', file_hash(LOCK_PATH)[:16])
else:
    LOCK = dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), mode=MODE, dataset='DF26', hf_repo='DF26/DF26', revision=DF26['revision'],
                archive=DF26['archive'], archive_bytes=DF26['bytes'], archive_sha256=ARCHIVE_SHA,
                members_sha256=digest(sorted((m.name, int(m.size)) for m in MEMBERS)),
                frames=FRAMES, skip_seconds=SKIP_S, crop=CROP, detector=DETECTOR_NAME, versions=VERSIONS,
                gend_revision=TCFG['revision'], gend_revision_date=GEND_DATE, gend_independent=GEND_INDEPENDENT,
                shards={s: m['sha256'] for s, m in SHARD_META.items()}, exclusions=EXCL,
                checkpoints=sorted(RUNS), addendum10_complete=A10_COMPLETE,
                videos=[dict(v, **{k: VMETA[v['key']][k] for k in VMETA[v['key']] if k != 'key'}) for v in VIDEOS])
    atomic_json(LOCK_PATH, LOCK)
    atomic_json(RECEIPT, dict(lock_sha=file_hash(LOCK_PATH), created=LOCK['created'], mode=MODE, archive_sha256=ARCHIVE_SHA))
    print('LOCK written before any scoring; LOCK_SHA =', file_hash(LOCK_PATH))
print(f'crops: {sum(len(v.get("crop_sha256", [])) for v in LOCK["videos"])} from {len(KEYS) - len(EXCL["excluded"])} videos; '
      f'excluded {len(EXCL["excluded"])}; unreliable subsets {EXCL["unreliable"]}; '
      f'borrowed boxes {sum(sum(not d for d in v.get("detected", [])) for v in LOCK["videos"] if not v["excluded"])}')

# %% md audit
### 5. Pipeline-confound audit (before scoring)
Video-level AUROC of three trivial features: mean PNG size of the 32 crops, source bit rate (bytes per second), and face box side. A subset (pooled, or one generator against the reals of its scenarios) is flagged as confounded if max(AUC, 1 − AUC) of any of them is at least 0.75; flagged subsets are secondary evidence. Source resolution is checked against 1280×720.

# %% code audit
AUDIT_PATH = WORK/'df26_audit.json'


def audit(lock):
    vs = [v for v in lock['videos'] if not v['excluded']]
    feat = pd.DataFrame(dict(
        key=[v['key'] for v in vs], label=[v['label'] for v in vs], scenario=[v['scenario'] for v in vs],
        generator=[v['generator'] for v in vs], png_bytes=[float(np.mean(v['png_bytes'])) for v in vs],
        bitrate=[v['bytes'] / (v['n_frames'] / v['fps']) if v['fps'] > 0 and v['n_frames'] > 0 else float('nan') for v in vs],
        box_side=[float(np.mean([max(b[2] - b[0], b[3] - b[1]) for b in v['boxes']])) for v in vs]))
    def sep(df):
        out = {}
        for c in ('png_bytes', 'bitrate', 'box_side'):
            a = auc(df.label.values, df[c].values)
            out[c] = dict(auc=a, sep=None if math.isnan(a) else max(a, 1 - a))
        out['flag'] = any(v['sep'] is not None and v['sep'] >= CONFOUND_SEP for v in out.values() if isinstance(v, dict))
        return out
    res = dict(rule=f'flag if max(AUC, 1-AUC) >= {CONFOUND_SEP} for mean PNG size, bit rate or box side', pooled=sep(feat), generators={})
    for g in sorted(set(feat.generator[feat.label == 1])):
        scn = set(feat.scenario[feat.generator == g])
        res['generators'][g] = sep(feat[(feat.generator == g) | ((feat.label == 0) & feat.scenario.isin(scn))])
    res['confounded'] = sorted(g for g, v in res['generators'].items() if v['flag'])
    res['pooled_confounded'] = res['pooled']['flag']
    res['resolution_not_1280x720'] = sorted(f'{v["key"]}: {v["width"]}x{v["height"]}' for v in lock['videos']
                                            if (v['width'], v['height']) != (1280, 720))
    res['lock_sha'] = file_hash(LOCK_PATH)
    return res


if AUDIT_PATH.is_file() and json.loads(AUDIT_PATH.read_text(encoding='utf-8'))['lock_sha'] == file_hash(LOCK_PATH):
    AUDIT = json.loads(AUDIT_PATH.read_text(encoding='utf-8')); print('audit read')
else:
    AUDIT = audit(LOCK); atomic_json(AUDIT_PATH, AUDIT)
print(json.dumps({'pooled': AUDIT['pooled'], 'confounded': AUDIT['confounded'],
                  'other resolutions': len(AUDIT['resolution_not_1280x720'])}, indent=1))
if DEVICE != 'cuda' and not globals().get('ALLOW_CPU_SCORING'):
    print('STAGE 1 COMPLETE (crops, lock, audit). Scoring needs a T4 GPU: rerun this notebook on a GPU runtime.')
    raise SystemExit('stage 1 complete; no GPU for stage 2')

# %% md score
### 6. Score every checkpoint and both teachers on the locked crops
Each shard is copied to the VM and its SHA-256 checked against the lock; every crop is decoded once per group of models with a direct PIL bilinear resize to each model's input size (224, 320 for RES320, 256 for Forensics Adapter), as in the paper run. Scores are saved per group of models, so the cell resumes after a lost session. In the dry run the student weights are re-initialised at random (the paths are exercised, no result exists) and teacher scores are only checked for finiteness.

# %% code score
SCORE_DIR = WORK/'scores'
SCORE_DIR.mkdir(parents=True, exist_ok=True)
assert json.loads(RECEIPT.read_text(encoding='utf-8'))['lock_sha'] == file_hash(LOCK_PATH), 'lock changed since its receipt'
assert AUDIT_PATH.is_file(), 'audit must exist before scoring'
ROWS = [dict(member=f'{v["key"]}/{j:02d}.png', shard=VMETA[v['key']]['shard'], video=v['key'], label=v['label'],
             scenario=v['scenario'], generator=v['generator'])
        for v in LOCK['videos'] if not v['excluded'] for j in range(len(v['indices']))]
MEMBER_LIST = [r['member'] for r in ROWS]


def scored_cols():
    out = {}
    for f in sorted(SCORE_DIR.glob('g*.csv.gz')):
        head = pd.read_csv(f, nrows=0).columns
        out.update({c: f for c in head if c != 'member'})
    return out


DONE = scored_cols()
todo = [c for c in sorted(RUNS) if c not in DONE]
GROUPS = [todo[i:i + CFG['score_group']] for i in range(0, len(todo), CFG['score_group'])]
if WITH_TEACHERS:
    GROUPS += [[t] for t in ('GenD_teacher', 'FA_teacher') if t not in DONE]
print(f'{len(DONE)} columns already scored; {len(GROUPS)} groups to score')
_checked = set()


def local_shard(name):
    dst = LOCAL/'shards'/f'{name}.zip'
    src = SHARD_DIR/f'{name}.zip'
    if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
        dst.parent.mkdir(parents=True, exist_ok=True); copy_atomic(src, dst)
    if name not in _checked:
        assert file_hash(dst) == LOCK['shards'][name], f'{name} differs from the lock'
        _checked.add(name)
    return dst


def load_student(c):
    arm, seed, path, _ = RUNS[c]
    m = Deploy(torch.load(path/'best.pt', map_location='cpu', weights_only=True), ARCH(arm))
    if DRY_RUN:                                                # dry run: random weights, so no DF26 result exists
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for p in m.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
    return m.to(DEVICE).to(memory_format=torch.channels_last).eval()


for gi, group in enumerate(GROUPS):
    t0 = time.time()
    models, sizes, teacher = {}, {224}, None
    if group[0] == 'GenD_teacher':
        teacher = load_teacher(); sizes = {224}
        run = lambda b: teacher(b[224])[0].float().sigmoid().numpy()
    elif group[0] == 'FA_teacher':
        teacher = load_fa(); sizes = {256}
        run = lambda b: teacher(b[256]).float().sigmoid().numpy()
    else:
        for c in group:
            models[c] = load_student(c); sizes.add(SIZE(RUNS[c][0]))
        def run(b):
            out = {}
            with torch.inference_mode(), torch.autocast(DEVICE, dtype=AMP_DTYPE, enabled=DEVICE == 'cuda'):
                for c, m in models.items():
                    s = SIZE(RUNS[c][0])
                    out[c] = m(gpu_view(b[s], False, size=s)).float().sigmoid().cpu().numpy()
            return out
    sizes = tuple(sorted(sizes))
    preds = {c: np.full(len(ROWS), np.nan, dtype=np.float32) for c in group}
    by_shard = collections.defaultdict(list)
    for i, r in enumerate(ROWS):
        by_shard[r['shard']].append(i)
    for name, gidx in sorted(by_shard.items()):
        sub_rows = [ROWS[i] for i in gidx]
        buf_i, buf_x = [], []
        def flush():
            if not buf_i:
                return
            batch = {s: np.stack([a[s] for a in buf_x]).transpose(0, 3, 1, 2) for s in sizes}
            out = run(batch)
            if teacher is not None:
                preds[group[0]][buf_i] = out
            else:
                for c, v in out.items():
                    preds[c][buf_i] = v
            buf_i.clear(); buf_x.clear()
        for i, arr, _ in decoded(local_shard(name), sub_rows, sizes, False):
            buf_i.append(gidx[i]); buf_x.append(arr)
            if len(buf_i) == CFG['batch']:
                flush()
        flush()
    for c, v in preds.items():
        assert np.isfinite(v).all(), f'{c}: a prediction is missing or not finite'
    frame = pd.DataFrame(dict(member=MEMBER_LIST, **preds))
    k = len(list(SCORE_DIR.glob('g*.csv.gz')))
    tmp = LOCAL/f'g{k:02d}.csv.gz'; frame.to_csv(tmp, index=False); copy_atomic(tmp, SCORE_DIR/f'g{k:02d}.csv.gz')
    print(f'group {gi + 1}/{len(GROUPS)} ({len(group)} columns, {group[0]}…) in {(time.time() - t0) / 60:.1f} min')
    del models, teacher; gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
DONE = scored_cols()
assert all(c in DONE for c in RUNS) and (not WITH_TEACHERS or {'GenD_teacher', 'FA_teacher'} <= set(DONE)), 'not every column is scored'
print('SCORING COMPLETE:', len(DONE), 'columns')

# %% md stats
### 7. Statistics (exploratory; rules in the addendum-11 pre-specification)
Video score = mean of the 32 frame probabilities. Primary metric: macro AUROC over the generator subsets; also pooled and per-generator AUROC. Seed-paired contrasts with 90 % t-intervals read against ±1.5 points, a stratified bootstrap over videos (2,000 draws, seed 6211), the teachers against the DF26 card, the chance check, the reading rule for KD − E0 (eight seeds) and KDL-FA − E0-S, and the rank agreement of 3-OOD gains with DF26 gains over the eleven cohort variants. In the dry run the teacher columns are left out (only finiteness was checked).

# %% code stats
FR = pd.DataFrame(ROWS)
for f in sorted(set(DONE.values())):
    part = pd.read_csv(f)
    assert list(part.member) == MEMBER_LIST, f'{f.name} uses another frame list'
    FR = pd.concat([FR, part.drop(columns='member')], axis=1)
COLS = [c for c in FR.columns if c in DONE and (c in RUNS or (c in STATS['TEACHERS'] and not DRY_RUN))]
VT = FR.groupby(['video', 'label', 'scenario', 'generator'], as_index=False)[COLS].mean()
assert VT.video.nunique() == len(VT), 'a video has two labels'
DEV = None
_ar = ADD_WORK/'results_addendum'/'addendum_results.json'
if _ar.is_file():
    DEV = json.loads(_ar.read_text(encoding='utf-8'))['auc_3ood']
    DEV = {k: (100 * v if v <= 1 else v) for k, v in DEV.items() if v is not None}
FLAGS = dict(unreliable=LOCK['exclusions']['unreliable'], confounded=AUDIT['confounded'], pooled_confounded=AUDIT['pooled_confounded'])
R, MD = STATS['analyse'](VT, FLAGS, DEV, draws=BOOT_DRAWS)
R['provenance'] = dict(mode=MODE, lock_sha=file_hash(LOCK_PATH), archive_sha256=LOCK['archive_sha256'], revision=LOCK['revision'],
                       gend_revision_date=LOCK['gend_revision_date'], gend_independent=LOCK['gend_independent'],
                       addendum10_complete=A10_COMPLETE, missing=[f'{a} s{s} ({w})' for a, s, w in MISSING],
                       stats_sha256=hashlib.sha256(A11_STATS_SRC.encode()).hexdigest(), versions=VERSIONS,
                       exclusions=LOCK['exclusions'], audit=AUDIT, dry_run_random_students=DRY_RUN,
                       dev_source=str(_ar) if DEV else None)
if LOCK['gend_independent'] is None:
    MD.append('\nGenD revision date unknown: check it by hand before reporting independence.')
elif not LOCK['gend_independent']:
    MD.append(f'\nGenD revision date {LOCK["gend_revision_date"]} is not older than DF26 ({DF26["first_release"]}): flag the set in the paper.')
if DRY_RUN:
    MD.insert(0, '**DRY RUN: random student weights, a few videos — these numbers are NOT results.**\n')
RES = WORK/'results_addendum11'
atomic_json(RES/'addendum11_results.json', R)
(RES/'addendum11_tables.md').write_text('\n'.join(MD) + '\n', encoding='utf-8')
for f in (LOCK_PATH, RECEIPT, AUDIT_PATH):
    copy_atomic(f, RES/f.name)
print('\n'.join(MD))
print('\nADDENDUM 11 COMPLETE ->', RES)
