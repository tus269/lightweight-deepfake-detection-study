# %% md setup
### 1. Environment, Drive and configuration
Select a GPU runtime and use **Run all**. Every stage is resumable: if the Colab session ends, reconnect and **Run all** again; finished work is detected and skipped. See the companion document `PAPER_NOTEBOOK_GUIDE.md` for the full description and the expected run time.

# %% code setup
%pip -q install --no-cache-dir timm==1.0.31 transformers==4.56.2 mlflow==3.18.0 scikit-learn
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import io, re, gc, sys, json, math, time, random, shutil, hashlib, zipfile, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from torchvision.io import encode_jpeg, decode_jpeg
from PIL import Image
import timm, transformers, mlflow
from tqdm.auto import tqdm
from google.colab import drive

drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive/newResearch')
if not ROOT.is_dir():
    matches = list(Path('/content/drive/MyDrive').glob('*/newResearch'))
    if len(matches) != 1:
        raise FileNotFoundError('Put a newResearch shortcut in MyDrive or edit ROOT.')
    ROOT = matches[0]
SRC = ROOT / 'work/baseline_JPEGaug_CSS'          # read-only: manifests + ImageNet initialisation
# MODE is set by build_notebook.py: 'dryrun' = run the whole pipeline on a down-scaled copy of the data, writing to a
# separate folder (never touches the real runs, predictions or held-out lock); 'full' = the confirmatory paper run.
MODE = 'full'
DRY_RUN = MODE == 'dryrun'
WORK = ROOT / ('work/BAKD_dryrun' if DRY_RUN else 'work/BAKD_eval')   # every output of this notebook
LOCAL = Path('/content/bakd_dryrun' if DRY_RUN else '/content/bakd_eval')
assert DRY_RUN == ('dryrun' in str(WORK)), 'WORK does not match MODE'
print(f'===== MODE = {MODE} | WORK = {WORK} =====')
for d in (WORK, LOCAL):
    d.mkdir(parents=True, exist_ok=True)

ARCHIVES = {'FFpp': ROOT/'rgb/FaceForensics++.zip', 'CelebDFv2': ROOT/'rgb/Celeb-DF-v2.zip',
            'DFDC': ROOT/'rgb/DFDC.zip', 'DFDCP': ROOT/'rgb/DFDCP.zip'}
IDENTITIES = json.loads((SRC/'manifests/identities.json').read_text())
INIT_PATH = SRC/'initialization/seed_42/imagenet.pt'
REQUIRED = [*ARCHIVES.values(), INIT_PATH, SRC/'manifests/identities.json',
            *[SRC/'manifests'/f'{k}_{v[:12]}.json' for k, v in IDENTITIES.items()]]
missing = [str(p) for p in REQUIRED if not p.is_file()]
if missing:
    raise FileNotFoundError('Files missing on Drive (this notebook uses no other source):\n' + '\n'.join(missing))
print('Drive OK:', len(REQUIRED), 'required files')

DEVICE = 'cuda'
assert torch.cuda.is_available(), 'Runtime > Change runtime type > GPU.'
# fp16 autocast on every GPU: the seed-42 runs used fp16 (T4), so all confirmatory runs use the same precision
# whatever GPU a session gets (bf16 would add an uncontrolled factor). probe_amp() falls back to fp32 only if fp16 fails.
AMP_DTYPE = torch.float16
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
MODEL_NAME = 'mobilenetv4_conv_small.e2400_r224_in1k'
METHODS = ('Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures')
TEST_SETS = ['FFpp_test', 'CelebDFv2', 'DFDC', 'DFDCP']
OOD = ['CelebDFv2', 'DFDC', 'DFDCP']

# ---------------- experiment configuration ----------------
SMOKE = DRY_RUN                  # dryrun: a few dozen videos per set, 2 epochs, read straight from Drive — pipeline check only
RUN_DEBUG_CHECKS = True          # sanity checks: SBI gallery, teacher preprocessing match, overfit-one-batch
# Pre-registered plan: input/ideas/lightweight-negative-analysis-plan.md (2026-11-23). Only the new seeds are confirmatory;
# seed 42 is exploratory (already trained during development; its runs are reused and reported separately).
# The original eval-v1 arm list was ['E0', 'SBI', 'KD', 'SBI+KD', 'BAKD']; DEG/RES256/RES320 were added on 2026-11-22.
# One Run all trains every (seed, arm) below in seed order; runs that already have completed.json are skipped.
RUN_PLAN = {
    42:   ['E0', 'SBI', 'KD', 'SBI+KD', 'BAKD', 'DEG', 'RES256', 'RES320'],   # exploratory, already trained
    123:  ['E0', 'KD', 'BAKD', 'SBI', 'DEG', 'RES320'],
    456:  ['E0', 'KD', 'BAKD', 'SBI', 'DEG', 'RES320'],
    789:  ['E0', 'KD', 'BAKD', 'SBI', 'DEG', 'RES320'],
    2026: ['E0', 'KD', 'BAKD'],
}
SESSION_SEEDS = [123, 456, 789, 2026, 42]   # all seeds in one run (seed 42 is only re-used, never retrained)
if DRY_RUN:                    # dry run: 2 seeds x 6 arms so that the seed-paired statistics are exercised too
    RUN_PLAN = {123: ['E0', 'KD', 'BAKD', 'SBI', 'DEG', 'RES320'], 456: ['E0', 'KD', 'BAKD', 'SBI', 'DEG', 'RES320']}
    SESSION_SEEDS = [123, 456]
if not DRY_RUN:                 # Stop Criterion of the plan: confirmatory seeds per arm (checked here, used everywhere)
    assert {s: sorted(RUN_PLAN[s]) for s in (123, 456, 789, 2026)} == {
        **{s: sorted(['E0', 'KD', 'BAKD', 'SBI', 'DEG', 'RES320']) for s in (123, 456, 789)},
        2026: sorted(['E0', 'KD', 'BAKD'])} and set(RUN_PLAN) == {42, 123, 456, 789, 2026}, 'RUN_PLAN != Stop Criterion'
    assert sorted(SESSION_SEEDS) == sorted(RUN_PLAN), 'the paper run must cover every planned seed'
RUNS = [(s, a) for s in SESSION_SEEDS for a in RUN_PLAN[s]]
ARMS_TO_RUN = list(dict.fromkeys(a for _, a in RUNS))
TEACHER_ON_TEST = True           # needed for H4 (student-wrong / teacher-right rate); each test set is scored once
HELDOUT_CAPS = dict(DFD_videos=4, WildDF_sequences=6, DF40_zips=2, DF40_videos=3) if DRY_RUN else None
STAGE_ZIPS = True                # copy ZIPs to /content (sequential local reads are much faster than random Drive reads)
CACHE_TRAIN_ON_DRIVE = False     # store the decoded train pack (~10 GB) on Drive so that a new session skips rebuilding it

CFG = dict(
    version='eval-v1', seed=42, epochs=15, batch=64, lr=2e-4, weight_decay=0.05, warmup_epochs=1, grad_clip=1.0,
    train_frames=8, val_frames=8, test_frames=32,           # SBI protocol (8 train frames) and GenD/BlenD (32 test frames)
    sbi_bank=4, bank_seed=7,                                 # 4 fixed SBI variants per real frame; variant = epoch mod 4
    train_size=256, test_size=224, crop_scale=(0.80, 1.0), jpeg_p=0.3, jpeg_q=(40, 100),
    loss=dict(T=2.0, alpha=1.0, beta=0.5, tau=0.7, lam_sbi=0.25),
    # 'selection' is kept verbatim (CFG is hashed into CODE_SIG, which names the seed-42 run folders); it reads:
    # 'max FF++ val video AUROC (8 frames); ties -> earlier epoch'.
    selection='max val_ff_video_auc (FF++ val, 8 frame); hoà -> epoch sớm hơn',
    teacher_batch=128, eval_batch=256, bootstrap=1000, decode_threads=4,
    smoke_caps=dict(train=(16, 4), val=(8, 2), test=(10, 10)))
if SMOKE:
    CFG.update(epochs=2, bootstrap=100, sbi_bank=2)
    STAGE_ZIPS = False
ARMS = {
    'E0':     dict(sbi=False, kd=False, gate='none'),
    'SBI':    dict(sbi=True,  kd=False, gate='none'),
    'KD':     dict(sbi=False, kd=True,  gate='c'),
    'SBI+KD': dict(sbi=True,  kd=True,  gate='c'),   # uniform KD on SBI samples (w = 1)
    'BAKD':   dict(sbi=True,  kd=True,  gate='cw'),  # blending-aware gate, λ_sbi = 0.25
}
# The 5 arms of the first evaluation: CODE_SIG and their run folders are derived from exactly this set (never changes).
ARMS_BASE = dict(ARMS)
# Arms added later (2026-11-22): their signature also contains the arm's own config, so the base signatures do not change.
EXTRA_CFG = dict(deg=dict(p=0.5, scale=(0.35, 0.7), blur=(0.0, 1.2), jpeg_q=(20, 60)))   # same as the D5 'strong augment'
ARMS['DEG'] = dict(sbi=False, kd=False, gate='none', deg=True)
# DEG screening rule (fixed in advance, seed 42 only, exploratory): DEG − E0 on 3-OOD ≥ +1.0 pp,
# ≥ 2 of 3 OOD sets positive, FF++ test drop ≤ 0.5 pp and Celeb-DFv2 drop ≤ 1.0 pp.
DEG_RULE = dict(ood3_min_pp=1.0, min_positive=2, ffpp_max_drop_pp=0.5, cdf_max_drop_pp=1.0)
# Resolution arms (2026-11-22): identical to E0 except the network input size. Train/val images are stored at 256 px.
# RES256 = feed 256 directly (no downscale to 224); RES320 = upsample 256 -> 320 (larger feature maps, no new detail).
# Same screening rule as DEG: compared with E0, video level, best-val checkpoint.
ARMS['RES256'] = dict(sbi=False, kd=False, gate='none', res=256)
ARMS['RES320'] = dict(sbi=False, kd=False, gate='none', res=320)
SCREEN_ARMS = ['DEG', 'RES256', 'RES320']
ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}
TARGETS = dict(floor={'CelebDFv2': .87, 'DFDC': .74, 'DFDCP': .84, 'ood3': .82},
               solid={'CelebDFv2': .90, 'DFDC': .76, 'DFDCP': .86, 'ood3': .84})
TCFG = dict(id='yermandy/GenD_CLIP_L_14', revision='891ce014a0308386c4d7d25b3dcf436a22db5504',
            weight_sha='d76f0bdfd74a29fe1b1c1b84a80ac92486993e426878e8c7a3944281fbb96833',
            weight_bytes=1215928160, clip_id='openai/clip-vit-large-patch14',
            clip_revision='32bd64288804d66eefd0ccbe215aa642df71cc41')
ENV = dict(python=sys.version.split()[0], torch=torch.__version__, torchvision=torchvision.__version__,
           timm=timm.__version__, transformers=transformers.__version__, mlflow=mlflow.__version__,
           gpu=torch.cuda.get_device_name(), amp=str(AMP_DTYPE))
print(ENV)

# %% code utils
# STATS_SCRIPTS_INSERTED_BY_BUILDER
STATS_SHA = {k: hashlib.sha256(v.encode('utf-8')).hexdigest() for k, v in STATS_SCRIPTS.items()}   # pinned in the lock receipt
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

DRIVE_ERRNO = {5, 103, 107, 110, 112}        # EIO, ECONNABORTED, ENOTCONN, ETIMEDOUT, EHOSTDOWN: Drive FUSE dropped

def drive_retry(fn, what, tries=4):
    """Run fn(); if the Google Drive mount drops (e.g. 'Transport endpoint is not connected'), remount and retry.
    fn must be idempotent (it is re-run from the start)."""
    for k in range(tries):
        try:
            return fn()
        except OSError as e:
            if e.errno not in DRIVE_ERRNO or k == tries - 1:
                raise
            print(f'Drive I/O error during {what}: {e} -> remounting Drive, retry {k + 1}/{tries - 1}')
            time.sleep(15 * (k + 1))
            try:
                drive.mount('/content/drive', force_remount=True)
            except Exception as m:                    # keep retrying; the next attempt reports the real error
                print('  remount failed:', m)

def atomic_json(path, value):
    path = Path(path)
    def write():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        os.replace(tmp, path)
    drive_retry(write, f'writing {path.name}')

def copy_atomic(src, dst):
    dst = Path(dst)
    def copy():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + '.tmp')
        shutil.copyfile(src, tmp)
        if tmp.stat().st_size != Path(src).stat().st_size:
            raise IOError(f'Copy is missing bytes: {src}')
        os.replace(tmp, dst)
    drive_retry(copy, f'copying {Path(src).name}')

def free_gb():
    return shutil.disk_usage(LOCAL).free / 1024**3

def stage_zip(key):
    """Copy a source ZIP to /content if there is room (keeps 8 GB free); otherwise read it straight from Drive."""
    src = ARCHIVES[key]
    if not STAGE_ZIPS:
        return src
    dst = LOCAL/'zips'/src.name
    size = src.stat().st_size
    if dst.is_file() and dst.stat().st_size == size:
        return dst
    if free_gb() < size / 1024**3 + 8:
        print(f'Not enough disk to copy {src.name} ({size/1024**3:.1f} GB, {free_gb():.1f} GB free) -> reading from Drive')
        return src
    t = time.time(); print(f'Copying {src.name} ({size/1024**3:.1f} GB) to /content ...')
    copy_atomic(src, dst); print(f'  done in {(time.time()-t)/60:.1f} min')
    return dst

def release_zip(key):
    (LOCAL/'zips'/ARCHIVES[key].name).unlink(missing_ok=True)

def landmark_member(member):
    parts = list(PurePosixPath(member).parts)
    parts[parts.index('frames')] = 'landmarks'
    return str(PurePosixPath(*parts).with_suffix('.npy'))

def decoded(zpath, rows, size, need_lm):
    """Read bytes sequentially by offset (1 thread), decode + resize in parallel. Yields (i, HxWx3 uint8, landmarks|None).
    If size is a tuple, returns {size: image}; each size is a direct PIL resize of the original (never via another size)."""
    assert not (isinstance(size, tuple) and need_lm), 'landmarks support a single size only'
    def work(i, img_b, lm_b):
        with Image.open(io.BytesIO(img_b)) as im:
            im = im.convert('RGB'); w, h = im.size
            if isinstance(size, tuple):
                arr = {s: np.asarray(im.resize((s, s), Image.BILINEAR)) for s in size}
            else:
                arr = np.asarray(im.resize((size, size), Image.BILINEAR))
        lm = None
        if lm_b is not None:
            lm = check_landmarks(np.load(io.BytesIO(lm_b), allow_pickle=False), w, h) * [size / w, size / h]
        return i, arr, lm
    with zipfile.ZipFile(zpath) as z, ThreadPoolExecutor(CFG['decode_threads']) as pool:
        order = sorted(range(len(rows)), key=lambda i: z.getinfo(rows[i]['member']).header_offset)
        for s in range(0, len(order), 512):
            futs = [pool.submit(work, i, z.read(rows[i]['member']),
                                z.read(landmark_member(rows[i]['member'])) if need_lm and rows[i]['label'] == 0 else None)
                    for i in order[s:s + 512]]
            for f in futs:
                yield f.result()

# %% md core
### 2. Method core (SBI, gate, loss, metrics)
Same code as `BAKD_pilot/bakd_core.py`, covered by CPU unit tests (`test_bakd.py`). Inserted here by the builder.

# %% code core
# CORE_INSERTED_BY_BUILDER

# %% md data
### 3. Training data: all FF++ c23 train/val videos, 8 frames per video; fixed SBI bank
Train/val frames are decoded once into a uint8 memmap on `/content` (~10 GB), not held in RAM. DeepfakeBench 68/81-point landmarks are read from the same ZIP. Test sets are **not** pre-built: at evaluation each test ZIP is read exactly once and every checkpoint is scored on the same decoded batch.

# %% code data
def load_manifest(name):
    rows = json.loads((SRC/'manifests'/f'{name}_{IDENTITIES[name][:12]}.json').read_text())
    labels = {}
    for r in rows:
        if labels.setdefault(r['video'], r['label']) != r['label']:
            raise ValueError(f'{name}: a video has two labels')
    return rows

def smoke_cap(rows, name, n_real, n_fake):
    rng = random.Random(int(digest([CFG['seed'], name])[:15], 16))
    if name.startswith('FFpp'):
        return pick_videos(rows, {'youtube': n_real, **{m: n_fake for m in METHODS}}, rng)
    return pick_videos([dict(r, _lab=r['label']) for r in rows], {0: n_real, 1: n_fake}, rng, '_lab')

def select_rows():
    sel = {'train': (load_manifest('FFpp_train'), CFG['train_frames']),
           'val': (load_manifest('FFpp_val'), CFG['val_frames']),
           **{ds: (load_manifest(ds), CFG['test_frames']) for ds in TEST_SETS}}
    out = {}
    for name, (rows, k) in sel.items():
        if SMOKE:
            caps = CFG['smoke_caps']['train' if name == 'train' else 'val' if name == 'val' else 'test']
            caps = (8, 2) if name == 'FFpp_test' else caps
            rows = smoke_cap(rows, name, *caps)
        out[name] = even_frames(rows, k)
        t = pd.DataFrame(out[name]).groupby('label').video.nunique().to_dict()
        print(f'{name:10s} frames={len(out[name]):7d} videos={t}')
    return out

def build_split(name, rows, variants):
    """memmap N x 3 x S x S: the original frames, then `variants` SBI images for each real frame."""
    S = CFG['train_size']; real = [i for i, r in enumerate(rows) if r['label'] == 0]
    n = len(rows) + len(real) * variants
    meta = [dict(r, kind=KIND_REAL if r['label'] == 0 else KIND_FF, variant=-1, parent=-1) for r in rows]
    for i in real:
        for b in range(variants):
            meta.append(dict(member=rows[i]['member'] + f'#sbi{b}', video='SBI/' + rows[i]['video'], label=1,
                             method='SBI', kind=KIND_SBI, variant=b, parent=i))
    need = n * 3 * S * S / 1024**3
    if free_gb() < need + 4:
        raise OSError(f'{name}: needs {need:.1f} GB of local disk, {free_gb():.1f} GB free')
    x = np.lib.format.open_memmap(LOCAL/'pack'/f'{name}.npy', mode='w+', dtype=np.uint8, shape=(n, 3, S, S))
    lms = {}
    for i, arr, lm in tqdm(decoded(stage_zip('FFpp'), rows, S, True), total=len(rows), desc=f'decode {name}', mininterval=10):
        x[i] = arr.transpose(2, 0, 1)
        if lm is not None:
            lms[i] = lm
    if len(lms) != len(real):
        raise ValueError(f'{name}: landmarks missing for {len(real) - len(lms)} real frames')
    def blend(job):
        j, i, b = job
        rng = np.random.default_rng(int(digest([CFG['bank_seed'], rows[i]['member'], b])[:15], 16))
        out, _ = self_blend(np.ascontiguousarray(x[i].transpose(1, 2, 0)), lms[i], rng)
        x[len(rows) + j] = out.transpose(2, 0, 1)
    jobs = [(k * variants + b, i, b) for k, i in enumerate(real) for b in range(variants)]
    with ThreadPoolExecutor(CFG['decode_threads']) as pool:
        list(tqdm(pool.map(blend, jobs), total=len(jobs), desc=f'SBI bank {name}', mininterval=10))
    x.flush(); del x
    pd.DataFrame(meta).to_pickle(LOCAL/'pack'/f'{name}_meta.pkl')

def open_split(name):
    meta = pd.read_pickle(LOCAL/'pack'/f'{name}_meta.pkl')
    x = np.load(LOCAL/'pack'/f'{name}.npy', mmap_mode='r')
    assert len(x) == len(meta)
    return dict(x=x, meta=meta, y=meta.label.to_numpy(np.float32), kind=meta.kind.to_numpy(np.int64),
                variant=meta.variant.to_numpy(np.int64))

t0 = time.time()
SEL = select_rows()
DATA_SIG = digest([IDENTITIES, CFG['bank_seed'], CFG['sbi_bank'], CFG['train_size'], SMOKE,
                   [r['member'] for r in SEL['train']], [r['member'] for r in SEL['val']]])
(LOCAL/'pack').mkdir(exist_ok=True)
done = LOCAL/'pack'/'done.json'
drive_pack = WORK/'pack'/DATA_SIG[:16]
if not (done.is_file() and json.loads(done.read_text()).get('sig') == DATA_SIG):
    if (drive_pack/'done.json').is_file():
        print('Restoring the train/val pack from Drive ...')
        shutil.copytree(drive_pack, LOCAL/'pack', dirs_exist_ok=True)
    else:
        build_split('train', SEL['train'], CFG['sbi_bank'])
        build_split('val', SEL['val'], 1)
        atomic_json(done, dict(sig=DATA_SIG))
        if CACHE_TRAIN_ON_DRIVE:
            shutil.copytree(LOCAL/'pack', drive_pack, dirs_exist_ok=True)
TRAIN, VAL = open_split('train'), open_split('val')
DATA_MIN = (time.time() - t0) / 60
print(f'Data ready after {DATA_MIN:.1f} min | train {len(TRAIN["y"])} images '
      f'(SBI {int((TRAIN["kind"]==KIND_SBI).sum())}) | val {len(VAL["y"])} | {free_gb():.0f} GB disk free')

# %% md heldout_check
### 3b. Held-out sets — Step A: inventory (plan Task 3; NO scoring)
Lists DFD (c23 only, inside `FaceForensics++.zip`), the WildDeepfake test archives and the DF40 tree; checks that no DFD frame overlaps the train/val/test sets in use; writes `heldout_inventory.json` **once**. Subset rules: DFD = **all** c23 videos (no random sampling), ≤32 frames per video evenly spaced by frame index; WildDF = every face sequence in real_test/fake_test, ≤32 frames per sequence; DF40 = `cdf`-domain frames in `DF40/<m>.zip` for the swap/reenactment methods that have a zip in `df40_videos/test` (details in Step B).

# %% code heldout_check
RUN_HELDOUT_CHECK = True             # the dry run writes to its own folder (its leakage check on a subset only tests the code)
assert not (SMOKE and not DRY_RUN), 'SMOKE is only allowed through MODE=dryrun (separate folder), so the real held-out lock is never created by mistake'
INV_PATH = WORK/'heldout_inventory.json'
IMG_EXT = ('.png', '.jpg', '.jpeg')
DF40_ALIAS = {'one_shot': 'one_shot_free'}      # name in df40_videos/test -> zip name in DF40/

def df40_methods():
    """Swap/reenactment methods = names of the video zips in df40_videos/test; frame source = zip of the same name in DF40/."""
    have = {q.stem.lower(): q for q in (ROOT/'DF40').glob('*.zip')}
    out, missing = [], []
    for v in sorted((ROOT/'df40_videos/test').glob('*.zip')):
        key = DF40_ALIAS.get(v.stem, v.stem).lower()
        (out.append((v.stem, have[key])) if key in have else missing.append(v.stem))
    if missing:
        raise ValueError(f'DF40: no frame zip for {missing} in DF40/ — not guessing; change the rule and log a deviation')
    return out

if RUN_HELDOUT_CHECK and DRY_RUN and INV_PATH.is_file():
    _old = json.loads(INV_PATH.read_text(encoding='utf-8'))
    if 'DF40_frame_zips_used' not in _old:          # DF40 rule changed (2026-11-23): the dry run re-does its inventory
        INV_PATH.unlink(); (WORK/'heldout_lock.json').unlink(missing_ok=True)
        print('dryrun: inventory follows the old DF40 rule -> redoing it')
if RUN_HELDOUT_CHECK and not INV_PATH.is_file():
    inv = dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), plan='input/ideas/lightweight-negative-analysis-plan.md')
    dfd = collections.defaultdict(lambda: collections.defaultdict(list))      # label -> video -> members
    with zipfile.ZipFile(ARCHIVES['FFpp']) as z:
        for n in z.namelist():
            p = n.split('/')
            if not n.lower().endswith(IMG_EXT) or 'frames' not in p or p[p.index('frames') - 1] != 'c23':
                continue
            for root, lab in (('actors', 0), ('DeepFakeDetection', 1)):
                if root in p and len(p) - p.index('frames') == 3:          # .../frames/<video>/<frame>
                    dfd[lab][f"{root}/{p[p.index('frames') + 1]}"].append(n)
    inv['DFD'] = {f'label{lab}': dict(videos=len(v), frames=sum(map(len, v.values())),
                                     video_ids=sorted(v)) for lab, v in sorted(dfd.items())}
    used = {r['member'] for rows in SEL.values() for r in rows}
    clash = [m for v in dfd.values() for ms in v.values() for m in ms if m in used]
    assert not clash, f'{len(clash)} DFD frames overlap the sets in use: {clash[:3]}'
    assert not any(('/actors/' in m or '/DeepFakeDetection/' in m) for m in used), 'The sets in use contain DFD members'
    wd = ROOT/'WildDeepfake/deepfake_in_the_wild'
    inv['WildDF_archives'] = ({g: [[p.name, p.stat().st_size] for p in sorted((wd/g).glob('*.tar.gz'))]
                               for g in ('real_test', 'fake_test')} if wd.is_dir() else 'NOT_FOUND')
    df40 = ROOT/'DF40'                       # cropped-frame zips per method; only the swap/reenactment methods are used
    inv['DF40_tree'] = ({d1.name: ({c.name: ('dir' if c.is_dir() else c.stat().st_size) for c in sorted(d1.iterdir())[:40]}
                                   if d1.is_dir() else d1.stat().st_size) for d1 in sorted(df40.iterdir())[:60]}
                        if df40.is_dir() else 'NOT_FOUND')
    dv = ROOT/'df40_videos/test'             # raw .mp4 zips (used only to define the list of swap/reenactment methods)
    inv['DF40_videos_test'] = [[p.name, p.stat().st_size] for p in sorted(dv.glob('*.zip'))] if dv.is_dir() else 'NOT_FOUND'
    inv['DF40_frame_zips_used'] = [[m, a.name, a.stat().st_size] for m, a in df40_methods()]
    inv['rules'] = dict(DFD='all c23 videos (actors=real, DeepFakeDetection=fake), <=32 frames/video evenly by frame index; reported as near-OOD',
                        WildDF='every face sequence in real_test/fake_test (expected 806), <=32 frames/sequence evenly',
                        DF40=('fake = .png frames under a "cdf" folder in DF40/<m>.zip (DeepfakeBench-style face crops), where m is '
                              'a swap/reenactment method with a zip in df40_videos/test (those zips hold uncropped .mp4 and are not used directly; '
                              'one_shot -> one_shot_free); <=32 frames/video; real = Celeb-DFv2 test real videos (same frames as SEL); '
                              'AUROC per method + mean; ff domain dropped; reported as near-held-out because the reals were used in development'),
                        scoring='every best-val checkpoint (every arm x seed), once, after H1-H5 are settled')
    atomic_json(INV_PATH, inv)
    print({k: (v if k != 'DFD' else {l: {kk: vv for kk, vv in d.items() if kk != 'video_ids'} for l, d in v.items()})
           for k, v in inv.items() if k != 'DF40_tree'})
    print('DF40 video test:', inv['DF40_videos_test'] if isinstance(inv['DF40_videos_test'], str) else [n for n, _ in inv['DF40_videos_test']])
elif INV_PATH.is_file():
    print('Inventory already locked:', json.loads(INV_PATH.read_text(encoding='utf-8'))['created'])

# %% md heldout_lock
### 3c. Held-out sets — Step B: lock the frame lists (once, before any held-out score exists)
**What is locked.** For each held-out set the exact list of frames (archive, member, video, label, method, file size) is written to `heldout_rows_<set>.json`, every file is SHA-256 hashed, and `heldout_lock.json` is written once. The lock is created automatically on the first run, *before* any model is trained or scored in this notebook, so the frame lists cannot depend on results. Its hash (`LOCK_SHA`) is stored in the write-once `heldout_lock_receipt.json` and in MLflow; the scoring step refuses to run if the lock, a frame list or the inventory changed.

**DF40 rule (fixed 2026-11-23, before any scoring).** Fake = `.png` frames under a `cdf` folder in `DF40/<m>.zip` (DeepfakeBench-style face crops, 32 frames/video), where `m` is a swap/reenactment method with a zip in `df40_videos/test` (those zips only hold uncropped `.mp4`, so they are not used directly; `one_shot` → `one_shot_free`). `__MACOSX`, masks and landmark `.npy` files are skipped. A method without a `cdf` domain is excluded and listed in `lock['DF40']['excluded']`. Real = Celeb-DFv2 test real videos. If a DF40 zip has no image frames at all, or no method has `cdf` frames, the cell stops and prints the layout — nothing is guessed.

**Pipeline-confound audit (fixed 2026-11-23, before any scoring).** For every set the image header of the first and last frame of each video is read (WildDF: every frame, in the same tar pass) to get the image size; a video-level AUROC is computed from the frame file size alone and from the image area alone. Fixed rule: if max(AUC, 1−AUC) of either is ≥ 0.75, the set is flagged `confound_flag` and is reported only as secondary evidence, not as a clean held-out result. DF40 is also audited per method.

**WildDF count.** The plan expects 806 face sequences. In this one-shot run a different count does not stop the notebook; it is recorded (`WildDF_sequences`, `WildDF_matches_806`) and shown in the final report.

# %% code heldout_lock
LOCK_HELDOUT = True             # the lock is created automatically on the first run, before any training or scoring
ACCEPT_WILD_COUNT = True        # one-shot run: a WildDF count != 806 is recorded in the lock and the report instead of stopping
DF40_RULE = ('cdf-domain frames from DF40/<m>.zip for the swap/reenactment methods named in df40_videos/test; '
             'if <m>.zip holds no image files but nested zips, the nested zips under a cdf folder are read instead '
             '(archive "DF40/<m>.zip::<inner>"); real = CelebDFv2 test real')
LOCK_PATH = WORK/'heldout_lock.json'

def cap_units(rows, n):
    """Dry run only: keep the first n units (videos/sequences) per label in sorted order — deterministic."""
    if n is None:
        return rows
    keep = set()
    for lab in (0, 1):
        keep |= set(sorted({r['video'] for r in rows if r['label'] == lab})[:n])
    return [r for r in rows if r['video'] in keep]

DF40_EXCLUDED = {}                               # rule: methods without a cdf domain are excluded and recorded in the lock
AUDIT_FRAMES = 2            # pipeline audit: read the image header of the first + last frame of each video (size is fixed per video)
CONFOUND_SEP = 0.75         # fixed rule: max(AUC, 1-AUC) of file size or image area >= 0.75 -> set is flagged

def head_size(head):
    """(w, h) from the first KB of an image file (PIL only parses the header); None if unreadable."""
    try:
        return list(Image.open(io.BytesIO(head)).size)
    except Exception:
        return None

def audit_pick(rows):
    """First and last frame (by name) of each video — deterministic."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r['video']].append(r['member'])
    pick = set()
    for ms in by.values():
        ms = sorted(ms); pick |= {ms[0], ms[-1]} if AUDIT_FRAMES >= 2 else {ms[0]}
    return pick

def even_frames_ho(rows, k):
    """even_frames for held-out sets; if some frame names carry no trailing number, frames of that video are
    ordered by name instead (deterministic) — avoids stopping on an unexpected naming scheme."""
    bad = set()
    for r in rows:
        try:
            frame_index(r['member'])
        except ValueError:
            bad.add(r['video'])
    if not bad:
        return even_frames(rows, k)
    print(f'even_frames_ho: {len(bad)} videos without numeric frame names -> ordered by name')
    out = even_frames([r for r in rows if r['video'] not in bad], k)
    by = collections.defaultdict(list)
    for r in rows:
        if r['video'] in bad:
            by[r['video']].append(r)
    for v in sorted(by):
        g = sorted(by[v], key=lambda r: r['member']); n = len(g)
        idx = [0] if n == 1 else sorted({round(i * (n - 1) / (min(k, n) - 1)) for i in range(min(k, n))})
        out.extend(g[i] for i in idx)
    return out

def materialize(rel):
    """Local path of an archive; 'outer.zip::inner.zip' (a zip stored inside a zip) is extracted once to /content."""
    if '::' not in rel:
        return ROOT/rel
    outer, inner = rel.split('::', 1)
    dst = LOCAL/'nested'/(Path(outer).stem + '__' + inner.replace('/', '_'))
    drive_retry(lambda: _extract_nested(outer, inner, dst), f'extracting {inner}')
    return dst

def _extract_nested(outer, inner, dst):
    with zipfile.ZipFile(ROOT/outer) as z:
        size = z.getinfo(inner).file_size
        if not (dst.is_file() and dst.stat().st_size == size):
            dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_suffix('.tmp')
            print(f'Extracting nested {inner} ({size/1024**3:.1f} GB) from {outer} ...')
            with z.open(inner) as src, tmp.open('wb') as out:
                shutil.copyfileobj(src, out, 16 * 1024**2)
            assert tmp.stat().st_size == size, f'{outer}::{inner}: incomplete extraction'
            os.replace(tmp, dst)

def add_sizes_zip(rows):
    """Store 'wh' for the audited frames by reading the first 64 KB of each frame from the zip (no full extraction)."""
    pick = audit_pick(rows)
    by_arc = collections.defaultdict(list)
    for r in rows:
        if r['member'] in pick and 'wh' not in r:
            by_arc[r['archive']].append(r)
    for arc, rs in by_arc.items():
        def read_heads(arc=arc, rs=rs):
            with zipfile.ZipFile(materialize(arc)) as z:
                for r in rs:
                    with z.open(r['member']) as f:
                        r['wh'] = head_size(f.read(65536))
        drive_retry(read_heads, f'reading image headers in {arc}')
    return rows

def pipeline_audit(rows):
    """Video level: AUROC from frame file size alone and from image area alone; separability = max(AUC, 1-AUC)."""
    df = pd.DataFrame([dict(video=r['video'], label=r['label'], bytes=r.get('bytes'),
                            area=(r['wh'][0] * r['wh'][1]) if r.get('wh') else None) for r in rows])
    v = df.groupby(['video', 'label'], as_index=False).agg(bytes=('bytes', 'mean'), area=('area', 'mean'))
    out = {}
    for c in ('bytes', 'area'):
        w = v.dropna(subset=[c])
        a = auc(w.label, w[c]) if w.label.nunique() == 2 else None
        out[f'{c}_auc'] = a
        out[f'{c}_sep'] = None if a is None else max(a, 1 - a)
    sizes = {str(k): collections.Counter(f"{r['wh'][0]}x{r['wh'][1]}" for r in rows if r['label'] == k and r.get('wh')).most_common(5)
             for k in (0, 1)}
    out['sizes_top5'] = sizes
    out['n_sized'] = sum(1 for r in rows if r.get('wh'))
    out['confound_flag'] = any(out[f'{c}_sep'] is not None and out[f'{c}_sep'] >= CONFOUND_SEP for c in ('bytes', 'area'))
    return out


def df40_rows():
    """Fake: .png frames under a 'cdf' folder in DF40/<method>.zip (DeepfakeBench-style face crops),
    skipping __MACOSX, masks and landmarks; video = parent folder of the frame."""
    rows, layout = [], {}
    methods = df40_methods()
    for method, arc in (methods[:HELDOUT_CAPS['DF40_zips']] if HELDOUT_CAPS else methods):
        def listing(arc=arc):
            with zipfile.ZipFile(arc) as z:
                return [i.filename for i in z.infolist() if not i.filename.startswith('__MACOSX')]
        names = drive_retry(listing, f'listing {arc.name}')
        sources = [(f'DF40/{arc.name}', '')]                 # (archive id, path prefix of its members inside the method zip)
        if not any(n.lower().endswith(IMG_EXT) for n in names):
            nested = [n for n in names if n.lower().endswith('.zip')]
            # nested layout (e.g. mobileswap/cdf/frames.zip): read only the nested zips that sit under a cdf folder
            sources = [(f'DF40/{arc.name}::{n}', n + '/') for n in nested
                       if 'cdf' in [x.lower() for x in PurePosixPath(n).parts[:-1]]]
            layout[method] = [f'nested: {n}' for n in nested[:3]]
        for src_id, prefix in sources:
            with zipfile.ZipFile(materialize(src_id)) as z:
                infos = [i for i in z.infolist() if i.filename.lower().endswith(IMG_EXT) and not i.filename.startswith('__MACOSX')]
            if not prefix:
                layout[method] = [i.filename for i in infos[:3]]
            elif infos:
                layout[method] = [prefix + i.filename for i in infos[:3]]
            else:
                raise ValueError(f'DF40: nested zip {src_id} has no image frames — not guessing; change the rule and log a deviation')
            for info in infos:
                pp = PurePosixPath(prefix + info.filename); parts = [x.lower() for x in pp.parts[:-1]]
                if 'cdf' in parts and not any(('mask' in x or 'landmark' in x) for x in parts):
                    rows.append(dict(member=info.filename, video=f'DF40/{method}/{pp.parent.as_posix()}', label=1, method=method,
                                     archive=src_id, bytes=info.file_size))
        layout.setdefault(method, [])
    empty = sorted(m for m, names in layout.items() if not names)
    if empty:
        raise ValueError(f'DF40: zip without image frames: {empty} — unexpected layout, not guessing; change the rule and log a deviation')
    no_cdf = sorted(m for m in layout if not any(r['method'] == m for r in rows))
    DF40_EXCLUDED.update({m: 'no frames under a cdf folder (e.g. ' + ', '.join(layout[m][:2]) + ')' for m in no_cdf})
    if not rows:
        raise ValueError('DF40: no method has cdf frames — example paths: ' + json.dumps(layout)[:600])
    if HELDOUT_CAPS:
        rows = [r for m in sorted(layout) for r in cap_units([r for r in rows if r['method'] == m], HELDOUT_CAPS['DF40_videos'])]
    return rows

def stage_any(rel):
    """Copy an archive to /content if there is room (sequential local reads are faster than random Drive reads); else read from Drive."""
    if '::' in rel:
        return materialize(rel)                      # nested zip: extracted once to /content
    src_p = ROOT/rel; dst = LOCAL/'zips'/src_p.name
    if not STAGE_ZIPS:
        return src_p
    if dst.is_file() and dst.stat().st_size == src_p.stat().st_size:
        return dst
    if free_gb() < src_p.stat().st_size / 1024**3 + 8:
        return src_p
    copy_atomic(src_p, dst)
    return dst

def wild_rows():
    """Each folder in a test archive is one face sequence (not a source video); only tar headers are read."""
    import tarfile
    rows = []
    for lab, g in ((0, 'real_test'), (1, 'fake_test')):
        arcs = sorted((ROOT/'WildDeepfake/deepfake_in_the_wild'/g).glob('*.tar.gz'))
        for arc in (arcs[:1] if HELDOUT_CAPS else arcs):        # dry run: one archive per class
            rel = f'WildDeepfake/deepfake_in_the_wild/{g}/{arc.name}'
            cache = WORK/'lock_scan'/f'wild_{g}_{arc.name}.json'  # listing cache (frame names/sizes only, no scores)
            size = drive_retry(lambda: arc.stat().st_size, f'stat {arc.name}')
            if cache.is_file():
                c = json.loads(cache.read_text(encoding='utf-8'))
                if c.get('v') == 1 and c.get('size') == size:
                    rows += c['rows']; continue
            def scan(arc=arc, g=g, lab=lab, rel=rel):
                local, part = stage_any(rel), []
                with tarfile.open(local, 'r|*') as tar:
                    for t in tar:
                        pp = PurePosixPath(t.name)
                        if t.isfile() and pp.suffix.lower() in IMG_EXT and len(pp.parts) >= 2:
                            part.append(dict(member=f'{g}/{arc.name}::{t.name}', video=f'{g}/{arc.name}/{pp.parent.as_posix()}',
                                             label=lab, method='WildDF', archive=rel,
                                             bytes=t.size, wh=head_size(tar.extractfile(t).read(65536))))
                if local != ROOT/rel:
                    local.unlink(missing_ok=True)
                return part
            part = drive_retry(scan, f'scanning {arc.name}')
            atomic_json(cache, dict(v=1, size=size, rows=part)); rows += part
    return rows

if DRY_RUN and LOCK_PATH.is_file() and 'pipeline_rule' not in json.loads(LOCK_PATH.read_text(encoding='utf-8')):
    LOCK_PATH.unlink(); (WORK/'heldout_lock_receipt.json').unlink(missing_ok=True)
    print('dryrun: old lock has no pipeline audit -> re-locking')
if LOCK_HELDOUT and not LOCK_PATH.is_file():
    assert INV_PATH.is_file(), 'Run Step A first'
    inv = json.loads(INV_PATH.read_text(encoding='utf-8'))
    sets = {}
    with zipfile.ZipFile(ARCHIVES['FFpp']) as z:
        dfd_rows = []
        for info in z.infolist():
            n = info.filename; p = n.split('/')
            if n.lower().endswith(IMG_EXT) and 'frames' in p and p[p.index('frames') - 1] == 'c23' and len(p) - p.index('frames') == 3:
                for root, lab in (('actors', 0), ('DeepFakeDetection', 1)):
                    if root in p:
                        dfd_rows.append(dict(member=n, video=f"{root}/{p[p.index('frames') + 1]}", label=lab, method='DFD',
                                             archive='rgb/FaceForensics++.zip', bytes=info.file_size))
    sets['DFD'] = even_frames(cap_units(dfd_rows, HELDOUT_CAPS and HELDOUT_CAPS['DFD_videos']), 32)
    wr = wild_rows(); n_wild = len({r['video'] for r in wr})
    print(f'WildDF: {n_wild} face sequences (expected 806)')
    if n_wild != 806 and not DRY_RUN:
        print('NOTE: WildDF count differs from the plan (806); recorded in the lock — log it as a deviation after the run')
    assert DRY_RUN or n_wild == 806 or ACCEPT_WILD_COUNT, f'WildDF has {n_wild} sequences != 806 — check, then set ACCEPT_WILD_COUNT=True and log a deviation'
    sets['WildDF'] = even_frames(cap_units(wr, HELDOUT_CAPS and HELDOUT_CAPS['WildDF_sequences']), 32)
    with zipfile.ZipFile(ARCHIVES['CelebDFv2']) as z:
        cdf_real = [dict(r, archive='rgb/Celeb-DF-v2.zip', bytes=z.getinfo(r['member']).file_size)
                    for r in SEL['CelebDFv2'] if r['label'] == 0]
    sets['DF40'] = even_frames_ho(df40_rows(), 32) + cdf_real            # SEL already has <=32 frames/video
    for k in ('DFD', 'DF40'):
        add_sizes_zip(sets[k])
    lock = dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), inventory_sha256=file_hash(INV_PATH), mode=MODE, caps=HELDOUT_CAPS,
                DF40=dict(rule=DF40_RULE, methods=sorted({r['method'] for r in sets['DF40'] if r['label'] == 1}),
                          excluded=DF40_EXCLUDED),
                WildDF_sequences=n_wild, WildDF_matches_806=n_wild == 806, sets={})
    for name, rows in sets.items():
        path = WORK/f'heldout_rows_{name}.json'
        atomic_json(path, sorted(rows, key=lambda r: r['member']))
        lab = collections.Counter(r['label'] for r in {r['video']: r for r in rows}.values())
        bts = {k: [r['bytes'] for r in rows if r['label'] == k and 'bytes' in r] for k in (0, 1)}
        lock['sets'][name] = dict(rows_file=path.name, sha256=file_hash(path), frames=len(rows),
                                  units=len({r['video'] for r in rows}), real_units=lab[0], fake_units=lab[1],
                                  frame_bytes_median={str(k): float(np.median(v)) if v else None for k, v in bts.items()},
                                  pipeline_audit=pipeline_audit(rows))
        if name == 'DF40':
            lock['sets'][name]['pipeline_audit_per_method'] = {
                m: pipeline_audit([r for r in rows if r['label'] == 0 or r['method'] == m])
                for m in sorted({r['method'] for r in rows if r['label'] == 1})}
    lock['pipeline_rule'] = (f'separability = max(AUC,1-AUC) of video-mean frame bytes or image area (w*h, header of first+last '
                             f'frame per video); set flagged pipeline-confounded if either >= {CONFOUND_SEP}; flagged sets are '
                             f'reported as secondary, not as clean held-out evidence')
    atomic_json(LOCK_PATH, lock)
    receipt = WORK/'heldout_lock_receipt.json'          # write-once record of the lock hash, used by the scoring step
    if not receipt.is_file():
        atomic_json(receipt, dict(lock_sha=file_hash(LOCK_PATH), created=lock['created'], mode=MODE, train_code_sha=TRAIN_CODE_SHA,
                                  stats_sha=STATS_SHA))
    print(json.dumps(lock, indent=1, ensure_ascii=False))
    print('Pipeline-confound flags:', {k: v['pipeline_audit']['confound_flag'] for k, v in lock['sets'].items()})
    print('LOCK_SHA =', file_hash(LOCK_PATH), '  <- also recorded in heldout_lock_receipt.json and MLflow')
elif LOCK_PATH.is_file():
    print('Held-out sets already locked. LOCK_SHA =', file_hash(LOCK_PATH))
if LOCK_PATH.is_file() and not (WORK/'heldout_lock_receipt.json').is_file():
    # lock created by an earlier notebook version that had no receipt: record the hash now (lock content unchanged)
    atomic_json(WORK/'heldout_lock_receipt.json', dict(lock_sha=file_hash(LOCK_PATH), mode=MODE, train_code_sha=TRAIN_CODE_SHA,
                                                       stats_sha=STATS_SHA, backfilled=True,
                                                       created=json.loads(LOCK_PATH.read_text(encoding='utf-8'))['created']))

# %% md mlflow
### 4. MLflow
Local SQLite store, restored from / synced to `newResearch/work/BAKD_eval/mlflow` after every long step. One parent run for the evaluation; each (arm, seed) is a nested run.

# %% code mlflow
MLDIR = LOCAL/'mlflow'
if (WORK/'mlflow/mlflow.db').is_file() and not (MLDIR/'mlflow.db').is_file():
    shutil.copytree(WORK/'mlflow', MLDIR, dirs_exist_ok=True)
MLDIR.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(f'sqlite:///{MLDIR/"mlflow.db"}')
EXPERIMENT = 'BAKD-eval' + ('-smoke' if SMOKE else '')
if mlflow.get_experiment_by_name(EXPERIMENT) is None:
    mlflow.create_experiment(EXPERIMENT, artifact_location=(MLDIR/'mlartifacts').as_uri())
mlflow.set_experiment(EXPERIMENT)

def sync_mlflow():
    shutil.copytree(MLDIR, WORK/'mlflow', dirs_exist_ok=True)

def mlkey(name):
    return re.sub(r'[^\w\-.:/ ]', '_', name)

CODE_SIG = digest([CFG, list(ARMS_BASE.items()), TCFG, MODEL_NAME, DATA_SIG])   # fixed by the 5 base arms
parent_file = WORK/f'parent_run_{CODE_SIG[:12]}.json'
PARENT_ID = json.loads(parent_file.read_text())['run_id'] if parent_file.is_file() else None
if PARENT_ID is not None:
    try:
        mlflow.get_run(PARENT_ID)
    except Exception:
        PARENT_ID = None
if PARENT_ID is None:
    with mlflow.start_run(run_name=f'eval-{CODE_SIG[:8]}') as run:
        PARENT_ID = run.info.run_id
        mlflow.log_params({k: v for k, v in CFG.items() if k not in ('loss', 'smoke_caps')})
        mlflow.log_params({'loss_' + k: v for k, v in CFG['loss'].items()})
        mlflow.log_dict(dict(arms=ARMS, teacher=TCFG, env=ENV, data_sig=DATA_SIG, identities=IDENTITIES,
                             targets_superseded_by_plan=TARGETS), 'protocol.json')
        mlflow.set_tags(dict(stage='efficacy-eval', smoke=str(SMOKE), model=MODEL_NAME, gpu=ENV['gpu']))
    atomic_json(parent_file, dict(run_id=PARENT_ID, code_sig=CODE_SIG))
with mlflow.start_run(run_id=PARENT_ID):
    mlflow.log_metric('data_min', DATA_MIN)
    _rc = WORK/'heldout_lock_receipt.json'
    if _rc.is_file():
        mlflow.set_tag('heldout_lock_sha', json.loads(_rc.read_text(encoding='utf-8'))['lock_sha'])
sync_mlflow()
print('MLflow parent run:', PARENT_ID)

# %% md teacher
### 5. GenD-CLIP teacher: cache logits + CLS once; check the 'blending searcher' premise
The only source outside Drive: the GenD weights from Hugging Face, pinned by revision + SHA-256. CLIP preprocessing runs on the GPU (bicubic resize to 224 + CLIP normalisation) instead of `CLIPImageProcessor` on the CPU; the sanity-check cell measures how closely the two agree.

# %% code teacher
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEVICE).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEVICE).view(1, 3, 1, 1)

def load_teacher():
    path = Path(hf_hub_download(TCFG['id'], 'model.safetensors', revision=TCFG['revision'], cache_dir=LOCAL/'hf'))
    if path.stat().st_size != TCFG['weight_bytes'] or file_hash(path) != TCFG['weight_sha']:
        raise IOError('GenD weights SHA256 mismatch')
    cfg = CLIPVisionConfig.from_pretrained(TCFG['clip_id'], revision=TCFG['clip_revision'], cache_dir=LOCAL/'hf')
    vision, head = CLIPVisionModel(cfg), nn.Linear(cfg.hidden_size, 2)
    pre = 'feature_extractor.'
    with safe_open(path, framework='pt', device='cpu') as f:
        keys = set(f.keys())
        expected = {pre + k for k in vision.state_dict() if 'position_ids' not in k}
        if not expected <= keys:
            raise ValueError('GenD key mismatch: ' + str(sorted(expected - keys))[:300])
        vision.load_state_dict({k: f.get_tensor(pre + k) for k in vision.state_dict() if pre + k in keys}, strict=False)
        head.load_state_dict({'weight': f.get_tensor('model.linear.weight'), 'bias': f.get_tensor('model.linear.bias')})
    vision.to(DEVICE).eval().requires_grad_(False); head.to(DEVICE).eval().requires_grad_(False)

    @torch.inference_mode()
    def score(x_u8):                                  # uint8 N,3,H,W (CPU, numpy or tensor)
        x = torch.as_tensor(np.ascontiguousarray(x_u8)).to(DEVICE, non_blocking=True).float().div_(255)
        x = F.interpolate(x, size=(224, 224), mode='bicubic', antialias=True, align_corners=False).clamp_(0, 1)
        with torch.autocast('cuda', dtype=torch.float16):
            feat = F.normalize(vision(pixel_values=(x - CLIP_MEAN) / CLIP_STD).pooler_output.float(), dim=1)
        logits = head(feat)
        return (logits[:, 1] - logits[:, 0]).float().cpu(), feat.half().cpu()
    score.vision, score.head = vision, head
    return score

def teacher_outputs(score, x, desc):
    zs, fs = [], []
    for i in tqdm(range(0, len(x), CFG['teacher_batch']), desc=desc, mininterval=10):
        z, f = score(x[i:i + CFG['teacher_batch']]); zs.append(z); fs.append(f)
    z = torch.cat(zs)
    if not torch.isfinite(z).all():
        raise FloatingPointError('Teacher NaN')
    return z, torch.cat(fs)

tcache = WORK/'teacher_cache'/f'{digest([TCFG, DATA_SIG, "gpu-preproc-v1"])[:16]}.pt'
t0 = time.time(); SCORE = None
if tcache.is_file():
    T_OUT = torch.load(tcache, weights_only=True); print('READ teacher cache', tcache.name)
else:
    SCORE = load_teacher()
    T_OUT = {n: teacher_outputs(SCORE, s['x'], f'GenD {n}') for n, s in (('train', TRAIN), ('val', VAL))}
    tmp = LOCAL/'tcache.pt'; torch.save(T_OUT, tmp); copy_atomic(tmp, tcache)
TEACHER_MIN = (time.time() - t0) / 60
TRAIN['t_logit'], TRAIN['t_feat'] = T_OUT['train']; VAL['t_logit'], VAL['t_feat'] = T_OUT['val']

def teacher_diagnostic(split, name):
    m, z = split['meta'], split['t_logit'].numpy(); real = split['kind'] == KIND_REAL
    rows = []
    for grp, sel in [('SBI', split['kind'] == KIND_SBI), *[(k, (m.method == k).to_numpy()) for k in METHODS],
                     ('FF_all', split['kind'] == KIND_FF)]:
        if sel.any():
            rows.append(dict(split=name, fake_group=grp, frames=int(sel.sum()),
                             teacher_auc_vs_real=auc(np.r_[np.zeros(real.sum()), np.ones(sel.sum())], np.r_[z[real], z[sel]])))
    g = kd_gate(split['t_logit'], torch.from_numpy(split['y']), torch.from_numpy(split['kind']), 'c', CFG['loss']['tau'], 1.0)
    cov = pd.Series(g.numpy(), index=m.method.to_numpy()).groupby(level=0).mean().rename(name)
    return pd.DataFrame(rows), cov

diag, cov = zip(*(teacher_diagnostic(s, n) for s, n in ((TRAIN, 'train'), (VAL, 'val'))))
DIAG = pd.concat(diag); COVER = pd.concat(cov, axis=1)
display(DIAG); display(COVER)                      # COVER: share of samples passing gate c(x), by type
PREMISE_AUC = float(DIAG.query("split=='val' and fake_group=='SBI'").teacher_auc_vs_real.iloc[0])
with mlflow.start_run(run_id=PARENT_ID):
    mlflow.log_metrics({'teacher/cache_min': TEACHER_MIN,
                        **{mlkey(f'teacher/{r.split}_{r.fake_group}_auc'): r.teacher_auc_vs_real for r in DIAG.itertuples()}})
    mlflow.log_table(DIAG, 'teacher_diagnostic.json'); mlflow.log_table(COVER.reset_index(), 'gate_c_coverage.json')
print(f'Blending-searcher premise (val, real vs SBI): teacher AUROC = {PREMISE_AUC:.3f}')

# %% md student
### 6. Student, GPU augmentation and training loop
ImageNet initialisation from `initialization/seed_42/imagenet.pt` on Drive, **zero-initialised head** (timm's default head gives initial logits with std ≈ 29, which broke pilot v1). The 1280→1024 projector is used only during training. The checkpoint is selected by FF++ val video AUROC (fixed in advance).

# %% code student
INIT = torch.load(INIT_PATH, map_location='cpu', weights_only=False)
assert INIT['model_name'] == MODEL_NAME, INIT['model_name']
MEAN = torch.tensor(INIT['preprocess']['mean'], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor(INIT['preprocess']['std'], device=DEVICE).view(1, 3, 1, 1)

class Student(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.net = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
        sd = {k: v for k, v in INIT['model'].items() if not k.startswith('classifier')}
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith('classifier') for k in missing), (missing, unexpected)
        nn.init.zeros_(self.net.get_classifier().weight); nn.init.zeros_(self.net.get_classifier().bias)
        self.proj = nn.Linear(self.net.head_hidden_size, 1024)
    def forward(self, x):
        pre = self.net.forward_head(self.net.forward_features(x), pre_logits=True)
        return self.net.get_classifier()(pre).flatten(), self.proj(pre)

class Deploy(nn.Module):
    """Inference model: MobileNetV4 + binary head only (no projector)."""
    def __init__(self, state):
        super().__init__()
        self.net = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
        self.net.load_state_dict(state)
    def forward(self, x):
        return self.net(x).flatten()

INFER_PARAMS = sum(p.numel() for p in Student(CFG['seed']).net.parameters())
print(f'Inference parameters: {INFER_PARAMS/1e6:.3f}M (projector excluded)')

def probe_amp():
    """Run a real forward+backward; if cuDNN has no kernel for the dtype, fall back fp16 -> fp32."""
    global AMP_DTYPE
    probe = Student(0).to(DEVICE).to(memory_format=torch.channels_last)
    x = torch.randn(4, 3, 224, 224, device=DEVICE).contiguous(memory_format=torch.channels_last)
    for dtype in dict.fromkeys([AMP_DTYPE, torch.float16, torch.float32]):
        try:
            with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                s, p = probe(x)
            (s.float().sum() + p.float().sum()).backward(); torch.cuda.synchronize()
            AMP_DTYPE = dtype; break
        except RuntimeError as e:
            print(f'AMP {dtype} failed ({str(e)[:80]}...), trying another dtype')
            probe.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    else:
        raise RuntimeError('No dtype can run the student')
    del probe; torch.cuda.empty_cache()
    ENV['amp'] = str(AMP_DTYPE); print('AMP dtype:', AMP_DTYPE)
probe_amp()

def jpeg_cpu(x_u8, rng):
    x = torch.from_numpy(np.ascontiguousarray(x_u8))
    for i in np.flatnonzero(rng.random(len(x)) < CFG['jpeg_p']):
        x[i] = decode_jpeg(encode_jpeg(x[i], quality=int(rng.integers(CFG['jpeg_q'][0], CFG['jpeg_q'][1] + 1))))
    return x

def gpu_view(x_u8, train, gen=None, size=224):
    """uint8 N,3,H,W -> normalised size x size. Train: random crop (scale) + flip via affine_grid, vectorised."""
    x = torch.as_tensor(x_u8).to(DEVICE, non_blocking=True).float().div_(255)
    n = x.shape[0]
    if train:
        lo, hi = CFG['crop_scale']
        s = torch.empty(n, device=DEVICE).uniform_(lo, hi, generator=gen)
        tx = (torch.rand(n, device=DEVICE, generator=gen) * 2 - 1) * (1 - s)
        ty = (torch.rand(n, device=DEVICE, generator=gen) * 2 - 1) * (1 - s)
        flip = torch.where(torch.rand(n, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
        theta = torch.zeros(n, 2, 3, device=DEVICE)
        theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = s * flip, tx, s, ty
        x = F.grid_sample(x, F.affine_grid(theta, (n, 3, size, size), align_corners=False),
                          mode='bilinear', padding_mode='reflection', align_corners=False)
    elif x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode='bilinear', antialias=True, align_corners=False)
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def predict(model, x_u8, size=224):
    model.eval(); out = []
    for i in range(0, len(x_u8), CFG['eval_batch']):
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            z = model(gpu_view(np.ascontiguousarray(x_u8[i:i + CFG['eval_batch']]), False, size=size))
        out.append((z[0] if isinstance(z, tuple) else z).float().sigmoid().cpu())
    p = torch.cat(out).numpy()
    if not np.isfinite(p).all():
        raise FloatingPointError('Prediction NaN')
    return p

def val_metrics(model, size=224):
    m = VAL['meta'].assign(p=predict(model, VAL['x'], size))
    v = video_table(m, ['p']); kinds = m.groupby('video').kind.first().reindex(v.video).to_numpy()
    ff, sb = kinds != KIND_SBI, kinds != KIND_FF
    return dict(val_ff_auc=auc(v.label[ff], v.p[ff]), val_sbi_auc=auc(v.label[sb], v.p[sb]))

def epoch_indices(arm, epoch):
    k, var = TRAIN['kind'], TRAIN['variant']
    keep = (k != KIND_SBI) | ((var == epoch % CFG['sbi_bank']) if ARMS[arm]['sbi'] else False)
    return np.flatnonzero(keep)

def model_name(arm, seed):
    """Seed 42 keeps its old name (matches existing prediction columns); other seeds: 'E0#s123'."""
    return arm if seed == 42 else f'{arm}#s{seed}'

def arm_key(arm, seed=42):
    """Base arms keep their original key (existing runs are found again); later arms add their own config to the key.
    Seeds other than 42 add ('seed', s) to the key -> separate run folder; seed 42 is unchanged."""
    base = [CODE_SIG, arm] if arm in ARMS_BASE else [CODE_SIG, arm, ARMS[arm], EXTRA_CFG]
    return base if seed == 42 else base + [('seed', seed)]

def run_dir(arm, seed=42):
    return WORK/'runs'/f'{arm}_s{seed}_{digest(arm_key(arm, seed))[:10]}'

def degrade_cpu(x_u8, rng):
    """Strong degradation augmentation (DEG arm) on uint8 N,3,H,W images before the GPU crop: with probability p an image is
    downscaled-upscaled, Gaussian-blurred and JPEG-compressed at low quality; other images get the usual JPEG augmentation."""
    d = EXTRA_CFG['deg']
    x = torch.from_numpy(np.array(x_u8, copy=True))          # never modify the caller's array
    for i in range(len(x)):
        if rng.random() < d['p']:
            im = Image.fromarray(x[i].permute(1, 2, 0).numpy()); S = im.size[0]
            f = rng.uniform(*d['scale']); im = im.resize((max(8, int(S * f)),) * 2, Image.BILINEAR).resize((S, S), Image.BILINEAR)
            im = im.filter(ImageFilter.GaussianBlur(rng.uniform(*d['blur'])))
            b = io.BytesIO(); im.save(b, format='JPEG', quality=int(rng.integers(d['jpeg_q'][0], d['jpeg_q'][1] + 1))); b.seek(0)
            x[i] = torch.from_numpy(np.asarray(Image.open(b).convert('RGB'))).permute(2, 0, 1)
        elif rng.random() < CFG['jpeg_p']:
            x[i] = decode_jpeg(encode_jpeg(x[i], quality=int(rng.integers(CFG['jpeg_q'][0], CFG['jpeg_q'][1] + 1))))
    return x

from PIL import ImageFilter

def train_arm(arm, seed=42):
    cfg = dict(ARMS[arm], **CFG['loss'])
    res = cfg.get('res', 224)                                  # network input size of this arm
    sig = digest(arm_key(arm, seed)); out = run_dir(arm, seed); out.mkdir(parents=True, exist_ok=True)
    if (out/'completed.json').is_file():
        print('SKIP (already trained)', out.name)
        return dict(json.loads((out/'completed.json').read_text()), model=model_name(arm, seed))
    with (out/'sessions.jsonl').open('a', encoding='utf-8') as f:     # every session that trains part of this run
        f.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), gpu=ENV['gpu'], amp=str(AMP_DTYPE),
                                torch=ENV['torch'], timm=ENV['timm'], train_code_sha=TRAIN_CODE_SHA)) + '\n')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = Student(seed).to(DEVICE).to(memory_format=torch.channels_last)
    decay = [p for p in model.parameters() if p.ndim > 1]; no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': CFG['weight_decay']},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=CFG['lr'], fused=True)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP_DTYPE == torch.float16)
    spe = math.ceil(len(epoch_indices(arm, 0)) / CFG['batch'])
    total, warm = spe * CFG['epochs'], spe * CFG['warmup_epochs']
    start, step, history, best = 1, 0, [], dict(auc=-1.0, epoch=0)
    if (out/'last.pt').is_file():                     # resume after a lost session
        st = torch.load(out/'last.pt', map_location='cpu', weights_only=False)
        assert st['sig'] == sig
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); scaler.load_state_dict(st['scaler'])
        start, step, history, best = st['epoch'] + 1, st['step'], st['history'], st['best']
    run_id = json.loads((out/'mlflow_run.json').read_text())['run_id'] if (out/'mlflow_run.json').is_file() else None
    child = dict(run_id=run_id) if run_id else dict(run_name=f'{arm}-s{seed}')
    with mlflow.start_run(run_id=PARENT_ID), mlflow.start_run(nested=True, **child) as run:
        atomic_json(out/'mlflow_run.json', dict(run_id=run.info.run_id))
        if run_id is None:
            mlflow.log_params(dict(arm=arm, seed=seed, sbi=cfg['sbi'], kd=cfg['kd'], gate=cfg['gate'], steps_per_epoch=spe,
                                   train_frames_per_epoch=len(epoch_indices(arm, 0)), infer_params=INFER_PARAMS))
        gen = torch.Generator(device=DEVICE)
        for epoch in range(start, CFG['epochs'] + 1):
            idx_all = epoch_indices(arm, epoch); rng = np.random.default_rng([seed, epoch]); rng.shuffle(idx_all)
            gen.manual_seed(seed * 1000 + epoch)
            y_all = TRAIN['y'][idx_all]
            pos_weight = torch.tensor([(y_all == 0).sum() / max(1, (y_all == 1).sum())], device=DEVICE, dtype=torch.float32)
            model.train(); torch.cuda.synchronize(); t_ep = time.time(); torch.cuda.reset_peak_memory_stats()
            agg = collections.defaultdict(float); gnorms = []
            for b in range(0, len(idx_all), CFG['batch']):
                idx = np.sort(idx_all[b:b + CFG['batch']])      # read the memmap in increasing order
                if len(idx) < 2:
                    continue
                for g in opt.param_groups:
                    g['lr'] = lr_at(step, total, warm, CFG['lr'])
                x = gpu_view((degrade_cpu if cfg.get('deg') else jpeg_cpu)(TRAIN['x'][idx], rng), True, gen, res)
                y = torch.from_numpy(TRAIN['y'][idx]).to(DEVICE)
                kind = torch.from_numpy(TRAIN['kind'][idx]).to(DEVICE)
                tl = TRAIN['t_logit'][idx].to(DEVICE); tf = TRAIN['t_feat'][idx].to(DEVICE)
                with torch.autocast('cuda', dtype=AMP_DTYPE):
                    s_logit, s_proj = model(x)
                loss, parts = bakd_loss(s_logit.float(), s_proj.float(), y, tl, tf, kind, cfg, pos_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{arm} e{epoch} step{step}: loss NaN/Inf — lower lr or check the inputs')
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                gn = float(nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip']))
                if math.isfinite(gn):
                    gnorms.append(gn)
                else:
                    agg['amp_skipped'] += 1
                if step == 0:
                    print(f'{arm}: step-0 bce={float(parts["bce"]):.3f} (≈0.69 expected), grad-norm={gn:.2f}')
                    mlflow.log_metrics({'step0_bce': float(parts['bce']), 'step0_grad_norm': gn})
                scaler.step(opt); scaler.update(); step += 1
                agg['loss'] += float(loss) * len(idx); agg['n'] += len(idx)
                for k, v in parts.items():
                    agg[k] += float(v) * len(idx)
            torch.cuda.synchronize(); sec = time.time() - t_ep
            row = dict(epoch=epoch, **{k: agg[k] / agg['n'] for k in ('loss', 'bce', 'kd', 'feat', 'gate_mean')},
                       lr=opt.param_groups[0]['lr'], amp_skipped=agg['amp_skipped'],
                       grad_norm_mean=float(np.mean(gnorms)) if gnorms else float('nan'),
                       grad_norm_max=float(np.max(gnorms)) if gnorms else float('nan'),
                       epoch_sec=sec, img_per_sec=agg['n'] / sec, peak_mem_gb=torch.cuda.max_memory_allocated() / 1024**3,
                       **val_metrics(model, res))
            history.append(row); print(arm, {k: round(v, 4) for k, v in row.items()})
            mlflow.log_metrics({k: v for k, v in row.items() if k != 'epoch'}, step=epoch)
            if row['val_ff_auc'] > best['auc']:                  # tie -> keep the earlier epoch
                best = dict(auc=row['val_ff_auc'], epoch=epoch)
                torch.save(model.net.state_dict(), LOCAL/'best.pt'); copy_atomic(LOCAL/'best.pt', out/'best.pt')
            tmp = LOCAL/'last.pt'
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                            step=step, history=history, best=best, sig=sig), tmp)
            copy_atomic(tmp, out/'last.pt')
            sync_mlflow()
        torch.save(model.net.state_dict(), LOCAL/'final.pt'); copy_atomic(LOCAL/'final.pt', out/'final.pt')
        hist = pd.DataFrame(history); hist.to_csv(out/'history.csv', index=False)
        res = dict(arm=arm, seed=seed, model=model_name(arm, seed), run_id=run.info.run_id,
                   train_code_sha=TRAIN_CODE_SHA, amp=str(AMP_DTYPE), gpu=ENV['gpu'], torch=ENV['torch'], timm=ENV['timm'], mode=MODE,
                   train_min=float(hist.epoch_sec.sum() / 60),
                   best_epoch=best['epoch'], best_val_ff_auc=best['auc'], final_val_ff_auc=float(hist.val_ff_auc.iloc[-1]))
        mlflow.log_metrics({k: v for k, v in res.items() if isinstance(v, (int, float)) and k != 'seed'})
        mlflow.log_artifact(str(out/'history.csv')); mlflow.log_artifact(str(out/'best.pt'))
    sess = [json.loads(l) for l in (out/'sessions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    res['sessions'] = sess
    res['mixed_env'] = len({(x['gpu'], x['amp'], x['torch'], x['train_code_sha']) for x in sess}) > 1
    atomic_json(out/'completed.json', res); sync_mlflow()
    (out/'last.pt').unlink(missing_ok=True)                    # only after completed.json exists
    del model, opt; gc.collect(); torch.cuda.empty_cache()
    return res

# %% md debug
### 7. Sanity checks before spending GPU time
(a) SBI gallery; (b) GPU CLIP preprocessing matches `CLIPImageProcessor` (logit correlation, AUROC and gate agreement); (c) teacher FF++ val AUROC > 0.9; (d) overfit one batch: initial BCE ≈ 0.69 and < 0.1 after 80 steps; (e) BAKD loss finite, gate rate by sample type.

# %% code debug
if RUN_DEBUG_CHECKS:
    import matplotlib.pyplot as plt
    real_i = np.flatnonzero(TRAIN['kind'] == KIND_REAL)[:4]
    sbi_i = [int(np.flatnonzero((TRAIN['meta'].parent.to_numpy() == i) & (TRAIN['kind'] == KIND_SBI))[0]) for i in real_i]
    fig, ax = plt.subplots(3, 4, figsize=(12, 9))
    for j, (r, s) in enumerate(zip(real_i, sbi_i)):
        a, b = TRAIN['x'][r].transpose(1, 2, 0), TRAIN['x'][s].transpose(1, 2, 0)
        ax[0, j].imshow(a); ax[1, j].imshow(b); ax[2, j].imshow(np.abs(a.astype(int) - b.astype(int)).sum(-1), cmap='magma')
        for k in range(3):
            ax[k, j].axis('off')
    ax[0, 0].set_title('real'); ax[1, 0].set_title('SBI'); ax[2, 0].set_title('|real − SBI|')
    plt.tight_layout(); fig.savefig(LOCAL/'sbi_gallery.png', dpi=80); plt.show()

    if SCORE is None:
        SCORE = load_teacher()
    proc = CLIPImageProcessor.from_pretrained(TCFG['clip_id'], revision=TCFG['clip_revision'], cache_dir=LOCAL/'hf')
    # Stratified sample real / FF / SBI (64 each), compared with exactly the cached logits used in training.
    # (An earlier version used the first 32 val frames = few videos of one type -> narrow logit range -> spuriously low Pearson.)
    rng_dbg = np.random.default_rng(0)
    pick = np.sort(np.concatenate([rng_dbg.choice(np.flatnonzero(VAL['kind'] == k), min(64, int((VAL['kind'] == k).sum())),
                                                  replace=False) for k in (KIND_REAL, KIND_FF, KIND_SBI)]))
    sample = np.ascontiguousarray(VAL['x'][pick]); ref = []
    for i in range(0, len(sample), 32):
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            pix = proc(images=list(sample[i:i + 32].transpose(0, 2, 3, 1)), return_tensors='pt')['pixel_values'].to(DEVICE)
            r = SCORE.head(F.normalize(SCORE.vision(pixel_values=pix).pooler_output.float(), dim=1)).float()
        ref.append((r[:, 1] - r[:, 0]).cpu().numpy())
    ref = np.concatenate(ref); gpu = VAL['t_logit'].numpy()[pick]; yk = VAL['y'][pick]
    corr = float(np.corrcoef(ref, gpu)[0, 1]); rel = float(np.abs(ref - gpu).mean() / ref.std())
    auc_ref, auc_gpu = auc(yk, ref), auc(yk, gpu)
    tau_logit = math.log(CFG['loss']['tau'] / (1 - CFG['loss']['tau'])); sgn = 2 * yk - 1
    gate_agree = float(np.mean((ref * sgn >= tau_logit) == (gpu * sgn >= tau_logit)))
    print(f'(b) teacher GPU vs CLIPImageProcessor on {len(pick)} stratified frames: corr={corr:.4f}, '
          f'|Δ|/std={rel:.3f}, AUROC {auc_ref:.4f} vs {auc_gpu:.4f}, gate c(x) agreement {gate_agree:.3f}')
    assert (corr > 0.98 and rel < 0.15 and abs(auc_ref - auc_gpu) < 0.01 and gate_agree > 0.95) or SMOKE, \
        'Teacher preprocessing really differs: stop and report line (b)'

    vf = VAL['kind'] != KIND_SBI
    t_val = auc(VAL['y'][vf], VAL['t_logit'].numpy()[vf])
    print(f'(c) teacher FF++ val frame AUROC = {t_val:.3f}')
    assert t_val > 0.9 or SMOKE, 'Teacher unexpectedly weak on FF++ val'

    model = Student(CFG['seed']).to(DEVICE).to(memory_format=torch.channels_last)
    idx = np.sort(np.r_[np.flatnonzero(TRAIN['kind'] == KIND_REAL)[:16], np.flatnonzero(TRAIN['kind'] == KIND_FF)[:8],
                        np.flatnonzero(TRAIN['kind'] == KIND_SBI)[:8]])
    x = gpu_view(np.ascontiguousarray(TRAIN['x'][idx]), False); y = torch.from_numpy(TRAIN['y'][idx]).to(DEVICE)
    kind = torch.from_numpy(TRAIN['kind'][idx]).to(DEVICE)
    tl, tf = TRAIN['t_logit'][idx].to(DEVICE), TRAIN['t_feat'][idx].to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3); cfg = dict(ARMS.get('BAKD', ARMS[list(ARMS)[-1]]), **CFG['loss'])
    model.train(); first = None
    for it in range(80):
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            s, pj = model(x)
        loss, parts = bakd_loss(s.float(), pj.float(), y, tl, tf, kind, cfg)
        first = float(parts['bce']) if first is None else first
        opt.zero_grad(); loss.backward(); opt.step()
        assert torch.isfinite(loss), f'NaN at step {it}'
    g = kd_gate(tl, y, kind, 'cw', cfg['tau'], cfg['lam_sbi'])
    print(f'(d,e) first BCE={first:.3f} -> last={float(parts["bce"]):.4f} | kd={float(parts["kd"]):.4f} | gate by type:',
          {n: round(float(g[kind == k].mean()), 3) for n, k in (('real', 0), ('ff', 1), ('sbi', 2))})
    assert abs(first - math.log(2)) < 0.05, 'Initial BCE differs from ln2: is the head zero-initialised?'
    assert float(parts['bce']) < 0.1, 'Cannot overfit 32 images: check labels/augmentation/lr'
    with mlflow.start_run(run_id=PARENT_ID):
        mlflow.log_artifact(str(LOCAL/'sbi_gallery.png'), 'debug')
        mlflow.log_metrics({'debug/teacher_preproc_corr': corr, 'debug/teacher_val_ff_auc': t_val})
    del model, opt; torch.cuda.empty_cache()
if SCORE is not None and not TEACHER_ON_TEST:
    del SCORE; SCORE = None; gc.collect(); torch.cuda.empty_cache()

# %% md run
### 8. Train every (seed, arm) in `RUNS` (15 epochs each)
Each run resumes from `last.pt` and is skipped if `completed.json` exists. A status table is printed first.

# %% code run
# Typical T4 minutes per arm (15 epochs), measured in the eval-v1 runs; only used for the remaining-time estimate.
T4_MIN = {'E0': 18, 'KD': 20, 'SBI': 27, 'SBI+KD': 30, 'BAKD': 30, 'DEG': 22, 'RES256': 27, 'RES320': 30}
status = pd.DataFrame([dict(seed=s, arm=a, done=(run_dir(a, s)/'completed.json').is_file(),
                            resumable=(run_dir(a, s)/'last.pt').is_file()) for s, a in RUNS])
todo = status[~status.done]
print(f'Runs: {int(status.done.sum())}/{len(status)} complete; remaining ≈ '
      f'{sum(T4_MIN.get(a, 30) for a in todo.arm) / 60 * (CFG["epochs"] / 15):.1f} h of training on a T4')
display(status.pivot(index='arm', columns='seed', values='done').fillna(''))
# Seed 42 is exploratory and must only be re-used: never (re)train it here.
assert DRY_RUN or not len(todo[todo.seed == 42]), f'seed-42 runs missing: {list(todo[todo.seed == 42].arm)} — check WORK/runs'
TRAINED = [train_arm(arm, seed) for seed, arm in RUNS]
display(pd.DataFrame(TRAINED)[['model', 'seed', 'train_min', 'best_epoch', 'best_val_ff_auc', 'final_val_ff_auc']].round(4))

# %% md eval
### 9. Standard evaluation: 32 frames per video, every checkpoint in **one read** of each test set
Each test ZIP is copied to `/content`, read exactly once and then deleted; every decoded batch goes through all checkpoints that still lack a prediction column (and the teacher, once). Frame predictions are stored in `eval/<sig>/<set>.csv.gz`, so this step resumes per test set.

# %% code eval
EVAL_DIR = WORK/'eval'/CODE_SIG[:12]; EVAL_DIR.mkdir(parents=True, exist_ok=True)
ALL_MODELS = {}
_have = [set(pd.read_csv(EVAL_DIR/f'{ds}.csv.gz', nrows=0).columns) if (EVAL_DIR/f'{ds}.csv.gz').is_file() else set()
         for ds in TEST_SETS]
for seed, arm in RUNS:
    # Seed 42: best-val + final epoch (as before). Confirmatory seeds: best-val only (the plan's primary checkpoint).
    for which in (('best', 'final') if seed == 42 else ('best',)):
        if all(f'{model_name(arm, seed)}@{which}' in h for h in _have):
            continue                                         # already scored on every test set
        ALL_MODELS[f'{model_name(arm, seed)}@{which}'] = Deploy(
            torch.load(run_dir(arm, seed)/f'{which}.pt', map_location='cpu', weights_only=True)
        ).to(DEVICE).to(memory_format=torch.channels_last).eval()
if TEACHER_ON_TEST and SCORE is None:
    SCORE = load_teacher()
MODEL_SIZE = {k: ARMS[k.split('@')[0].split('#')[0]].get('res', 224) for k in ALL_MODELS}

def native_sizes(zpath, rows, n=16):
    """Native size (w, h) of the first frames — shows whether RES320 is an upsampling."""
    with zipfile.ZipFile(zpath) as z:
        return collections.Counter(Image.open(io.BytesIO(z.read(r['member']))).size for r in rows[:n])

@torch.inference_mode()
def score_batch(batches, models, with_teacher):
    """batches: {size: uint8 N,3,s,s} — each checkpoint only receives images PIL-resized directly to its own size,
    so a prediction column does not depend on which other checkpoints are scored in the same session."""
    out = {}
    with torch.autocast('cuda', dtype=AMP_DTYPE):
        views = {s: gpu_view(b, False, size=s) for s, b in batches.items()}   # already the right size -> normalise only
        for name, m in models.items():
            out[name] = m(views[MODEL_SIZE[name]]).float().sigmoid().cpu().numpy()
    if with_teacher:
        out['GenD_teacher'] = SCORE(batches[224])[0].sigmoid().numpy()
    return out

DECODE_TAG = 'PIL-bilinear-direct'      # the single preprocessing path for every new column

def legacy_meta(col):
    """Provenance of columns scored before sidecars existed (seed 42, exploratory)."""
    arm = col.split('@')[0].split('#')[0]
    m = dict(code_sha='legacy-pre-2026-11-23', eval_code_sha='legacy', amp='torch.float16', gpu='Tesla T4', seed=42,
             legacy_unverified=True)   # declared from the log, cannot be verified -> exploratory use only
    if arm == 'RES256':      # RES scoring run: decoded at 320, then GPU-downsampled to 256 (before the M1 fix)
        return dict(m, decode='PIL-bilinear-320+GPU-antialias', size=256)
    return dict(m, decode=DECODE_TAG, size=ARMS_ALL_RES.get(arm, 224))

ARMS_ALL_RES = {'RES256': 256, 'RES320': 320}
def train_provenance(name):
    arm = name.split('@')[0]
    seed = int(arm.split('#s')[1]) if '#s' in arm else 42
    done = run_dir(arm.split('#')[0], seed)/'completed.json'
    info = json.loads(done.read_text()) if done.is_file() else {}
    return dict(code_sha=info.get('train_code_sha', 'legacy-pre-2026-11-23'), amp=info.get('amp', 'unknown'),
                gpu=info.get('gpu', 'unknown'), seed=seed)

t0 = time.time()
for ds in TEST_SETS:
    path = EVAL_DIR/f'{ds}.csv.gz'
    # Score only checkpoints that have no column in the prediction file yet, then merge (same frame order as SEL).
    old = pd.read_csv(path) if path.is_file() else None
    if old is not None and list(old.member) != [r['member'] for r in SEL[ds]]:
        raise ValueError(f'{ds}: existing prediction file has a different frame list')
    MODELS = {k: v for k, v in ALL_MODELS.items() if old is None or k not in old.columns}
    want_teacher = TEACHER_ON_TEST and (old is None or 'GenD_teacher' not in old.columns)
    if not MODELS and not want_teacher:
        print('SKIP (fully scored)', ds); continue
    print(f'{ds}: scoring {list(MODELS)}' + (' + teacher' if want_teacher else ''))
    rows = SEL[ds]; key = 'FFpp' if ds.startswith('FFpp') else ds
    preds = collections.defaultdict(lambda: np.full(len(rows), np.nan, dtype=np.float32))
    buf_i, buf_x = [], []
    sizes = tuple(sorted({MODEL_SIZE[k] for k in MODELS} | ({224} if want_teacher else set())))
    def flush():
        if buf_i:
            batches = {s: np.stack([a[s] for a in buf_x]).transpose(0, 3, 1, 2) for s in sizes}
            out = score_batch(batches, MODELS, want_teacher)
            for name, v in out.items():
                preds[name][buf_i] = v
            buf_i.clear(); buf_x.clear()
    zp = stage_zip(key)
    print(f'  {DECODE_TAG} at {sizes} | native size (first 16 frames):', dict(native_sizes(zp, rows)))
    for i, arr, _ in tqdm(decoded(zp, rows, sizes, False), total=len(rows), desc=f'eval {ds}', mininterval=10):
        buf_i.append(i); buf_x.append(arr)
        if len(buf_i) == CFG['eval_batch']:
            flush()
    flush()
    frame = (old if old is not None else pd.DataFrame(rows)[['member', 'video', 'label']]).assign(**preds)
    if frame[list(preds)].isna().any().any():
        raise ValueError(f'{ds}: some frames were not scored')
    # Per-column provenance sidecar: only add new keys, never change existing ones.
    meta_path = EVAL_DIR/f'{ds}.meta.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {}
    for c in frame.columns:
        if c in ('member', 'video', 'label') or c in meta:
            continue
        if c in preds:
            meta[c] = dict(train_provenance(c) if c != 'GenD_teacher' else
                           dict(seed=None, code_sha='teacher', tcfg_digest=digest(TCFG), weight_sha=TCFG['weight_sha']),
                           decode=DECODE_TAG, size=MODEL_SIZE.get(c, 224), train_code_sha_at_eval=TRAIN_CODE_SHA,
                           eval_amp=str(AMP_DTYPE), eval_gpu=ENV['gpu'], mode=MODE)
        else:
            meta[c] = legacy_meta(c)
    tmp = LOCAL/f'{ds}.csv.gz'; frame.to_csv(tmp, index=False); copy_atomic(tmp, path)
    atomic_json(meta_path, meta)
    release_zip(key)                                 # each ZIP serves one test set only -> delete now to free disk
EVAL_MIN = (time.time() - t0) / 60
print(f'Evaluation done in {EVAL_MIN:.1f} min')

# %% md h5_probe
### 9b. H5 — does E0 detect SBI when both classes are JPEG-compressed at Q75? (plan Task 7)
For each E0 best-val checkpoint in `RUNS`: FF++ val real frames and SBI val frames (bank variant 0, the same val pack used in training), **both** JPEG Q75, video-level AUROC (mean of 8 frames). Writes `h5/E0_s<seed>.json`.

# %% code h5_probe
H5_DIR = WORK/'h5'; H5_DIR.mkdir(parents=True, exist_ok=True)

def jpeg_nchw(x_u8, q=75):
    out = np.empty_like(x_u8)
    for i, im in enumerate(x_u8):
        b = io.BytesIO(); Image.fromarray(im.transpose(1, 2, 0)).save(b, format='JPEG', quality=q); b.seek(0)
        out[i] = np.asarray(Image.open(b).convert('RGB')).transpose(2, 0, 1)
    return out

_real, _sbi = VAL['kind'] == KIND_REAL, VAL['kind'] == KIND_SBI
for seed, arm in RUNS:
    out = H5_DIR/f'E0_s{seed}.json'
    if arm != 'E0' or out.is_file():
        continue
    m = Deploy(torch.load(run_dir('E0', seed)/'best.pt', map_location='cpu', weights_only=True)).to(DEVICE).to(memory_format=torch.channels_last)
    pr = predict(m, jpeg_nchw(np.asarray(VAL['x'][_real])))
    ps = predict(m, jpeg_nchw(np.asarray(VAL['x'][_sbi])))
    rv = pd.Series(pr).groupby(VAL['meta'].video.to_numpy()[_real]).mean()
    sv = pd.Series(ps).groupby(VAL['meta'].video.to_numpy()[_sbi]).mean()
    res = dict(seed=seed, auc_video=auc(np.r_[np.zeros(len(rv)), np.ones(len(sv))], np.r_[rv.to_numpy(), sv.to_numpy()]),
               auc_frame=auc(np.r_[np.zeros(len(pr)), np.ones(len(ps))], np.r_[pr, ps]), real_videos=len(rv), sbi_videos=len(sv),
               protocol='FF++ val real vs SBI bank variant 0, both JPEG Q75, video = mean of val frames, best-val checkpoint',
               train_code_sha=json.loads((run_dir('E0', seed)/'completed.json').read_text()).get('train_code_sha'), mode=MODE)
    atomic_json(out, res); print('H5', res)
    del m; torch.cuda.empty_cache()

# %% md stats
### 9c. Pre-registered statistics (H1–H5)
Runs `seed_stats.py` (H1–H3) and `h4h5_stats.py` (H4–H5) — the same code that was tested on synthetic data, embedded by the builder — on all predictions in `eval/<sig>/`. A missing seed gives "not yet available" (with a provisional reading); nothing is ever imputed. In the dry run the verdicts only test the pipeline.

# %% code stats
import subprocess
RES_DIR = WORK/'results'; RES_DIR.mkdir(parents=True, exist_ok=True)
for fname, text in STATS_SCRIPTS.items():
    (LOCAL/fname).write_text(text, encoding='utf-8')
_frozen = (WORK/'PAPER_RUN_COMPLETE.json').is_file() or (WORK/'heldout'/'verdicts_at_gate.json').is_file()
if _frozen:
    print('Statistics frozen (held-out stage reached): results/ is not recomputed.')
for cmd in ([] if _frozen else
            [[sys.executable, str(LOCAL/'seed_stats.py'), '--pred-dir', str(EVAL_DIR), '--out', str(RES_DIR)],
             [sys.executable, str(LOCAL/'h4h5_stats.py'), '--pred-dir', str(EVAL_DIR), '--h5-dir', str(H5_DIR), '--out', str(RES_DIR)]]):
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-4000:]); print(r.stderr[-2000:])
    if r.returncode != 0:
        raise RuntimeError(f'{Path(cmd[1]).name} failed (exit code {r.returncode}) — see stderr above')
print((RES_DIR/'tables.md').read_text(encoding='utf-8')[:6000] if (RES_DIR/'tables.md').is_file() else 'no tables.md yet')

# %% md heldout_score
### 9d. Held-out sets — scored ONCE (plan Task 8)
This cell comes AFTER the statistics cell: in full mode it reads the freshly written `results/seed_stats.json` and `results/h4h5.json` and only scores the held-out sets when every pre-registered hypothesis H1–H5 has a verdict (i.e. every planned seed and arm is present). It checks the lock hash against `heldout_lock_receipt.json`, the inventory hash and every frame-list hash, then scores every best-val checkpoint of `RUN_PLAN` (every arm × seed, including the exploratory seed 42) and the teacher on exactly the locked frames, with the same `PIL-bilinear-direct` preprocessing. Outputs: video-level AUROC per checkpoint, per-arm mean over the confirmatory seeds, DF40 per method, the trivial file-size baselines and the pipeline-confound flags. The result file is written once; partial results are kept per archive so the cell resumes after a lost session.

# %% code heldout_score
HELDOUT_GO = True                 # one-shot run: scored automatically once H1–H5 are settled (gate below)
_rc = WORK/'heldout_lock_receipt.json'
EXPECTED_LOCK_SHA = json.loads(_rc.read_text(encoding='utf-8'))['lock_sha'] if _rc.is_file() else None
HO_DIR = WORK/'heldout'
RES_DIR = WORK/'results'
CONFIRM_SEEDS = {a: [s for s in RUN_PLAN if s != 42 and a in RUN_PLAN[s]] for a in dict.fromkeys(
    a for s in RUN_PLAN if s != 42 for a in RUN_PLAN[s])}           # derived from RUN_PLAN (single source of truth)

def tar_decoded(arc_path, rows, sizes):
    """Walk a tar once and decode exactly the members in rows; yields (i, {size: image})."""
    import tarfile
    want = {r['member'].split('::', 1)[1]: i for i, r in enumerate(rows)}
    with tarfile.open(arc_path, 'r|*') as tar:
        for t in tar:
            i = want.pop(t.name, None)
            if i is None:
                continue
            with Image.open(io.BytesIO(tar.extractfile(t).read())) as im:
                im = im.convert('RGB')
                yield i, {s: np.asarray(im.resize((s, s), Image.BILINEAR)) for s in sizes}
    if want:
        raise ValueError(f'{arc_path.name}: {len(want)} locked members are missing')

if DRY_RUN and (HO_DIR/'heldout_results.json').is_file() and LOCK_PATH.is_file() and         json.loads((HO_DIR/'heldout_results.json').read_text(encoding='utf-8')).get('lock_sha') != file_hash(LOCK_PATH):
    shutil.rmtree(HO_DIR); print('dryrun: lock changed -> deleting old dry-run held-out scores and re-scoring')
if HELDOUT_GO and (HO_DIR/'heldout_results.json').is_file():
    print('Held-out sets ALREADY scored (once only) — not re-scoring:', HO_DIR/'heldout_results.json')
elif HELDOUT_GO:
    assert LOCK_PATH.is_file(), 'heldout_lock.json is missing'
    lock_sha = file_hash(LOCK_PATH)
    LOCK = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
    assert LOCK.get('mode') == MODE and LOCK.get('caps') == HELDOUT_CAPS, 'Lock belongs to another mode (dryrun/full)'
    assert LOCK['inventory_sha256'] == file_hash(INV_PATH), 'heldout_inventory.json changed after locking'
    # The checkpoint list must be COMPLETE: every (seed, arm) of RUN_PLAN has finished training.
    plan_runs = [(s, a) for s, arms in RUN_PLAN.items() for a in arms]
    missing_runs = [model_name(a, s) for s, a in plan_runs if not (run_dir(a, s)/'completed.json').is_file()]
    assert not missing_runs, f'Not trained yet: {missing_runs} — held-out sets are scored once, with every checkpoint'
    if not DRY_RUN:
        assert EXPECTED_LOCK_SHA == lock_sha, f'LOCK_SHA {lock_sha} differs from the recorded receipt'
        vp = json.loads((RES_DIR/'seed_stats.json').read_text(encoding='utf-8'))['verdicts_primary']
        hh = json.loads((RES_DIR/'h4h5.json').read_text(encoding='utf-8'))
        open_h = [k for k in ('H1', 'H2', 'H3') if k not in vp or 'not yet available' in str(vp[k])] + \
                 [k for k in ('H4', 'H5') if hh.get(k, {}).get('verdict', 'not yet available') == 'not yet available']
        assert not open_h, f'H1–H5 not settled ({open_h}) — held-out scoring runs only after every hypothesis has a verdict'
        rc = json.loads(_rc.read_text(encoding='utf-8'))
        assert rc.get('stats_sha') == STATS_SHA, 'statistics code changed after the held-out lock'
        # Freeze the confirmatory verdicts that opened the gate (write-once, hashed) before any held-out score exists.
        gate = HO_DIR/'verdicts_at_gate.json'
        if not gate.is_file():
            atomic_json(gate, dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), lock_sha=lock_sha, stats_sha=STATS_SHA,
                                   verdicts=dict(vp, H4=hh['H4']['verdict'], H5=hh['H5']['verdict']),
                                   results_sha={f.name: file_hash(f) for f in sorted(RES_DIR.glob('*')) if f.is_file()}))
    HO_DIR.mkdir(parents=True, exist_ok=True)
    (HO_DIR/'parts').mkdir(exist_ok=True)
    ho_models = {}
    for s, a in plan_runs:
        name = f'{model_name(a, s)}@best'
        ho_models[name] = Deploy(torch.load(run_dir(a, s)/'best.pt', map_location='cpu', weights_only=True)
                                 ).to(DEVICE).to(memory_format=torch.channels_last).eval()
        MODEL_SIZE[name] = {'RES256': 256, 'RES320': 320}.get(a, 224)
    if SCORE is None:
        SCORE = load_teacher()
    cols_all = sorted(ho_models) + ['GenD_teacher']
    print('Scoring held-out sets:', len(ho_models), 'checkpoints + teacher | LOCK_SHA', lock_sha)
    HO_RESULTS, HO_BASELINE = {}, {}
    for name, info in LOCK['sets'].items():
        rows_path = WORK/info['rows_file']
        assert file_hash(rows_path) == info['sha256'], f'{name}: frame-list file was modified after locking'
        rows = json.loads(rows_path.read_text(encoding='utf-8'))
        sizes = tuple(sorted({MODEL_SIZE[k] for k in ho_models} | {224}))
        preds = {c: np.full(len(rows), np.nan, dtype=np.float32) for c in cols_all}
        by_arc = collections.defaultdict(list)
        for i, r in enumerate(rows):
            by_arc[r['archive']].append(i)
        for arc, idxs in sorted(by_arc.items()):
            part = HO_DIR/'parts'/f"{name}__{arc.replace('::', '__').replace('/', '_')}.npz"
            if part.is_file():                                # resume per archive after a lost session
                with np.load(part) as zp:
                    assert str(zp['lock_sha']) == lock_sha, f'{part.name}: belongs to another lock'
                    assert list(zp['cols']) == cols_all and len(zp['pred']) == len(idxs), f'{part.name}: does not match'
                    for k, c in enumerate(cols_all):
                        preds[c][idxs] = zp['pred'][:, k]
                continue
            sub = [rows[i] for i in idxs]
            local_p = stage_any(arc)
            gen = tar_decoded(local_p, sub, sizes) if arc.endswith('.tar.gz') else decoded(local_p, sub, sizes, False)
            buf_i, buf_x = [], []
            def flush():
                if buf_i:
                    out = score_batch({s: np.stack([a[s] for a in buf_x]).transpose(0, 3, 1, 2) for s in sizes}, ho_models, True)
                    for c, v in out.items():
                        preds[c][[idxs[j] for j in buf_i]] = v
                    buf_i.clear(); buf_x.clear()
            for j, arr, *_ in tqdm(gen, total=len(sub), desc=f'{name} {Path(arc).name}', mininterval=30):
                buf_i.append(j); buf_x.append(arr)
                if len(buf_i) == CFG['eval_batch']:
                    flush()
            flush()
            arr_p = np.stack([preds[c][idxs] for c in cols_all], 1)
            assert np.isfinite(arr_p).all(), f'{name}/{arc}: some frames were not scored'
            tmp = LOCAL/'ho_part.npz'
            np.savez(tmp, pred=arr_p, cols=np.array(cols_all), lock_sha=np.array(lock_sha)); copy_atomic(tmp, part)
            if local_p != ROOT/arc:
                local_p.unlink(missing_ok=True)
        frame = pd.DataFrame(rows)
        frame['method'] = frame['method'].fillna('real') if 'method' in frame else 'real'
        frame = frame.assign(**preds)
        frame.to_csv(LOCAL/f'ho_{name}.csv.gz', index=False)
        copy_atomic(LOCAL/f'ho_{name}.csv.gz', HO_DIR/f'{name}.csv.gz')
        teacher_meta = dict(tcfg_digest=digest(TCFG), weight_sha=TCFG['weight_sha'], decode=DECODE_TAG, size=224)
        meta = {c: (teacher_meta if c == 'GenD_teacher' else dict(train_provenance(c), decode=DECODE_TAG, size=MODEL_SIZE[c], mode=MODE))
                for c in cols_all}
        meta['_lock_sha'] = lock_sha
        atomic_json(HO_DIR/f'{name}.meta.json', meta)
        agg = {c: 'mean' for c in cols_all}
        if 'bytes' in frame:
            agg['bytes'] = 'mean'
        v = frame.groupby(['video', 'label', 'method'], as_index=False).agg(agg)
        HO_RESULTS[name] = {c: auc(v.label, v[c]) for c in cols_all}
        if 'bytes' in v:     # trivial baseline: frame file size only (pipeline difference between the classes?)
            HO_BASELINE[name] = dict(bytes_auc=auc(v.label, v['bytes']))
        if name == 'DF40':
            reals = v[v.label == 0]
            score_cols = cols_all + (['bytes'] if 'bytes' in v else [])
            fakes = {m: v[(v.method == m) & (v.label == 1)] for m in sorted(v.method[v.label == 1].unique())}
            HO_RESULTS['DF40_per_method'] = {m: {c: auc(np.r_[np.zeros(len(reals)), np.ones(len(f))],
                                                        np.r_[reals[c].to_numpy(), f[c].to_numpy()]) for c in score_cols}
                                              for m, f in fakes.items()}
    if 'DF40_per_method' in HO_RESULTS:                   # locked DF40 summary = unweighted mean over methods
        pm = HO_RESULTS['DF40_per_method']
        HO_RESULTS['DF40_method_mean'] = {c: float(np.mean([pm[m][c] for m in pm])) for c in cols_all}
        ok = [m for m in pm if not LOCK['sets']['DF40'].get('pipeline_audit_per_method', {}).get(m, {}).get('confound_flag')]
        HO_RESULTS['DF40_method_mean_unflagged'] = {c: float(np.mean([pm[m][c] for m in ok])) if ok else None for c in cols_all}
    # Mean per arm over the confirmatory seeds (seed 42 reported separately, exploratory).
    per_arm = {}
    for name, res in HO_RESULTS.items():
        if name == 'DF40_per_method':
            continue
        for arm, seeds in CONFIRM_SEEDS.items():
            vals = [res[f'{model_name(arm, s)}@best'] for s in seeds if res.get(f'{model_name(arm, s)}@best') is not None]
            if vals:
                per_arm.setdefault(arm, {})[name] = dict(mean=float(np.mean(vals)), n_seeds=len(vals),
                                                         sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                                                         per_seed={s: res[f'{model_name(arm, s)}@best'] for s in seeds
                                                                   if res.get(f'{model_name(arm, s)}@best') is not None},
                                                         seed42=res.get(f'{arm}@best'))
    # Held-out analysis (rule fixed before scoring, descriptive): arm − E0 paired by seed, mean and 90 % t CI in pp,
    # per set; read against the same ±1.5 pp margin as H2. Flagged sets / methods are secondary.
    from scipy import stats as _st
    paired = {}
    for name in [k for k in HO_RESULTS if k != 'DF40_per_method']:
        for arm, seeds in CONFIRM_SEEDS.items():
            if arm == 'E0':
                continue
            d = [100 * (HO_RESULTS[name][f'{model_name(arm, s)}@best'] - HO_RESULTS[name][f'{model_name("E0", s)}@best'])
                 for s in seeds if HO_RESULTS[name].get(f'{model_name(arm, s)}@best') is not None
                 and HO_RESULTS[name].get(f'{model_name("E0", s)}@best') is not None]
            if len(d) >= 2:
                m, se = float(np.mean(d)), float(np.std(d, ddof=1) / np.sqrt(len(d)))
                h = float(_st.t.ppf(0.95, len(d) - 1) * se)
                paired.setdefault(arm, {})[name] = dict(delta_pp=m, ci90=[m - h, m + h], n_seeds=len(d), per_seed_pp=d,
                                                        within_1p5=bool(m - h > -1.5 and m + h < 1.5))
    atomic_json(HO_DIR/'heldout_results.json', dict(
        lock_sha=lock_sha, mode=MODE, checkpoints=cols_all, results=HO_RESULTS, per_arm_confirmatory=per_arm,
        trivial_baseline=HO_BASELINE, paired_vs_E0=paired,
        analysis_rule='descriptive: arm - E0 per held-out set, paired by confirmatory seed, mean and 90% t CI (pp), '
                      'read against the H2 margin +/-1.5 pp; DF40 summary = mean over methods; flagged sets/methods secondary',
        pipeline_audit={k: v.get('pipeline_audit') for k, v in LOCK['sets'].items()},
        pipeline_confounded=sorted(k for k, v in LOCK['sets'].items() if (v.get('pipeline_audit') or {}).get('confound_flag')),
        note='scored once; never re-scored; DFD near-OOD; DF40 near-held-out (CDF reals were used in development)'))
    print(pd.DataFrame({k: v for k, v in HO_RESULTS.items() if k != 'DF40_per_method'}).mul(100).round(2))
    print('File-size baseline (AUROC; ~0.5 = no pipeline difference visible):', HO_BASELINE)
    print('Sets flagged as pipeline-confounded (fixed rule in the lock):',
          sorted(k for k, v in LOCK['sets'].items() if (v.get('pipeline_audit') or {}).get('confound_flag')) or 'none')
    del ho_models
    gc.collect(); torch.cuda.empty_cache()

# %% md metrics
### 10. Descriptive metrics (video & frame), efficiency
Primary unit: **video level** (mean probability over ≤32 frames). Frame-level table kept separate (for DeepfakeBench-style comparison only). Paired contrasts in this cell use the seed-42 columns and are **exploratory**; the confirmatory statistics are in `results/` (section 9c).

# %% code metrics
FRAMES = {ds: pd.read_csv(EVAL_DIR/f'{ds}.csv.gz') for ds in TEST_SETS}
SCORE_COLS = [c for c in FRAMES[TEST_SETS[0]].columns if c not in ('member', 'video', 'label')]
VIDEOS = {ds: video_table(f, SCORE_COLS).set_index('video') for ds, f in FRAMES.items()}

rows = []
for ds in TEST_SETS:
    f, v = FRAMES[ds], VIDEOS[ds]
    for col in SCORE_COLS:
        rows.append(dict(dataset=ds, model=col, video_auc=auc(v.label, v[col]), video_ap=ap(v.label, v[col]),
                         video_eer=eer(v.label, v[col]), frame_auc=auc(f.label, f[col]), videos=len(v), frames=len(f)))
MET = pd.DataFrame(rows)
VID = MET.pivot(index='model', columns='dataset', values='video_auc')[TEST_SETS]; VID['ood3'] = VID[OOD].mean(1)
FRM = MET.pivot(index='model', columns='dataset', values='frame_auc')[TEST_SETS]; FRM['ood3'] = FRM[OOD].mean(1)
print('Video-level AUROC (%)'); display((VID * 100).round(2))
print('Frame-level AUROC (%) — only for comparison with DeepfakeBench, never mixed with the video table'); display((FRM * 100).round(2))

def contrast(b, a, which='best'):
    out = []
    for ds in TEST_SETS:
        v = VIDEOS[ds]
        d, lo, hi, pr = paired_bootstrap(v.label, v[f'{a}@{which}'], v[f'{b}@{which}'], CFG['bootstrap'])
        out.append(dict(contrast=f'{b} − {a}', dataset=ds, delta_pp=d, ci_lo=lo, ci_hi=hi, p_gt0=pr))
    d, lo, hi, pr = paired_bootstrap_mean([(VIDEOS[ds].label, VIDEOS[ds][f'{a}@{which}'], VIDEOS[ds][f'{b}@{which}'])
                                           for ds in OOD], CFG['bootstrap'])
    out.append(dict(contrast=f'{b} − {a}', dataset='ood3', delta_pp=d, ci_lo=lo, ci_hi=hi, p_gt0=pr))
    return out

SCORED = {c.split('@')[0] for c in SCORE_COLS if c.endswith('@best')}     # includes arms scored in earlier runs
PAIRS = [p for p in [('SBI', 'E0'), ('KD', 'E0'), ('SBI+KD', 'E0'), ('BAKD', 'E0'), ('BAKD', 'SBI+KD'), ('BAKD', 'SBI'),
                     ('DEG', 'E0'), ('DEG', 'KD'), ('BAKD', 'DEG'),
                     ('RES256', 'E0'), ('RES320', 'E0'), ('RES320', 'RES256')]
         if p[0] in SCORED and p[1] in SCORED]
DELTA = pd.DataFrame([r for b, a in PAIRS for r in contrast(b, a)],
                     columns=['contrast', 'dataset', 'delta_pp', 'ci_lo', 'ci_hi', 'p_gt0'])   # empty without seed-42 columns
display(DELTA.round(2))

# Inference efficiency: parameters, GMACs (FlopCounterMode), batch-1 latency on GPU (AMP) and CPU (fp32, 1 thread).
from torch.utils.flop_counter import FlopCounterMode
_eff_seed = next(s for s, a in RUNS if a == 'E0')       # architecture is identical for every arm; weights do not change cost
deploy = Deploy(torch.load(run_dir('E0', _eff_seed)/'best.pt', map_location='cpu', weights_only=True)).eval()
def gmacs(model, size):
    with FlopCounterMode(display=False) as fc:
        model(torch.randn(1, 3, size, size))
    return fc.get_total_flops() / 2 / 1e9
GMACS = gmacs(deploy, 224)
def latency(model, device, reps, size=224):
    x = torch.randn(1, 3, size, size, device=device)
    with torch.inference_mode(), torch.autocast(device, dtype=AMP_DTYPE, enabled=device == 'cuda'):
        for _ in range(10):
            model(x)
        if device == 'cuda':
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            model(x)
        if device == 'cuda':
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000
threads = torch.get_num_threads(); torch.set_num_threads(1)
LAT_CPU = latency(deploy, 'cpu', 30); torch.set_num_threads(threads)
LAT_GPU = latency(deploy.to(DEVICE).to(memory_format=torch.channels_last), 'cuda', 200)
PER_RES = {}
for s in sorted({ARMS[a].get('res', 224) for a in ARMS}):         # cost at each arm's input resolution
    torch.set_num_threads(1); cpu_ms = latency(deploy.cpu(), 'cpu', 20, s); torch.set_num_threads(threads)
    PER_RES[s] = dict(gmacs=gmacs(deploy.cpu().float(), s), latency_cpu1t_ms_bs1=cpu_ms,
                      latency_gpu_ms_bs1=latency(deploy.to(DEVICE).to(memory_format=torch.channels_last), 'cuda', 100, s))
print('Cost per resolution:', json.dumps(PER_RES, indent=1))
EFF = dict(infer_params_M=INFER_PARAMS / 1e6, gmacs_224=GMACS, latency_gpu_ms_bs1=LAT_GPU, latency_cpu1t_ms_bs1=LAT_CPU,
           per_resolution=PER_RES,
           train_min={r['model']: r.get('train_min') for r in TRAINED}, teacher_cache_min=TEACHER_MIN,
           data_min=DATA_MIN, eval_min=EVAL_MIN)
print(json.dumps(EFF, indent=1))

# %% md verdict
### 11. Final report and paper bundle
Collects everything the paper needs into `paper_results/`:
- the pre-registered verdicts (H1–H3 from `seed_stats.json`, H4–H5 from `h4h5.json`) and the result tables (`tables.md`, `h4h5.md`);
- the held-out results with the pipeline-confound flags;
- descriptive per-checkpoint AUROC tables, the exploratory seed-42 contrasts, efficiency numbers, training histories and the environment;
- `MANIFEST.json`: SHA-256 of every bundle file, of every prediction file and of every best-val checkpoint.

When the held-out results exist (full mode) the run is complete: `PAPER_RUN_COMPLETE.json` is written once, and later runs only print the report. Sanity diagnostics (not hypotheses): FF++ test video AUROC ≥ 0.90 for every confirmatory checkpoint, and the teacher's real-vs-SBI premise AUROC ≥ 0.90.

# %% code verdict
BUNDLE = WORK/'paper_results'; DONE_MARK = WORK/'PAPER_RUN_COMPLETE.json'
CONF_SEEDS = [s for s in RUN_PLAN if s != 42]

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8')) if Path(path).is_file() else None

stats, h45 = read_json(RES_DIR/'seed_stats.json'), read_json(RES_DIR/'h4h5.json')
heldout = read_json(HO_DIR/'heldout_results.json')
VERDICTS = dict((stats or {}).get('verdicts_primary', {}),
                **{k: (h45 or {}).get(k, {}).get('verdict', 'not yet available') for k in ('H4', 'H5')})
conf_cols = [f'{model_name(a, s)}@best' for s in CONF_SEEDS for a in RUN_PLAN[s] if f'{model_name(a, s)}@best' in VID.index]
SANITY = dict(ffpp_test_video_auc_ge_0_90={c: bool(VID.loc[c, 'FFpp_test'] >= 0.90) for c in conf_cols},
              teacher_premise_auc=PREMISE_AUC, teacher_premise_ge_0_90=PREMISE_AUC >= 0.90)
COMPLETE = heldout is not None and not DRY_RUN

if DONE_MARK.is_file():
    print('Paper run already complete:', read_json(DONE_MARK))
else:
    BUNDLE.mkdir(parents=True, exist_ok=True)
    for f in ('tables.md', 'h4h5.md', 'seed_stats.json', 'h4h5.json'):
        if (RES_DIR/f).is_file():
            shutil.copyfile(RES_DIR/f, BUNDLE/f)
    for f in (HO_DIR/'heldout_results.json', LOCK_PATH, WORK/'heldout_lock_receipt.json', INV_PATH):
        if Path(f).is_file():
            shutil.copyfile(f, BUNDLE/Path(f).name)
    MET.to_csv(BUNDLE/'metrics_long.csv', index=False); (VID * 100).round(3).to_csv(BUNDLE/'video_auroc_per_checkpoint.csv')
    (FRM * 100).round(3).to_csv(BUNDLE/'frame_auroc_per_checkpoint.csv')
    DELTA.to_csv(BUNDLE/'paired_deltas_seed42_exploratory.csv', index=False)
    DIAG.to_csv(BUNDLE/'teacher_diagnostic.csv', index=False)
    runs_tab = pd.DataFrame([dict(read_json(run_dir(a, s)/'completed.json') or {}, arm=a, seed=s,
                                  run_dir=run_dir(a, s).name) for s, a in RUNS])
    runs_tab.to_csv(BUNDLE/'runs.csv', index=False)
    (BUNDLE/'histories').mkdir(exist_ok=True)
    for s, a in RUNS:
        if (run_dir(a, s)/'history.csv').is_file():
            shutil.copyfile(run_dir(a, s)/'history.csv', BUNDLE/'histories'/f"{model_name(a, s).replace('#', '_')}.csv")
    atomic_json(BUNDLE/'report.json', dict(
        mode=MODE, verdicts_preregistered=VERDICTS, sanity=SANITY, efficiency=EFF, cfg=CFG, env=ENV, run_plan=RUN_PLAN,
        code_sig=CODE_SIG, train_code_sha=TRAIN_CODE_SHA, stats_sha=STATS_SHA, data_sig=DATA_SIG, teacher=TCFG,
        runs_with_mixed_env=[f'{a}#s{s}' for s, a in RUNS if (read_json(run_dir(a, s)/'completed.json') or {}).get('mixed_env')],
        heldout_pipeline_confounded=(heldout or {}).get('pipeline_confounded'),
        heldout_wild_sequences=(read_json(LOCK_PATH) or {}).get('WildDF_sequences'),
        plan='input/ideas/lightweight-negative-analysis-plan.md'))
    hashed = sorted(p for p in BUNDLE.rglob('*') if p.is_file() and p.name != 'MANIFEST.json')
    hashed += sorted(EVAL_DIR.glob('*')) + (sorted(HO_DIR.glob('*.csv.gz')) + sorted(HO_DIR.glob('*.meta.json')) if HO_DIR.is_dir() else [])
    hashed += [run_dir(a, s)/f for s, a in RUNS for f in ('best.pt', 'final.pt', 'completed.json') if (run_dir(a, s)/f).is_file()]
    hashed += sorted(H5_DIR.glob('*.json')) + sorted(WORK.glob('heldout_rows_*.json'))
    hashed += [HO_DIR/'verdicts_at_gate.json'] if (HO_DIR/'verdicts_at_gate.json').is_file() else []
    manifest = {p.relative_to(WORK).as_posix(): dict(sha256=file_hash(p), bytes=p.stat().st_size) for p in hashed}
    atomic_json(BUNDLE/'MANIFEST.json', manifest)
    with mlflow.start_run(run_id=PARENT_ID):
        mlflow.log_dict(dict(verdicts=VERDICTS, sanity=SANITY), 'paper_verdicts.json')
        mlflow.log_metrics({mlkey(f'efficiency/{k}'): float(v) for k, v in EFF.items() if isinstance(v, (int, float))})
        mlflow.log_artifacts(str(BUNDLE), 'paper_results')
    sync_mlflow()
    if COMPLETE:
        atomic_json(DONE_MARK, dict(completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'), manifest_sha256=file_hash(BUNDLE/'MANIFEST.json'),
                                    lock_sha=heldout['lock_sha'], verdicts=VERDICTS))
print('Pre-registered verdicts (primary analysis):', json.dumps(VERDICTS, indent=1))
print('Sanity:', {k: (all(v.values()) if isinstance(v, dict) else v) for k, v in SANITY.items()})
if heldout:
    print('Held-out, mean over confirmatory seeds (AUROC %):')
    display(pd.DataFrame({arm: {ds: round(100 * d['mean'], 2) for ds, d in sets.items()}
                          for arm, sets in heldout['per_arm_confirmatory'].items()}).T)
    print('Pipeline-confounded held-out sets (secondary evidence only):', heldout.get('pipeline_confounded') or 'none')
print('Bundle:', BUNDLE, '| complete:', DONE_MARK.is_file())
