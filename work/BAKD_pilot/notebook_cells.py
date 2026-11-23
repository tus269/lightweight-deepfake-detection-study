# %% md setup
### 1. Môi trường, Drive và cấu hình
Chọn GPU (T4 đủ; L4/A100 nhanh hơn) rồi **Run all**. `DEBUG=True` chạy bản tí hon (~10 phút) để kiểm tra toàn bộ pipeline trước; đổi về `False` cho pilot.

# %% code setup
%pip -q install --no-cache-dir timm==1.0.31 transformers==4.56.2 mlflow scikit-learn
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import io, re, gc, sys, json, math, time, random, shutil, hashlib, zipfile, collections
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
        raise FileNotFoundError('Đặt shortcut newResearch trong MyDrive hoặc sửa ROOT.')
    ROOT = matches[0]
SRC = ROOT / 'work/baseline_JPEGaug_CSS'          # chỉ đọc: manifest + khởi tạo ImageNet
WORK = ROOT / 'work/BAKD_pilot'                     # mọi đầu ra của notebook này
LOCAL = Path('/content/bakd_pilot')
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
    raise FileNotFoundError('Thiếu file trên Drive (notebook không dùng nguồn khác):\n' + '\n'.join(missing))
print('Drive OK:', len(REQUIRED), 'file bắt buộc')

DEVICE = 'cuda'
assert torch.cuda.is_available(), 'Runtime > Change runtime type > GPU.'
# T4 (sm_75) báo is_bf16_supported()=True do giả lập, nhưng cuDNN không có kernel conv bf16 ->
# "FIND was unable to find an engine". Chỉ dùng bf16 khi GPU có bf16 thật (Ampere+, sm_80+).
AMP_DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
torch.backends.cudnn.benchmark = True                # pilot: ưu tiên tốc độ hơn tất định bit-exact
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
MODEL_NAME = 'mobilenetv4_conv_small.e2400_r224_in1k'
METHODS = ('Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures')

DEBUG = False
RUN_DEBUG_CHECKS = True          # /debug: SBI gallery, overfit-one-batch, sanity của teacher
TEACHER_ON_TEST = True           # cận trên tham chiếu trên cùng tập test con
CACHE_PACK_ON_DRIVE = True       # lưu ảnh train/val/SBI bank (~2.4 GB) để phiên sau khỏi đọc lại ZIP

# v2 (sau pilot v1): head khởi tạo 0, lr 2e-4 + warmup 100 bước, toàn bộ video real FF++ train, 12 epoch.
# v1 thất bại sanity vì head uniform(±1) của timm cho logit ban đầu rất lớn (BCE epoch 1 = 3.8, grad-norm ~1e3)
# cộng lr 5e-4 trên chỉ ~200 bước tối ưu.
PILOT = dict(
    version='v2', data_seed=2026, train_real_videos=None, train_fake_per_method=180, train_frames=4,
    val_real_videos=60, val_fake_per_method=15, val_frames=4, sbi_bank=2, bank_seed=7,
    test_frames=8, test_caps={'FFpp_test': (100, 25), 'CelebDFv2': None, 'DFDC': (400, 400), 'DFDCP': None},
    train_size=256, test_size=224, crop_scale=(0.80, 1.0),
    epochs=12, batch=64, lr=2e-4, weight_decay=0.05, warmup_steps=100, grad_clip=1.0,
    jpeg_p=0.3, jpeg_q=(40, 100), seeds=[42], bootstrap=1000,
    loss=dict(T=2.0, alpha=1.0, beta=0.5, tau=0.7, lam_sbi=0.25), teacher_batch=64, eval_batch=256)
if DEBUG:
    PILOT.update(train_real_videos=16, train_fake_per_method=4, train_frames=2, val_real_videos=8,
                 val_fake_per_method=2, val_frames=2, test_frames=2, epochs=2, bootstrap=100, warmup_steps=2,
                 test_caps={'FFpp_test': (8, 2), 'CelebDFv2': (10, 10), 'DFDC': (10, 10), 'DFDCP': (10, 10)})
ARMS = {
    'E0':     dict(sbi=False, kd=False, gate='none'),
    'SBI':    dict(sbi=True,  kd=False, gate='none'),
    'KD':     dict(sbi=False, kd=True,  gate='c'),
    'SBI+KD': dict(sbi=True,  kd=True,  gate='c'),   # KD đồng đều trên SBI (w = 1)
    'BAKD':   dict(sbi=True,  kd=True,  gate='cw'),  # cổng nhận biết blending
}
TCFG = dict(id='yermandy/GenD_CLIP_L_14', revision='891ce014a0308386c4d7d25b3dcf436a22db5504',
            weight_sha='d76f0bdfd74a29fe1b1c1b84a80ac92486993e426878e8c7a3944281fbb96833',
            weight_bytes=1215928160, clip_id='openai/clip-vit-large-patch14',
            clip_revision='32bd64288804d66eefd0ccbe215aa642df71cc41')
ENV = dict(python=sys.version.split()[0], torch=torch.__version__, torchvision=torchvision.__version__,
           timm=timm.__version__, transformers=transformers.__version__, mlflow=mlflow.__version__,
           gpu=torch.cuda.get_device_name(), amp=str(AMP_DTYPE))
print(ENV)

# %% code utils
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    os.replace(tmp, path)

def copy_atomic(src, dst):
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + '.tmp')
    shutil.copyfile(src, tmp)
    if tmp.stat().st_size != Path(src).stat().st_size:
        raise IOError(f'Copy thiếu bytes: {src}')
    os.replace(tmp, dst)

def landmark_member(member):
    parts = list(PurePosixPath(member).parts)
    parts[parts.index('frames')] = 'landmarks'
    return str(PurePosixPath(*parts).with_suffix('.npy'))

# %% md core
### 2. Lõi phương pháp (SBI, cổng, loss, metric)
Cùng mã với `bakd_core.py` đã có unit test CPU (`test_bakd.py`).

# %% code core
# CORE_INSERTED_BY_BUILDER

# %% md data
### 3. Chọn tập con có kiểm soát và nạp ảnh từ ZIP trên Drive
Chỉ đọc đúng frame cần dùng (theo thứ tự offset trong ZIP). Tập con xác định bởi `data_seed`, độc lập với seed huấn luyện, nên mọi nhánh thấy đúng cùng dữ liệu.

# %% code data
def load_manifest(name):
    rows = json.loads((SRC/'manifests'/f'{name}_{IDENTITIES[name][:12]}.json').read_text())
    labels = {}
    for r in rows:
        if labels.setdefault(r['video'], r['label']) != r['label']:
            raise ValueError(f'{name}: video có hai nhãn')
    return rows

def select_rows():
    # RNG riêng cho từng split: đổi cấu hình train không làm đổi tập test con.
    split_rng = lambda name: random.Random(int(digest([PILOT['data_seed'], name])[:15], 16))
    sel = {}
    tr = load_manifest('FFpp_train')
    sel['train'] = even_frames(pick_videos(tr, {'youtube': PILOT['train_real_videos'],
                               **{m: PILOT['train_fake_per_method'] for m in METHODS}}, split_rng('train')), PILOT['train_frames'])
    va = load_manifest('FFpp_val')
    sel['val'] = even_frames(pick_videos(va, {'youtube': PILOT['val_real_videos'],
                             **{m: PILOT['val_fake_per_method'] for m in METHODS}}, split_rng('val')), PILOT['val_frames'])
    for ds, cap in PILOT['test_caps'].items():
        rng = split_rng(ds)
        rows = load_manifest(ds)
        if cap is not None:
            if ds == 'FFpp_test':
                rows = pick_videos(rows, {'youtube': cap[0], **{m: cap[1] for m in METHODS}}, rng)
            else:
                rows = pick_videos([dict(r, _lab=r['label']) for r in rows], {0: cap[0], 1: cap[1]}, rng, '_lab')
        sel[ds] = even_frames(rows, PILOT['test_frames'])
    for k, rows in sel.items():
        t = pd.DataFrame(rows).groupby('label').video.nunique().to_dict()
        print(f'{k:10s} frames={len(rows):6d} videos={t}')
    return sel

def read_images(dataset, rows, size, with_landmarks=False):
    """Đọc ảnh (và landmark cho frame real) theo offset; resize về size×size, landmark scale tương ứng."""
    out = np.zeros((len(rows), size, size, 3), dtype=np.uint8)
    lms = [None] * len(rows)
    with zipfile.ZipFile(ARCHIVES['FFpp' if dataset.startswith('FFpp') else dataset]) as z:
        order = sorted(range(len(rows)), key=lambda i: z.getinfo(rows[i]['member']).header_offset)
        for i in tqdm(order, desc=f'read {dataset}', mininterval=5):
            with Image.open(io.BytesIO(z.read(rows[i]['member']))) as im:
                im = im.convert('RGB'); w, h = im.size
                out[i] = np.asarray(im.resize((size, size), Image.BILINEAR, reducing_gap=None))
            if with_landmarks and rows[i]['label'] == 0:
                p = np.load(io.BytesIO(z.read(landmark_member(rows[i]['member']))), allow_pickle=False)
                lms[i] = check_landmarks(p, w, h) * [size / w, size / h]
    return out, lms

def build_bank(imgs, lms, rows, variants, tag):
    """SBI cố định: `variants` ảnh tự-blend cho mỗi frame real, RNG theo (member, biến thể)."""
    real = [i for i, r in enumerate(rows) if r['label'] == 0]
    bank = np.zeros((len(real) * variants, *imgs.shape[1:]), dtype=np.uint8); meta = []
    for j, i in enumerate(tqdm(real, desc=f'SBI bank {tag}', mininterval=5)):
        for b in range(variants):
            rng = np.random.default_rng(int(digest([PILOT['bank_seed'], rows[i]['member'], b])[:15], 16))
            bank[j * variants + b], _ = self_blend(imgs[i], lms[i], rng)
            meta.append(dict(member=rows[i]['member'] + f'#sbi{b}', video='SBI/' + rows[i]['video'],
                             label=1, method='SBI', parent=i, variant=b))
    return bank, meta

def pack_split(name, rows, imgs, extra_imgs=None, extra_meta=None):
    meta = [dict(r, kind=KIND_REAL if r['label'] == 0 else KIND_FF, variant=-1) for r in rows]
    if extra_imgs is not None:
        imgs = np.concatenate([imgs, extra_imgs]); meta += [dict(m, kind=KIND_SBI) for m in extra_meta]
    df = pd.DataFrame(meta)
    return dict(x=torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous(), y=df.label.to_numpy(np.float32),
                kind=df.kind.to_numpy(np.int64), variant=df.variant.to_numpy(np.int64), meta=df)

t0 = time.time()
SEL = select_rows()
DATA_SIG = digest([IDENTITIES, PILOT['data_seed'], PILOT['bank_seed'], {k: v for k, v in PILOT.items()
                   if k.startswith(('train_', 'val_', 'sbi', 'test_'))}, [[r['member'] for r in v] for v in SEL.values()]])
pack_file = f'trainval_{DATA_SIG[:16]}.npz'
if (WORK/'packs'/pack_file).is_file() and not (LOCAL/pack_file).is_file():
    copy_atomic(WORK/'packs'/pack_file, LOCAL/pack_file)
if (LOCAL/pack_file).is_file():
    z = np.load(LOCAL/pack_file, allow_pickle=False)
    tr_img, bank, va_img, vbank = (z[k] for k in ('tr', 'bank', 'va', 'vbank'))
    bank_meta = json.loads(str(z['bank_meta'])); vbank_meta = json.loads(str(z['vbank_meta']))
    print('READ cached pack', pack_file)
else:
    tr_img, tr_lm = read_images('FFpp_train', SEL['train'], PILOT['train_size'], True)
    va_img, va_lm = read_images('FFpp_val', SEL['val'], PILOT['train_size'], True)
    bank, bank_meta = build_bank(tr_img, tr_lm, SEL['train'], PILOT['sbi_bank'], 'train')
    vbank, vbank_meta = build_bank(va_img, va_lm, SEL['val'], 1, 'val')
    np.savez(LOCAL/pack_file, tr=tr_img, bank=bank, va=va_img, vbank=vbank,
             bank_meta=json.dumps(bank_meta), vbank_meta=json.dumps(vbank_meta))
    if CACHE_PACK_ON_DRIVE:
        copy_atomic(LOCAL/pack_file, WORK/'packs'/pack_file)
TRAIN = pack_split('train', SEL['train'], tr_img, bank, bank_meta)
VAL = pack_split('val', SEL['val'], va_img, vbank, vbank_meta)
del tr_img, bank, va_img, vbank; gc.collect()

TESTS = {}
for ds in PILOT['test_caps']:
    path = LOCAL/f'test_{ds}_{digest([r["member"] for r in SEL[ds]])[:12]}_{PILOT["test_size"]}.npy'
    if path.is_file():
        arr = np.load(path, mmap_mode='r')
    else:
        arr, _ = read_images(ds, SEL[ds], PILOT['test_size'])
        np.save(path, arr)
    TESTS[ds] = dict(x=arr, meta=pd.DataFrame(SEL[ds]))
print(f'Data ready in {(time.time()-t0)/60:.1f} min | train {len(TRAIN["y"])} (SBI {int((TRAIN["kind"]==KIND_SBI).sum())}) '
      f'| val {len(VAL["y"])} | tests', {k: len(v['meta']) for k, v in TESTS.items()})

# %% md mlflow
### 4. MLflow
SQLite cục bộ (an toàn hơn ghi SQLite trực tiếp qua Drive FUSE), khôi phục từ Drive nếu đã có và đồng bộ ngược sau mỗi nhánh. Xem UI trên máy: tải `newResearch/work/BAKD_pilot/mlflow` về rồi chạy `mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db` (params/metrics xem đầy đủ; artifact ghi đường dẫn Colab tuyệt đối, bản sao nằm trong `mlflow/mlartifacts` và `runs/`).

# %% code mlflow
MLDIR = LOCAL/'mlflow'
if (WORK/'mlflow/mlflow.db').is_file() and not (MLDIR/'mlflow.db').is_file():
    shutil.copytree(WORK/'mlflow', MLDIR, dirs_exist_ok=True)
MLDIR.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(f'sqlite:///{MLDIR/"mlflow.db"}')
EXPERIMENT = 'BAKD-pilot' + ('-debug' if DEBUG else '')
if mlflow.get_experiment_by_name(EXPERIMENT) is None:
    mlflow.create_experiment(EXPERIMENT, artifact_location=(MLDIR/'mlartifacts').as_uri())
mlflow.set_experiment(EXPERIMENT)

def sync_mlflow():
    shutil.copytree(MLDIR, WORK/'mlflow', dirs_exist_ok=True)

CODE_SIG = digest([PILOT, ARMS, TCFG, MODEL_NAME, DATA_SIG])
parent_file = WORK/f'parent_run_{CODE_SIG[:12]}.json'
PARENT_ID = json.loads(parent_file.read_text())['run_id'] if parent_file.is_file() else None
if PARENT_ID is not None:
    try:
        mlflow.get_run(PARENT_ID)
    except Exception:
        PARENT_ID = None
if PARENT_ID is None:
    with mlflow.start_run(run_name=f'pilot-{CODE_SIG[:8]}') as run:
        PARENT_ID = run.info.run_id
        mlflow.log_params({'pilot_' + k: v for k, v in PILOT.items() if k != 'loss'})
        mlflow.log_params({'loss_' + k: v for k, v in PILOT['loss'].items()})
        mlflow.log_dict(dict(arms=ARMS, teacher=TCFG, env=ENV, data_sig=DATA_SIG, identities=IDENTITIES), 'protocol.json')
        mlflow.set_tags(dict(stage='pilot', debug=str(DEBUG), model=MODEL_NAME, gpu=ENV['gpu']))
    atomic_json(parent_file, dict(run_id=PARENT_ID, code_sig=CODE_SIG))
sync_mlflow()
print('MLflow parent run:', PARENT_ID)

# %% md teacher
### 5. Teacher GenD-CLIP: cache logit + CLS, và kiểm tra tiền đề "blending searcher"
Ngoại lệ duy nhất ngoài Drive: trọng số GenD tải từ Hugging Face, ghim revision + SHA-256. Teacher chạy đúng một lần trên ảnh sạch (fp16) cho train, SBI bank và validation.

# %% code teacher
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

def load_teacher():
    path = Path(hf_hub_download(TCFG['id'], 'model.safetensors', revision=TCFG['revision'], cache_dir=LOCAL/'hf'))
    if path.stat().st_size != TCFG['weight_bytes'] or file_hash(path) != TCFG['weight_sha']:
        raise IOError('GenD weights SHA256 mismatch')
    cfg = CLIPVisionConfig.from_pretrained(TCFG['clip_id'], revision=TCFG['clip_revision'], cache_dir=LOCAL/'hf')
    proc = CLIPImageProcessor.from_pretrained(TCFG['clip_id'], revision=TCFG['clip_revision'], cache_dir=LOCAL/'hf')
    vision, head = CLIPVisionModel(cfg), nn.Linear(cfg.hidden_size, 2)
    pre = 'feature_extractor.'
    with safe_open(path, framework='pt', device='cpu') as f:
        keys = set(f.keys())
        vision.load_state_dict({k: f.get_tensor(pre + k) for k in vision.state_dict() if pre + k in keys}, strict=False)
        head.load_state_dict({'weight': f.get_tensor('model.linear.weight'), 'bias': f.get_tensor('model.linear.bias')})
        expected = {pre + k for k in vision.state_dict() if 'position_ids' not in k}
        if not expected <= keys:
            raise ValueError('GenD key mismatch: ' + str(sorted(expected - keys))[:300])
    vision.to(DEVICE).eval().requires_grad_(False); head.to(DEVICE).eval().requires_grad_(False)

    @torch.inference_mode()
    def score(x_u8):                                  # uint8 N,3,H,W (CPU)
        pix = proc(images=list(x_u8.permute(0, 2, 3, 1).numpy()), return_tensors='pt')['pixel_values'].to(DEVICE)
        with torch.autocast('cuda', dtype=torch.float16):
            feat = F.normalize(vision(pixel_values=pix).pooler_output.float(), dim=1)
        logits = head(feat)
        return (logits[:, 1] - logits[:, 0]).float().cpu(), feat.half().cpu()
    return score

def teacher_outputs(score, x, desc):
    zs, fs = [], []
    for i in tqdm(range(0, len(x), PILOT['teacher_batch']), desc=desc, mininterval=5):
        z, f = score(x[i:i + PILOT['teacher_batch']]); zs.append(z); fs.append(f)
    z = torch.cat(zs)
    if not torch.isfinite(z).all():
        raise FloatingPointError('Teacher NaN')
    return z, torch.cat(fs)

tcache = WORK/'teacher_cache'/f'{digest([TCFG, DATA_SIG])[:16]}.pt'
t0 = time.time(); SCORE = None
if tcache.is_file():
    T_OUT = torch.load(tcache, weights_only=True); print('READ teacher cache', tcache.name)
else:
    SCORE = load_teacher()
    T_OUT = {}
    for name, split in (('train', TRAIN), ('val', VAL)):
        T_OUT[name] = teacher_outputs(SCORE, split['x'], f'GenD {name}')
    tmp = LOCAL/'tcache.pt'; torch.save(T_OUT, tmp); copy_atomic(tmp, tcache)
TEACHER_MIN = (time.time() - t0) / 60
TRAIN['t_logit'], TRAIN['t_feat'] = T_OUT['train']; VAL['t_logit'], VAL['t_feat'] = T_OUT['val']

def teacher_diagnostic(split, name):
    m, z = split['meta'], split['t_logit'].numpy()
    y = split['y']; real = m.kind.to_numpy() == KIND_REAL
    rows = []
    for grp, sel in [('SBI', m.kind.to_numpy() == KIND_SBI), *[(k, (m.method == k).to_numpy()) for k in METHODS],
                     ('FF_all', m.kind.to_numpy() == KIND_FF)]:
        if sel.any():
            rows.append(dict(split=name, fake_group=grp, frames=int(sel.sum()),
                             teacher_auc_vs_real=auc(np.r_[np.zeros(real.sum()), np.ones(sel.sum())], np.r_[z[real], z[sel]])))
    g = kd_gate(split['t_logit'], torch.from_numpy(y), torch.from_numpy(split['kind']), 'c', PILOT['loss']['tau'], 1.0).numpy()
    cov = pd.DataFrame(dict(kind=m.kind, method=m.method, c=g)).groupby('method').c.mean()
    return pd.DataFrame(rows), cov

diag, cov = zip(*(teacher_diagnostic(s, n) for s, n in ((TRAIN, 'train'), (VAL, 'val'))))
DIAG = pd.concat(diag); COVER = pd.concat(cov, axis=1, keys=['train', 'val'])
display(DIAG); display(COVER)  # tỉ lệ mẫu qua cổng c(x) theo loại
PREMISE_AUC = float(DIAG.query("split=='train' and fake_group=='SBI'").teacher_auc_vs_real.iloc[0])
with mlflow.start_run(run_id=PARENT_ID):
    mlflow.log_metrics({'teacher/sbi_auc_train': PREMISE_AUC, 'teacher/cache_min': TEACHER_MIN,
                        **{f'teacher/{r.split}_{r.fake_group}_auc': r.teacher_auc_vs_real for r in DIAG.itertuples()}})
    mlflow.log_table(DIAG, 'teacher_diagnostic.json'); mlflow.log_table(COVER.reset_index(), 'gate_c_coverage.json')
print(f'Tiền đề blending-searcher: teacher AUROC real vs SBI = {PREMISE_AUC:.3f} (ngưỡng 0.90)')

# %% md student
### 6. Student, augmentation trên GPU và vòng huấn luyện
Khởi tạo ImageNet lấy từ `initialization/seed_42/imagenet.pt` trên Drive (seed khác chỉ khởi tạo lại head 1 lớp). Projector 1280→1024 chỉ dùng khi train.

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
        # Head khởi tạo 0: logit ban đầu = 0, BCE = ln 2. Head mặc định của timm (uniform ±1/sqrt(fan_out)=±1
        # trên 1280 đặc trưng) cho logit cỡ hàng chục và grad-norm ~1e3 ở pilot v1.
        nn.init.zeros_(self.net.get_classifier().weight); nn.init.zeros_(self.net.get_classifier().bias)
        self.proj = nn.Linear(self.net.head_hidden_size, 1024)
    def forward(self, x):
        pre = self.net.forward_head(self.net.forward_features(x), pre_logits=True)
        return self.net.get_classifier()(pre).flatten(), self.proj(pre)

INFER_PARAMS = sum(p.numel() for p in Student(42).net.parameters())
print(f'Tham số suy luận: {INFER_PARAMS/1e6:.3f}M (projector không tính)')

def probe_amp():
    """Thử forward+backward thật với AMP_DTYPE; nếu cuDNN không có kernel thì lùi fp16 -> fp32."""
    global AMP_DTYPE
    probe = Student(42).to(DEVICE).to(memory_format=torch.channels_last)
    x = torch.randn(4, 3, 224, 224, device=DEVICE).contiguous(memory_format=torch.channels_last)
    for dtype in dict.fromkeys([AMP_DTYPE, torch.float16, torch.float32]):
        try:
            with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                s, p = probe(x)
            (s.float().sum() + p.float().sum()).backward(); torch.cuda.synchronize()
            AMP_DTYPE = dtype; break
        except RuntimeError as e:
            print(f'AMP {dtype} không chạy được ({str(e)[:80]}...), thử dtype khác')
            probe.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    else:
        raise RuntimeError('Không dtype nào chạy được forward/backward của student')
    del probe; torch.cuda.empty_cache()
    ENV['amp'] = str(AMP_DTYPE); print('AMP dtype dùng cho student:', AMP_DTYPE)
probe_amp()

def jpeg_cpu(x_u8, idx, rng):
    x = x_u8[idx].clone()
    for i in np.flatnonzero(rng.random(len(idx)) < PILOT['jpeg_p']):
        x[i] = decode_jpeg(encode_jpeg(x[i], quality=int(rng.integers(PILOT['jpeg_q'][0], PILOT['jpeg_q'][1] + 1))))
    return x

def gpu_view(x_u8, train, gen=None):
    """uint8 N,3,H,W -> chuẩn hoá 224. Train: crop ngẫu nhiên (scale) + lật bằng affine_grid, vector hoá."""
    x = x_u8.to(DEVICE, non_blocking=True).float().div_(255)
    n = x.shape[0]
    if train:
        lo, hi = PILOT['crop_scale']
        s = torch.empty(n, device=DEVICE).uniform_(lo, hi, generator=gen)
        tx = (torch.rand(n, device=DEVICE, generator=gen) * 2 - 1) * (1 - s)
        ty = (torch.rand(n, device=DEVICE, generator=gen) * 2 - 1) * (1 - s)
        flip = torch.where(torch.rand(n, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
        theta = torch.zeros(n, 2, 3, device=DEVICE)
        theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = s * flip, tx, s, ty
        x = F.grid_sample(x, F.affine_grid(theta, (n, 3, 224, 224), align_corners=False),
                          mode='bilinear', padding_mode='reflection', align_corners=False)
    elif x.shape[-1] != 224:
        x = F.interpolate(x, size=(224, 224), mode='bilinear', antialias=True, align_corners=False)
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def predict(model, x_u8):
    model.eval(); out = []
    for i in range(0, len(x_u8), PILOT['eval_batch']):
        xb = torch.as_tensor(np.ascontiguousarray(x_u8[i:i + PILOT['eval_batch']]))
        if xb.shape[-1] == 3:
            xb = xb.permute(0, 3, 1, 2)
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            out.append(model(gpu_view(xb, False))[0].float().sigmoid().cpu())
    p = torch.cat(out).numpy()
    if not np.isfinite(p).all():
        raise FloatingPointError('Prediction NaN')
    return p

def val_metrics(model):
    p = predict(model, VAL['x']); m = VAL['meta'].assign(p=p)
    v = video_table(m, ['p']); kinds = m.groupby('video').kind.first().reindex(v.video).to_numpy()
    ff, sb = kinds != KIND_SBI, kinds != KIND_FF
    return dict(val_ff_auc=auc(v.label[ff], v.p[ff]), val_sbi_auc=auc(v.label[sb], v.p[sb]))

def epoch_indices(arm, epoch):
    k, var = TRAIN['kind'], TRAIN['variant']
    keep = (k != KIND_SBI) | ((var == epoch % PILOT['sbi_bank']) if ARMS[arm]['sbi'] else False)
    return np.flatnonzero(keep)

def train_arm(arm, seed):
    cfg = dict(ARMS[arm], **PILOT['loss'])
    sig = digest([CODE_SIG, arm, seed]); out = WORK/'runs'/f'{arm}_s{seed}_{sig[:10]}'; out.mkdir(parents=True, exist_ok=True)
    if (out/'completed.json').is_file():
        print('SKIP (đã xong)', out.name); return json.loads((out/'completed.json').read_text())
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = Student(seed).to(DEVICE).to(memory_format=torch.channels_last)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': PILOT['weight_decay']},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=PILOT['lr'], betas=(0.9, 0.999), fused=True)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP_DTYPE == torch.float16)
    steps_per_epoch = math.ceil(len(epoch_indices(arm, 0)) / PILOT['batch'])
    total, warm = steps_per_epoch * PILOT['epochs'], PILOT['warmup_steps']
    start, step, history = 1, 0, []
    if (out/'last.pt').is_file():                     # resume giữa chừng sau khi mất phiên
        st = torch.load(out/'last.pt', map_location='cpu', weights_only=False)
        assert st['sig'] == sig
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); scaler.load_state_dict(st['scaler'])
        start, step, history = st['epoch'] + 1, st['step'], st['history']
    run_id = json.loads((out/'mlflow_run.json').read_text())['run_id'] if (out/'mlflow_run.json').is_file() else None
    child = dict(run_id=run_id) if run_id else dict(run_name=f'{arm}-s{seed}')
    with mlflow.start_run(run_id=PARENT_ID), mlflow.start_run(nested=True, **child) as run:
        atomic_json(out/'mlflow_run.json', dict(run_id=run.info.run_id))
        if run_id is None:
            mlflow.log_params(dict(arm=arm, seed=seed, sbi=cfg['sbi'], kd=cfg['kd'], gate=cfg['gate'],
                                   steps_per_epoch=steps_per_epoch, train_frames_per_epoch=len(epoch_indices(arm, 0)),
                                   infer_params=INFER_PARAMS, amp=str(AMP_DTYPE)))
        gen = torch.Generator(device=DEVICE)
        for epoch in range(start, PILOT['epochs'] + 1):
            idx_all = epoch_indices(arm, epoch); rng = np.random.default_rng([seed, epoch]); rng.shuffle(idx_all)
            gen.manual_seed(seed * 1000 + epoch)
            y_all = torch.from_numpy(TRAIN['y'][idx_all])
            pos_weight = torch.tensor([(y_all == 0).sum().item() / max(1, (y_all == 1).sum().item())], device=DEVICE)
            model.train(); torch.cuda.synchronize(); t_ep = time.time(); torch.cuda.reset_peak_memory_stats()
            agg = collections.defaultdict(float); gnorms = []
            for b in range(0, len(idx_all), PILOT['batch']):
                idx = idx_all[b:b + PILOT['batch']]
                if len(idx) < 2:
                    continue
                for g in opt.param_groups:
                    g['lr'] = lr_at(step, total, warm, PILOT['lr'])
                x = gpu_view(jpeg_cpu(TRAIN['x'], torch.from_numpy(idx), rng), True, gen)
                y = torch.from_numpy(TRAIN['y'][idx]).to(DEVICE)
                kind = torch.from_numpy(TRAIN['kind'][idx]).to(DEVICE)
                tl = TRAIN['t_logit'][idx].to(DEVICE); tf = TRAIN['t_feat'][idx].to(DEVICE)
                with torch.autocast('cuda', dtype=AMP_DTYPE):
                    s_logit, s_proj = model(x)
                loss, parts = bakd_loss(s_logit.float(), s_proj.float(), y, tl, tf, kind, cfg, pos_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{arm} e{epoch} step{step}: loss NaN/Inf — giảm lr hoặc kiểm tra input')
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                gn = float(nn.utils.clip_grad_norm_(model.parameters(), PILOT['grad_clip']))
                if math.isfinite(gn):
                    gnorms.append(gn)
                else:
                    agg['amp_skipped'] += 1                 # GradScaler bỏ bước do tràn fp16
                if step == 0:
                    print(f'{arm}: step-0 bce={float(parts["bce"]):.3f} (≈0.69 nếu head khởi tạo đúng), grad-norm={gn:.1f}')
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
                       **val_metrics(model))
            history.append(row); print(arm, f's{seed}', {k: round(v, 4) for k, v in row.items()})
            mlflow.log_metrics({k: v for k, v in row.items() if k != 'epoch'}, step=epoch)
            tmp = LOCAL/'last.pt'
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                            epoch=epoch, step=step, history=history, sig=sig), tmp)
            copy_atomic(tmp, out/'last.pt')
        # Quy tắc định trước: dùng epoch cuối, không chọn checkpoint.
        torch.save(model.net.state_dict(), LOCAL/'final.pt'); copy_atomic(LOCAL/'final.pt', out/'final.pt')
        hist = pd.DataFrame(history); hist.to_csv(out/'history.csv', index=False)
        train_min = float(hist.epoch_sec.sum() / 60)
        res = dict(arm=arm, seed=seed, run_id=run.info.run_id, train_min=train_min, final_epoch=PILOT['epochs'])
        res.update(test_arm(model, out))
        mlflow.log_metrics({'train_min': train_min, **{k: v for k, v in res.items() if k.startswith('test/')}})
        mlflow.log_artifact(str(out/'history.csv')); mlflow.log_artifact(str(out/'final.pt'))
        for f in sorted((out/'tests').glob('*.csv')):
            mlflow.log_artifact(str(f), 'predictions')
    (out/'last.pt').unlink(missing_ok=True)
    atomic_json(out/'completed.json', res); sync_mlflow()
    del model, opt; gc.collect(); torch.cuda.empty_cache()
    return res

def test_arm(model, out):
    res = {}; (out/'tests').mkdir(exist_ok=True)
    for ds, t in TESTS.items():
        m = t['meta'].assign(p=predict(model, t['x']))
        m[['member', 'video', 'label', 'p']].to_csv(out/'tests'/f'{ds}.csv', index=False)
        v = video_table(m, ['p'])
        res[f'test/{ds}/video_auc'] = auc(v.label, v.p); res[f'test/{ds}/frame_auc'] = auc(m.label, m.p)
    res['test/ood3_video_auc'] = float(np.mean([res[f'test/{d}/video_auc'] for d in ('CelebDFv2', 'DFDC', 'DFDCP')]))
    return res

# %% md debug
### 7. /debug — kiểm tra trước khi tốn GPU
(a) SBI gallery: mặt nạ phải phủ vùng mặt, ảnh SBI gần như không thấy vết bằng mắt; (b) overfit một batch: nếu BCE không xuống < 0.1 sau 80 bước thì pipeline có lỗi; (c) loss BAKD hữu hạn và tỉ lệ cổng khác 0 cho mỗi loại mẫu; (d) teacher trên val FF phải có AUROC > 0.9, nếu không là sai tiền xử lý/trọng số.

# %% code debug
if RUN_DEBUG_CHECKS:
    import matplotlib.pyplot as plt
    real_i = np.flatnonzero(TRAIN['kind'] == KIND_REAL)[:4]
    sbi_i = [np.flatnonzero((TRAIN['meta'].parent == i) & (TRAIN['kind'] == KIND_SBI))[0] for i in real_i]
    fig, ax = plt.subplots(3, 4, figsize=(12, 9))
    for j, (r, s) in enumerate(zip(real_i, sbi_i)):
        a, b = TRAIN['x'][r].permute(1, 2, 0).numpy(), TRAIN['x'][s].permute(1, 2, 0).numpy()
        ax[0, j].imshow(a); ax[1, j].imshow(b)
        ax[2, j].imshow(np.abs(a.astype(int) - b.astype(int)).sum(-1), cmap='magma')
        for k in range(3):
            ax[k, j].axis('off')
    ax[0, 0].set_title('real'); ax[1, 0].set_title('SBI'); ax[2, 0].set_title('|real − SBI|')
    plt.tight_layout(); fig.savefig(LOCAL/'sbi_gallery.png', dpi=80); plt.show()
    with mlflow.start_run(run_id=PARENT_ID):
        mlflow.log_artifact(str(LOCAL/'sbi_gallery.png'), 'debug')

    vf = VAL['meta'].kind != KIND_SBI
    t_val = auc(VAL['y'][vf], VAL['t_logit'].numpy()[vf])
    print(f'(d) teacher val FF frame AUROC = {t_val:.3f}')
    assert t_val > 0.9 or DEBUG, 'Teacher yếu bất thường trên FF++ val: kiểm tra trọng số/processor trước khi train.'

    model = Student(42).to(DEVICE).to(memory_format=torch.channels_last)
    idx = np.r_[np.flatnonzero(TRAIN['kind'] == KIND_REAL)[:16], np.flatnonzero(TRAIN['kind'] == KIND_FF)[:8],
                np.flatnonzero(TRAIN['kind'] == KIND_SBI)[:8]]
    x = gpu_view(TRAIN['x'][idx], False); y = torch.from_numpy(TRAIN['y'][idx]).to(DEVICE)
    kind = torch.from_numpy(TRAIN['kind'][idx]).to(DEVICE)
    tl, tf = TRAIN['t_logit'][idx].to(DEVICE), TRAIN['t_feat'][idx].to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = dict(ARMS['BAKD'], **PILOT['loss']); model.train()
    for it in range(80):
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            s, pj = model(x)
        loss, parts = bakd_loss(s.float(), pj.float(), y, tl, tf, kind, cfg)
        opt.zero_grad(); loss.backward(); opt.step()
        assert torch.isfinite(loss), f'NaN ở bước {it}'
    g = kd_gate(tl, y, kind, 'cw', cfg['tau'], cfg['lam_sbi'])
    print(f'(b,c) overfit-one-batch: bce={float(parts["bce"]):.4f} kd={float(parts["kd"]):.4f} '
          f'feat={float(parts["feat"]):.4f} | gate theo loại:',
          {n: round(float(g[kind == k].mean()), 3) for n, k in (('real', 0), ('ff', 1), ('sbi', 2))})
    assert float(parts['bce']) < 0.1, 'Không overfit được 32 ảnh: kiểm tra nhãn/augmentation/lr.'
    del model, opt; torch.cuda.empty_cache()

# %% md run
### 8. Chạy 5 nhánh × seed
Mỗi nhánh tự resume (`last.pt`) và bỏ qua nếu đã có `completed.json`; MLflow đồng bộ về Drive sau mỗi nhánh.

# %% code run
RESULTS = []
for seed in PILOT['seeds']:
    for arm in ARMS:
        RESULTS.append(train_arm(arm, seed))
RES = pd.DataFrame(RESULTS)
display(RES[['arm', 'seed', 'train_min'] + [c for c in RES if c.startswith('test/') and 'video' in c]].round(4))

# %% md teacher_test
### 9. (Tuỳ chọn) Teacher trên cùng tập test con — cận trên tham chiếu, ⚠ suy luận ~304M tham số

# %% code teacher_test
TEACHER_TEST = {}
if TEACHER_ON_TEST:
    tpath = WORK/'teacher_cache'/f'test_{digest([TCFG, DATA_SIG])[:16]}.json'
    if tpath.is_file():
        TEACHER_TEST = json.loads(tpath.read_text())
    else:
        SCORE = SCORE or load_teacher()
        for ds, t in TESTS.items():
            zs = []
            for i in tqdm(range(0, len(t['meta']), PILOT['teacher_batch']), desc=f'GenD {ds}', mininterval=5):
                zs.append(SCORE(torch.from_numpy(np.ascontiguousarray(t['x'][i:i + PILOT['teacher_batch']])).permute(0, 3, 1, 2))[0])
            m = t['meta'].assign(p=torch.cat(zs).sigmoid().numpy()); v = video_table(m, ['p'])
            TEACHER_TEST[f'test/{ds}/video_auc'] = auc(v.label, v.p)
        atomic_json(tpath, TEACHER_TEST)
    with mlflow.start_run(run_id=PARENT_ID):
        mlflow.log_metrics({'teacher_' + k: v for k, v in TEACHER_TEST.items()})
    SCORE = None; gc.collect(); torch.cuda.empty_cache()
    print(TEACHER_TEST)

# %% md summary
### 10. Tổng hợp, bootstrap ghép cặp và quyết định go/no-go
So sánh trên **cùng video**; bootstrap phân tầng theo nhãn, 1 seed → CI không phản ánh biến thiên seed.

# %% code summary
def video_preds(arm, seed, ds):
    out = WORK/'runs'/f'{arm}_s{seed}_{digest([CODE_SIG, arm, seed])[:10]}'
    return video_table(pd.read_csv(out/'tests'/f'{ds}.csv'), ['p']).set_index('video')

DSETS = ['FFpp_test', 'CelebDFv2', 'DFDC', 'DFDCP']
CONTRASTS = [('SBI', 'E0'), ('KD', 'E0'), ('SBI+KD', 'E0'), ('BAKD', 'E0'), ('BAKD', 'SBI+KD'), ('BAKD', 'SBI')]
rows = []
for seed in PILOT['seeds']:
    for b, a in CONTRASTS:
        for ds in DSETS:
            va, vb = video_preds(a, seed, ds), video_preds(b, seed, ds)
            vb = vb.reindex(va.index)
            d, lo, hi, pr = paired_bootstrap(va.label, va.p, vb.p, PILOT['bootstrap'])
            rows.append(dict(seed=seed, contrast=f'{b} − {a}', dataset=ds, delta_pp=d, ci_lo=lo, ci_hi=hi, p_gt0=pr))
DELTA = pd.DataFrame(rows)
TABLE = RES.groupby('arm')[[f'test/{d}/video_auc' for d in DSETS] + ['test/ood3_video_auc', 'train_min']].agg(['mean', 'std'])
SHOW = TABLE.copy(); auc_cols = [c for c in SHOW.columns if c[0] != 'train_min']
SHOW[auc_cols] = SHOW[auc_cols] * 100                    # AUROC theo %, train_min giữ nguyên phút
display(SHOW.round(2)); display(DELTA.round(2))

def mean_metric(arm, key):
    return float(RES.query('arm==@arm')[key].mean())

ood = lambda arm: mean_metric(arm, 'test/ood3_video_auc')
# Tên khoá chỉ dùng ký tự MLflow chấp nhận (chữ, số, _ - . : / và dấu cách).
CHECKS = {
    '1_sanity_ffpp_ge_0.80': all(RES['test/FFpp_test/video_auc'] >= 0.80),
    '2_teacher_sbi_auc_ge_0.90': PREMISE_AUC >= 0.90,
    '3_SBI-E0_CDF_ge_2pp': 100 * (mean_metric('SBI', 'test/CelebDFv2/video_auc') - mean_metric('E0', 'test/CelebDFv2/video_auc')) >= 2,
    '4_KD-E0_DFDC_ge_1pp': 100 * (mean_metric('KD', 'test/DFDC/video_auc') - mean_metric('E0', 'test/DFDC/video_auc')) >= 1,
    '5_BAKD_ge_SBI+KD_ood3': ood('BAKD') >= ood('SBI+KD'),
}
GO = CHECKS['1_sanity_ffpp_ge_0.80'] and CHECKS['2_teacher_sbi_auc_ge_0.90'] and sum(list(CHECKS.values())[2:]) >= 2
interaction = 100 * (ood('SBI+KD') - ood('SBI') - ood('KD') + ood('E0'))
overhead = mean_metric('BAKD', 'train_min') + TEACHER_MIN - mean_metric('SBI', 'train_min')
print(json.dumps(CHECKS, indent=1)); print('GO' if GO else 'NO-GO', '| tương tác SBI×KD trên 3-OOD (pp):', round(interaction, 2),
      '| chi phí thêm của BAKD so với SBI (phút, gồm cache teacher):', round(overhead, 1))

summary_dir = WORK/'summary'/CODE_SIG[:12]; summary_dir.mkdir(parents=True, exist_ok=True)
TABLE.to_csv(summary_dir/'auroc_by_arm.csv'); DELTA.to_csv(summary_dir/'paired_deltas.csv', index=False)
RES.to_csv(summary_dir/'runs.csv', index=False); DIAG.to_csv(summary_dir/'teacher_diagnostic.csv', index=False)
atomic_json(summary_dir/'decision.json', dict(checks=CHECKS, go=GO, interaction_pp=interaction,
            bakd_overhead_min=overhead, teacher_test=TEACHER_TEST, premise_auc=PREMISE_AUC, env=ENV))
with mlflow.start_run(run_id=PARENT_ID):
    mlflow.log_metrics({'go': float(GO), 'interaction_sbi_kd_pp': interaction, 'bakd_overhead_min': overhead,
                        **{re.sub(r'[^\w\-.:/ ]', '_', f'check/{k}'): float(v) for k, v in CHECKS.items()}})
    mlflow.log_artifacts(str(summary_dir), 'summary')
sync_mlflow()
print('Đầu ra:', summary_dir)
