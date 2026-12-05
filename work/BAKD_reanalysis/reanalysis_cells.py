# %% md setup
### 1. Environment, Drive and configuration
Select a **T4 GPU** runtime and use **Run all**. Nothing is trained: the notebook scores the existing `final.pt` checkpoints on the frozen development frames, scores `best.pt` and `final.pt` on FF++ validation, and computes threshold and calibration metrics. It reads `work/BAKD_eval` and `work/BAKD_addendum` read-only and writes only to `work/BAKD_reanalysis`. Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-4.md`.

# %% code setup
%pip -q install --no-cache-dir timm==1.0.31 scikit-learn
import os, io, re, gc, sys, json, math, time, random, shutil, hashlib, zipfile, collections, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import timm
from scipy import stats as _st
from sklearn.metrics import roc_auc_score, roc_curve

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
EVAL_WORK, ADD_WORK = ROOT/'work/BAKD_eval', ROOT/'work/BAKD_addendum'      # read only
SRC = ROOT/'work/baseline_JPEGaug_CSS'                                      # read only: FF++ manifests
WORK = globals().get('WORK') or ROOT/'work/BAKD_reanalysis'                  # every output of this notebook
LOCAL = globals().get('LOCAL') or Path('/content/bakd_reanalysis')
for d in (WORK, LOCAL):
    d.mkdir(parents=True, exist_ok=True)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP_DTYPE = torch.float16
MODEL_NAME = 'mobilenetv4_conv_small.e2400_r224_in1k'
CFG = dict(decode_threads=4, batch=256, val_frames=8, val_decode=256, ece_bins=15, margin=1.5)
FROZEN_SIG = '68cc3de2c292'                                 # code signature of the paper run (eval folder name)
FZ = ADD_WORK/'eval'/FROZEN_SIG                             # paper + addendum-1 columns on the same frames
SETS = globals().get('SETS') or ['FFpp_test', 'CelebDFv2', 'DFDC', 'DFDCP']
OOD = [s for s in ('CelebDFv2', 'DFDC', 'DFDCP') if s in SETS]
ARCHIVE = {'FFpp_val': 'rgb/FaceForensics++.zip', 'FFpp_test': 'rgb/FaceForensics++.zip', 'CelebDFv2': 'rgb/Celeb-DF-v2.zip',
           'DFDC': 'rgb/DFDC.zip', 'DFDCP': 'rgb/DFDCP.zip'}
IDENTITIES = json.loads((SRC/'manifests/identities.json').read_text())
ALLOW_PARTIAL = globals().get('ALLOW_PARTIAL', False)       # tests only: score whatever checkpoints exist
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
### 2. Models, preprocessing and run discovery (same definitions as the paper run)

# %% code models
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)     # ImageNet statistics of both backbones
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
CFG.update(crop_scale=(0.8, 1.0))                                                # unused here (train=False)


class Deploy(nn.Module):
    """Inference model: backbone + binary head only (no projector)."""
    def __init__(self, state, arch=MODEL_NAME):
        super().__init__()
        self.net = timm.create_model(arch, pretrained=False, num_classes=1)
        self.net.load_state_dict(state)
    def forward(self, x):
        return self.net(x).flatten()


# GPU_VIEW_FROM_PAPER_NOTEBOOK


def find_run(arm, seed, where):
    base = EVAL_WORK if where == 'paper' else ADD_WORK
    found = [p for p in (base/'runs').glob(f'{arm}_s{seed}_*') if (p/'best.pt').is_file() and (p/'completed.json').is_file()]
    assert len(found) <= 1, f'{arm} seed {seed}: several finished runs in {base}: {[p.name for p in found]}'
    return found[0] if found else None


RUNS, MISSING, NO_FINAL = {}, [], []                          # RUNS: model name -> (arm, seed, folder)
for arm, seeds, where in PLAN:
    for s in seeds:
        p = find_run(arm, s, where)
        if p is None:
            MISSING.append(f'{arm} s{s} ({where})'); continue
        RUNS[model_name(arm, s)] = (arm, s, p)
        if not (p/'final.pt').is_file():
            NO_FINAL.append(model_name(arm, s))                # reported as missing, never replaced
print(f'{len(RUNS)} runs found; missing runs: {MISSING}; runs without final.pt: {NO_FINAL}')


def load_model(name, which):
    arm, _, path = RUNS[name]
    state = torch.load(path/f'{which}.pt', map_location='cpu', weights_only=True)
    return Deploy(state, ARCH(arm)).to(DEVICE).to(memory_format=torch.channels_last).eval()


def stage(rel):
    """Copy an archive to local disk when there is room (keeps 8 GB free); otherwise read it from Drive."""
    src = ROOT/rel; dst = LOCAL/'zips'/src.name
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return dst
    if shutil.disk_usage(LOCAL).free < src.stat().st_size + 8 * 1024**3:
        print(f'not enough local disk for {src.name}; reading from Drive'); return src
    t = time.time(); copy_atomic(src, dst); print(f'copied {src.name} in {(time.time() - t) / 60:.1f} min')
    return dst


@torch.inference_mode()
def score_rows(zpath, rows, models, decode_size=None):
    """models: column -> (model, input size). decode_size=None: every frame is decoded by a direct PIL bilinear resize to
    each model's input size (paper evaluation). decode_size=256: decoded at 256 px, then resized on the GPU to the model
    input (training-time validation)."""
    sizes = (decode_size,) if decode_size else tuple(sorted({s for _, s in models.values()}))
    preds = {c: np.full(len(rows), np.nan, dtype=np.float32) for c in models}
    buf_i, buf_x = [], []
    def flush():
        if not buf_i:
            return
        batch = {s: np.stack([a[s] for a in buf_x]).transpose(0, 3, 1, 2) for s in sizes}
        with torch.autocast(DEVICE, dtype=AMP_DTYPE, enabled=DEVICE == 'cuda'):
            for c, (m, s) in models.items():
                x = batch[decode_size or s]
                preds[c][buf_i] = m(gpu_view(x, False, size=s)).float().sigmoid().cpu().numpy()
        buf_i.clear(); buf_x.clear()
    t = time.time()
    for k, (i, arr, _) in enumerate(decoded(zpath, rows, sizes, False)):
        buf_i.append(i); buf_x.append(arr)
        if len(buf_i) == CFG['batch']:
            flush()
        if k and k % 20000 == 0:
            print(f'  {k}/{len(rows)} frames, {(time.time() - t) / 60:.1f} min')
    flush()
    bad = [c for c, v in preds.items() if not np.isfinite(v).all()]
    assert not bad, f'missing or non-finite predictions: {bad[:4]}'
    return preds

# %% md preflight
### 3. Pre-flight and lock (written before any score exists)
Checks that every planned run, archive, manifest and frozen prediction file is present and that each frozen file holds the `@best` column of every run. Then the FF++ validation frame list (8 evenly spaced frames per video, as in training), the frame lists of the frozen files and the SHA-256 of every `best.pt` and `final.pt` go to `reanalysis_lock.json`. A later run re-checks them and refuses to continue if anything changed.

# %% code preflight
problems = []
if MISSING and not ALLOW_PARTIAL:
    problems.append(f'{len(MISSING)} planned runs missing: {MISSING[:8]}')
for ds in ['FFpp_val'] + SETS:
    if not (ROOT/ARCHIVE[ds]).is_file():
        problems.append(f'archive missing on Drive: {ARCHIVE[ds]}')
if not (SRC/'manifests'/f'FFpp_val_{IDENTITIES["FFpp_val"][:12]}.json').is_file():
    problems.append('FF++ validation manifest missing')
FROZEN = {}
for ds in SETS:
    f = FZ/f'{ds}.csv.gz'
    if not f.is_file():
        problems.append(f'frozen predictions missing: {f}'); continue
    FROZEN[ds] = pd.read_csv(f)
    lacking = [n for n in RUNS if f'{n}@best' not in FROZEN[ds].columns]
    if lacking:
        problems.append(f'{ds}: frozen file lacks @best columns {lacking[:6]}')
if problems:
    print('PRE-FLIGHT FAILED:'); [print(' -', p) for p in problems]
    raise SystemExit('fix the items above (paste this output) before scoring')

VAL_ROWS = even_frames(load_manifest('FFpp_val'), CFG['val_frames'])
VAL_ROWS = [dict(member=r['member'], video=r['video'], label=int(r['label'])) for r in VAL_ROWS]
DEV_ROWS = {ds: FROZEN[ds][['member', 'video', 'label']].to_dict('records') for ds in SETS}
sha = lambda v: hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
ckpt = {n: dict(best=file_hash(p/'best.pt'), final=file_hash(p/'final.pt') if (p/'final.pt').is_file() else None,
                folder=str(p.relative_to(ROOT))) for n, (_, _, p) in sorted(RUNS.items())}
lock_now = dict(val=dict(rows_sha256=sha(VAL_ROWS), frames=len(VAL_ROWS), videos=len({r['video'] for r in VAL_ROWS})),
                sets={ds: dict(frozen_file_sha256=file_hash(FZ/f'{ds}.csv.gz'), rows_sha256=sha(DEV_ROWS[ds]),
                               frames=len(DEV_ROWS[ds]), videos=int(FROZEN[ds].video.nunique())) for ds in SETS},
                checkpoints=ckpt, missing_runs=MISSING, no_final=NO_FINAL)
LOCK_PATH = WORK/'reanalysis_lock.json'
if LOCK_PATH.is_file():
    lock = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
    changed = [k for k in ('val', 'sets', 'checkpoints') if lock[k] != json.loads(json.dumps(lock_now[k]))]
    assert not changed, f'changed since the lock was written: {changed}'
    print('lock re-checked')
else:
    atomic_json(WORK/'FFpp_val_rows.json', VAL_ROWS)
    lock = dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), frozen_sig=FROZEN_SIG, **lock_now)
    atomic_json(LOCK_PATH, lock)
    print('lock written before scoring')
print(f'PRE-FLIGHT OK: {len(RUNS)} runs ({len(NO_FINAL)} without final.pt), FF++ val {len(VAL_ROWS)} frames / '
      f'{lock_now["val"]["videos"]} videos, ' + ', '.join(f'{ds} {len(DEV_ROWS[ds])} frames' for ds in SETS))

# %% md score
### 4. Score
FF++ validation: `best.pt` and `final.pt` of every run (columns `<run>@best`, `<run>@final`). Development sets: `final.pt` on the frozen frames (`<set>_final.csv.gz`). Each archive is read once per set; columns already present are skipped, so the cell resumes.

# %% code score
def score_set(name, rows, cols, out_csv, decode_size):
    old = pd.read_csv(out_csv) if out_csv.is_file() else None
    if old is not None:
        assert list(old.member) == [r['member'] for r in rows], f'{out_csv.name} uses another frame list'
    todo = [c for c in cols if old is None or c not in old.columns]
    print(f'{name}: {len(todo)} columns to score ({len(cols) - len(todo)} already scored)')
    if not todo:
        return
    models = {c: (load_model(c.split('@')[0], c.split('@')[1]), SIZE(c.split('#')[0])) for c in todo}
    preds = score_rows(stage(ARCHIVE[name]), rows, models, decode_size)
    del models; gc.collect(); torch.cuda.empty_cache() if DEVICE == 'cuda' else None
    frame = (old if old is not None else pd.DataFrame(rows)[['member', 'video', 'label']]).assign(**preds)
    tmp = LOCAL/out_csv.name; frame.to_csv(tmp, index=False); copy_atomic(tmp, out_csv)
    print('  wrote', out_csv.name, frame.shape)


t0 = time.time()
with_final = [n for n in sorted(RUNS) if n not in NO_FINAL]
score_set('FFpp_val', VAL_ROWS, [f'{n}@best' for n in sorted(RUNS)] + [f'{n}@final' for n in with_final],
          WORK/'FFpp_val.csv.gz', CFG['val_decode'])
for ds in sorted(SETS, key=lambda d: ARCHIVE[d] != ARCHIVE['FFpp_val']):     # FF++ sets first, while the archive is local
    score_set(ds, DEV_ROWS[ds], [f'{n}@final' for n in with_final], WORK/f'{ds}_final.csv.gz', None)
    if ARCHIVE[ds] != ARCHIVE['FFpp_val']:
        (LOCAL/'zips'/Path(ARCHIVE[ds]).name).unlink(missing_ok=True)
print(f'SCORING DONE in {(time.time() - t0) / 60:.1f} min')

# %% md metrics
### 5. Metrics and seed-paired contrasts (exploratory; reading rules in the addendum-4 pre-specification)
Video score = mean frame probability. Per checkpoint and set: AUROC, AP and EER; balanced accuracy, TPR and FPR at τ, the threshold at which the checkpoint's FF++ validation videos reach their equal error rate; TPR at 1 % FPR; ECE (15 equal-width bins) and Brier score. All values are in percent (Brier ×100). Contrasts to E0 are paired by seed with 90 % t-intervals; 3-OOD is the unweighted mean over CelebDFv2, DFDC and DFDCP.

# %% code metrics
def tau_eer(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[int(np.nanargmin(np.abs(fpr - (1 - tpr))))])


def metrics(y, s, tau):
    y, s = np.asarray(y, int), np.asarray(s, float)
    fpr, tpr, _ = roc_curve(y, s)
    hit = s >= tau
    tp, fp = float(hit[y == 1].mean()), float(hit[y == 0].mean())
    b = np.minimum((s * CFG['ece_bins']).astype(int), CFG['ece_bins'] - 1)
    ece = sum(abs(y[b == k].mean() - s[b == k].mean()) * (b == k).mean() for k in np.unique(b))
    return {k: 100 * float(v) for k, v in dict(
        AUROC=auc(y, s), AP=ap(y, s), EER=eer(y, s), BalAcc=(tp + 1 - fp) / 2, TPR=tp, FPR=fp,
        TPR_at_1FPR=tpr[fpr <= 0.01].max(), ECE=ece, Brier=np.mean((s - y) ** 2)).items()}


VAL = pd.read_csv(WORK/'FFpp_val.csv.gz')
VCOLS = [c for c in VAL.columns if '@' in c]
VV = video_table(VAL, VCOLS)
TAU = {c: tau_eer(VV.label, VV[c]) for c in VCOLS}
VAL_AUC = {c: 100 * auc(VV.label, VV[c]) for c in VCOLS}
# consistency with training: our FF++ validation AUROC against the value each run logged in completed.json
VAL_CHECK = {}
for c in VCOLS:
    n, which = c.split('@')
    logged = json.loads((RUNS[n][2]/'completed.json').read_text()).get(f'{which}_val_ff_auc')
    if logged is not None:
        VAL_CHECK[c] = VAL_AUC[c] - 100 * float(logged)
val_dev = max((abs(v) for v in VAL_CHECK.values()), default=float('nan'))
print(f'FF++ val AUROC vs completed.json: max |diff| = {val_dev:.3f} points over {len(VAL_CHECK)} checkpoints'
      + ('  <-- WARNING: larger than 0.5 points, check the validation preprocessing' if val_dev > 0.5 else ''))

ROWS_M = []                                                       # one row per (checkpoint, set)
for ds in SETS:
    fin = pd.read_csv(WORK/f'{ds}_final.csv.gz')
    assert list(fin.member) == list(FROZEN[ds].member), ds
    cols_b = [f'{n}@best' for n in sorted(RUNS)]
    cols_f = [c for c in fin.columns if '@final' in c]
    fr = pd.concat([FROZEN[ds][['member', 'video', 'label'] + cols_b], fin[cols_f]], axis=1)
    vt = video_table(fr, cols_b + cols_f)
    for c in cols_b + cols_f:
        if c in TAU:
            n, which = c.split('@')
            ROWS_M.append(dict(model=n, arm=n.split('#')[0], seed=int(n.split('#s')[1]), ckpt=which, set=ds,
                               tau=TAU[c], **metrics(vt.label, vt[c], TAU[c])))
M = pd.DataFrame(ROWS_M)
MET = ['AUROC', 'AP', 'EER', 'BalAcc', 'TPR', 'FPR', 'TPR_at_1FPR', 'ECE', 'Brier']
ood = M[M.set.isin(OOD)].groupby(['model', 'arm', 'seed', 'ckpt'], as_index=False)[MET].mean().assign(set='3-OOD')
M = pd.concat([M, ood], ignore_index=True)
M.to_csv(WORK/'reanalysis_per_checkpoint.csv', index=False)


def value(arm, ckpt, ds, met):
    q = M[(M.arm == arm) & (M.ckpt == ckpt) & (M.set == ds)]
    return dict(zip(q.seed, q[met]))


def paired(a, b, ckpt, ds, met):
    va, vb = value(a, ckpt, ds, met), value(b, ckpt, ds, met)
    ss = sorted(set(va) & set(vb))
    if len(ss) < 2:
        return None
    d = np.array([va[s] - vb[s] for s in ss])
    m, h = float(d.mean()), float(_st.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return dict(seeds=ss, mean=m, ci90=[m - h, m + h], excludes_zero=bool(m - h > 0 or m + h < 0), per_seed=[float(x) for x in d])


ARMS = list(dict.fromkeys(a for a, _, _ in PLAN if any(n.split('#')[0] == a for n in RUNS)))
OTHERS = [a for a in ARMS if a != 'E0']
R = dict(note='exploratory (addendum 4); video level; percent (Brier x100); 90 % seed-paired t-intervals',
         sets=SETS, ood=OOD, no_final=NO_FINAL, missing_runs=MISSING, val_check_max_abs_points=val_dev,
         val_check=VAL_CHECK, val_auc=VAL_AUC, tau=TAU,
         arm_means={ck: {a: {ds: {met: float(np.mean(list(value(a, ck, ds, met).values()) or [np.nan])) for met in MET}
                             for ds in SETS + ['3-OOD']} for a in ARMS} for ck in ('best', 'final')},
         contrasts={ck: {f'{a} - E0': {ds: {met: paired(a, 'E0', ck, ds, met) for met in MET} for ds in SETS + ['3-OOD']}
                         for a in OTHERS} for ck in ('best', 'final')},
         final_epoch={}, calibration={})
for a in OTHERS:                                                 # reading rule 2 (final epoch, 3-OOD AUROC)
    b, f = R['contrasts']['best'][f'{a} - E0']['3-OOD']['AUROC'], R['contrasts']['final'][f'{a} - E0']['3-OOD']['AUROC']
    if b and f:
        R['final_epoch'][a] = dict(best=b, final=f, holds_at_final=bool(f['ci90'][0] > 0),
                                   checkpoint_dependent=bool(abs(f['mean'] - b['mean']) > CFG['margin']))
for a in OTHERS:                                                 # reading rule 3 (calibration, @best)
    sets_ex = [ds for ds in OOD if (r := R['contrasts']['best'][f'{a} - E0'][ds]['ECE']) and r['excludes_zero']]
    R['calibration'][a] = dict(sets_ece_interval_excludes_zero=sets_ex, changes_calibration=len(sets_ex) >= 2)
atomic_json(WORK/'reanalysis_results.json', R)

fmt = lambda r: '—' if not r else f'{r["mean"]:+.2f} [{r["ci90"][0]:.2f}, {r["ci90"][1]:.2f}]'
md = ['# Addendum 4 — final-epoch checkpoints, threshold and calibration metrics (exploratory)', '',
      f'FF++ val AUROC reproduced within {val_dev:.3f} points of the training logs. Runs without final.pt: {NO_FINAL or "none"}.', '',
      '## 3-OOD AUROC, arm − E0 (points) at the best-validation and the final checkpoint', '',
      '| arm | n | @best | @final | holds at final | checkpoint dependent (>1.5) |', '|---|---|---|---|---|---|']
for a, v in R['final_epoch'].items():
    md.append(f'| {a} | {len(v["final"]["seeds"])} | {fmt(v["best"])} | {fmt(v["final"])} | {v["holds_at_final"]} | {v["checkpoint_dependent"]} |')
for ck in ('best', 'final'):
    md += ['', f'## Arm means on 3-OOD, @{ck} (percent; Brier ×100; τ from FF++ val EER)', '',
           '| arm | ' + ' | '.join(MET) + ' |', '|---' * (len(MET) + 1) + '|']
    md += [f'| {a} | ' + ' | '.join(f'{R["arm_means"][ck][a]["3-OOD"][m]:.2f}' for m in MET) + ' |' for a in ARMS]
md += ['', '## Arm − E0 on 3-OOD, @best (points, 90 % t-interval)', '',
       '| arm | AP | EER | BalAcc@τ | TPR@1%FPR | ECE | Brier×100 | ECE excludes 0 on | changes calibration |', '|---' * 9 + '|']
for a in OTHERS:
    c = R['contrasts']['best'][f'{a} - E0']['3-OOD']
    k = R['calibration'][a]
    md.append(f'| {a} | ' + ' | '.join(fmt(c[m]) for m in ('AP', 'EER', 'BalAcc', 'TPR_at_1FPR', 'ECE', 'Brier'))
              + f' | {", ".join(k["sets_ece_interval_excludes_zero"]) or "—"} | {k["changes_calibration"]} |')
md += ['', '## Per set, @best: arm means of AUROC / BalAcc@τ / ECE', '', '| arm | ' + ' | '.join(SETS) + ' |', '|---' * (len(SETS) + 1) + '|']
md += [f'| {a} | ' + ' | '.join('{AUROC:.1f} / {BalAcc:.1f} / {ECE:.1f}'.format(**R['arm_means']['best'][a][ds]) for ds in SETS) + ' |' for a in ARMS]
(WORK/'reanalysis_tables.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print('\n'.join(md))
print('\nREANALYSIS COMPLETE — send reanalysis_tables.md and reanalysis_results.json')
