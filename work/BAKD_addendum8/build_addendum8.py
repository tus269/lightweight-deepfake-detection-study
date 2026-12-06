"""Build the addendum-8 notebooks: weight averaging (E0-W, KD-W: EMA and SWA kept beside the registered training) and an
unlabelled FFHQ transfer set for distillation (KD-FFHQ), seeds 123, 456, 789, 2026.
  MobileNetV4_addendum8_dryrun.ipynb — tiny data, 2 seeds, 2 epochs, 256 FFHQ images, folder work/BAKD_addendum8_dryrun
  MobileNetV4_addendum8.ipynb        — the runs, folder work/BAKD_addendum8
Reuses the addendum-1 builder (../BAKD_addendum/build_addendum.py): the same patches of the frozen paper-run source,
then the addendum-8 patches below (every patch asserted) and one new cell (FFHQ pack + teacher outputs).
Reads work/BAKD_eval, work/BAKD_addendum and newResearch/FFHQ_20k read only.
Plan: input/ideas/lightweight-negative-analysis-addendum-8.md
"""
import ast, hashlib, importlib.util
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('build_addendum', here.parent/'BAKD_addendum/build_addendum.py')
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
rep = ba.rep
stats8 = (here/'addendum8_stats.py').read_text(encoding='utf-8')
ARMS8 = ['E0-W', 'KD-W', 'KD-FFHQ']
SEEDS = (123, 456, 789, 2026)
FFHQ_MANIFEST_SHA = '23d31b5486c0f77fe3545215802949d105de37fa586e1f7b0ef44a67d17173d9'

SETUP_ARMS = f'''# Addendum 8 (exploratory, pre-specified 2026-12-06): weight averaging and an unlabelled FFHQ transfer set.
# Last third of training for SWA (epochs 11-15 of 15; the last epoch in a 2-epoch dry run).
AVG_CFG = dict(ema_decay=0.999, swa_epochs=tuple(range(CFG['epochs'] - max(1, CFG['epochs'] // 3) + 1, CFG['epochs'] + 1)),
               bn_frames=4096, bn_size=224)
assert DRY_RUN or SMOKE or AVG_CFG['swa_epochs'] == (11, 12, 13, 14, 15)
FFHQ_CFG = dict(dir='FFHQ_20k', manifest_sha={FFHQ_MANIFEST_SHA!r}, n_zips=1 if DRY_RUN else 20,
                per_zip=256 if DRY_RUN else 1000, batch=32, ffhq_interocular=0.25, crop_clip=(0.6, 1.0), ff_landmark_frames=512)
ARMS['E0-W'] = dict(sbi=False, kd=False, gate='none', avg=dict(AVG_CFG))
ARMS['KD-W'] = dict(sbi=False, kd=True, gate='c', avg=dict(AVG_CFG))
ARMS['KD-FFHQ'] = dict(sbi=False, kd=True, gate='c', ffhq=dict(FFHQ_CFG))
def CKPT_LIST(arm, seed):
    """Checkpoints scored on the development sets."""
    return ('best', 'final', 'ema', 'emabest', 'swa') if ARMS[arm].get('avg') else ('best', 'final')
def HO_CKPTS(arm):
    """Checkpoints scored on the held-out cohorts."""
    return ('best', 'ema', 'swa') if ARMS[arm].get('avg') else ('best',)
'''

STUDENT_HELPERS = '''
# ---- addendum 8: weight averaging and the unlabelled transfer term ----
class EmaState:
    """Exponential moving average of every weight and batch-norm buffer of a network (decay warms up as (1+t)/(10+t))."""
    def __init__(self, net, decay):
        self.decay = decay
        self.state = {k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone())
                      for k, v in net.state_dict().items()}
    @torch.no_grad()
    def update(self, net, step):
        d = min(self.decay, (1 + step) / (10 + step))
        for k, v in net.state_dict().items():
            e = self.state[k]
            if v.is_floating_point():
                e.mul_(d).add_(v.detach().float(), alpha=1 - d)
            else:
                e.copy_(v)
    def export(self):
        return {k: v.detach().cpu().clone() for k, v in self.state.items()}
    def load(self, state):
        for k, v in state.items():
            self.state[k].copy_(v.to(self.state[k].device))
    def deploy(self, arch=MODEL_NAME):
        return Deploy(self.export(), arch).to(DEVICE).to(memory_format=torch.channels_last).eval()

def swa_add(swa, net):
    """Running equal average of the end-of-epoch weights (CPU, float32); integer buffers keep the latest value."""
    sd = {k: (v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()) for k, v in net.state_dict().items()}
    if swa['state'] is None:
        return dict(n=1, state=sd)
    n = swa['n'] + 1
    return dict(n=n, state={k: (swa['state'][k] + (v - swa['state'][k]) / n) if v.is_floating_point() else v
                            for k, v in sd.items()})

@torch.no_grad()
def swa_bn(state, arm, seed, arch=MODEL_NAME):
    """SWA weights with batch-norm statistics recomputed (cumulative average) on a fixed subset of FF++ training frames."""
    m = Deploy(state, arch).to(DEVICE).to(memory_format=torch.channels_last)
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats(); mod.momentum = None
    idx = np.sort(np.random.default_rng([seed, 77]).permutation(epoch_indices(arm, 0))[:AVG_CFG['bn_frames']])
    m.train()
    for i in range(0, len(idx), CFG['batch']):
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            m(gpu_view(np.ascontiguousarray(TRAIN['x'][idx[i:i + CFG['batch']]]), False, size=AVG_CFG['bn_size']))
    return {k: v.detach().cpu() for k, v in m.net.state_dict().items()}

def ffhq_kd_loss(s_logit, s_proj, t_logit, t_feat, cfg):
    """Unlabelled transfer term: ungated logit and feature distillation, averaged over the FFHQ images."""
    kd = (cfg['T'] ** 2 * bernoulli_kl(t_logit, s_logit, cfg['T'])).mean()
    feat = (1 - F.cosine_similarity(s_proj.float(), t_feat.float(), dim=1)).mean() if cfg['beta'] > 0 else s_logit.new_zeros(())
    return cfg['alpha'] * kd + cfg['beta'] * feat, kd.detach(), feat.detach()

def ffhq_batch(perm, j):
    """FFHQ indices of step j of an epoch (fixed permutation per seed and epoch, wrapping around)."""
    fb = FFHQ_CFG['batch']
    return np.sort(perm[np.arange(j * fb, (j + 1) * fb) % len(perm)])

'''

FFHQ_MD = '''### 5b. Unlabelled FFHQ transfer set (addendum 8, KD-FFHQ only)
The FFHQ images in `newResearch/FFHQ_20k` are checked against the pinned manifest (SHA-256 per image), centre-cropped
to the FF++ face scale (crop fraction from the inter-ocular distance of 512 FF++ real training frames), resized to
256 px into a uint8 memmap (cached on Drive), and scored once by the GenD teacher (cached). Nothing here runs unless an
arm uses FFHQ.'''

FFHQ_CODE = '''FFHQ = None
if any(ARMS[a].get('ffhq') for a in ARMS):
    t_f = time.time()
    FDIR = ROOT/FFHQ_CFG['dir']
    assert file_hash(FDIR/'manifest.json') == FFHQ_CFG['manifest_sha'], 'FFHQ manifest missing or changed'
    FMAN = json.loads((FDIR/'manifest.json').read_text())
    FZIPS = sorted(FMAN['zips'])[:FFHQ_CFG['n_zips']]
    # 1. FF++ face scale: median inter-ocular distance / crop side over real training frames (68/81-point landmarks)
    _real = [r for r in SEL['train'] if r['label'] == 0]
    _pick = [_real[i] for i in np.linspace(0, len(_real) - 1, min(FFHQ_CFG['ff_landmark_frames'], len(_real))).astype(int)]
    _S = CFG['train_size']
    _ratios = [float(np.linalg.norm(lm[36:42].mean(0) - lm[42:48].mean(0)) / _S)
               for _, _, lm in decoded(stage_zip('FFpp'), _pick, _S, True)]
    R_FF = float(np.median(_ratios))
    CROP_F = float(np.clip(FFHQ_CFG['ffhq_interocular'] / R_FF, *FFHQ_CFG['crop_clip']))
    print(f'FF++ inter-ocular / side: median {R_FF:.3f} (IQR {np.percentile(_ratios, 25):.3f}-{np.percentile(_ratios, 75):.3f}, '
          f'n={len(_ratios)}) -> FFHQ centre-crop fraction {CROP_F:.3f}')
    # 2. pack: N x 3 x 256 x 256 uint8, every image checked against the manifest
    FSIG = digest([FFHQ_CFG, round(CROP_F, 4), FZIPS])[:16]
    fpack, fpack_drive = LOCAL/'ffhq'/f'{FSIG}.npy', WORK/'ffhq_pack'/f'{FSIG}.npy'
    fpack.parent.mkdir(parents=True, exist_ok=True)
    def _ffhq_img(b, name):
        if hashlib.sha256(b).hexdigest() != FMAN['images'][name]['sha256']:
            raise IOError(f'FFHQ {name}: SHA-256 differs from the manifest')
        with Image.open(io.BytesIO(b)) as im:
            im = im.convert('RGB'); w = im.size[0]; c = int(round(w * CROP_F)); o = (w - c) // 2
            return np.asarray(im.crop((o, o, o + c, o + c)).resize((_S, _S), Image.BILINEAR)).transpose(2, 0, 1)
    if not fpack.is_file():
        if fpack_drive.is_file():
            print('Restoring the FFHQ pack from Drive ...'); copy_atomic(fpack_drive, fpack)
        else:
            n_f = len(FZIPS) * FFHQ_CFG['per_zip']
            tmpf = LOCAL/'ffhq'/'build.npy'
            fx = np.lib.format.open_memmap(tmpf, mode='w+', dtype=np.uint8, shape=(n_f, 3, _S, _S))
            for zi, zn in enumerate(FZIPS):
                lz = LOCAL/'ffhq'/zn
                copy_atomic(FDIR/zn, lz)
                assert lz.stat().st_size == FMAN['zips'][zn]['bytes'], f'{zn}: size differs from the manifest'
                with zipfile.ZipFile(lz) as z, ThreadPoolExecutor(CFG['decode_threads']) as pool:
                    names = sorted(z.namelist())[:FFHQ_CFG['per_zip']]
                    futs = [pool.submit(_ffhq_img, z.read(nm), nm) for nm in names]
                    for k, f in enumerate(tqdm(futs, desc=f'FFHQ {zn}', mininterval=30)):
                        fx[zi * FFHQ_CFG['per_zip'] + k] = f.result()
                lz.unlink()
            fx.flush(); del fx
            os.replace(tmpf, fpack); copy_atomic(fpack, fpack_drive)
    FX = np.load(fpack, mmap_mode='r')
    # 3. teacher outputs on the pack (same GPU preprocessing as for FF++)
    fcache = WORK/'teacher_cache'/f'ffhq_{digest([TCFG, FSIG, "gpu-preproc-v1"])[:16]}.pt'
    if fcache.is_file():
        FT = torch.load(fcache, weights_only=True); print('READ FFHQ teacher cache', fcache.name)
    else:
        if SCORE is None:
            SCORE = load_teacher()
        FT = teacher_outputs(SCORE, FX, 'GenD FFHQ')
        torch.save(FT, LOCAL/'ffhq_t.pt'); copy_atomic(LOCAL/'ffhq_t.pt', fcache)
    FFHQ = dict(x=FX, t_logit=FT[0], t_feat=FT[1], crop=CROP_F, r_ff=R_FF, sig=FSIG, n=len(FX),
                p_fake=float(torch.sigmoid(FT[0]).mean()))
    assert len(FT[0]) == len(FX) and torch.isfinite(FT[0]).all()
    print(f'FFHQ ready: {len(FX)} images, teacher mean p(fake) {FFHQ["p_fake"]:.3f} '
          f'(share > 0.5: {float((FT[0] > 0).float().mean()):.3f}), {(time.time() - t_f) / 60:.1f} min')
'''


def patch8(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')",
                   "WORK = ROOT / ('work/BAKD_addendum8_dryrun' if DRY_RUN else 'work/BAKD_addendum8')", name)
        body = rep(body, "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n",
                   "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n"
                   "ADD_WORK = ROOT / 'work/BAKD_addendum'       # addendum 1 (paper + addendum-1 columns): read only\n", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')",
                   "LOCAL = Path('/content/bakd_addendum8_dryrun' if DRY_RUN else '/content/bakd_addendum8')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum_dryrun'", "DRY_RUN = MODE == 'addendum8_dryrun'", name)
        body = rep(body, "ADD_ARMS = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']\n"
                         "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n"
                         "RUN_PLAN[2026] += ['SBI', 'DEG', 'RES320']          # fourth seed for the 3-seed arms\n",
                   f"ADD_ARMS = {ARMS8!r}       # addendum 8\n"
                   f"RUN_PLAN = {{s: list(ADD_ARMS) for s in {SEEDS!r}}}\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS, 'SBI'], 456: ['E0', 'KD', *ADD_ARMS, 'SBI']}\n",
                   "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD', *ADD_ARMS]}\n", name)
        body = rep(body, "PRIORITY = ['E0', 'KD', 'LS', 'EffB0', 'EffB0-KD', 'KD-logit', 'KD-feat', 'SBI', 'DEG', 'RES320', 'KD-nogate']\n",
                   "PRIORITY = ['E0', 'KD', 'E0-W', 'KD-W', 'KD-FFHQ']   # addendum 8 (E0/KD only in the dry run)\n", name)
        body = rep(body, "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n",
                   "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n" + SETUP_ARMS, name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum'", "EXPERIMENT = 'BAKD-addendum8'", name)
    elif name == 'student':
        body = rep(body, "from PIL import ImageFilter\n", "from PIL import ImageFilter\n" + STUDENT_HELPERS, name)
        body = rep(body, "    scaler = torch.amp.GradScaler('cuda', enabled=AMP_DTYPE == torch.float16)\n",
                   "    scaler = torch.amp.GradScaler('cuda', enabled=AMP_DTYPE == torch.float16)\n"
                   "    avg, use_ffhq = bool(cfg.get('avg')), bool(cfg.get('ffhq'))       # addendum 8\n"
                   "    assert not use_ffhq or FFHQ is not None, 'KD-FFHQ needs the FFHQ pack (cell 5b)'\n"
                   "    ema = EmaState(model.net, AVG_CFG['ema_decay']) if avg else None\n"
                   "    swa, best_ema = dict(n=0, state=None), dict(auc=-1.0, epoch=0)\n", name)
        body = rep(body, "        start, step, history, best = st['epoch'] + 1, st['step'], st['history'], st['best']\n",
                   "        start, step, history, best = st['epoch'] + 1, st['step'], st['history'], st['best']\n"
                   "        if avg:\n"
                   "            ema.load(st['ema']); swa, best_ema = st['swa'], st['best_ema']\n", name)
        body = rep(body, "        gen = torch.Generator(device=DEVICE)\n",
                   "        gen = torch.Generator(device=DEVICE)\n"
                   "        gen_f = torch.Generator(device=DEVICE)        # FFHQ crops: own stream, FF++ stream unchanged\n", name)
        body = rep(body, "            gen.manual_seed(seed * 1000 + epoch)\n",
                   "            gen.manual_seed(seed * 1000 + epoch)\n"
                   "            if use_ffhq:\n"
                   "                f_perm = np.random.default_rng([seed, epoch, 8]).permutation(FFHQ['n'])\n"
                   "                f_rng = np.random.default_rng([seed, epoch, 9]); gen_f.manual_seed(seed * 1000 + epoch + 500000)\n", name)
        body = rep(body, "                with torch.autocast('cuda', dtype=AMP_DTYPE):\n"
                         "                    s_logit, s_proj = model(x)\n"
                         "                loss, parts = bakd_loss(s_logit.float(), s_proj.float(), y, tl, tf, kind, cfg, pos_weight)\n",
                   "                if use_ffhq:                                  # one forward pass over FF++ + FFHQ images\n"
                   "                    fi = ffhq_batch(f_perm, b // CFG['batch'])\n"
                   "                    xf = gpu_view(jpeg_cpu(FFHQ['x'][fi], f_rng), True, gen_f, res)\n"
                   "                    with torch.autocast('cuda', dtype=AMP_DTYPE):\n"
                   "                        s_all, p_all = model(torch.cat([x, xf]))\n"
                   "                    s_logit, s_proj, s_f, p_f = s_all[:len(x)], p_all[:len(x)], s_all[len(x):], p_all[len(x):]\n"
                   "                else:\n"
                   "                    with torch.autocast('cuda', dtype=AMP_DTYPE):\n"
                   "                        s_logit, s_proj = model(x)\n"
                   "                loss, parts = bakd_loss(s_logit.float(), s_proj.float(), y, tl, tf, kind, cfg, pos_weight)\n"
                   "                if use_ffhq:\n"
                   "                    l_f, kd_f, feat_f = ffhq_kd_loss(s_f.float(), p_f.float(), FFHQ['t_logit'][fi].to(DEVICE),\n"
                   "                                                     FFHQ['t_feat'][fi].to(DEVICE), cfg)\n"
                   "                    loss = loss + l_f; parts = dict(parts, kd_ffhq=kd_f, feat_ffhq=feat_f)\n", name)
        body = rep(body, "                scaler.step(opt); scaler.update(); step += 1\n",
                   "                scaler.step(opt); scaler.update(); step += 1\n"
                   "                if avg:\n"
                   "                    ema.update(model.net, step)\n", name)
        body = rep(body, "                torch.save(model.net.state_dict(), LOCAL/'best.pt'); copy_atomic(LOCAL/'best.pt', out/'best.pt')\n",
                   "                torch.save(model.net.state_dict(), LOCAL/'best.pt'); copy_atomic(LOCAL/'best.pt', out/'best.pt')\n"
                   "            if avg:                                           # addendum 8: EMA selection and SWA accumulation\n"
                   "                ema_auc = val_metrics(ema.deploy(), res)['val_ff_auc']\n"
                   "                history[-1]['val_ff_auc_ema'] = ema_auc; mlflow.log_metric('val_ff_auc_ema', ema_auc, step=epoch)\n"
                   "                if ema_auc > best_ema['auc']:\n"
                   "                    best_ema = dict(auc=ema_auc, epoch=epoch)\n"
                   "                    torch.save(ema.export(), LOCAL/'emabest.pt'); copy_atomic(LOCAL/'emabest.pt', out/'emabest.pt')\n"
                   "                if epoch in AVG_CFG['swa_epochs']:\n"
                   "                    swa = swa_add(swa, model.net)\n"
                   "            if use_ffhq:\n"
                   "                history[-1]['kd_ffhq'] = agg['kd_ffhq'] / agg['n']; history[-1]['feat_ffhq'] = agg['feat_ffhq'] / agg['n']\n", name)
        body = rep(body, "                            step=step, history=history, best=best, sig=sig), tmp)\n",
                   "                            step=step, history=history, best=best, sig=sig,\n"
                   "                            **(dict(ema=ema.export(), swa=swa, best_ema=best_ema) if avg else {})), tmp)\n", name)
        body = rep(body, "        torch.save(model.net.state_dict(), LOCAL/'final.pt'); copy_atomic(LOCAL/'final.pt', out/'final.pt')\n",
                   "        torch.save(model.net.state_dict(), LOCAL/'final.pt'); copy_atomic(LOCAL/'final.pt', out/'final.pt')\n"
                   "        if avg:\n"
                   "            assert swa['n'] == len(AVG_CFG['swa_epochs']), f\"SWA averaged {swa['n']} epochs\"\n"
                   "            torch.save(ema.export(), LOCAL/'ema.pt'); copy_atomic(LOCAL/'ema.pt', out/'ema.pt')\n"
                   "            torch.save(swa_bn(swa['state'], arm, seed), LOCAL/'swa.pt'); copy_atomic(LOCAL/'swa.pt', out/'swa.pt')\n", name)
        body = rep(body, "best_epoch=best['epoch'], best_val_ff_auc=best['auc'], final_val_ff_auc=float(hist.val_ff_auc.iloc[-1]))\n",
                   "best_epoch=best['epoch'], best_val_ff_auc=best['auc'], final_val_ff_auc=float(hist.val_ff_auc.iloc[-1]),\n"
                   "                   **(dict(best_ema_epoch=best_ema['epoch'], best_ema_val_ff_auc=best_ema['auc'], swa_n=swa['n'])\n"
                   "                      if avg else {}))\n", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'KD-logit': 23,", "T4_MIN = {'E0-W': 25, 'KD-W': 26, 'KD-FFHQ': 36, 'KD-logit': 23,", name)
    elif name == 'eval':
        body = rep(body, "    for which in (('best', 'final') if seed == 42 else ('best',)):",
                   "    for which in (('best', 'final') if seed == 42 else CKPT_LIST(arm, seed) if arm in ADD_ARMS else ('best',)):", name)
    elif name == 'preflight':
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1b. Addendum-1 predictions (read only): they hold the paper's E0 and KD columns compared with here.\n"
                   "if not DRY_RUN:\n"
                   "    for ds in TEST_SETS:\n"
                   "        f = ADD_WORK/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'\n"
                   "        need(f.is_file(), f'addendum-1 predictions missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   f"            need(all(f'{{a}}#s{{s}}@best' in head for a in ('E0', 'KD') for s in {SEEDS!r}), f'{{ds}}: addendum-1 file lacks E0/KD columns')\n"
                   "            need(not any(c.split('#')[0] in ADD_ARMS for c in head), f'{ds}: already holds addendum-8 columns')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((ADD_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'addendum-1 held-out predictions missing: {name}')\n"
                   "# 1c. Addendum 8: FFHQ pack and teacher outputs, SWA epochs\n"
                   "need(FFHQ is not None and FFHQ['n'] == FFHQ_CFG['n_zips'] * FFHQ_CFG['per_zip'], 'FFHQ pack missing or wrong size')\n"
                   "if FFHQ is not None:\n"
                   "    need(FFHQ_CFG['crop_clip'][0] <= FFHQ['crop'] <= FFHQ_CFG['crop_clip'][1], f\"FFHQ crop fraction {FFHQ['crop']}\")\n"
                   "    need(tuple(FFHQ['x'].shape[1:]) == (3, CFG['train_size'], CFG['train_size']), 'FFHQ pack shape')\n"
                   "need(len(AVG_CFG['swa_epochs']) >= 1 and max(AVG_CFG['swa_epochs']) == CFG['epochs'], 'SWA epochs')\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
        body = rep(body, "# 4. Disk and teacher cache.\n",
                   "# 3b. Addendum 8: the FFHQ term (one combined step) and the averaging path (EMA, SWA with BN recompute, Deploy).\n"
                   "try:\n"
                   "    cfg = dict(ARMS['KD-FFHQ'], **CFG['loss'])\n"
                   "    m = Student(123).to(DEVICE).to(memory_format=torch.channels_last)\n"
                   "    fi = ffhq_batch(np.random.default_rng([123, 1, 8]).permutation(FFHQ['n']), 0)\n"
                   "    x = gpu_view(jpeg_cpu(TRAIN['x'][_idx], np.random.default_rng(0)), True, torch.Generator(device=DEVICE).manual_seed(0))\n"
                   "    xf = gpu_view(jpeg_cpu(FFHQ['x'][fi], np.random.default_rng(1)), True, torch.Generator(device=DEVICE).manual_seed(1))\n"
                   "    with torch.autocast('cuda', dtype=AMP_DTYPE):\n"
                   "        s_all, p_all = m(torch.cat([x, xf]))\n"
                   "    l_f, kd_f, feat_f = ffhq_kd_loss(s_all[len(x):].float(), p_all[len(x):].float(), FFHQ['t_logit'][fi].to(DEVICE),\n"
                   "                                     FFHQ['t_feat'][fi].to(DEVICE), cfg)\n"
                   "    need(torch.isfinite(l_f).item() and float(kd_f) > 0 and float(feat_f) > 0, 'KD-FFHQ: transfer term inactive')\n"
                   "    l_f.backward()\n"
                   "    ema = EmaState(m.net, AVG_CFG['ema_decay']); ema.update(m.net, 1)\n"
                   "    swa = swa_add(swa_add(dict(n=0, state=None), m.net), m.net)\n"
                   "    sw = swa_bn(swa['state'], 'E0-W', 123)\n"
                   "    for st_ in (ema.export(), sw):\n"
                   "        torch.save(st_, LOCAL/'pf.pt')\n"
                   "        p = predict(Deploy(torch.load(LOCAL/'pf.pt', map_location='cpu', weights_only=True)).to(DEVICE).eval(), TRAIN['x'][_idx[:4]])\n"
                   "        need(np.isfinite(p).all() and p.shape == (4,), 'EMA/SWA Deploy round trip failed')\n"
                   "    print(f'  addendum 8: FFHQ term kd={float(kd_f):.3f} feat={float(feat_f):.3f}; EMA and SWA round trips OK')\n"
                   "    del m, ema, swa, sw; torch.cuda.empty_cache()\n"
                   "except Exception as e:\n"
                   "    need(False, f'addendum-8 components: {type(e).__name__}: {e}')\n"
                   "# 4. Disk and teacher cache.\n", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = EVAL_WORK/'eval'/FROZEN_CODE_SIG\n", "    src = ADD_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 columns\n", name)
    elif name == 'heldout_add':
        body = rep(body, "for seed, arm in RUNS:\n"
                         "    name = f'{model_name(arm, seed)}@best'\n"
                         "    ho_new[name] = Deploy(torch.load(run_dir(arm, seed)/'best.pt', map_location='cpu', weights_only=True),\n"
                         "                          ARMS[arm].get('model', MODEL_NAME)).to(DEVICE).to(memory_format=torch.channels_last).eval()\n"
                         "    MODEL_SIZE[name] = ARMS[arm].get('res', 224)\n",
                   "for seed, arm in RUNS:\n"
                   "    for which in (HO_CKPTS(arm) if arm in ADD_ARMS else ('best',)):     # addendum 8: also EMA and SWA\n"
                   "        name = f'{model_name(arm, seed)}@{which}'\n"
                   "        ho_new[name] = Deploy(torch.load(run_dir(arm, seed)/f'{which}.pt', map_location='cpu', weights_only=True),\n"
                   "                              ARMS[arm].get('model', MODEL_NAME)).to(DEVICE).to(memory_format=torch.channels_last).eval()\n"
                   "        MODEL_SIZE[name] = ARMS[arm].get('res', 224)\n", name)
        body = rep(body, "        base = pd.read_csv(EVAL_WORK/'heldout'/f'{name}.csv.gz')\n",
                   "        base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM8_STATS, encoding='utf-8')", name)
        body = rep(body, "addendum_stats_sha=hashlib.sha256(ADDENDUM_STATS.encode()).hexdigest()",
                   "addendum8_stats_sha=hashlib.sha256(ADDENDUM8_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum'", "RES_ADD = WORK/'results_addendum8'", name)
        body = rep(body, "                                            cost=COST, training_order=",
                   "                                            ffhq=None if FFHQ is None else dict(\n"
                   "                                                crop_fraction=FFHQ['crop'], ff_interocular_median=FFHQ['r_ff'], pack_sig=FFHQ['sig'],\n"
                   "                                                n=FFHQ['n'], teacher_mean_p_fake=FFHQ['p_fake']),\n"
                   "                                            avg_cfg=AVG_CFG, ffhq_cfg=FFHQ_CFG, training_order=", name)
        body = rep(body, "print('ADDENDUM COMPLETE ->', RES_ADD)", "print('ADDENDUM 8 COMPLETE ->', RES_ADD)", name)
    return body


def build(mode, filename, title):
    intro = ('This notebook runs the **exploratory** addendum 8 (`input/ideas/lightweight-negative-analysis-addendum-8.md`, '
             'committed before any run): the registered baseline and distillation recipes with EMA and SWA weights kept beside '
             'training (E0-W, KD-W), and distillation with an unlabelled FFHQ transfer set (KD-FFHQ), on seeds 123, 456, 789 '
             'and 2026. It reads `work/BAKD_eval`, `work/BAKD_addendum` and `FFHQ_20k` read-only and writes only to its own '
             'folder; no registered verdict can change. Use a T4 GPU and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a8-00-title'
    order = []
    for kind, name, body in ba.cells_from(ba.src):
        if name not in ba.KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in ba.add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'teacher'):
            order += [('md', 'ffhq', FFHQ_MD), ('code', 'ffhq', FFHQ_CODE)]
        if (kind, name) == ('code', 'run'):
            order += [x for x in ba.add if x[1] == 'seed_eval']
    order += [x for x in ba.add if x[1] not in ('seed_eval', 'preflight', 'cost')]
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER',
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM8_STATS = {stats8!r}\n')
        if kind == 'code':
            if name != 'ffhq':
                body = patch8(name, ba.patch(name, body))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a8-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code'
                                     and c.id.split('-', 3)[-1] in ('core', 'data', 'ffhq', 'student'))
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum8.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    s1 = build('addendum8_dryrun', 'MobileNetV4_addendum8_dryrun.ipynb',
               'DRY RUN of addendum 8 (tiny data, 2 seeds, 2 epochs, 256 FFHQ images) — numbers are NOT results')
    s2 = build('addendum8', 'MobileNetV4_addendum8.ipynb',
               'Addendum 8 — weight averaging (EMA, SWA) and an unlabelled FFHQ transfer set (exploratory)')
    assert s1 == s2
