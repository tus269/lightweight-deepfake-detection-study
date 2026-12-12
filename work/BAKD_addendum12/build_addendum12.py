"""Build the addendum-12 notebooks: a deterministic session with the registered E0/KD pair, a determinism replicate,
logit-only KD from GenD and from a teacher assistant (the addendum-1 EfficientNet-B0 student), and consistent-view KD.
  MobileNetV4_addendum12_dryrun.ipynb — tiny data, 2 seeds, 2 epochs, folder work/BAKD_addendum12_dryrun
  MobileNetV4_addendum12.ipynb        — the runs, folder work/BAKD_addendum12
Reuses the addendum-1 builder (../BAKD_addendum/build_addendum.py): the same patches of the frozen paper-run source,
then the addendum-12 patches below (every patch asserted). Reads work/BAKD_eval and work/BAKD_addendum read only.
Plan: input/ideas/lightweight-negative-analysis-addendum-12.md
"""
import ast, hashlib, importlib.util
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('build_addendum', here.parent/'BAKD_addendum/build_addendum.py')
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
rep = ba.rep
stats12 = (here/'addendum12_stats.py').read_text(encoding='utf-8')
NEW_ARMS = ['E0-D', 'KD-D', 'E0-DR', 'KDL-G-D', 'KDL-TA-D', 'KD-CV-D']
SEEDS = (123, 456, 789, 2026)
S6_HELDOUT = 'work/BAKD_addendum7/heldout'      # session S6 (addendum 7) held-out predictions, read only, optional

A12_MD = ('### 6b. Teacher assistant and online teacher (addendum 12)\n'
          'Teacher assistant: the EfficientNet-B0 student distilled from GenD in addendum 1 (arm EffB0-KD, same seed), read '
          'only from `work/BAKD_addendum/runs`; its logit is computed once on the un-augmented training and validation frames '
          '(evaluation view, 256 → 224 px) and cached. Online teacher (consistent-view KD): GenD scores the student\'s own '
          'augmented view at every step. The cell writes the diagnostics of both teachers.')

A12_CODE = r'''# ---- addendum 12: teacher-assistant caches and the online GenD teacher ----
def t_key_for(cfg, seed):
    """Cached teacher logit of an arm; the teacher assistant is seed-matched."""
    k = cfg.get('t_key', 't_logit')
    return f'{k}_s{seed}' if k == 't_logit_ta' else k

def ta_checkpoint(seed):
    c = sorted(p for p in (ADD_WORK/'runs').glob(f'EffB0-KD_s{seed}_*')
               if (p/'completed.json').is_file() and (p/'best.pt').is_file())
    if len(c) != 1:
        raise IOError(f'teacher assistant, seed {seed}: expected one completed EffB0-KD run in {ADD_WORK/"runs"}, found {len(c)}')
    info = json.loads((c[0]/'completed.json').read_text(encoding='utf-8'))
    if info.get('arm') != 'EffB0-KD' or int(info.get('seed', -1)) != seed:
        raise IOError(f'{c[0].name}: completed.json says arm {info.get("arm")}, seed {info.get("seed")}')
    return c[0]/'best.pt'

@torch.inference_mode()
def logits_of(model, x_u8, size=224):
    model.eval(); out = []
    for i in range(0, len(x_u8), CFG['eval_batch']):
        with torch.autocast('cuda', dtype=AMP_DTYPE):
            z = model(gpu_view(np.ascontiguousarray(x_u8[i:i + CFG['eval_batch']]), False, size=size))
        out.append(z.float().view(-1).cpu())
    z = torch.cat(out)
    if not torch.isfinite(z).all():
        raise FloatingPointError('teacher-assistant logit not finite')
    return z

TA_SEEDS = sorted({s for s, a in RUNS if ARMS[a].get('t_key') == 't_logit_ta'})
TA_INFO = {}
for seed in TA_SEEDS:
    ck = ta_checkpoint(seed); sha = file_hash(ck)
    cache = WORK/'teacher_cache'/f'ta_s{seed}_{digest([sha, DATA_SIG, "ta-v1"])[:16]}.pt'
    if cache.is_file():
        out = torch.load(cache, weights_only=True); print('READ teacher-assistant cache', cache.name)
    else:
        m = Deploy(torch.load(ck, map_location='cpu', weights_only=True), 'efficientnet_b0').to(DEVICE).to(memory_format=torch.channels_last)
        out = {n: logits_of(m, s['x']) for n, s in (('train', TRAIN), ('val', VAL))}
        del m; torch.cuda.empty_cache()
        tmp = LOCAL/'ta_cache.pt'; torch.save(out, tmp); copy_atomic(tmp, cache)
    if len(out['train']) != len(TRAIN['y']) or len(out['val']) != len(VAL['y']):
        raise ValueError(f'teacher-assistant cache {cache.name}: wrong length')
    TRAIN[f't_logit_ta_s{seed}'], VAL[f't_logit_ta_s{seed}'] = out['train'], out['val']
    TA_INFO[seed] = dict(checkpoint=str(ck.relative_to(ROOT)), sha256=sha, cache=cache.name)

def _teacher_diag(key, split_keys=(('train', TRAIN), ('val', VAL))):
    vf = VAL['kind'] != KIND_SBI
    d = dict(val_auc=float(auc(VAL['y'][vf], VAL[key].numpy()[vf])))
    for n, s in split_keys:
        z, y = s[key].numpy(), s['y']
        d[f'{n}_logit_quantiles_real'] = np.quantile(z[y == 0], [0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()
        d[f'{n}_logit_quantiles_fake'] = np.quantile(z[y == 1], [0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()
        g = kd_gate(s[key], torch.from_numpy(s['y']), torch.from_numpy(s['kind']), 'c', CFG['loss']['tau'], 1.0)
        d[f'{n}_gate_c_coverage'] = float(g.float().mean())
    return d

TA_DIAG = dict(gend=_teacher_diag('t_logit'), **{f'ta_s{s}': _teacher_diag(f't_logit_ta_s{s}') for s in TA_SEEDS},
               ta=TA_INFO)

ONLINE = None
if any(ARMS[a].get('online') for _, a in RUNS):
    if SCORE is None:
        SCORE = load_teacher()                       # GenD, pinned weights (the cached outputs did not need it)

    def ONLINE(x_norm):
        """GenD on the student's own view: ImageNet-normalised N,3,s,s -> (logit difference, normalised feature)."""
        with torch.no_grad():
            x = (x_norm.float() * STD + MEAN).clamp_(0, 1)
            if x.shape[-1] != 224:
                x = F.interpolate(x, size=(224, 224), mode='bicubic', antialias=True, align_corners=False).clamp_(0, 1)
            with torch.autocast('cuda', dtype=torch.float16):
                feat = F.normalize(SCORE.vision(pixel_values=(x - CLIP_MEAN) / CLIP_STD).pooler_output.float(), dim=1)
            z = SCORE.head(feat)
        return (z[:, 1] - z[:, 0]).float(), feat

    # online logit on un-augmented validation frames against the cached logit (same frames)
    _pick = np.sort(np.random.default_rng(0).choice(len(VAL['y']), min(256, len(VAL['y'])), replace=False))
    _z = torch.cat([ONLINE(gpu_view(VAL['x'][_pick[i:i + 64]], False, size=224))[0].cpu()
                    for i in range(0, len(_pick), 64)]).numpy()
    TA_DIAG['online_vs_cache_corr_val'] = float(np.corrcoef(_z, VAL['t_logit'].numpy()[_pick])[0, 1])
    # gate coverage of the online teacher on augmented training views against the cached teacher on the same frames
    _ti = np.sort(np.random.default_rng(1).choice(len(TRAIN['y']), min(1024, len(TRAIN['y'])), replace=False))
    _gen, _rng = torch.Generator(device=DEVICE).manual_seed(1), np.random.default_rng(1)
    _zo = torch.cat([ONLINE(gpu_view(jpeg_cpu(TRAIN['x'][_ti[i:i + 64]], _rng), True, _gen, 224))[0].cpu()
                     for i in range(0, len(_ti), 64)])
    _y, _k = torch.from_numpy(TRAIN['y'][_ti]), torch.from_numpy(TRAIN['kind'][_ti])
    TA_DIAG['gate_c_coverage_train_sample'] = dict(
        online_augmented=float(kd_gate(_zo, _y, _k, 'c', CFG['loss']['tau'], 1.0).float().mean()),
        cached_clean=float(kd_gate(TRAIN['t_logit'][_ti], _y, _k, 'c', CFG['loss']['tau'], 1.0).float().mean()),
        online_p_fake_real_mean=float(torch.sigmoid(_zo[_y == 0]).mean()) if (_y == 0).any() else None,
        frames=int(len(_ti)))
atomic_json(WORK/'teacher_ta_diag.json', TA_DIAG)
print(json.dumps(TA_DIAG, indent=1, default=str)[:3000])
'''


def patch12(name, body):
    if name == 'setup':
        body = rep(body, "import os\n", "import os\nos.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'   # addendum 12: deterministic cuBLAS\n", name)
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')",
                   "WORK = ROOT / ('work/BAKD_addendum12_dryrun' if DRY_RUN else 'work/BAKD_addendum12')", name)
        body = rep(body, "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n",
                   "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n"
                   "ADD_WORK = ROOT / 'work/BAKD_addendum'       # addendum 1 (paper + addendum-1 columns, EffB0-KD runs): read only\n"
                   f"S6_HELDOUT = ROOT / {S6_HELDOUT!r}   # session S6 held-out predictions (addendum 7): read only, optional\n", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')",
                   "LOCAL = Path('/content/bakd_addendum12_dryrun' if DRY_RUN else '/content/bakd_addendum12')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum_dryrun'", "DRY_RUN = MODE == 'addendum12_dryrun'", name)
        body = rep(body, "torch.backends.cudnn.benchmark = True\n",
                   "# Addendum 12: deterministic kernels, precision unchanged (fp16 autocast as in every paper run).\n"
                   "torch.backends.cudnn.benchmark = False\n"
                   "torch.backends.cudnn.deterministic = True\n"
                   "torch.use_deterministic_algorithms(True, warn_only=True)\n"
                   "import warnings\n"
                   "DET_WARNINGS = []                     # every 'nondeterministic' warning raised in this session\n"
                   "_show_warning = warnings.showwarning\n"
                   "def _record_warning(message, category, filename, lineno, file=None, line=None):\n"
                   "    if 'determinis' in str(message).lower() and str(message)[:300] not in DET_WARNINGS:\n"
                   "        DET_WARNINGS.append(str(message)[:300])\n"
                   "    _show_warning(message, category, filename, lineno, file, line)\n"
                   "warnings.showwarning = _record_warning\n", name)
        body = rep(body, "ADD_ARMS = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']\n"
                         "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n"
                         "RUN_PLAN[2026] += ['SBI', 'DEG', 'RES320']          # fourth seed for the 3-seed arms\n",
                   "# Addendum 12 (exploratory, pre-specified 2026-12-12): deterministic session; teacher assistant; consistent view.\n"
                   f"ADD_ARMS = {NEW_ARMS!r}\n"
                   f"RUN_PLAN = {{s: [a for a in ADD_ARMS if a != 'E0-DR' or s == 123] for s in {SEEDS!r}}}\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS, 'SBI'], 456: ['E0', 'KD', *ADD_ARMS, 'SBI']}\n",
                   "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD', *[a for a in ADD_ARMS if a != 'E0-DR']]}\n", name)
        body = rep(body, "PRIORITY = ['E0', 'KD',",
                   "BLOCK = {'E0': 0, 'KD': 0, 'E0-D': 1, 'KD-D': 1, 'E0-DR': 1, 'KDL-G-D': 2, 'KDL-TA-D': 2, 'KD-CV-D': 3}\n"
                   "PRIORITY = [*ADD_ARMS, 'E0', 'KD',", name)
        body = rep(body, "# Addendum revision 1: train the most informative arms first (all seeds of an arm before the next arm).\n",
                   "# Addendum 12: blocks in order (E0-D/KD-D/E0-DR, then KDL-G-D/KDL-TA-D, then KD-CV-D), seed by seed inside a block,\n"
                   "# so that a session cut short leaves complete blocks.\n", name)
        body = rep(body, "RUNS = sorted(RUNS, key=lambda r: (PRIORITY.index(r[1]), r[0]))\n",
                   "RUNS = sorted(RUNS, key=lambda r: (BLOCK[r[1]], r[0], PRIORITY.index(r[1])))\n", name)
        body = rep(body, "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n",
                   "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n"
                   "# Addendum 12. E0-D/KD-D: the registered E0 and KD recipes in a deterministic session; E0-DR repeats E0-D (seed 123)\n"
                   "# as a determinism check; KDL-G-D: logit-only KD from GenD; KDL-TA-D: the same loss, teacher assistant logit\n"
                   "# ('t_key'); KD-CV-D: registered KD with GenD scoring the student's own augmented view ('online').\n"
                   "ARMS['E0-D'] = dict(sbi=False, kd=False, gate='none')\n"
                   "ARMS['E0-DR'] = dict(sbi=False, kd=False, gate='none')\n"
                   "ARMS['KD-D'] = dict(sbi=False, kd=True, gate='c')\n"
                   "ARMS['KDL-G-D'] = dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0))\n"
                   "ARMS['KDL-TA-D'] = dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0), t_key='t_logit_ta')\n"
                   "ARMS['KD-CV-D'] = dict(sbi=False, kd=True, gate='c', online=True)\n", name)
    elif name == 'student':
        body = rep(body, "_ARCH_STATE = {}\n",
                   "class MeanPool(nn.Module):\n"
                   "    \"\"\"Global average pooling as a mean: the values of AdaptiveAvgPool2d(1), with a deterministic CUDA backward.\"\"\"\n"
                   "    def forward(self, x):\n"
                   "        return x.mean((2, 3), keepdim=True)\n\n"
                   "def det_pool(net):\n"
                   "    \"\"\"Addendum 12: replace every AdaptiveAvgPool2d(1) by MeanPool (no parameter, state_dict unchanged).\"\"\"\n"
                   "    for _, m in list(net.named_modules()):\n"
                   "        for cn, c in list(m.named_children()):\n"
                   "            if isinstance(c, nn.AdaptiveAvgPool2d) and c.output_size in (1, (1, 1)):\n"
                   "                setattr(m, cn, MeanPool())\n"
                   "    return net\n\n"
                   "_ARCH_STATE = {}\n", name)
        body = rep(body, "        self.net = timm.create_model(arch, pretrained=False, num_classes=1)\n        sd = arch_state(arch)",
                   "        self.net = det_pool(timm.create_model(arch, pretrained=False, num_classes=1))\n        sd = arch_state(arch)", name)
        body = rep(body, "                tl = TRAIN['t_logit'][idx].to(DEVICE); tf = TRAIN['t_feat'][idx].to(DEVICE)\n",
                   "                if cfg.get('online'):                        # addendum 12: GenD on the student's own view\n"
                   "                    tl, tf = ONLINE(x)\n"
                   "                else:\n"
                   "                    tl = TRAIN[t_key_for(cfg, seed)][idx].to(DEVICE); tf = TRAIN['t_feat'][idx].to(DEVICE)\n", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum'", "EXPERIMENT = 'BAKD-addendum12'", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'KD-logit': 23,",
                   "T4_MIN = {'E0-D': 26, 'KD-D': 28, 'E0-DR': 26, 'KDL-G-D': 28, 'KDL-TA-D': 28, 'KD-CV-D': 55, 'KD-logit': 23,", name)
    elif name == 'eval':
        body = rep(body, "    for which in (('best', 'final') if seed == 42 else ('best',)):",
                   "    for which in (('best', 'final') if seed == 42 or arm in ADD_ARMS else ('best',)):", name)
    elif name == 'preflight':
        body = rep(body, "        tl, tf = TRAIN['t_logit'][_idx].to(DEVICE), TRAIN['t_feat'][_idx].to(DEVICE)\n",
                   "        if cfg.get('online'):\n"
                   "            tl, tf = ONLINE(x)\n"
                   "        else:\n"
                   "            tl, tf = TRAIN[t_key_for(cfg, 123)][_idx].to(DEVICE), TRAIN['t_feat'][_idx].to(DEVICE)\n", name)
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1a. Hardware: bitwise determinism holds on one GPU model only; full runs use a Tesla T4.\n"
                   "need(DRY_RUN or 'T4' in ENV['gpu'], f\"GPU is {ENV['gpu']}: addendum 12 runs on a Tesla T4 only (Runtime > Change runtime type)\")\n"
                   "if not DRY_RUN:\n"
                   "    _gpus = {json.loads(l)['gpu'] for s, a in RUNS if (run_dir(a, s)/'sessions.jsonl').is_file()\n"
                   "             for l in (run_dir(a, s)/'sessions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()}\n"
                   "    need(_gpus <= {ENV['gpu']}, f'earlier sessions ran on {_gpus}, this one on {ENV[\"gpu\"]}')\n"
                   "# 1b. Addendum-1 predictions (read only): paper E0/KD columns and the EffB0-KD teacher-assistant columns.\n"
                   "if not DRY_RUN:\n"
                   "    for ds in TEST_SETS:\n"
                   "        f = ADD_WORK/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'\n"
                   "        need(f.is_file(), f'addendum-1 predictions missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   "            need(all(f'{a}#s{s}@best' in head for a in ('E0', 'KD', 'EffB0-KD') for s in (123, 456, 789, 2026)),\n"
                   "                 f'{ds}: addendum-1 file lacks E0/KD/EffB0-KD columns')\n"
                   "            need(not any(c.split('#')[0] in ADD_ARMS for c in head), f'{ds}: already holds addendum-12 columns')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((ADD_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'addendum-1 held-out predictions missing: {name}')\n"
                   "# 1c. The arms differ only as pre-specified; the teacher assistant and the online teacher are sane.\n"
                   "for _a in ('E0-D', 'E0-DR'):\n"
                   "    need(ARMS.get(_a, ARMS_BASE['E0']) == ARMS_BASE['E0'], f'{_a} is not the E0 recipe')\n"
                   "need(ARMS.get('KD-D', ARMS_BASE['KD']) == ARMS_BASE['KD'], 'KD-D is not the registered KD recipe')\n"
                   "if 'KDL-G-D' in ARMS:\n"
                   "    need(ARMS['KDL-G-D'] == dict(ARMS_BASE['KD'], loss=dict(beta=0.0)), 'KDL-G-D is not logit-only KD')\n"
                   "if 'KDL-TA-D' in ARMS:\n"
                   "    need({k: v for k, v in ARMS['KDL-TA-D'].items() if k != 't_key'} == dict(ARMS_BASE['KD'], loss=dict(beta=0.0))\n"
                   "         and ARMS['KDL-TA-D']['t_key'] == 't_logit_ta', 'KDL-TA-D differs from KDL-G-D in more than the teacher')\n"
                   "    for _s in TA_SEEDS:\n"
                   "        _k = f't_logit_ta_s{_s}'\n"
                   "        need(len(TRAIN[_k]) == len(TRAIN['y']) and bool(torch.isfinite(TRAIN[_k]).all()), f'{_k}: wrong length or non-finite')\n"
                   "        need(DRY_RUN or TA_DIAG[f'ta_s{_s}']['val_auc'] > 0.9, f\"teacher assistant s{_s}: FF++ val AUROC {TA_DIAG[f'ta_s{_s}']['val_auc']:.3f} <= 0.9\")\n"
                   "if 'KD-CV-D' in ARMS:\n"
                   "    need({k: v for k, v in ARMS['KD-CV-D'].items() if k != 'online'} == ARMS_BASE['KD'] and ARMS['KD-CV-D']['online'] is True,\n"
                   "         'KD-CV-D differs from KD-D in more than the online teacher')\n"
                   "    need(TA_DIAG.get('online_vs_cache_corr_val', 0) > 0.99, f\"online GenD disagrees with its cache: r = {TA_DIAG.get('online_vs_cache_corr_val')}\")\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
        body = rep(body, "# 4. Disk and teacher cache.",
                   "# 3b. Determinism: three optimisation steps (the exact train_arm step: fused AdamW, GradScaler, clipping) run twice\n"
                   "#     from the same seed must give bitwise-identical weights, for every arm.\n"
                   "def _mini_train(arm, steps=3):\n"
                   "    cfg = dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})\n"
                   "    random.seed(123); np.random.seed(123); torch.manual_seed(123)\n"
                   "    m = Student(123, ARMS[arm].get('model', MODEL_NAME)).to(DEVICE).to(memory_format=torch.channels_last)\n"
                   "    opt = torch.optim.AdamW(m.parameters(), lr=CFG['lr'], fused=True)\n"
                   "    scaler = torch.amp.GradScaler('cuda', enabled=AMP_DTYPE == torch.float16)\n"
                   "    gen, rng = torch.Generator(device=DEVICE).manual_seed(123), np.random.default_rng(123)\n"
                   "    y = torch.from_numpy(TRAIN['y'][_idx]).to(DEVICE); kind = torch.from_numpy(TRAIN['kind'][_idx]).to(DEVICE)\n"
                   "    for _ in range(steps):\n"
                   "        x = gpu_view(jpeg_cpu(TRAIN['x'][_idx], rng), True, gen, cfg.get('res', 224))\n"
                   "        if cfg.get('online'):\n"
                   "            tl, tf = ONLINE(x)\n"
                   "        else:\n"
                   "            tl, tf = TRAIN[t_key_for(cfg, 123)][_idx].to(DEVICE), TRAIN['t_feat'][_idx].to(DEVICE)\n"
                   "        with torch.autocast('cuda', dtype=AMP_DTYPE):\n"
                   "            s_logit, s_proj = m(x)\n"
                   "        loss, _ = bakd_loss(s_logit.float(), s_proj.float(), y, tl, tf, kind, cfg)\n"
                   "        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)\n"
                   "        nn.utils.clip_grad_norm_(m.parameters(), CFG['grad_clip']); scaler.step(opt); scaler.update()\n"
                   "    sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}\n"
                   "    del m, opt; torch.cuda.empty_cache()\n"
                   "    return sd\n"
                   "DET_CHECK = {}\n"
                   "for arm in ARMS:\n"
                   "    try:\n"
                   "        _a, _b = _mini_train(arm), _mini_train(arm)\n"
                   "        _diff = [k for k in _a if not torch.equal(_a[k], _b[k])]\n"
                   "        DET_CHECK[arm] = dict(identical=not _diff, differing_tensors=_diff[:5])\n"
                   "        need(not _diff, f'{arm}: three training steps are not bitwise reproducible ({_diff[:3]})')\n"
                   "    except Exception as e:\n"
                   "        need(False, f'{arm} determinism check: {type(e).__name__}: {e}')\n"
                   "print('determinism (3 steps twice):', {a: d['identical'] for a, d in DET_CHECK.items()}, '| warnings:', DET_WARNINGS[:3])\n"
                   "# 4. Disk and teacher cache.", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = EVAL_WORK/'eval'/FROZEN_CODE_SIG\n", "    src = ADD_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 columns\n", name)
    elif name == 'heldout_add':
        body = rep(body, "        base = pd.read_csv(EVAL_WORK/'heldout'/f'{name}.csv.gz')\n",
                   "        base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM12_STATS, encoding='utf-8')", name)
        body = rep(body, "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD)]",
                   "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD),\n"
                   "                    *(['--extra-heldout-dir', str(S6_HELDOUT)] if not DRY_RUN and S6_HELDOUT.is_dir() else [])]", name)
        body = rep(body, "addendum_stats_sha=hashlib.sha256(ADDENDUM_STATS.encode()).hexdigest()",
                   "addendum12_stats_sha=hashlib.sha256(ADDENDUM12_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum'", "RES_ADD = WORK/'results_addendum12'", name)
        body = rep(body, "import subprocess\n",
                   "import subprocess\n"
                   "# determinism evidence: checkpoint hashes of E0-D and its repeat E0-DR (seed 123), GPU of every run, warnings\n"
                   "DETERMINISM = dict(preflight_3_steps=DET_CHECK, warnings=DET_WARNINGS,\n"
                   "                   gpus={model_name(a, s): sorted({json.loads(l)['gpu'] for l in (run_dir(a, s)/'sessions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()})\n"
                   "                         for s, a in RUNS})\n"
                   "if (123, 'E0-DR') in RUNS:\n"
                   "    DETERMINISM['replicate_s123'] = {w: dict(E0_D=file_hash(run_dir('E0-D', 123)/f'{w}.pt'), E0_DR=file_hash(run_dir('E0-DR', 123)/f'{w}.pt'))\n"
                   "                                     for w in ('best', 'final')}\n"
                   "    for w, d in DETERMINISM['replicate_s123'].items():\n"
                   "        d['identical'] = d['E0_D'] == d['E0_DR']\n"
                   "    print('replicate E0-DR vs E0-D (seed 123), identical checkpoints:', {w: d['identical'] for w, d in DETERMINISM['replicate_s123'].items()})\n", name)
        body = rep(body, "cost=COST,", "cost=COST, determinism=DETERMINISM, teacher_assistant=TA_INFO,\n"
                   "                                            teacher_diag=json.loads((WORK/'teacher_ta_diag.json').read_text(encoding='utf-8')),", name)
        body = rep(body, "print('ADDENDUM COMPLETE ->', RES_ADD)", "print('ADDENDUM 12 COMPLETE ->', RES_ADD)", name)
    return body


def build(mode, filename, title):
    intro = ('This notebook runs the **exploratory** addendum 12 (`input/ideas/lightweight-negative-analysis-addendum-12.md`, '
             'committed before any run): a deterministic session (deterministic cuDNN/cuBLAS kernels, fp16 as in the paper) '
             'with the registered E0 and KD recipes, a full repeat of E0 on seed 123, logit-only KD from GenD and from a teacher '
             'assistant, and KD with GenD scoring the student\'s own augmented view; seeds 123, 456, 789 and 2026. It reads '
             '`work/BAKD_eval` and `work/BAKD_addendum` read-only and writes only to its own folder; no registered verdict can '
             'change. Use a **T4 GPU** and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a12-00-title'
    order = []
    for kind, name, body in ba.cells_from(ba.src):
        if name not in ba.KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in ba.add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'student'):
            order += [('md', 'a12_teachers', A12_MD), ('code', 'a12_teachers', A12_CODE)]
        if (kind, name) == ('code', 'run'):
            order += [x for x in ba.add if x[1] == 'seed_eval']
    order += [x for x in ba.add if x[1] not in ('seed_eval', 'preflight')]
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER',
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM12_STATS = {stats12!r}\n')
        if name == 'cost':                               # addendum 12 measures no cost
            body = ('### 10b. Inference cost\nNot measured in addendum 12 (the student network is unchanged).'
                    if kind == 'md' else 'COST = {}   # addendum 12: no cost measurement (unchanged student network)')
        elif kind == 'code' and name != 'a12_teachers':
            body = patch12(name, ba.patch(name, body))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a12-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code'
                                     and c.id.split('-', 3)[-1] in ('core', 'data', 'student', 'a12_teachers'))
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum12.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    s1 = build('addendum12_dryrun', 'MobileNetV4_addendum12_dryrun.ipynb',
               'DRY RUN of addendum 12 (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    s2 = build('addendum12', 'MobileNetV4_addendum12.ipynb',
               'Addendum 12 — deterministic reruns, a teacher assistant and consistent-view distillation (exploratory)')
    assert s1 == s2
