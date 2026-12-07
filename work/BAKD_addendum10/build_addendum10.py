"""Build the addendum-10 notebooks: logit-only distillation from a second teacher (Forensics Adapter) against GenD, with
the baseline retrained in the same session.
  MobileNetV4_addendum10_dryrun.ipynb — tiny data, 2 seeds, 2 epochs, folder work/BAKD_addendum10_dryrun
  MobileNetV4_addendum10.ipynb        — the runs, folder work/BAKD_addendum10
Reuses the addendum-1 builder (../BAKD_addendum/build_addendum.py): the same patches of the frozen paper-run source,
then the addendum-10 patches below (every patch asserted). Reads work/BAKD_eval and work/BAKD_addendum read only.
Plan: input/ideas/lightweight-negative-analysis-addendum-10.md
"""
import ast, hashlib, importlib.util
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('build_addendum', here.parent/'BAKD_addendum/build_addendum.py')
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
rep = ba.rep
stats10 = (here/'addendum10_stats.py').read_text(encoding='utf-8')
NEW_ARMS = ['E0-S', 'KDL-G', 'KDL-FA']
FA = dict(path='ckpt_best.pth', drive_id='1UlaAUTtsX87ofIibf38TtfAKIsnA7WVm', bytes=962621690,
          sha256='3d87f9bfabb2a4ab3ad5fa0c2bf43bd0b41377b7546fdad0a9b61a1d4adfbddb',
          repo='https://github.com/OUC-VAS/ForensicsAdapter.git', commit='a4cc94fa4255d2baa85cb26989fb884b098010e3')

FA_MD = ('### 5b. Second teacher: Forensics Adapter (addendum 10)\n'
         'The official checkpoint on Drive (`newResearch/ckpt_best.pth`, size and SHA-256 checked) and the official model '
         'code cloned at a pinned commit (approved exception, 2026-12-07). The CLIP part is built from the checkpoint itself, '
         'so nothing else is downloaded, and the whole model is loaded strictly. Input: the stored 256 px frames with CLIP '
         'normalisation; the model resizes to 224 px for CLIP internally. Teacher logit $z_t = \\text{cls}_1 - \\text{cls}_0$, '
         'computed once in fp16 on the un-augmented training and validation frames and cached on Drive. The cell also writes '
         'the diagnostics of both teachers (validation AUROC, logit quantiles, gate coverage, fp16 against fp32).')

FA_CODE = r'''# ---- addendum 10: Forensics Adapter teacher (official checkpoint, official code at a pinned commit) ----
import subprocess
FA_DIR = Path('/content/ForensicsAdapter')
FA_BATCH = 32
FA_SCORE = None

def fa_code():
    if not (FA_DIR/'.git').is_dir():
        subprocess.run(['git', 'clone', '-q', FA['repo'], str(FA_DIR)], check=True)
    subprocess.run(['git', '-C', str(FA_DIR), 'checkout', '-q', FA['commit']], check=True)
    head = subprocess.run(['git', '-C', str(FA_DIR), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    if head != FA['commit']:
        raise IOError(f'Forensics Adapter code at {head}, expected {FA["commit"]}')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ftfy', 'regex'], check=True)
    if str(FA_DIR) not in sys.path:
        sys.path.insert(0, str(FA_DIR))

def load_fa():
    """The official model, every tensor from the Drive checkpoint. Returns score(x_u8) and score.unit(x in [0, 1])."""
    path = ROOT/FA['path']
    if not path.is_file() or path.stat().st_size != FA['bytes'] or file_hash(path) != FA['sha256']:
        raise IOError(f'Forensics Adapter checkpoint missing or SHA256 mismatch: {path}')
    fa_code()
    import yaml
    import model.clip.clip as fa_clip, model.ds as fa_ds
    from model.clip.model import build_model
    sd = torch.load(path, map_location='cpu', weights_only=False)
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    clip_sd = {k[len('clip_model.'):]: v for k, v in sd.items() if k.startswith('clip_model.')}
    def _load(name, device='cpu', jit=False, download_root=None):      # build CLIP from the checkpoint, no download
        return build_model({k: v.clone() for k, v in clip_sd.items()}).float().eval(), None
    fa_clip.load = _load; fa_ds.load = _load
    cfg = yaml.safe_load(open(FA_DIR/'config/test.yaml'))
    net = fa_ds.DS(clip_name=cfg['clip_model_name'], adapter_vit_name=cfg['vit_name'], num_quires=cfg['num_quires'],
                   fusion_map=cfg['fusion_map'], mlp_dim=cfg['mlp_dim'], mlp_out_dim=cfg['mlp_out_dim'],
                   head_num=cfg['head_num'], device=DEVICE)
    res = net.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise ValueError(f'Forensics Adapter keys: missing {res.missing_keys[:5]}, unexpected {res.unexpected_keys[:5]}')
    del sd, clip_sd
    net.to(DEVICE).eval().requires_grad_(False)
    R = int(cfg['resolution'])
    mean = torch.tensor(cfg['mean'], device=DEVICE).view(1, 3, 1, 1); std = torch.tensor(cfg['std'], device=DEVICE).view(1, 3, 1, 1)

    @torch.inference_mode()
    def unit(x, amp=True):                             # float N,3,H,W in [0, 1] on the GPU -> logit difference
        if x.shape[-1] != R:
            x = F.interpolate(x, size=(R, R), mode='bilinear', antialias=True, align_corners=False).clamp_(0, 1)
        zs = []
        for i in range(0, len(x), FA_BATCH):
            xb = ((x[i:i + FA_BATCH].float() - mean) / std)
            n = len(xb)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                out = net({'image': xb, 'label': torch.zeros(n, dtype=torch.long, device=DEVICE), 'xray': None,
                           'if_boundary': torch.ones(n, (R // 16) ** 2, device=DEVICE)}, inference=True)
            net.prob.clear(); net.label.clear()
            z = out['cls'].float().view(-1, 2)
            zs.append(z[:, 1] - z[:, 0])
        return torch.cat(zs)

    def score(x_u8, amp=True):                        # uint8 N,3,H,W (CPU) -> logit difference (CPU)
        x = torch.as_tensor(np.ascontiguousarray(x_u8)).to(DEVICE, non_blocking=True).float().div_(255)
        return unit(x, amp).cpu()
    score.unit, score.net, score.R = unit, net, R
    return score

FA_TAG = digest([FA, DATA_SIG, 'fa-v1'])[:16]
fa_cache = WORK/'teacher_cache'/f'fa_{FA_TAG}.pt'
fa_diag_path = WORK/'teacher_fa_diag.json'
t0 = time.time()
if fa_cache.is_file():
    FA_OUT = torch.load(fa_cache, weights_only=True); print('READ Forensics Adapter cache', fa_cache.name)
else:
    FA_SCORE = load_fa()
    FA_OUT = {}
    for n, s in (('train', TRAIN), ('val', VAL)):
        zs = [FA_SCORE(s['x'][i:i + CFG['teacher_batch']]) for i in tqdm(range(0, len(s['x']), CFG['teacher_batch']),
                                                                          desc=f'Forensics Adapter {n}', mininterval=10)]
        FA_OUT[n] = torch.cat(zs)
        if not torch.isfinite(FA_OUT[n]).all() or len(FA_OUT[n]) != len(s['y']):
            raise FloatingPointError(f'Forensics Adapter {n}: non-finite or wrong length')
    # fp16 (used) against fp32 on a fixed sample of validation frames
    _pick = np.sort(np.random.default_rng(0).choice(len(VAL['y']), min(64, len(VAL['y'])), replace=False))
    _z16, _z32 = FA_SCORE(VAL['x'][_pick]).numpy(), FA_SCORE(VAL['x'][_pick], amp=False).numpy()
    FA_FP = dict(fp16_vs_fp32_corr=float(np.corrcoef(_z16, _z32)[0, 1]), fp16_vs_fp32_max_abs=float(np.abs(_z16 - _z32).max()),
                 sign_agreement=float(np.mean(np.sign(_z16) == np.sign(_z32))))
    tmp = LOCAL/'fa_tcache.pt'; torch.save(FA_OUT, tmp); copy_atomic(tmp, fa_cache)
    atomic_json(WORK/'teacher_fa_fp16.json', FA_FP)
FA_CACHE_MIN = (time.time() - t0) / 60
TRAIN['t_logit_fa'], VAL['t_logit_fa'] = FA_OUT['train'], FA_OUT['val']

def _teacher_diag(key):
    vf = VAL['kind'] != KIND_SBI
    d = dict(val_auc=float(auc(VAL['y'][vf], VAL[key].numpy()[vf])))
    for n, s in (('train', TRAIN), ('val', VAL)):
        z, y = s[key].numpy(), s['y']
        d[f'{n}_logit_quantiles_real'] = np.quantile(z[y == 0], [0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()
        d[f'{n}_logit_quantiles_fake'] = np.quantile(z[y == 1], [0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()
        g = kd_gate(s[key], torch.from_numpy(s['y']), torch.from_numpy(s['kind']), 'c', CFG['loss']['tau'], 1.0)
        d[f'{n}_gate_c_coverage'] = float(g.float().mean())
    return d
FA_DIAG = dict(forensics_adapter=_teacher_diag('t_logit_fa'), gend=_teacher_diag('t_logit'), cache_min=FA_CACHE_MIN,
               cache=fa_cache.name, fa=FA)
if (WORK/'teacher_fa_fp16.json').is_file():
    FA_DIAG['forensics_adapter'].update(json.loads((WORK/'teacher_fa_fp16.json').read_text(encoding='utf-8')))
atomic_json(fa_diag_path, FA_DIAG)
print(json.dumps(FA_DIAG, indent=1)[:3000])
if FA_SCORE is not None:
    del FA_SCORE.net; FA_SCORE = None; gc.collect(); torch.cuda.empty_cache()   # free the GPU before training
'''


def patch10(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')",
                   "WORK = ROOT / ('work/BAKD_addendum10_dryrun' if DRY_RUN else 'work/BAKD_addendum10')", name)
        body = rep(body, "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n",
                   "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n"
                   "ADD_WORK = ROOT / 'work/BAKD_addendum'       # addendum 1 (paper + addendum-1 columns): read only\n", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')",
                   "LOCAL = Path('/content/bakd_addendum10_dryrun' if DRY_RUN else '/content/bakd_addendum10')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum_dryrun'", "DRY_RUN = MODE == 'addendum10_dryrun'", name)
        body = rep(body, "ADD_ARMS = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']\n"
                         "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n"
                         "RUN_PLAN[2026] += ['SBI', 'DEG', 'RES320']          # fourth seed for the 3-seed arms\n",
                   "# Addendum 10 (exploratory, pre-specified 2026-12-07): a second teacher, same-session baseline.\n"
                   f"ADD_ARMS = {NEW_ARMS!r}\n"
                   "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS, 'SBI'], 456: ['E0', 'KD', *ADD_ARMS, 'SBI']}\n",
                   "    RUN_PLAN = {123: ['E0', 'KD-logit', *ADD_ARMS], 456: ['E0', 'KD-logit', *ADD_ARMS]}\n", name)
        body = rep(body, "PRIORITY = ['E0', 'KD',", "PRIORITY = [*ADD_ARMS, 'E0', 'KD',", name)
        body = rep(body, "# Addendum revision 1: train the most informative arms first (all seeds of an arm before the next arm).\n",
                   "# Addendum 10: seed by seed, E0-S, KDL-G, KDL-FA (a session cut short leaves complete seed triplets).\n", name)
        body = rep(body, "if DRY_RUN:                    # also E0 and KD so that the paired comparisons run end to end",
                   "if DRY_RUN:                    # also E0 and KD-logit so that the drift contrasts run end to end", name)
        body = rep(body, "RUNS = sorted(RUNS, key=lambda r: (PRIORITY.index(r[1]), r[0]))\n",
                   "RUNS = sorted(RUNS, key=lambda r: (r[0], PRIORITY.index(r[1])))\n", name)
        body = rep(body, "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n",
                   "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n"
                   "# Addendum 10: E0-S = E0 retrained in this session; KDL-G = addendum-1 KD-logit (GenD); KDL-FA = the same loss,\n"
                   "# Forensics Adapter logit ('t_key' selects the cached teacher logit).\n"
                   "ARMS['E0-S'] = dict(sbi=False, kd=False, gate='none')\n"
                   "ARMS['KDL-G'] = dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0))\n"
                   "ARMS['KDL-FA'] = dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0), t_key='t_logit_fa')\n"
                   f"FA = {FA!r}   # official checkpoint on Drive + official code at a pinned commit (approved 2026-12-07)\n", name)
    elif name == 'student':
        body = rep(body, "                tl = TRAIN['t_logit'][idx].to(DEVICE); tf = TRAIN['t_feat'][idx].to(DEVICE)",
                   "                tl = TRAIN[cfg.get('t_key', 't_logit')][idx].to(DEVICE); tf = TRAIN['t_feat'][idx].to(DEVICE)", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum'", "EXPERIMENT = 'BAKD-addendum10'", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'KD-logit': 23,", "T4_MIN = {'E0-S': 18, 'KDL-G': 23, 'KDL-FA': 23, 'KD-logit': 23,", name)
    elif name == 'eval':
        body = rep(body, "    for which in (('best', 'final') if seed == 42 else ('best',)):",
                   "    for which in (('best', 'final') if seed == 42 or arm in ADD_ARMS else ('best',)):", name)
        body = rep(body, "MODEL_SIZE = {k: ARMS[k.split('@')[0].split('#')[0]].get('res', 224) for k in ALL_MODELS}\n",
                   "MODEL_SIZE = {k: ARMS[k.split('@')[0].split('#')[0]].get('res', 224) for k in ALL_MODELS}\n"
                   "# addendum 10: Forensics Adapter's own scores on the development sets (column FA_teacher, 256 px input)\n"
                   "_FA_EVAL = None\n"
                   "if any(not ((EVAL_DIR/f'{ds}.csv.gz').is_file() and 'FA_teacher' in pd.read_csv(EVAL_DIR/f'{ds}.csv.gz', nrows=0).columns)\n"
                   "       for ds in TEST_SETS):\n"
                   "    _FA_EVAL = load_fa()\n"
                   "    class _FAWrap(nn.Module):\n"
                   "        def forward(self, v):           # the shared view is ImageNet-normalised -> back to [0, 1] for the teacher\n"
                   "            return _FA_EVAL.unit((v.float() * STD + MEAN).clamp_(0, 1))\n"
                   "    ALL_MODELS['FA_teacher'] = _FAWrap(); MODEL_SIZE['FA_teacher'] = 256\n", name)
        body = rep(body, "            meta[c] = dict(train_provenance(c) if c != 'GenD_teacher' else",
                   "            meta[c] = dict(dict(seed=None, code_sha='teacher', fa_sha256=FA['sha256'], fa_commit=FA['commit'])\n"
                   "                           if c == 'FA_teacher' else train_provenance(c) if c != 'GenD_teacher' else", name)
        body = rep(body, "EVAL_MIN = (time.time() - t0) / 60\n",
                   "ALL_MODELS.pop('FA_teacher', None)\n"
                   "if _FA_EVAL is not None:\n"
                   "    del _FA_EVAL.net; _FA_EVAL = None; gc.collect(); torch.cuda.empty_cache()\n"
                   "EVAL_MIN = (time.time() - t0) / 60\n", name)
    elif name == 'preflight':
        body = rep(body, "        tl, tf = TRAIN['t_logit'][_idx].to(DEVICE), TRAIN['t_feat'][_idx].to(DEVICE)\n",
                   "        tl, tf = TRAIN[cfg.get('t_key', 't_logit')][_idx].to(DEVICE), TRAIN['t_feat'][_idx].to(DEVICE)\n", name)
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1b. Addendum-1 predictions (read only): they hold the paper's E0 and the addendum-1 KD-logit columns.\n"
                   "if not DRY_RUN:\n"
                   "    for ds in TEST_SETS:\n"
                   "        f = ADD_WORK/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'\n"
                   "        need(f.is_file(), f'addendum-1 predictions missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   "            need(all(f'{a}#s{s}@best' in head for a in ('E0', 'KD-logit') for s in (123, 456, 789, 2026)),\n"
                   "                 f'{ds}: addendum-1 file lacks E0/KD-logit columns')\n"
                   "            need(not any(c.split('#')[0] in ADD_ARMS for c in head) and 'FA_teacher' not in head,\n"
                   "                 f'{ds}: already holds addendum-10 columns')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((ADD_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'addendum-1 held-out predictions missing: {name}')\n"
                   "# 1c. The arms differ only as pre-specified, and the second teacher is sane.\n"
                   "need(ARMS['E0-S'] == dict(sbi=False, kd=False, gate='none'), 'E0-S is not the E0 recipe')\n"
                   "need(ARMS['KDL-G'] == dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0)), 'KDL-G is not the addendum-1 KD-logit recipe')\n"
                   "need({k: v for k, v in ARMS['KDL-FA'].items() if k != 't_key'} == ARMS['KDL-G'] and ARMS['KDL-FA']['t_key'] == 't_logit_fa',\n"
                   "     'KDL-FA differs from KDL-G in more than the teacher')\n"
                   "need(len(TRAIN['t_logit_fa']) == len(TRAIN['y']) and bool(torch.isfinite(TRAIN['t_logit_fa']).all()),\n"
                   "     'Forensics Adapter cache: wrong length or non-finite')\n"
                   "need(FA_DIAG['forensics_adapter']['val_auc'] > 0.9 or DRY_RUN,\n"
                   "     f\"Forensics Adapter FF++ val AUROC {FA_DIAG['forensics_adapter']['val_auc']:.3f} <= 0.9\")\n"
                   "need(FA_DIAG['forensics_adapter'].get('fp16_vs_fp32_corr', 1.0) > 0.99, 'Forensics Adapter fp16 disagrees with fp32')\n"
                   "print('teachers:', {k: round(FA_DIAG[k]['val_auc'], 4) for k in ('gend', 'forensics_adapter')},\n"
                   "      '| gate coverage (train):', {k: round(FA_DIAG[k]['train_gate_c_coverage'], 3) for k in ('gend', 'forensics_adapter')})\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = EVAL_WORK/'eval'/FROZEN_CODE_SIG\n", "    src = ADD_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 columns\n", name)
    elif name == 'heldout_add':
        body = rep(body, "        base = pd.read_csv(EVAL_WORK/'heldout'/f'{name}.csv.gz')\n",
                   "        base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM10_STATS, encoding='utf-8')", name)
        body = rep(body, "addendum_stats_sha=hashlib.sha256(ADDENDUM_STATS.encode()).hexdigest()",
                   "addendum10_stats_sha=hashlib.sha256(ADDENDUM10_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum'", "RES_ADD = WORK/'results_addendum10'", name)
        body = rep(body, "cost=COST,", "cost=COST, fa=FA, teacher_diag=json.loads(fa_diag_path.read_text(encoding='utf-8')),", name)
        body = rep(body, "print('ADDENDUM COMPLETE ->', RES_ADD)", "print('ADDENDUM 10 COMPLETE ->', RES_ADD)", name)
    return body


def build(mode, filename, title):
    intro = ('This notebook runs the **exploratory** addendum 10 (`input/ideas/lightweight-negative-analysis-addendum-10.md`, '
             'committed before any run): the baseline (E0-S), logit-only distillation from GenD (KDL-G) and the same loss from '
             'Forensics Adapter (KDL-FA), all trained in this session on seeds 123, 456, 789 and 2026. It reads `work/BAKD_eval` '
             'and `work/BAKD_addendum` read-only and writes only to its own folder; no registered verdict can change. '
             'Use a T4 GPU and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a10-00-title'
    order = []
    for kind, name, body in ba.cells_from(ba.src):
        if name not in ba.KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in ba.add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'teacher'):
            order += [('md', 'fa_teacher', FA_MD), ('code', 'fa_teacher', FA_CODE)]
        if (kind, name) == ('code', 'run'):
            order += [x for x in ba.add if x[1] == 'seed_eval']
    order += [x for x in ba.add if x[1] not in ('seed_eval', 'preflight')]
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER',
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM10_STATS = {stats10!r}\n')
        if name == 'cost':                               # addendum 10 measures no cost
            body = ('### 10b. Inference cost\nNot measured in addendum 10 (the student network is unchanged).'
                    if kind == 'md' else 'COST = {}   # addendum 10: no cost measurement (unchanged student network)')
        elif kind == 'code' and name != 'fa_teacher':
            body = patch10(name, ba.patch(name, body))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a10-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code'
                                     and c.id.split('-', 3)[-1] in ('core', 'data', 'student'))
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum10.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    s1 = build('addendum10_dryrun', 'MobileNetV4_addendum10_dryrun.ipynb',
               'DRY RUN of addendum 10 (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    s2 = build('addendum10', 'MobileNetV4_addendum10.ipynb',
               'Addendum 10 — Forensics Adapter as a second teacher, with a same-session baseline (exploratory)')
    assert s1 == s2
