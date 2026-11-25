"""Build the addendum-1 notebooks from the frozen paper-run source (exploratory control runs after peer review).
  MobileNetV4_addendum_dryrun.ipynb — tiny data, 2 seeds, 2 epochs, folder work/BAKD_addendum_dryrun
  MobileNetV4_addendum.ipynb        — the addendum runs, folder work/BAKD_addendum (reads work/BAKD_eval read-only)
Sources: ../BAKD_eval/notebook_cells.py (patched below, every patch asserted), addendum_cells.py,
../BAKD_pilot/bakd_core.py, ../../output/data-analysis/addendum_stats.py.
Plan: input/ideas/lightweight-negative-analysis-addendum-1.md
"""
import ast, hashlib, re
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
ev = here.parent/'BAKD_eval'
core = (here.parent/'BAKD_pilot/bakd_core.py').read_text(encoding='utf-8')
core = core[core.index('import math'):]
src = (ev/'notebook_cells.py').read_text(encoding='utf-8')
add_stats = (here.parent.parent/'output/data-analysis/addendum_stats.py').read_text(encoding='utf-8')
KEEP = ['setup', 'utils', 'core', 'data', 'mlflow', 'teacher', 'student', 'debug', 'run', 'eval']

EFFB0 = dict(repo='timm/efficientnet_b0.ra_in1k', revision='1b5383e5f79cc0f7fc067e372f8f26a5fa73f26a',
             file='model.safetensors', sha256='d569899762ea9b1384ee07f4af64805cf8caa1c55f9253ebb1080dc40e87a2cd',
             bytes=21355344, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
FROZEN = dict(lock='5809dd74d1b485b8ac8994838eddc932b523823d69166843e410cc43446efd6b', code_sig='68cc3de2c292')


def func_src(text, name):
    """Source of a top-level function `name` in text (until the next top-level statement)."""
    m = re.search(rf'^def {re.escape(name)}\(.*?(?=^\S)', text, re.S | re.M)
    assert m, name
    return m.group(0).rstrip() + '\n'


def rep(body, old, new, cell):
    assert body.count(old) == 1, (cell, body.count(old), old[:80])
    return body.replace(old, new, 1)


def patch(name, body):
    if name == 'setup':
        body = rep(body, "DRY_RUN = MODE == 'dryrun'", "DRY_RUN = MODE == 'addendum_dryrun'", name)
        body = rep(body, "WORK = ROOT / ('work/BAKD_dryrun' if DRY_RUN else 'work/BAKD_eval')   # every output of this notebook",
                   "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')   # every output of this notebook\n"
                   "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n"
                   f"FROZEN_LOCK_SHA = {FROZEN['lock']!r}\nFROZEN_CODE_SIG = {FROZEN['code_sig']!r}", name)
        body = rep(body, "LOCAL = Path('/content/bakd_dryrun' if DRY_RUN else '/content/bakd_eval')",
                   "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')", name)
        i, j = body.index('RUN_PLAN = {'), body.index('RUNS = [(s, a) for s in SESSION_SEEDS')
        body = body[:i] + (
            "# Addendum 1 (exploratory, pre-specified 2026-11-24): control runs after peer review. H1–H5 are final.\n"
            "ADD_ARMS = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']\n"
            "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n"
            "RUN_PLAN[2026] += ['SBI', 'DEG', 'RES320']          # fourth seed for the 3-seed arms\n"
            "SESSION_SEEDS = [123, 456, 789, 2026]\n"
            "if DRY_RUN:                    # also E0 and KD so that the paired comparisons run end to end\n"
            "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS, 'SBI'], 456: ['E0', 'KD', *ADD_ARMS, 'SBI']}\n"
            "    SESSION_SEEDS = [123, 456]\n"
            "assert sorted(SESSION_SEEDS) == sorted(RUN_PLAN) and 42 not in RUN_PLAN\n") + body[j:]
        body = rep(body, "RUNS = [(s, a) for s in SESSION_SEEDS for a in RUN_PLAN[s]]\n",
                   "RUNS = [(s, a) for s in SESSION_SEEDS for a in RUN_PLAN[s]]\n"
                   "# Addendum revision 1: train the most informative arms first (all seeds of an arm before the next arm).\n"
                   "PRIORITY = ['E0', 'KD', 'LS', 'EffB0', 'EffB0-KD', 'KD-logit', 'KD-feat', 'SBI', 'DEG', 'RES320', 'KD-nogate']\n"
                   "RUNS = sorted(RUNS, key=lambda r: (PRIORITY.index(r[1]), r[0]))\n", name)
        body = rep(body, "RUN_DEBUG_CHECKS = True", "RUN_DEBUG_CHECKS = DRY_RUN       # full checks ran in the paper run; repeated in the dry run", name)
        body = rep(body, "SCREEN_ARMS = ['DEG', 'RES256', 'RES320']",
                   "SCREEN_ARMS = ['DEG', 'RES256', 'RES320']\n"
                   "# Addendum arms: per-arm loss overrides ('loss'), label smoothing ('ls'), another backbone ('model').\n"
                   "ARMS['KD-logit'] = dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0))\n"
                   "ARMS['KD-feat'] = dict(sbi=False, kd=True, gate='c', loss=dict(alpha=0.0))\n"
                   "ARMS['KD-nogate'] = dict(sbi=False, kd=True, gate='uniform')\n"
                   "ARMS['LS'] = dict(sbi=False, kd=False, gate='none', ls=0.1)\n"
                   "ARMS['EffB0'] = dict(sbi=False, kd=False, gate='none', model='efficientnet_b0')\n"
                   "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n"
                   f"EFFB0 = {EFFB0!r}   # Hugging Face weights, pinned (Drive-only exception approved 2026-11-24)", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-eval'", "EXPERIMENT = 'BAKD-addendum'", name)
    elif name == 'teacher':
        body = rep(body, "tcache = WORK/'teacher_cache'/f'{digest([TCFG, DATA_SIG, \"gpu-preproc-v1\"])[:16]}.pt'",
                   "_tname = f'{digest([TCFG, DATA_SIG, \"gpu-preproc-v1\"])[:16]}.pt'\n"
                   "tcache = next((p for p in (EVAL_WORK/'teacher_cache'/_tname, WORK/'teacher_cache'/_tname) if p.is_file()),\n"
                   "              WORK/'teacher_cache'/_tname)   # re-use the paper run's cache (read only) when the data match", name)
    elif name == 'student':
        body = rep(body, """class Student(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.net = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
        sd = {k: v for k, v in INIT['model'].items() if not k.startswith('classifier')}""",
                   """_ARCH_STATE = {}
def arch_state(arch):
    \"\"\"ImageNet weights without the classifier: MobileNetV4 from Drive; EfficientNet-b0 from Hugging Face (pinned).\"\"\"
    if arch == MODEL_NAME:
        return {k: v for k, v in INIT['model'].items() if not k.startswith('classifier')}
    assert arch == 'efficientnet_b0', arch
    if arch not in _ARCH_STATE:
        from safetensors.torch import load_file
        p = Path(hf_hub_download(EFFB0['repo'], EFFB0['file'], revision=EFFB0['revision'], cache_dir=LOCAL/'hf'))
        if p.stat().st_size != EFFB0['bytes'] or file_hash(p) != EFFB0['sha256']:
            raise IOError('EfficientNet-b0 weights SHA256 mismatch')
        _ARCH_STATE[arch] = {k: v for k, v in load_file(str(p)).items() if not k.startswith('classifier')}
    return _ARCH_STATE[arch]

# Every backbone uses the same input normalisation (ImageNet mean/std), so gpu_view stays shared.
assert np.allclose(INIT['preprocess']['mean'], EFFB0['mean']) and np.allclose(INIT['preprocess']['std'], EFFB0['std'])

class Student(nn.Module):
    def __init__(self, seed, arch=MODEL_NAME):
        super().__init__()
        torch.manual_seed(seed)
        self.net = timm.create_model(arch, pretrained=False, num_classes=1)
        sd = arch_state(arch)""", name)
        body = rep(body, """    def __init__(self, state):
        super().__init__()
        self.net = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)""",
                   """    def __init__(self, state, arch=MODEL_NAME):
        super().__init__()
        self.net = timm.create_model(arch, pretrained=False, num_classes=1)""", name)
        body = rep(body, "    cfg = dict(ARMS[arm], **CFG['loss'])\n",
                   "    cfg = dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})   # per-arm loss overrides\n", name)
        body = rep(body, "    model = Student(seed).to(DEVICE).to(memory_format=torch.channels_last)\n    decay",
                   "    model = Student(seed, ARMS[arm].get('model', MODEL_NAME)).to(DEVICE).to(memory_format=torch.channels_last)\n    decay", name)
        body = rep(body, "                y = torch.from_numpy(TRAIN['y'][idx]).to(DEVICE)\n                kind",
                   "                y = torch.from_numpy(TRAIN['y'][idx]).to(DEVICE)\n"
                   "                if cfg.get('ls'):                                   # label smoothing: 0/1 -> ls/2, 1 - ls/2\n"
                   "                    y = y * (1 - cfg['ls']) + cfg['ls'] / 2\n"
                   "                kind", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'E0': 18,", "T4_MIN = {'KD-logit': 23, 'KD-feat': 23, 'KD-nogate': 23, 'LS': 22, 'EffB0': 35, 'EffB0-KD': 38, 'E0': 18,", name)
        # A session that dies during epoch 1 leaves a run id in mlflow_run.json that the synced MLflow database never received
        # (sync_mlflow runs at the end of each epoch). Resuming would then crash in mlflow.start_run -> drop such stale ids.
        body = rep(body, "TRAINED = [train_arm(arm, seed) for seed, arm in RUNS]\n",
                   "for _s, _a in RUNS:\n"
                   "    _f = run_dir(_a, _s)/'mlflow_run.json'\n"
                   "    if _f.is_file() and not (run_dir(_a, _s)/'completed.json').is_file():\n"
                   "        try:\n"
                   "            mlflow.get_run(json.loads(_f.read_text())['run_id'])\n"
                   "        except Exception:\n"
                   "            _f.unlink(); print('removed stale MLflow run id of', model_name(_a, _s), '(training resumes from last.pt)')\n"
                   "TRAINED = [train_arm(arm, seed) for seed, arm in RUNS]\n", name)
    elif name == 'eval':
        body = rep(body, "EVAL_DIR = WORK/'eval'/CODE_SIG[:12]; EVAL_DIR.mkdir(parents=True, exist_ok=True)\n", "", name)
        body = rep(body, """        ALL_MODELS[f'{model_name(arm, seed)}@{which}'] = Deploy(
            torch.load(run_dir(arm, seed)/f'{which}.pt', map_location='cpu', weights_only=True)
        )""", """        ALL_MODELS[f'{model_name(arm, seed)}@{which}'] = Deploy(
            torch.load(run_dir(arm, seed)/f'{which}.pt', map_location='cpu', weights_only=True), ARMS[arm].get('model', MODEL_NAME)
        )""", name)
    return body


def cells_from(text):
    return [(h.split()[0], h.split()[1], b.strip()) for h, _, b in (x.partition('\n') for x in text.split('# %% ')[1:])]


base = {(k, n): b for k, n, b in cells_from(src)}
add = cells_from((here/'addendum_cells.py').read_text(encoding='utf-8'))
helpers = ''.join(func_src(src, f) for f in ('materialize', '_extract_nested', 'stage_any', 'tar_decoded'))


def build(mode, filename, title):
    intro = ('This notebook runs the **exploratory** control runs of addendum 1 '
             '(`input/ideas/lightweight-negative-analysis-addendum-1.md`, frozen before any run). It reads the frozen paper run '
             '(`work/BAKD_eval`) only, writes to its own folder, and cannot change any pre-registered verdict. '
             'Use a T4 GPU and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-add-00-title'
    order = []
    for kind, name, body in cells_from(src):
        if name not in KEEP:
            continue
        if (kind, name) == ('md', 'run'):            # pre-flight checks right before the long training cell
            order += [x for x in add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'run'):          # copy the frozen predictions before evaluation
            order += [x for x in add if x[1] == 'seed_eval']
    order += [x for x in add if x[1] not in ('seed_eval', 'preflight')]
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER', helpers + f'\nADDENDUM_STATS = {add_stats!r}\n')
        if kind == 'code':
            body = patch(name, body)
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-add-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code'
                                     and c.id.split('-', 3)[-1] in ('core', 'data', 'student'))
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum.py (differs from the paper run: addendum arms)\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    s1 = build('addendum_dryrun', 'MobileNetV4_addendum_dryrun.ipynb',
               'DRY RUN of addendum 1 (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    s2 = build('addendum', 'MobileNetV4_addendum.ipynb', 'Addendum 1 — exploratory control runs (KD ablations, label smoothing, EfficientNet-b0, 4th seed)')
    assert s1 == s2
