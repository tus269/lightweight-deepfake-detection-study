"""Build the addendum-6 notebooks: a third backbone, MobileNetV3-Large, without (MNV3) and with (MNV3-KD) distillation.
  MobileNetV4_addendum6_dryrun.ipynb — tiny data, 2 seeds, 2 epochs, folder work/BAKD_addendum6_dryrun
  MobileNetV4_addendum6.ipynb        — the runs, folder work/BAKD_addendum6
Reuses the addendum-1 builder (../BAKD_addendum/build_addendum.py): the same patches of the frozen paper-run source,
then the addendum-6 patches below (every patch asserted). Reads work/BAKD_eval and work/BAKD_addendum read only.
Plan: input/ideas/lightweight-negative-analysis-addendum-6.md
"""
import ast, hashlib, importlib.util
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('build_addendum', here.parent/'BAKD_addendum/build_addendum.py')
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
rep = ba.rep
stats6 = (here/'addendum6_stats.py').read_text(encoding='utf-8')
ARCH = 'mobilenetv3_large_100'
NEW_ARMS = ['MNV3', 'MNV3-KD']
MNV3 = dict(repo='timm/mobilenetv3_large_100.ra_in1k', revision='96f46a1c52932f27492dff66c72378eb99b443a7',
            file='model.safetensors', sha256='f425af34cc1cead2b5d6211f789a1f30b94835dc32f9c0fcc5a916e4fd2dde85',
            bytes=22058321, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def patch6(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')",
                   "WORK = ROOT / ('work/BAKD_addendum6_dryrun' if DRY_RUN else 'work/BAKD_addendum6')", name)
        body = rep(body, "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n",
                   "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n"
                   "ADD_WORK = ROOT / 'work/BAKD_addendum'       # addendum 1 (paper + addendum-1 columns): read only\n", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')",
                   "LOCAL = Path('/content/bakd_addendum6_dryrun' if DRY_RUN else '/content/bakd_addendum6')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum_dryrun'", "DRY_RUN = MODE == 'addendum6_dryrun'", name)
        body = rep(body, "ADD_ARMS = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']\n"
                         "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n"
                         "RUN_PLAN[2026] += ['SBI', 'DEG', 'RES320']          # fourth seed for the 3-seed arms\n",
                   "# Addendum 6 (exploratory, pre-specified 2026-12-06): MobileNetV3-Large without and with distillation.\n"
                   f"ADD_ARMS = {NEW_ARMS!r}\n"
                   "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS, 'SBI'], 456: ['E0', 'KD', *ADD_ARMS, 'SBI']}\n",
                   "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD', *ADD_ARMS]}\n", name)
        body = rep(body, "PRIORITY = ['E0', 'KD',", "PRIORITY = [*ADD_ARMS, 'E0', 'KD',", name)
        body = rep(body, "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n",
                   "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n"
                   f"ARMS['MNV3'] = dict(sbi=False, kd=False, gate='none', model={ARCH!r})       # addendum 6\n"
                   f"ARMS['MNV3-KD'] = dict(sbi=False, kd=True, gate='c', model={ARCH!r})        # addendum 6\n"
                   f"MNV3 = {MNV3!r}   # Hugging Face weights, pinned (Drive-only exception approved 2026-12-06)\n", name)
    elif name == 'student':
        body = rep(body, "    assert arch == 'efficientnet_b0', arch\n"
                         "    if arch not in _ARCH_STATE:\n"
                         "        from safetensors.torch import load_file\n"
                         "        p = Path(hf_hub_download(EFFB0['repo'], EFFB0['file'], revision=EFFB0['revision'], cache_dir=LOCAL/'hf'))\n"
                         "        if p.stat().st_size != EFFB0['bytes'] or file_hash(p) != EFFB0['sha256']:\n"
                         "            raise IOError('EfficientNet-b0 weights SHA256 mismatch')\n",
                   f"    pin = {{'efficientnet_b0': EFFB0, {ARCH!r}: MNV3}}[arch]      # addendum 6: second pinned HF backbone\n"
                   "    if arch not in _ARCH_STATE:\n"
                   "        from safetensors.torch import load_file\n"
                   "        p = Path(hf_hub_download(pin['repo'], pin['file'], revision=pin['revision'], cache_dir=LOCAL/'hf'))\n"
                   "        if p.stat().st_size != pin['bytes'] or file_hash(p) != pin['sha256']:\n"
                   "            raise IOError(f'{arch} weights SHA256 mismatch')\n", name)
        body = rep(body, "assert np.allclose(INIT['preprocess']['mean'], EFFB0['mean']) and np.allclose(INIT['preprocess']['std'], EFFB0['std'])",
                   "assert all(np.allclose(INIT['preprocess']['mean'], q['mean']) and np.allclose(INIT['preprocess']['std'], q['std']) for q in (EFFB0, MNV3))", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum'", "EXPERIMENT = 'BAKD-addendum6'", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'KD-logit': 23,", "T4_MIN = {'MNV3': 28, 'MNV3-KD': 31, 'KD-logit': 23,", name)
    elif name == 'eval':
        # the new arms are also scored at their final epoch (addendum 4 scored every other run at both checkpoints)
        body = rep(body, "    for which in (('best', 'final') if seed == 42 else ('best',)):",
                   "    for which in (('best', 'final') if seed == 42 or arm in ADD_ARMS else ('best',)):", name)
    elif name == 'preflight':
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1b. Addendum-1 predictions (read only): they hold the E0, KD and EfficientNet-B0 columns compared with here.\n"
                   "if not DRY_RUN:\n"
                   "    for ds in TEST_SETS:\n"
                   "        f = ADD_WORK/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'\n"
                   "        need(f.is_file(), f'addendum-1 predictions missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   "            need(all(f'{a}#s{s}@best' in head for a in ('E0', 'KD', 'EffB0', 'EffB0-KD') for s in (123, 456, 789, 2026)),\n"
                   "                 f'{ds}: addendum-1 file lacks E0/KD/EffB0/EffB0-KD columns')\n"
                   "            need(not any(c.split('#')[0] in ADD_ARMS for c in head), f'{ds}: already holds addendum-6 columns')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((ADD_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'addendum-1 held-out predictions missing: {name}')\n"
                   "    need(all((ROOT/'work/BAKD_reanalysis'/f'{ds}_final.csv.gz').is_file() for ds in ('CelebDFv2', 'DFDC', 'DFDCP')),\n"
                   "         'addendum-4 final-epoch files missing in work/BAKD_reanalysis')\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = EVAL_WORK/'eval'/FROZEN_CODE_SIG\n", "    src = ADD_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 columns\n", name)
    elif name == 'heldout_add':
        body = rep(body, "        base = pd.read_csv(EVAL_WORK/'heldout'/f'{name}.csv.gz')\n",
                   "        base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n", name)
    elif name == 'cost':
        # the three backbones in one session; latency and MACs do not depend on the weights, so untrained students are timed
        body = rep(body, "for arm, arch in (('LS', MODEL_NAME), ('EffB0', 'efficientnet_b0')):    # LS shares MobileNetV4's architecture\n"
                         "    if (run_dir(arm, _cost_seed)/'best.pt').is_file():\n"
                         "        m = Deploy(torch.load(run_dir(arm, _cost_seed)/'best.pt', map_location='cpu', weights_only=True), arch).eval()\n",
                   f"for arm, arch in (('E0', MODEL_NAME), ('EffB0', 'efficientnet_b0'), ('MNV3', {ARCH!r})):   # addendum 6: same session\n"
                   "    if True:\n"
                   "        m = Deploy(Student(_cost_seed, arch).net.state_dict(), arch).eval()\n", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM6_STATS, encoding='utf-8')", name)
        body = rep(body, "addendum_stats_sha=hashlib.sha256(ADDENDUM_STATS.encode()).hexdigest()",
                   "addendum6_stats_sha=hashlib.sha256(ADDENDUM6_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum'", "RES_ADD = WORK/'results_addendum6'", name)
        body = rep(body, "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD)]",
                   "'--heldout-dir', str(HO_DIR), '--final-dir', str(ROOT/'work/BAKD_reanalysis'), '--out', str(RES_ADD)]", name)
        body = rep(body, "print('ADDENDUM COMPLETE ->', RES_ADD)", "print('ADDENDUM 6 COMPLETE ->', RES_ADD)", name)
    return body


def build(mode, filename, title):
    intro = ('This notebook runs the **exploratory** addendum 6 (`input/ideas/lightweight-negative-analysis-addendum-6.md`, '
             'committed before any run): MobileNetV3-Large trained with the baseline recipe (MNV3) and with the registered '
             'distillation recipe (MNV3-KD), on seeds 123, 456, 789 and 2026. It reads `work/BAKD_eval`, `work/BAKD_addendum` '
             'and `work/BAKD_reanalysis` read-only and writes only to its own folder; no registered verdict can change. '
             'Use a T4 GPU and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a6-00-title'
    order = []
    for kind, name, body in ba.cells_from(ba.src):
        if name not in ba.KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in ba.add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'run'):
            order += [x for x in ba.add if x[1] == 'seed_eval']
    order += [x for x in ba.add if x[1] not in ('seed_eval', 'preflight')]
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER',
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM6_STATS = {stats6!r}\n')
        if kind == 'code':
            body = patch6(name, ba.patch(name, body))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        elif name == 'cost':
            body = ('### 10b. Inference cost of the three backbones (addendum 6)\n'
                    'Parameters, GMACs (FlopCounterMode) and batch-1 latency on the GPU (fp16) and CPU (fp32, one thread) at '
                    '224 px for MobileNetV4-Conv-Small, EfficientNet-B0 and MobileNetV3-Large, measured in the same session '
                    '(latency does not depend on the weights).')
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a6-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code'
                                     and c.id.split('-', 3)[-1] in ('core', 'data', 'student'))
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum6.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    s1 = build('addendum6_dryrun', 'MobileNetV4_addendum6_dryrun.ipynb',
               'DRY RUN of addendum 6 (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    s2 = build('addendum6', 'MobileNetV4_addendum6.ipynb', 'Addendum 6 — MobileNetV3-Large without and with distillation (exploratory)')
    assert s1 == s2
