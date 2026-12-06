"""Build the addendum-9 notebooks: MobileNetV4-Conv-Small with an SRM high-frequency stream fused at the stem, trained
without (SRM) and with (SRM-KD) distillation.
  MobileNetV4_addendum9_dryrun.ipynb — tiny data, 2 seeds, 2 epochs, folder work/BAKD_addendum9_dryrun
  MobileNetV4_addendum9.ipynb        — the runs, folder work/BAKD_addendum9
Reuses the addendum-1 builder (../BAKD_addendum/build_addendum.py): the same patches of the frozen paper-run source,
then the addendum-9 patches below (every patch asserted). Reads work/BAKD_eval, work/BAKD_addendum and
work/BAKD_reanalysis read only. Plan: input/ideas/lightweight-negative-analysis-addendum-9.md
"""
import ast, hashlib, importlib.util
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('build_addendum', here.parent/'BAKD_addendum/build_addendum.py')
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
rep = ba.rep
stats9 = (here/'addendum9_stats.py').read_text(encoding='utf-8')
SRM_ARCH = 'mnv4s_srm'
NEW_ARMS = ['SRM', 'SRM-KD']

SRM_CODE = '''# ---- addendum 9: SRM high-frequency stream fused at the stem ----
SRM_ARCH = 'mnv4s_srm'
_SRM_F = torch.tensor([
    [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
    [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],
    [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]], dtype=torch.float32) \\
    / torch.tensor([4., 12., 2.]).view(3, 1, 1)

class SRMStem(nn.Module):
    """Pretrained RGB stem convolution plus a zero-initialised convolution over three fixed SRM residual maps."""
    def __init__(self, conv):
        super().__init__()
        self.rgb = conv
        with torch.random.fork_rng(devices=[]):        # leaves the seeded stream as in E0/KD of the same seed
            self.hf = nn.Conv2d(3, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
        nn.init.zeros_(self.hf.weight)
        self.register_buffer('srm', _SRM_F[:, None].expand(3, 3, 5, 5).clone(), persistent=False)
    def forward(self, x):
        r = nn.functional.hardtanh(nn.functional.conv2d(x, self.srm.to(x.dtype), padding=2), -3.0, 3.0)
        return self.rgb(x) + self.hf(r)

def make_net(arch):
    if arch == SRM_ARCH:
        net = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
        net.conv_stem = SRMStem(net.conv_stem)
        return net
    return timm.create_model(arch, pretrained=False, num_classes=1)

'''


def patch9(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')",
                   "WORK = ROOT / ('work/BAKD_addendum9_dryrun' if DRY_RUN else 'work/BAKD_addendum9')", name)
        body = rep(body, "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n",
                   "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n"
                   "ADD_WORK = ROOT / 'work/BAKD_addendum'       # addendum 1 (paper + addendum-1 columns): read only\n", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')",
                   "LOCAL = Path('/content/bakd_addendum9_dryrun' if DRY_RUN else '/content/bakd_addendum9')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum_dryrun'", "DRY_RUN = MODE == 'addendum9_dryrun'", name)
        body = rep(body, "ADD_ARMS = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']\n"
                         "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n"
                         "RUN_PLAN[2026] += ['SBI', 'DEG', 'RES320']          # fourth seed for the 3-seed arms\n",
                   "# Addendum 9 (exploratory, pre-specified 2026-12-06): SRM high-frequency stream without and with distillation.\n"
                   f"ADD_ARMS = {NEW_ARMS!r}\n"
                   "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS, 'SBI'], 456: ['E0', 'KD', *ADD_ARMS, 'SBI']}\n",
                   "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD', *ADD_ARMS]}\n", name)
        body = rep(body, "PRIORITY = ['E0', 'KD',", "PRIORITY = [*ADD_ARMS, 'E0', 'KD',", name)
        body = rep(body, "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n",
                   "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n"
                   f"ARMS['SRM'] = dict(sbi=False, kd=False, gate='none', model={SRM_ARCH!r})       # addendum 9\n"
                   f"ARMS['SRM-KD'] = dict(sbi=False, kd=True, gate='c', model={SRM_ARCH!r})        # addendum 9\n", name)
    elif name == 'student':
        body = rep(body, "    assert arch == 'efficientnet_b0', arch\n",
                   "    if arch == SRM_ARCH:     # addendum 9: the MobileNetV4 weights, stem convolution moved to the RGB path\n"
                   "        return {('conv_stem.rgb.weight' if k == 'conv_stem.weight' else k): v for k, v in arch_state(MODEL_NAME).items()}\n"
                   "    assert arch == 'efficientnet_b0', arch\n", name)
        body = rep(body, "class Student(nn.Module):\n", SRM_CODE + "class Student(nn.Module):\n", name)
        body = rep(body, "        self.net = timm.create_model(arch, pretrained=False, num_classes=1)\n        sd = arch_state(arch)\n",
                   "        self.net = make_net(arch)\n        sd = arch_state(arch)\n", name)
        body = rep(body, "        assert not unexpected and all(k.startswith('classifier') for k in missing), (missing, unexpected)\n",
                   "        assert not unexpected and all(k.startswith('classifier') or k == 'conv_stem.hf.weight' for k in missing), (missing, unexpected)\n", name)
        body = rep(body, "        self.net = timm.create_model(arch, pretrained=False, num_classes=1)\n        self.net.load_state_dict(state)\n",
                   "        self.net = make_net(arch)\n        self.net.load_state_dict(state)\n", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum'", "EXPERIMENT = 'BAKD-addendum9'", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'KD-logit': 23,", "T4_MIN = {'SRM': 27, 'SRM-KD': 29, 'KD-logit': 23,", name)
    elif name == 'eval':
        body = rep(body, "    for which in (('best', 'final') if seed == 42 else ('best',)):",
                   "    for which in (('best', 'final') if seed == 42 or arm in ADD_ARMS else ('best',)):", name)
    elif name == 'preflight':
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1b. Addendum-1 predictions (read only): they hold the paper's E0 and KD columns compared with here.\n"
                   "if not DRY_RUN:\n"
                   "    for ds in TEST_SETS:\n"
                   "        f = ADD_WORK/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'\n"
                   "        need(f.is_file(), f'addendum-1 predictions missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   "            need(all(f'{a}#s{s}@best' in head for a in ('E0', 'KD') for s in (123, 456, 789, 2026)),\n"
                   "                 f'{ds}: addendum-1 file lacks E0/KD columns')\n"
                   "            need(not any(c.split('#')[0] in ADD_ARMS for c in head), f'{ds}: already holds addendum-9 columns')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((ADD_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'addendum-1 held-out predictions missing: {name}')\n"
                   "    need(all((ROOT/'work/BAKD_reanalysis'/f'{ds}_final.csv.gz').is_file() for ds in ('CelebDFv2', 'DFDC', 'DFDCP')),\n"
                   "         'addendum-4 final-epoch files missing in work/BAKD_reanalysis')\n"
                   "# 1c. The SRM network starts as the baseline: same output as MobileNetV4 of the same seed, 864 extra parameters.\n"
                   "_m0, _m1 = Student(123).eval(), Student(123, SRM_ARCH).eval()\n"
                   "with torch.no_grad():\n"
                   "    _x = torch.randn(2, 3, 224, 224)\n"
                   "    need(torch.allclose(_m0(_x)[1], _m1(_x)[1], atol=1e-5), 'SRM network does not start as the baseline')\n"
                   "need(sum(p.numel() for p in _m1.net.parameters()) - sum(p.numel() for p in _m0.net.parameters()) == 864,\n"
                   "     'SRM stream parameter count is not 864')\n"
                   "del _m0, _m1\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = EVAL_WORK/'eval'/FROZEN_CODE_SIG\n", "    src = ADD_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 columns\n", name)
    elif name == 'heldout_add':
        body = rep(body, "        base = pd.read_csv(EVAL_WORK/'heldout'/f'{name}.csv.gz')\n",
                   "        base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n", name)
    elif name == 'cost':
        # both networks in one session; latency and MACs do not depend on the weights, so untrained students are timed
        body = rep(body, "for arm, arch in (('LS', MODEL_NAME), ('EffB0', 'efficientnet_b0')):    # LS shares MobileNetV4's architecture\n"
                         "    if (run_dir(arm, _cost_seed)/'best.pt').is_file():\n"
                         "        m = Deploy(torch.load(run_dir(arm, _cost_seed)/'best.pt', map_location='cpu', weights_only=True), arch).eval()\n",
                   "for arm, arch in (('E0', MODEL_NAME), ('SRM', SRM_ARCH)):   # addendum 9: same session\n"
                   "    if True:\n"
                   "        m = Deploy(Student(_cost_seed, arch).net.state_dict(), arch).eval()\n", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM9_STATS, encoding='utf-8')", name)
        body = rep(body, "addendum_stats_sha=hashlib.sha256(ADDENDUM_STATS.encode()).hexdigest()",
                   "addendum9_stats_sha=hashlib.sha256(ADDENDUM9_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum'", "RES_ADD = WORK/'results_addendum9'", name)
        body = rep(body, "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD)]",
                   "'--heldout-dir', str(HO_DIR), '--final-dir', str(ROOT/'work/BAKD_reanalysis'), '--out', str(RES_ADD)]", name)
        body = rep(body, "print('ADDENDUM COMPLETE ->', RES_ADD)", "print('ADDENDUM 9 COMPLETE ->', RES_ADD)", name)
    return body


def build(mode, filename, title):
    intro = ('This notebook runs the **exploratory** addendum 9 (`input/ideas/lightweight-negative-analysis-addendum-9.md`, '
             'committed before any run): MobileNetV4-Conv-Small with an SRM high-frequency stream fused at the stem, trained '
             'with the baseline recipe (SRM) and with the registered distillation recipe (SRM-KD), on seeds 123, 456, 789 and 2026. It reads `work/BAKD_eval`, `work/BAKD_addendum` '
             'and `work/BAKD_reanalysis` read-only and writes only to its own folder; no registered verdict can change. '
             'Use a T4 GPU and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a9-00-title'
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
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM9_STATS = {stats9!r}\n')
        if kind == 'code':
            body = patch9(name, ba.patch(name, body))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        elif name == 'cost':
            body = ('### 10b. Inference cost with and without the SRM stream (addendum 9)\n'
                    'Parameters, GMACs (FlopCounterMode) and batch-1 latency on the GPU (fp16) and CPU (fp32, one thread) at '
                    '224 px for MobileNetV4-Conv-Small without and with the SRM stream, measured in the same session '
                    '(latency does not depend on the weights).')
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a9-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code'
                                     and c.id.split('-', 3)[-1] in ('core', 'data', 'student'))
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum9.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    s1 = build('addendum9_dryrun', 'MobileNetV4_addendum9_dryrun.ipynb',
               'DRY RUN of addendum 9 (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    s2 = build('addendum9', 'MobileNetV4_addendum9.ipynb', 'Addendum 9 — an SRM high-frequency stream without and with distillation (exploratory)')
    assert s1 == s2
