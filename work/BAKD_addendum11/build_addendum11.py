"""Build the addendum-11 notebooks: existing checkpoints and both teachers scored on DF26 (no training).
  MobileNetV4_addendum11_dryrun.ipynb — a few videos per generator, random student weights, folder work/BAKD_addendum11_dryrun
  MobileNetV4_addendum11.ipynb        — the full run, folder work/BAKD_addendum11
Sources: a11_cells.py and addendum11_stats.py; helpers are taken by name from ../BAKD_eval/notebook_cells.py and
../BAKD_pilot/bakd_core.py (as in addendum 3), the Forensics Adapter loader from ../BAKD_addendum10/build_addendum10.py.
Plan: input/ideas/lightweight-negative-analysis-addendum-11.md
"""
import ast, hashlib, importlib.util, re
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('build_addendum3', here.parent/'BAKD_addendum3/build_addendum3.py')
b3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b3)
spec = importlib.util.spec_from_file_location('build_addendum10', here.parent/'BAKD_addendum10/build_addendum10.py')
b10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b10)
ev, core, top_level = b3.ev, b3.core, b3.top_level
stats_src = (here/'addendum11_stats.py').read_text(encoding='utf-8')

HELPERS = '\n'.join(top_level(ev, 'def', n) for n in ('digest', 'file_hash', 'drive_retry', 'atomic_json', 'copy_atomic', 'decoded'))
TCFG = re.search(r'^TCFG = dict\(.*?\)\n', ev, re.S | re.M).group(0).rstrip()
assert "revision='891ce014" in TCFG, TCFG
FA_LOADER = b10.FA_CODE[b10.FA_CODE.index('import subprocess'):b10.FA_CODE.index('FA_TAG =')].rstrip() + '\n'
assert 'def load_fa' in FA_LOADER and 'def fa_code' in FA_LOADER and 'FA_TAG' not in FA_LOADER
FA_DICT = f"FA = {b10.FA!r}   # Forensics Adapter: official checkpoint on Drive + official code at a pinned commit (approved 2026-12-07)"
REPLACE = {
    '# TCFG_FROM_PAPER_NOTEBOOK': TCFG,
    '# FA_DICT_FROM_ADDENDUM10': FA_DICT,
    '# HELPERS_FROM_PAPER_NOTEBOOK': HELPERS,
    '# CORE_INSERTED_BY_BUILDER': core.strip(),
    'A11_STATS_SRC = None   # A11_STATS_INSERTED_BY_BUILDER': f'A11_STATS_SRC = {stats_src!r}',
    '# GPU_VIEW_FROM_PAPER_NOTEBOOK': top_level(ev, 'def', 'gpu_view'),
    '# TEACHER_FROM_PAPER_NOTEBOOK': top_level(ev, 'def', 'load_teacher'),
    '# FA_LOADER_FROM_ADDENDUM10': FA_LOADER,
}


def build(mode, filename, title, intro):
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a11-00-title'
    used = set()
    for kind, name, body in b3.cells_from((here/'a11_cells.py').read_text(encoding='utf-8')):
        for k, v in REPLACE.items():
            if k in body:
                body = body.replace(k, v); used.add(k)
        if name == 'setup' and kind == 'code':
            assert body.count("MODE = 'full'") == 1
            body = body.replace("MODE = 'full'", f'MODE = {mode!r}')
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a11-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    assert used == set(REPLACE), set(REPLACE) - used
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    code = '\n'.join(c.source for c in cells if c.cell_type == 'code').replace(f'MODE = {mode!r}', "MODE = 'full'")
    sha = hashlib.sha256(code.encode()).hexdigest()
    print(f'{filename}: {len(cells)} cells, MODE={mode}, code SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    intro = ('Scores every best-validation checkpoint of the paper run and of Addenda 1, 5, 6, 7 and (if complete) 10, and the '
             'GenD and Forensics Adapter teachers, on DF26, a 2026 benchmark of generated talking-head video. Nothing is trained. '
             'Face crops, frame indices and boxes are hash-locked and audited before any score exists. Exploratory and post-hoc; '
             'no registered verdict can change. Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-11.md` '
             '(frozen before the notebook read any DF26 video). Stage 1 runs on CPUs, stage 2 needs a T4; **Run all**, every stage resumes.')
    s1 = build('addendum11_dryrun', 'MobileNetV4_addendum11_dryrun.ipynb',
               'DRY RUN of addendum 11 (a few videos, random student weights) — numbers are NOT results', intro)
    s2 = build('addendum11', 'MobileNetV4_addendum11.ipynb',
               'Addendum 11 — existing checkpoints scored on DF26 (exploratory, post-hoc)', intro)
    assert s1 == s2, 'dry-run and full notebooks differ in more than MODE'
