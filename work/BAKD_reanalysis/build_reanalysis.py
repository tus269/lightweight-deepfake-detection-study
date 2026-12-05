"""Build MobileNetV4_reanalysis.ipynb (addendum 4): final-epoch checkpoints and threshold/calibration metrics.
Source: reanalysis_cells.py; helpers are copied by name from ../BAKD_eval/notebook_cells.py and ../BAKD_pilot/bakd_core.py.
Plan: input/ideas/lightweight-negative-analysis-addendum-4.md
"""
import ast, re
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
ev = (here.parent/'BAKD_eval/notebook_cells.py').read_text(encoding='utf-8')
core = (here.parent/'BAKD_pilot/bakd_core.py').read_text(encoding='utf-8')
core = core[core.index('import math'):]


def cells_from(text):
    return [(h.split()[0], h.split()[1], b.strip()) for h, _, b in (x.partition('\n') for x in text.split('# %% ')[1:])]


def top_level(text, kind, name):
    m = re.search(rf'^{kind} {re.escape(name)}\b.*?(?=^\S)', text + '\n_END_', re.S | re.M)
    assert m, (kind, name)
    return m.group(0).rstrip() + '\n'


def build(filename, title, intro, cells):
    out = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    out[0].id = 'bakd-a4-00-title'
    for kind, name, body in cells:
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a4-{len(out):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        out.append(cell)
    notebook = nb.v4.new_notebook(cells=out, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(out)} cells')


if __name__ == '__main__':
    helpers = '\n'.join(top_level(ev, 'def', n) for n in
                        ('digest', 'file_hash', 'drive_retry', 'atomic_json', 'copy_atomic', 'decoded', 'load_manifest'))
    helpers = 'DRIVE_ERRNO = {5, 103, 107, 110, 112}\n' + helpers
    gpu_view = top_level(ev, 'def', 'gpu_view')
    cells = []
    for kind, name, body in cells_from((here/'reanalysis_cells.py').read_text(encoding='utf-8')):
        body = body.replace('# HELPERS_FROM_PAPER_NOTEBOOK', helpers)
        body = body.replace('# GPU_VIEW_FROM_PAPER_NOTEBOOK', gpu_view)
        body = body.replace('# CORE_INSERTED_BY_BUILDER', core.strip())
        cells.append((kind, name, body))
    build('MobileNetV4_reanalysis.ipynb', 'Addendum 4 — final-epoch checkpoints, threshold and calibration metrics (exploratory)',
          'Re-analysis of the 48 existing runs, no training. Scores `final.pt` on the frozen development frames and `best.pt` '
          'and `final.pt` on FF++ validation, then reports AUROC, AP, EER, balanced accuracy/TPR/FPR at a threshold fixed on '
          'FF++ validation, TPR at 1 % FPR, ECE and Brier score, with seed-paired contrasts to E0. Pre-specification: '
          '`input/ideas/lightweight-negative-analysis-addendum-4.md` (commit it before running). Use a T4 GPU runtime and '
          '**Run all**; every stage resumes.', cells)
