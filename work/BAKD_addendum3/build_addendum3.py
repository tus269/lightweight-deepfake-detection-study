"""Build the addendum-3 notebooks.
  MobileNetV4_latency.ipynb      — deployment latency (PyTorch eager + ONNX Runtime, batch 1, one CPU thread), no data needed
  MobileNetV4_fresh_uadfv.ipynb  — existing checkpoints scored on UADFV, a benchmark not used for development or teacher selection
Sources: latency_cells.py, fresh_cells.py; the fresh notebook reuses source text of ../BAKD_eval/notebook_cells.py and
../BAKD_pilot/bakd_core.py (helpers are extracted by name and asserted).  Plan: input/ideas/lightweight-negative-analysis-addendum-3.md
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
    """Source of the top-level `def name` / `class name` in text (up to the next top-level statement)."""
    m = re.search(rf'^{kind} {re.escape(name)}\b.*?(?=^\S)', text + '\n_END_', re.S | re.M)
    assert m, (kind, name)
    return m.group(0).rstrip() + '\n'


def cell_body(text, name):
    return next(b for k, n, b in cells_from(text) if n == name and k == 'code')


def build(filename, title, intro, cells):
    out = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    out[0].id = 'bakd-a3-00-title'
    for kind, name, body in cells:
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a3-{len(out):02d}-{name}'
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
    lat = cells_from((here/'latency_cells.py').read_text(encoding='utf-8'))
    build('MobileNetV4_latency.ipynb', 'Addendum 3a — deployment latency of the detector (exploratory)',
          'Measures batch-1 latency of MobileNetV4-Conv-Small and EfficientNet-b0 on one CPU thread with eager PyTorch and with '
          'ONNX Runtime, in one session with interleaved rounds, and records the CPU and library versions. No data and no '
          'Drive files are needed; results go to `work/BAKD_latency` when Drive is mounted. Pre-specification: '
          '`input/ideas/lightweight-negative-analysis-addendum-3.md`. Run on a standard Colab CPU or GPU runtime, **Run all**.', lat)

    fr = cells_from((here/'fresh_cells.py').read_text(encoding='utf-8'))
    helpers = (top_level(ev, 'def', 'decoded') + '\n' + top_level(ev, 'def', 'copy_atomic') + '\n'
               + top_level(ev, 'def', 'file_hash') + '\n' + top_level(ev, 'def', 'digest') + '\n'
               + top_level(ev, 'def', 'drive_retry') + '\n' + top_level(ev, 'def', 'atomic_json'))
    teacher = top_level(ev, 'def', 'load_teacher')
    gpu_view = top_level(ev, 'def', 'gpu_view')
    tcfg = re.search(r'^TCFG = dict\(.*?\)\n', ev, re.S | re.M).group(0).rstrip()
    assert tcfg.count('(') == tcfg.count(')') == 1 and "revision='891ce014" in tcfg, tcfg
    cells = []
    for kind, name, body in fr:
        body = body.replace('# TCFG_FROM_PAPER_NOTEBOOK', tcfg)
        body = body.replace('# HELPERS_FROM_PAPER_NOTEBOOK', helpers)
        body = body.replace('# TEACHER_FROM_PAPER_NOTEBOOK', teacher)
        body = body.replace('# GPU_VIEW_FROM_PAPER_NOTEBOOK', gpu_view)
        body = body.replace('# CORE_INSERTED_BY_BUILDER', core.strip())
        cells.append((kind, name, body))
    build('MobileNetV4_fresh_uadfv.ipynb', 'Addendum 3b — existing checkpoints scored on UADFV (exploratory)',
          'Scores every trained checkpoint of the paper run and of addendum 1 (no training) and the GenD teacher on UADFV, a '
          'benchmark that was neither used during development nor in the teacher\'s checkpoint selection. The frame list is '
          'built and hash-locked before any score is computed. Pre-specification: '
          '`input/ideas/lightweight-negative-analysis-addendum-3.md`. Use a T4 GPU runtime and **Run all**; every stage resumes.', cells)
