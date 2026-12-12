"""Export the clean release layout (branch `main`) from this working repository.

Usage:  python release/export_release.py <target_dir>
<target_dir> is a git worktree of `main`; everything in it except .git is replaced.

Only tracked files are exported (git ls-files), so untracked drafts never leak. Frozen sources
(notebook cells, statistics scripts, pre-registration archive) are copied byte for byte; only the
two builders get their path to the statistics folder updated, and the script then checks that the
rebuilt notebooks are byte-identical to the committed ones.
"""
import re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REL = ROOT/'release'
DST = Path(sys.argv[1]).resolve()

tracked = set(subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines())

# source prefix -> release prefix (first match wins)
MAP = [
    ('output/paper/figures/', 'paper/figures/'),
    ('output/paper/main.qmd', 'paper/main.qmd'),
    ('output/paper/main.pdf', 'paper/main.pdf'),
    ('output/paper/ieee-control.bib', 'paper/ieee-control.bib'),
    ('output/paper/twocol-tables.lua', 'paper/twocol-tables.lua'),
    ('input/ideas/lightweight-negative-analysis-plan.md', 'preregistration/lightweight-negative-analysis-plan.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-1.md', 'preregistration/lightweight-negative-analysis-addendum-1.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-2.md', 'preregistration/lightweight-negative-analysis-addendum-2.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-3.md', 'preregistration/lightweight-negative-analysis-addendum-3.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-4.md', 'preregistration/lightweight-negative-analysis-addendum-4.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-5.md', 'preregistration/lightweight-negative-analysis-addendum-5.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-6.md', 'preregistration/lightweight-negative-analysis-addendum-6.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-7.md', 'preregistration/lightweight-negative-analysis-addendum-7.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-8.md', 'preregistration/lightweight-negative-analysis-addendum-8.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-9.md', 'preregistration/lightweight-negative-analysis-addendum-9.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-10.md', 'preregistration/lightweight-negative-analysis-addendum-10.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-11.md', 'preregistration/lightweight-negative-analysis-addendum-11.md'),
    ('input/ideas/lightweight-negative-analysis-addendum-12.md', 'preregistration/lightweight-negative-analysis-addendum-12.md'),
    ('output/prereg_archive/', 'preregistration/archive/'),
    ('output/data-analysis/', 'analysis/'),
    ('work/BAKD_addendum/results/', 'results/addendum/'),
    ('work/BAKD_rerun42/results/', 'results/addendum2_seed42/'),
    ('work/BAKD_addendum3/results/', 'results/addendum3/'),
    ('work/BAKD_eval/paper_results/', 'results/paper_run/'),
    ('work/BAKD_reanalysis/results/', 'results/addendum4_reanalysis/'),
    ('work/BAKD_addendum5/results/', 'results/addendum5/'),
    ('work/BAKD_addendum6/results/', 'results/addendum6/'),
    ('work/BAKD_addendum7/results/', 'results/addendum7/'),
    ('work/BAKD_addendum8/results/', 'results/addendum8/'),
    ('work/BAKD_addendum9/results/', 'results/addendum9/'),
    ('work/BAKD_addendum10/results/', 'results/addendum10/'),
    ('work/BAKD_addendum11/results/', 'results/addendum11/'),
    ('work/BAKD_eval/', 'notebooks/BAKD_eval/'),
    ('work/BAKD_addendum/', 'notebooks/BAKD_addendum/'),
    ('work/BAKD_rerun42/', 'notebooks/BAKD_rerun42/'),
    ('work/BAKD_addendum3/', 'notebooks/BAKD_addendum3/'),
    ('work/BAKD_diag/', 'notebooks/BAKD_diag/'),
    ('work/BAKD_pilot/', 'notebooks/BAKD_pilot/'),
    ('work/BAKD_reanalysis/', 'notebooks/BAKD_reanalysis/'),
    ('work/BAKD_addendum5/', 'notebooks/BAKD_addendum5/'),
    ('work/BAKD_addendum6/', 'notebooks/BAKD_addendum6/'),
    ('work/BAKD_addendum7/', 'notebooks/BAKD_addendum7/'),
    ('work/BAKD_addendum8/', 'notebooks/BAKD_addendum8/'),
    ('work/BAKD_addendum9/', 'notebooks/BAKD_addendum9/'),
    ('work/BAKD_addendum10/', 'notebooks/BAKD_addendum10/'),
    ('work/BAKD_addendum11/', 'notebooks/BAKD_addendum11/'),
    ('work/BAKD_addendum12/', 'notebooks/BAKD_addendum12/'),
    ('work/BAKD_figures/', 'notebooks/BAKD_figures/'),
    ('work/FFHQ_copy/', 'notebooks/FFHQ_copy/'),
    # journal version (IEEE Access submission), its supplement, post-hoc analyses, figures and tables
    ('output/paper/journal/access/main.tex', 'paper/journal/access/main.tex'),
    ('output/paper/journal/access/main.pdf', 'paper/journal/access/main.pdf'),
    ('output/paper/journal/access/references.bib', 'paper/journal/access/references.bib'),
    ('output/paper/journal/access/latexmkrc', 'paper/journal/access/latexmkrc'),
    ('output/paper/journal/access/figures/', 'paper/journal/access/figures/'),
    ('output/paper/journal/analysis/', 'paper/journal/analysis/'),
    ('output/paper/journal/figures/', 'paper/journal/figures/'),
    ('output/paper/journal/tables/', 'paper/journal/tables/'),
    ('output/paper/journal/supplement_short.qmd', 'paper/journal/supplement_short.qmd'),
    ('output/paper/journal/supplement_short.tex', 'paper/journal/supplement_short.tex'),
    ('output/paper/journal/supplement_short.pdf', 'paper/journal/supplement_short.pdf'),
    ('output/paper/journal/references.bib', 'paper/journal/references.bib'),
]
SKIP = {'work/BAKD_eval/patch_debug_cell.py'}            # one-off debugging helper, not part of the pipeline
TEMPLATES = {'README.md': 'README.md', 'LICENSE': 'LICENSE', 'LICENSE-CC-BY-4.0.md': 'LICENSE-CC-BY-4.0.md',
             'CITATION.cff': 'CITATION.cff', 'requirements.txt': 'requirements.txt', 'gitignore.txt': '.gitignore',
             'gitattributes.txt': '.gitattributes',
             'results_README.md': 'results/README.md', 'check_paper_numbers.py': 'analysis/check_paper_numbers.py'}
BUILDERS = {'notebooks/BAKD_eval/build_notebook.py', 'notebooks/BAKD_addendum/build_addendum.py'}
GUIDES = ('.md',)                                        # notebook guides: update paths in prose (not hashed)


def target(src):
    if src in SKIP:
        return None
    for a, b in MAP:
        if src == a or (a.endswith('/') and src.startswith(a)):
            return b + src[len(a):] if a.endswith('/') else b
    return None


# 1. clear target (keep .git)
DST.mkdir(parents=True, exist_ok=True)
for p in DST.iterdir():
    if p.name != '.git':
        shutil.rmtree(p) if p.is_dir() else p.unlink()

# 2. copy tracked files
copied = []
for src in sorted(tracked):
    t = target(src)
    if t is None:
        continue
    out = DST/t
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT/src, out)
    copied.append(t)

# 3. builders: statistics now live in analysis/
for b in BUILDERS:
    p = DST/b
    s = p.read_text(encoding='utf-8')
    assert 'output/data-analysis' in s, b
    p.write_text(s.replace('output/data-analysis', 'analysis'), encoding='utf-8', newline='')

# 4. stand-alone guides: path names in prose (protocol.md / paper_intro.md are embedded by builders, so untouched)
for p in [DST/'notebooks/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md', DST/'notebooks/BAKD_addendum/ADDENDUM_GUIDE.md']:
    s = p.read_text(encoding='utf-8')
    s2 = s.replace('output/data-analysis', 'analysis').replace('input/ideas/', 'preregistration/')
    if s2 != s:
        p.write_text(s2, encoding='utf-8', newline='')

# 5. paper: local bibliography with only the cited entries
qmd = DST/'paper/main.qmd'
s = qmd.read_text(encoding='utf-8')
assert '../bibtex/references.bib' in s
qmd.write_text(s.replace('../bibtex/references.bib', 'references.bib'), encoding='utf-8', newline='')
body = s.split('\n---', 1)[1]
keys = set(re.findall(r'@([a-z][a-z0-9-]+)', body)) - set(re.findall(r'@((?:fig|tbl|sec)-[a-z0-9-]+)', body))
bib = (ROOT/'output/bibtex/references.bib').read_text(encoding='utf-8')
entries = {m.group(2): m.group(0) for m in re.finditer(r'@(\w+)\{([^,\s]+),.*?\n\}', bib, re.S)}
missing = keys - entries.keys()
assert not missing, missing
(DST/'paper/references.bib').write_text('\n\n'.join(entries[k] for k in sorted(keys)) + '\n', encoding='utf-8', newline='')

# 6. release files
for a, b in TEMPLATES.items():
    shutil.copyfile(REL/a, DST/b)

# 7. rebuild the notebooks whose builders read moved files and compare with the committed ones
#    (the pilot notebook is kept as run; its core changed later, so it is not rebuilt)
before = {p: p.read_bytes() for p in (DST/'notebooks').rglob('*.ipynb') if 'BAKD_pilot' not in p.parts}
for b in ['notebooks/BAKD_eval/build_notebook.py',
          'notebooks/BAKD_addendum/build_addendum.py', 'notebooks/BAKD_diag/build_notebook.py',
          'notebooks/BAKD_rerun42/build_rerun42.py', 'notebooks/BAKD_addendum3/build_addendum3.py']:
    subprocess.run([sys.executable, str(DST/b)], cwd=DST, check=True, capture_output=True)
changed = [str(p.relative_to(DST)) for p, data in before.items() if p.read_bytes() != data]
assert not changed, f'rebuilt notebooks differ: {changed}'

print(f'exported {len(copied)} files + {len(TEMPLATES)} release files + paper/references.bib ({len(keys)} entries)')
print('rebuilt notebooks identical:', len(before))
