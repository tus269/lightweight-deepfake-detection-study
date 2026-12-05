"""Bundle the condensed journal manuscript (Quarto-generated main_short.tex) into an Overleaf-ready zip."""
import re
import shutil
import sys
from pathlib import Path

J = Path(__file__).resolve().parent
FIGS = J.parent / "figures"
OUT = Path(sys.argv[1])

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "figures").mkdir(parents=True)

tex = (J / "main_short.tex").read_text(encoding="utf-8")
for f in ("fig_icip_method", "fig_icip_pareto"):
    a = "{../figures/%s.pdf}" % f
    assert tex.count(a) == 1, a
    tex = tex.replace(a, "{figures/%s.pdf}" % f)
    shutil.copy2(FIGS / f"{f}.pdf", OUT / "figures" / f"{f}.pdf")
for f in sorted(set(re.findall(r"\{figures/(fig_[a-z0-9_]+)\.pdf\}", tex))):
    if not (OUT / "figures" / f"{f}.pdf").exists():
        shutil.copy2(J / "figures" / f"{f}.pdf", OUT / "figures" / f"{f}.pdf")
tex = tex.replace(r"\bibliography{references.bib}", r"\bibliography{references}")
assert "../" not in tex, "relative path left in main.tex"

(OUT / "main.tex").write_text(tex, encoding="utf-8", newline="\n")
shutil.copy2(J / "references.bib", OUT / "references.bib")
(OUT / "latexmkrc").write_text("$pdf_mode = 4;\n$postscript_mode = $dvi_mode = 0;\n", encoding="utf-8", newline="\n")
(OUT / "README.txt").write_text(
    "Journal paper (condensed, 10 pages, IEEEtran journal) - Overleaf bundle\n"
    "Compiler: LuaLaTeX (Menu > Settings > Compiler; latexmkrc also selects it).\n"
    "Main document: main.tex. Bibliography: references.bib with IEEEtran.bst (shipped with TeX Live).\n"
    "Generated from output/paper/journal/main_short.qmd via Quarto; edit the .qmd and rebuild to keep sources in sync.\n",
    encoding="utf-8", newline="\n")
print("bundle written to", OUT)
