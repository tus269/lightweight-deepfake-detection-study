"""Bundle the ICIP manuscript (Quarto-generated main.tex) into an Overleaf-ready folder."""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the output/ folder
ICIP = ROOT / "paper" / "icip"
OUT = Path(sys.argv[1])

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "figures").mkdir(parents=True)

tex = (ICIP / "main.tex").read_text(encoding="utf-8")


def rep(a, b, n=1):
    global tex
    assert tex.count(a) == n, (a, tex.count(a))
    tex = tex.replace(a, b)


# Times New Roman is not installed on Overleaf; TeX Gyre Termes is the metric-compatible Times clone.
rep(r"\setmainfont[]{Times New Roman}", r"\setmainfont[]{TeX Gyre Termes}")
rep("\\usepackage{spconf}\n\\setmainfont{Times New Roman}", "\\usepackage{spconf}\n\\setmainfont{TeX Gyre Termes}")
for f in ("fig_icip_method", "fig_icip_effects", "fig_icip_pareto"):
    rep("{../figures/%s.pdf}" % f, "{figures/%s.pdf}" % f)
    shutil.copy2(ROOT / "paper" / "figures" / f"{f}.pdf", OUT / "figures" / f"{f}.pdf")
rep(r"\bibliography{../../bibtex/references.bib}", r"\bibliography{references}")
assert "../" not in tex, "relative path left in main.tex"

(OUT / "main.tex").write_text(tex, encoding="utf-8", newline="\n")
shutil.copy2(ROOT / "bibtex" / "references.bib", OUT / "references.bib")
shutil.copy2(ICIP / "spconf.sty", OUT / "spconf.sty")
shutil.copy2(ICIP / "IEEEbib.bst", OUT / "IEEEbib.bst")
# Overleaf reads latexmkrc; pdf_mode 4 = LuaLaTeX (needed for fontspec/unicode-math).
(OUT / "latexmkrc").write_text("$pdf_mode = 4;\n$postscript_mode = $dvi_mode = 0;\n", encoding="utf-8", newline="\n")
(OUT / "README.txt").write_text(
    "ICIP 2027 submission - Overleaf bundle\n"
    "Compiler: LuaLaTeX (Menu > Settings > Compiler; latexmkrc also selects it).\n"
    "Main document: main.tex. Bibliography: references.bib with IEEEbib.bst. Template: spconf.sty.\n"
    "Generated from output/paper/icip/main.qmd via Quarto; edit the .qmd and rebuild to keep sources in sync.\n",
    encoding="utf-8", newline="\n")
print("bundle written to", OUT)
