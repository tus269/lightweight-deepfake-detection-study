IEEE Access upload bundle
=========================

Main file:      main.tex  (class: ieeeaccess.cls from the IEEE Access LaTeX template, May 2026)
Compiler:       pdfLaTeX + BibTeX (latexmkrc sets $pdf_mode = 1). On Overleaf choose Menu -> Compiler -> pdfLaTeX.
Bibliography:   references.bib with IEEEtran.bst
Figures:        figures/ (8 PDFs)
Template files: ieeeaccess.cls, IEEEtran.cls, IEEEtran.bst, spotcolor.sty, *.fd, *.pfb, *.tfm, *.map, logo PNGs

Expected build: 14 pages, no undefined references. The two 9.3 pt overfull warnings at \maketitle and the
"\output is active" overfull warnings also appear in the unmodified IEEE Access sample and come from the class.

Before submission, fill the TODO placeholders in main.tex: author list, affiliations, e-mail, funding footnote,
acknowledgment, and one biography per author (IEEE Access requires biographies for all authors).

Supplementary Material: ../supplement_short.pdf (10 pages, Tables S1-S20, Figures S1-S3).
