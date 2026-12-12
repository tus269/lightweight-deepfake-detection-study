Overleaf Upload Bundle (Q1 Journal Revision)
==========================================

Main file:        main.tex
Document class:   IEEEtran (journal, 13 pages compiled)
Compiler:         LuaLaTeX (configured automatically via latexmkrc: $pdf_mode = 4)
Bibliography:     references.bib (BibTeX, IEEEtran style; 63 cited references)
Figures folder:   figures/ (8 vector/composite PDFs:
                    fig_icip_method.pdf, fig_perdataset.pdf, fig_replication.pdf,
                    fig_cohorts.pdf, fig_df26.pdf, fig_df40_small.pdf,
                    fig_icip_pareto.pdf, fig_qualitative.pdf)

Overleaf settings:
- Set Menu -> Compiler to "LuaLaTeX" if latexmkrc is overridden (needed for fontspec/TeX Gyre Termes).
- Expected build output: 13 pages, 0 undefined references/citations, 0 Overfull \hbox warnings.

Companion files (outside this Overleaf main-paper zip):
- ../supplement_short.pdf (9-page Supplementary Material, Tables S1-S18, Figures S1-S3)
- ../analysis/q1_reanalysis.py and q1_reanalysis.json (reproducible mixed-effects, multiplicity, and confound-adjustment checks)
