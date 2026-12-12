# IEEE Access submission checklist

## Done
- [x] Manuscript in the IEEE Access LaTeX template (`main.tex`, pdfLaTeX): 15 pages, no undefined references.
- [x] Abstract: one paragraph, 150–250 words, no abbreviations or citations.
- [x] Keywords: alphabetical, 3–10 terms.
- [x] Funding footnote: "This work received no external funding."
- [x] Acknowledgment section omitted (nothing to acknowledge; no AI-use statement, by author decision).
- [x] Supplementary Material: `../supplement_short.pdf` (10 pages, Tables S1–S20).
- [x] Overleaf/source bundle: `../main_access_overleaf.zip`, tested in a clean folder.
- [x] Cover letter draft: `cover_letter.md`.

## Author input still needed
- [ ] Author names, in order; affiliation(s) with city and country; e-mail of every author.
- [ ] Corresponding author (`\corresp`).
- [ ] One biography per author: degrees (field, institution, year), current position, research interests. Photos are optional at submission.
- [ ] ORCID iDs (asked for in the submission system).
- [ ] Supplement author line (`supplement_short.qmd`, line 3, now "Anonymous Authors").
- [ ] Cover letter: corresponding author signature; confirm the no-conflict sentence.

## In the submission system (author does this)
- [ ] Check the current author guidelines on ieeeaccess.ieee.org for the required upload items (for example, a graphical abstract) and the article processing charge.
- [ ] Upload: the manuscript PDF, the source zip, the supplement PDF and the cover letter.
- [ ] Suggest or oppose reviewers if you want to.
- [ ] Update https://github.com/tus269/lightweight-deepfake-detection before submission: it was last pushed on 2026-12-02 and holds addenda 1-3 only. Add addenda 4-12, the DF26 lock and audit, the review reanalysis scripts, and refresh the README results (it still shows the S1-only KD verdict).

## After the first decision
- Run Addendum 12 (`work/BAKD_addendum12`, about 14 T4 hours; pre-specification committed in 24c838c). Use the results in the response to reviewers.
