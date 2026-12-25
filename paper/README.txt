CNS-MAFSI — Final Single-Column Paper Deliverables
==================================================

Contents of this folder:
  1. CNS_MAFSI_Revised_Manuscript.docx  — Editable single-column Microsoft Word manuscript
                                          (A4, 2.54 cm margins, Times New Roman 11 pt,
                                           justified, 1.15 spacing, native headings & tables)
  2. CNS_MAFSI_Single_Column.tex        — Clean single-column LaTeX source (article class)
  3. references.bib                     — 24 peer-reviewed journal articles only
                                          (23 Crossref-verified DOIs + Holm 1979 print record)
  4. CNS_MAFSI_Compiled.pdf             — Compiled PDF generated from CNS_MAFSI_Single_Column.tex
  5. figures/                           — All 15 publication-grade figures (PDF, SVG, 600 DPI PNG)
  6. CNS_MAFSI_Editing_Audit.docx       — Itemized editing, correction, and verification audit
  7. README.txt                         — This file

How to compile the LaTeX manuscript:
  Option A (Tectonic — recommended, automatic BibTeX & multi-pass):
      tectonic CNS_MAFSI_Single_Column.tex

  Option B (Standard TeX Live / MiKTeX):
      pdflatex CNS_MAFSI_Single_Column.tex
      bibtex CNS_MAFSI_Single_Column
      pdflatex CNS_MAFSI_Single_Column.tex
      pdflatex CNS_MAFSI_Single_Column.tex

Target Journal Note:
  This clean single-column template prepares the manuscript for author review prior to
  submission to Journal of Forecasting (John Wiley & Sons Ltd.). Verify live author
  instructions, figure specifications, and reference-style requirements on the official
  Wiley Online Library portal before final upload. Verify Scopus journal indexing directly
  via https://www.scopus.com/sources prior to submission.
