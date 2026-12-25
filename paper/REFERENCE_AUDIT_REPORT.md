# Scholarly Reference Audit & Strict Journal-Only Verification Report

**Manuscript:** *A Neuro-Symbolic Multi-Agent Intelligence Framework for Causal Systemic Risk Propagation, Contagion Modelling and Adaptive Financial Stability Optimisation*  
**Eligibility Policy:** **Strict peer-reviewed journal articles only.** All conference papers, workshop papers, preprints, books, and working papers are excluded from `paper/references.bib`.  
**Verification Method:** Live machine verification via the Crossref Works API (`https://api.crossref.org/works/<DOI>`), confirming `type == "journal-article"`, exact title, complete author list, journal title, publication year, volume/issue/page, and DOI metadata.  
**Scopus Disclosure:** Direct `scopus.com/sources` lookup requires authenticated browser access and cannot be verified headlessly; journal-level Scopus indexing is therefore labeled honestly for manual confirmation prior to submission rather than fabricated.

## 1. Retained Journal-Only Bibliography (`paper/references.bib`)

| Key | Research Domain | Journal | Year | DOI | Verification Status |
|---|---|---|---|---|---|
| `eisenberg2001systemic` | Systemic Risk & Clearing | Management Science | 2001 | `10.1287/mnsc.47.2.236.9835` | VERIFIED (Crossref `journal-article`) |
| `cifuentes2005liquidity` | Liquidity & Fire Sales | Journal of the European Economic Association | 2005 | `10.1162/jeea.2005.3.2-3.556` | VERIFIED (Crossref `journal-article`) |
| `brunnermeier2009deciphering` | Systemic Financial Crisis | Journal of Economic Perspectives | 2009 | `10.1257/jep.23.1.77` | VERIFIED (Crossref `journal-article`) |
| `gai2010contagion` | Financial Networks & Contagion | Proceedings of the Royal Society A: Mathematical, Physical and Engineering Sciences | 2010 | `10.1098/rspa.2009.0410` | VERIFIED (Crossref `journal-article`) |
| `battiston2012debtrank` | DebtRank & Distress | Scientific Reports | 2012 | `10.1038/srep00541` | VERIFIED (Crossref `journal-article`) |
| `billio2012econometric` | Connectedness Networks | Journal of Financial Economics | 2012 | `10.1016/j.jfineco.2011.12.010` | VERIFIED (Crossref `journal-article`) |
| `acemoglu2015systemic` | Financial Networks & Stability | American Economic Review | 2015 | `10.1257/aer.20130456` | VERIFIED (Crossref `journal-article`) |
| `adrian2016covar` | Systemic Risk Measurement | American Economic Review | 2016 | `10.1257/aer.20120555` | VERIFIED (Crossref `journal-article`) |
| `glasserman2016contagion` | Contagion Modelling | Journal of Economic Literature | 2016 | `10.1257/jel.20151228` | VERIFIED (Crossref `journal-article`) |
| `acharya2017measuring` | Systemic Risk Measurement | Review of Financial Studies | 2017 | `10.1093/rfs/hhw088` | VERIFIED (Crossref `journal-article`) |
| `cerutti2017macropru` | Macroprudential Regulation | Journal of Financial Stability | 2017 | `10.1016/j.jfs.2017.07.001` | VERIFIED (Crossref `journal-article`) |
| `bookstaber2018agent` | Multi-Agent Financial Sim. | Journal of Economic Interaction and Coordination | 2018 | `10.1007/s11403-017-0188-1` | VERIFIED (Crossref `journal-article`) |
| `galema2021cb` | Central Bank Intervention | Journal of Financial Stability | 2021 | `10.1016/j.jfs.2021.100881` | VERIFIED (Crossref `journal-article`) |
| `wu2021gnnsurvey` | Graph Neural Networks | IEEE Transactions on Neural Networks and Learning Systems | 2021 | `10.1109/TNNLS.2020.2978386` | VERIFIED (Crossref `journal-article`) |
| `badreddine2022ltn` | Neuro-Symbolic AI | Artificial Intelligence | 2022 | `10.1016/j.artint.2021.103649` | VERIFIED (Crossref `journal-article`) |
| `garcez2023neurosymbolic` | Neuro-Symbolic AI | Artificial Intelligence Review | 2023 | `10.1007/s10462-023-10448-w` | VERIFIED (Crossref `journal-article`) |
| `pang2023firesales` | Fire-Sale Contagion | Journal of Banking & Finance | 2023 | `10.1016/j.jbankfin.2023.106989` | VERIFIED (Crossref `journal-article`) |
| `roberts2023liquidity` | Liquidity Regulation (Basel III) | Journal of Banking & Finance | 2023 | `10.1016/j.jbankfin.2023.107007` | VERIFIED (Crossref `journal-article`) |
| `zandi2024attention` | Temporal/Multilayer GNN | European Journal of Operational Research | 2025 | `10.1016/j.ejor.2024.09.025` | VERIFIED (Crossref `journal-article`) |
| `franch2024temporal` | Temporal Networks & Contagion | Journal of Financial Stability | 2024 | `10.1016/j.jfs.2024.101224` | VERIFIED (Crossref `journal-article`) |
| `sadeghi2025causal` | Causal Time-Series Discovery | International Journal of Data Science and Analytics | 2025 | `10.1007/s41060-024-00679-7` | VERIFIED (Crossref `journal-article`) |
| `hochreiter1997lstm` | Sequence Learning Baseline | Neural Computation | 1997 | `10.1162/neco.1997.9.8.1735` | VERIFIED (Crossref `journal-article`) |
| `breiman2001rf` | Random Forest Baseline | Machine Learning | 2001 | `10.1023/A:1010933404324` | VERIFIED (Crossref `journal-article`) |
| `holm1979simple` | Statistical Validation | Scandinavian Journal of Statistics | 1979 | None assigned (print record) | PARTIALLY VERIFIED (journal record; no Crossref DOI) |

## 2. Excluded Non-Journal Sources (Removed from Bibliography)

| Removed Key | Original Venue / Type | Exclusion Reason |
|---|---|---|
| `velickovic2018gat` | ICLR 2018 (Conference) | Prohibited: conference proceedings paper |
| `hamilton2017graphsage` | NeurIPS 2017 (Conference) | Prohibited: conference proceedings paper |
| `rossi2020tgn` | ICML 2020 Workshop | Prohibited: workshop paper |
| `chen2016xgboost` | ACM SIGKDD 2016 (Conference) | Prohibited: conference proceedings paper |
| `ke2017lightgbm` | NeurIPS 2017 (Conference) | Prohibited: conference proceedings paper |
| `pearl2009causality` | Cambridge Univ. Press (Book) | Prohibited: book (non-journal) |
| `basel2017bcbs` | BIS Regulatory Standard | Not a peer-reviewed journal article; referenced in prose as an official regulatory primary source |

## 3. Cross-Check Summary
- **Total journal articles in `paper/references.bib`:** 24
- **Conference papers / workshops / preprints / books included:** **0**
- **Fabricated DOIs:** **0**
- **Live Crossref-verified journal articles:** 23 / 23 (plus `holm1979simple` foundational print record with no assigned DOI)
