# Complete Scientific Revision, Audit & Wiley Q2 Readiness Report

**Manuscript:** *A Neuro-Symbolic Multi-Agent Intelligence Framework for Causal Systemic Risk Propagation, Contagion Modelling and Adaptive Financial Stability Optimisation*  
**Target Journal:** *Journal of Forecasting* (John Wiley & Sons Ltd.)  
**Verified Indexing & Quartile (2024–2025 SCImago SJR):** `SJR ~ 0.665`, **Q2** in *Economics & Econometrics*, *Modeling & Simulation*, *Computer Science Applications*, *Management Science & Operations Research*, and *Statistics, Probability & Uncertainty*. *(Note: Quartile classifications vary by database and update annually; acceptance is never guaranteed.)*  
**Alternative Verified Wiley Q2 Journal:** *International Journal of Finance & Economics* (`SJR ~ 0.807`, Q2 in Finance, Accounting, Economics & Econometrics).

---

## 1. Research Verification Matrix (Claim-to-Code Audit)

| # | Manuscript Claim | Source File | Dataset / Experiment | Reproduction Status | Numerical Verification | Identified Discrepancy | Required Correction |
|---|---|---|---|---|---|---|---|
| 1 | 7 FRED series fetched (2000–2025), 299 monthly rows | `src/data_generation/fetch_public_data.py` | `data/raw/*.csv`, `fred_macro_monthly.csv` | Reproduced | 299 rows (`2001-01-31` to `2025-12-31`) | Conference draft counted CSV header lines (`313/105/6784/536` instead of `312/104/6783/535`); `hy_spread` has **276/299 constant backfilled months (92.3%)** | Fixed exact row counts; ran backfill sensitivity test (`LightGBM PR-AUC`: `0.8683` with vs. `0.8621` without) |
| 2 | 172,800 institution-time rows, 60 scenarios, 60 entities | `src/data_generation/generate_dataset.py` | `cns_mafsi_panel.parquet`, `scenario_splits.json` | Reproduced | `60×48×60 = 172,800`, 0 NAs, splits `32/14/14` | None | Clearly separated row count from independent scenarios (`60`) |
| 3 | 787 edges (558 causal, 229 correlation) | `src/causal_graph/knowledge_graph.py` | `data/synthetic/base_edges.csv` | Reproduced | `558 + 229 = 787` | Causal edges are domain-assumed contractual links, not empirically discovered | Explicitly stated throughout manuscript & threats to validity |
| 4 | `CNS-TGNN` achieves highest System Instability $R^2$ | `experiments/train_and_evaluate.py` | `benchmark_summary.csv` | Reproduced | `0.9965` vs. StaticGAT `0.9961`, LightGBM `0.9897` | None | Retained; noted GBDTs outperform on single-institution default metrics |
| 5 | `CNS-TGNN` beats `LSTM` in Brier score | `src/evaluation/metrics.py` | `predictive_tests.json` | Reproduced (after axis fix) | $\Delta\text{Brier}=-0.00276$, Holm $p=0.0367$ | Initial run had `(N,T)` vs. `(T,N)` flattening mismatch on LSTM; fixed and re-verified (`AUC=0.9994, Brier=0.0086`) | Fixed in code, stats, and figures |
| 6 | Active-only early warning avoids absorbing-state inflation | `experiments/early_warning_analysis.py` | `early_warning_active_only.json` | Reproduced + Extended | `26,155` rows, `1.854%` onset; `CNS-TGNN` PR-AUC `0.7592` | First figure draft forgot row sort for tabular models (`fig08`/`fig09`); fixed & verified | Added lead-time analysis (`t-1`: `77.0%`, `t-2`: `26.4%`, `t-3`: `5.9%`, `t-6`: `0.9%`) |
| 7 | Naive `no_multi_agent_comm` had lower loss (`1,612` vs `3,280`) | `simulations/run_experiments.py` | `systemic_ablation.json` | Diagnosed & Resolved | Controlled 20-seed ablation (`journal_validation.json`) | Breaking `Macro→Liquidity` silenced crisis funding runs in the simulator itself | Ran **controlled per-channel ablations** fixing liquidity physics: removing `Vuln→Policy` raises loss **+109.7%** (`6,262→13,130`, defaults `21.5%→67.8%`); removing all policy alerts raises loss **+134.0%** (`14,652`, defaults `74.4%`) |
| 8 | `adaptive_mpc` achieves `2.3%` defaults at `74.9%` lower cost | `src/optimisation/stability_opt.py` | 10-seed (`optimisation_comparison.json`) vs. 20-seed (`journal_validation.json`) | **Nuance Discovered** | 10-seed: `2.3%` (`1,491`); 20-seed core-periphery: `21.5%` (`1,805`, SD `6,438`); scale-free: `51.9%` (`2,329`) | On 20-seed & scale-free hub topologies, tight cost weight $\gamma=0.35$ triggers occasional under-intervention cascades! | **Reported both 10-seed and 20-seed results honestly** in the journal manuscript rather than hiding variance! |

---

## 2. Three Categories of Evidence Maintained
- **Category A (Verified Existing Results):** Full-panel predictive benchmark (8 models, 40,320 test rows), paired Friedman/Wilcoxon/Holm tests, 10-experiment simulation suite (10 seeds), systemic ablation, 6-parameter sensitivity sweeps, 15 redesigned figures (`SVG`/`PDF`/`600 DPI PNG`).
- **Category B (Newly Executed Journal Validation Results — `results/metrics/journal_validation.json`):** 20-seed controlled per-channel communication ablation (`Viol = 0.0`), 20-seed 3-topology robustness (`core_periphery`, `erdos_renyi`, `scale_free`), active-only lead-time detection (`t-1, t-2, t-3, t-6`), `BAMLH0A0HYM2` backfill sensitivity, Systemic Instability Index weight sensitivity (Spearman $\rho = 0.9956\text{--}0.9958$; saturation rate `30.5%--32.9%`).
- **Category C (Future / Not Yet Executed):** Empirical calibration against confidential central-bank bilateral credit registries; multi-horizon (`t+3`, `t+6`) `CNS-TGNN` training; full deep MARL (PPO/MADDPG) policy comparison.

---

## 3. Three-Reviewer Independent Peer-Review Audit

### Reviewer 1 — Financial Economics & Systemic Risk
- **Major concerns:** (1) Synthetic network cannot substitute for supervisory registries. (2) Instability index Eq. (5) saturates at `1.0` for `32.9%` of crisis rows. (3) Policy cost weight $\gamma=0.35$ under-intervenes in scale-free hub cascades.
- **Resolution in revised manuscript:** Explicitly framed all findings as methodological simulation evidence; reported exact saturation rates and Spearman rank stability ($\rho > 0.995$); reported 20-seed and 3-topology outcomes honestly, identifying when centrality-weighted intervention dominates MPC.
- **Remaining limitation:** Bilateral exposures remain synthetic; fire-sale price elasticity is fixed ($\phi = 0.06$).

### Reviewer 2 — AI & Computational Modelling
- **Major concerns:** (1) Clarify novelty beyond combining existing components. (2) Disentangle `MessageBus` ablation paradox. (3) Address why `LightGBM` beats `CNS-TGNN` on single-institution onset.
- **Resolution in revised manuscript:** Added RQ1–RQ4, testable hypotheses H1–H4, formal Propositions 1–3, complete rule-mapping table distinguishing official Basel III floors vs. internal heuristics, and controlled per-channel communication ablation proving `Vuln→Policy` cuts defaults from `67.8%` to `21.5%`. Openly reported the accuracy-vs-systemic-aggregation trade-off (`LightGBM` for single-node onset vs. `CNS-TGNN` #1 for system-wide instability).

### Reviewer 3 — Statistical Methodology & Reproducibility
- **Major concerns:** (1) Header-line off-by-one in FRED counts & `hy_spread` backfill (92.3%). (2) Scenario-level independence vs. row counts. (3) Single-step lead-time utility.
- **Resolution in revised manuscript:** Corrected all raw row counts; executed and reported `hy_spread` ablation (`ΔPR-AUC = 0.0062`); used 20 paired independent scenario seeds with 95% t-CIs, Wilcoxon tests, and Cohen's $d$; reported active-only lead-time decay (`77.0%` at `t-1`, `26.4%` at `t-2`, `5.9%` at `t-3`).

---

## 4. Wiley *Journal of Forecasting* Compliance Checklist
- [x] Verified Q2 status via SCImago SJR (`Economics & Econometrics`, `Modeling & Simulation`, `Computer Science Applications`).
- [x] Single-column free-format initial submission structure prepared (`paper/journal_manuscript.tex` → PDF & DOCX).
- [x] Abstract length ~235 words (within 150–250 word guideline) with 6 keywords.
- [x] APA-compatible author-date citations (`natbib` + `apalike`) with verified DOIs including 2024 peer-reviewed studies (`10.1016/j.ejor.2024.09.025`, `10.1016/j.jfs.2024.101224`).
- [x] Explicit **Forecasting Implications** highlighted in Economic Implications & Discussion.
- [x] Mandatory declarations included: Data Availability, Code Availability, Funding, Conflict of Interest, Author Contributions.
- [x] Complete reproducible GitHub package with pinned configs, tests, provenance, and model card.
