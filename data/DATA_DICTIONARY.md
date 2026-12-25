# Data Dictionary — CNS-MAFSI Hybrid Systemic Risk Dataset

## Important Disclosure & Observation Counting
- **Total rows (institution-time observations):** `172,800`
- **Structure:** `60 independent scenarios × 48 monthly time steps × 60 synthetic institutions`
- **Real public data:** `299` monthly macroeconomic observations sourced from FRED (St. Louis Fed) saved in `data/raw/` and merged in `data/processed/fred_macro_monthly.csv` (see `data/raw/PROVENANCE.json`). Note: the publicly downloadable `BAMLH0A0HYM2` CSV on FRED covers a ~2-year trailing window (536 daily rows), so earlier months are backfilled with the earliest available observation.
- **Synthetic financial network:** All 60 institutions (`CB_01`–`LP_06`) and their bilateral exposures are **explicitly synthetic** (`is_synthetic=True`), calibrated against published Basel III regulatory ratios. No real bank names or confidential supervisory data are used.
- **Leakage prevention:** Train (`36` scenarios, `103,680` rows), Validation (`12` scenarios, `34,560` rows), and Test (`12` scenarios, `34,560` rows) are strictly scenario-disjoint and stratified across all 7 stress regimes.

## Panel Schema (`data/processed/cns_mafsi_panel.parquet`)

| Column | Type | Category | Description |
|---|---|---|---|
| `scenario_id` | int | Index | Independent scenario identifier (0–59) |
| `step` | int | Index | Monthly time step within scenario (0–47) |
| `institution_id` | int | Index | Synthetic institution node ID (0–59) |
| `split` | str | Split | `train`, `val`, or `test` (scenario-disjoint) |
| `regime` | str | Scenario | One of 7 stress regimes |
| `entity_type` | int | Static | Entity category (0=Commercial Bank, ..., 7=Liquidity Provider) |
| `tier` | int | Static | Network tier (0=periphery, 1=mid, 2=core) |
| `is_synthetic` | bool | Provenance | Always `True` for synthetic institutions |
| `inflation_yoy` | float | Macro | Year-over-year CPI inflation (%) |
| `fed_funds` | float | Macro | Policy interest rate (%) |
| `unemployment` | float | Macro | Unemployment rate (%) |
| `gdp_growth_yoy` | float | Macro | Year-over-year real GDP growth (%) |
| `vix` | float | Market | Implied volatility index (points) |
| `hy_spread` | float | Market | High-yield credit OAS (%) |
| `rate_change_1m` | float | Macro | Monthly policy rate change (percentage points) |
| `market_stress_z` | float | Market | Standardized VIX z-score |
| `volatility_regime` | int | Market | 0=Normal, 1=Elevated (VIX>=20), 2=Crisis (VIX>=32) |
| `macro_shock_intensity` | float | Macro | Composite macro shock index |
| `assets` | float | Institutional | Total balance-sheet assets (synthetic units) |
| `equity` | float | Institutional | Tier-1 equity capital |
| `capital_ratio` | float | Institutional | CET1-proxy capital ratio (`equity / RWA`) |
| `leverage_ratio` | float | Institutional | Tier-1 leverage ratio (`equity / assets`) |
| `liquidity_ratio` | float | Institutional | LCR proxy (`liquid_assets / short_term_liab`) |
| `liquid_assets` | float | Liquidity | High-quality liquid assets |
| `short_term_liab` | float | Liquidity | Short-term runnable liabilities |
| `max_single_exposure_ratio` | float | Credit | Largest single counterparty exposure / equity |
| `in_degree` | float | Network | Normalized in-degree in `G_t` |
| `out_degree` | float | Network | Normalized out-degree in `G_t` |
| `pagerank` | float | Network | Scaled weighted PageRank |
| `betweenness` | float | Network | Normalized undirected betweenness centrality |
| `hhi_concentration` | float | Network | Counterparty exposure Herfindahl-Hirschman Index |
| `centrality` | float | Network | Composite systemic importance score |
| `total_out_exposure` | float | Network | Total outgoing exposure weight |
| `total_in_exposure` | float | Network | Total incoming exposure weight |
| `funding_withdrawal` | float | Liquidity | Simulated monthly funding outflows |
| `funding_gap_ratio` | float | Liquidity | Unfunded withdrawal gap / short-term liabilities |
| `liquidity_stress` | float | Liquidity | Liquidity stress index in `[0, 1]` |
| `symbolic_risk_score` | float | Symbolic | Interpretable rule-engine score (Rules R1–R8) in `[0, 1]` |
| `direct_loss` | float | Contagion | First-order shock + counterparty default losses |
| `indirect_loss` | float | Contagion | Second-order DebtRank distress transmission losses |
| `fire_sale_loss` | float | Contagion | Mark-to-market forced-liquidation losses |
| `contagion_loss` | float | Contagion | Total loss (`direct + indirect + fire_sale`) |
| `contagion_loss_ratio` | float | Contagion | `contagion_loss / equity` (clipped to 1.5) |
| `cascade_depth` | int | Contagion | Maximum propagation rounds in step `t` |
| `price_discount` | float | Market | Endogenous fire-sale asset price discount |
| `capital_injection` | float | Policy | Capital support allocated by Policy Agent |
| `liquidity_support` | float | Policy | Liquidity support allocated by Policy Agent |
| `exposure_cap_factor` | float | Policy | Counterparty exposure cap multiplier |
| `default_event` | int | Outcome | Institution default state at step `t` (0/1) |
| `new_default` | int | Outcome | Newly defaulted indicator at step `t` (0/1) |
| `systemic_vulnerability` | float | Outcome | Systemic vulnerability score at step `t` |
| `system_instability` | float | Outcome | System-wide instability index at step `t` |
| `target_default_next` | int | Target | 1-step-ahead default indicator (`t+1`) |
| `target_vuln_next` | float | Target | 1-step-ahead systemic vulnerability (`t+1`) |
| `target_loss_ratio_next` | float | Target | 1-step-ahead contagion loss ratio (`t+1`) |
| `target_liq_stress_next` | float | Target | 1-step-ahead liquidity stress (`t+1`) |
| `target_sys_instab_next` | float | Target | 1-step-ahead system instability (`t+1`) |
