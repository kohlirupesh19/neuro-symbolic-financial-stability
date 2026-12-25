# Model Card — CNS-MAFSI

## Model Overview
- **Name:** Causal Neuro-Symbolic Multi-Agent Financial Stability Intelligence (`CNS-MAFSI`)
- **Primary Predictive Backbone:** `CNSTGNN` (2-layer multi-head Causal Graph Attention Network + 1-layer GRU temporal encoder + 5 multi-task prediction heads + differentiable Basel III symbolic constraint loss)
- **Primary Control Module:** Constrained SLSQP Model-Predictive Control (`StabilityOptimiser`)
- **Saved Checkpoint:** `models/cns_mafsi_tgnn.pt`

## Intended Use
Academic research and reproducible stress-testing simulation for:
1. One-step-ahead institutional default risk and systemic vulnerability forecasting.
2. Counterfactual contagion, liquidity fire-sale, and macro-shock propagation analysis.
3. Evaluating budget-constrained macroprudential intervention policies.

## Out-of-Scope / Misuse Warnings
- **Not** certified for live regulatory capital allocation, supervisory stress tests, or investment trading.
- Trained on a **hybrid dataset** combining real US FRED macroeconomic indicators with **synthetic bilateral interbank exposures**. Real supervisory balance-sheet calibration is required before institutional deployment.

## Training Data & Splits
- `172,800` institution-time observations (`60` scenarios × `48` steps × `60` synthetic institutions).
- Strictly scenario-disjoint splits: Train `32` scenarios (`92,160` rows), Validation `14` scenarios (`40,320` rows), Test `14` scenarios (`40,320` rows).
- Scalers fit strictly on training split; decision thresholds selected strictly on validation split.

## Limitations & Failure Modes
1. **Default persistence:** Because insolvency (`equity == 0`) is near-absorbing in panel trajectories, full-panel next-step default classification achieves very high AUC across all model families; pre-default early-warning evaluation is therefore essential and explicitly discussed in the manuscript.
2. **Extreme tail budget exhaustion:** In `exp10_extreme_stress_recovery` (severity `1.65`, `+450 bps` rate shock, `22%` withdrawals), an `8%` fiscal budget cap cannot prevent widespread defaults (`1.000`).
3. **Assumed causal edges:** Contractual edge directions represent domain-assumed structural channels, not empirically discovered causal graphs from supervisory loan-level data.
