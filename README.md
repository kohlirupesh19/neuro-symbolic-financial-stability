# Neuro-Symbolic Multi-Agent Intelligence Framework for Causal Systemic Risk Propagation, Contagion Modelling and Adaptive Financial Stability Optimisation

**CNS-MAFSI** (**C**ausal **N**euro-**S**ymbolic **M**ulti-**A**gent **F**inancial **S**tability **I**ntelligence) is a reproducible, simulation-driven research framework for modeling systemic financial risk, interbank contagion, liquidity fire-sale feedback, and constrained adaptive macroprudential intervention.

## Key Features
- **Module A (`src/causal_graph/`)**: Dynamic directed causal financial knowledge graph `G_t = (V, E_t, W_t)` built with NetworkX across 60 synthetic institutions (8 entity types) and 787 weighted directed edges separating `558` causal/contractual links from `229` statistical correlation links.
- **Module B (`src/symbolic_reasoning/`)**: Interpretable financial rule engine encoding 8 Basel III / macroprudential rules (CET1 capital, LCR, leverage, large exposures, default propagation, liquidity shortage, market stress, HHI concentration) plus a differentiable PyTorch constraint penalty (`DifferentiableSymbolicLoss`).
- **Module C (`src/agents/`)**: Five independent, communicating agents (`MacroFinancialShockAgent`, `InstitutionalVulnerabilityAgent`, `ContagionPropagationAgent`, `MarketLiquidityAgent`, `AdaptivePolicyAgent`) exchanging typed `AgentMessage` records over a synchronous `MessageBus`.
- **Module D (`src/models/`)**: Multi-task Temporal Graph Neural Network (`CNSTGNN`: Causal GAT + GRU + symbolic constraint regularization) predicting default probability, systemic vulnerability, expected contagion loss ratio, liquidity stress, and system-wide instability simultaneously.
- **Module E (`src/optimisation/`)**: Constrained Model-Predictive Control (SLSQP) optimiser minimizing `J = α L_systemic + β L_contagion + γ C_intervention + δ L_liquidity` subject to regulatory, liquidity, exposure, and budget constraints — benchmarked against static rules, centrality heuristics, and a contextual RL policy.

## Hybrid Dataset (172,800 Institution-Time Observations)
- **Real public macroeconomic data**: 299 monthly observations (2001–2025) downloaded from FRED (St. Louis Fed): `CPIAUCSL`, `FEDFUNDS`, `UNRATE`, `GDPC1`, `VIXCLS`, `BAMLH0A0HYM2`, `TB3MS` (`data/raw/PROVENANCE.json`).
- **Synthetic financial network**: 60 scenarios × 48 monthly steps × 60 synthetic institutions = **172,800 institution-time rows** (`is_synthetic=True`). Train/Val/Test splits are strictly **scenario-disjoint** (32 / 14 / 14 scenarios).

## Quick Start
```bash
pip install -r requirements.txt

# 1. Fetch public FRED macroeconomic data (already cached in data/raw/)
PYTHONPATH=. python3 src/data_generation/fetch_public_data.py

# 2. Generate 172,800-row hybrid systemic-risk dataset
PYTHONPATH=. python3 src/data_generation/generate_dataset.py

# 3. Run unit tests
PYTHONPATH=. python3 tests/test_core.py

# 4. Run 10 simulation experiments, policy optimisation, ablations, and sensitivity sweeps
PYTHONPATH=. python3 simulations/run_experiments.py

# 5. Train & evaluate predictive baselines + CNS-MAFSI TGNN + statistical tests
PYTHONPATH=. python3 experiments/train_and_evaluate.py

# 6. Generate all 15 research-grade figures (PNG + PDF)
PYTHONPATH=. python3 experiments/generate_figures.py
```

## Repository Structure
- `configs/` — YAML configurations for dataset, model, and experiments
- `data/raw/`, `data/processed/`, `data/synthetic/`, `data/DATA_DICTIONARY.md` — Data, provenance, and schema
- `src/` — Modular implementation of Modules A–E, contagion engine, and evaluation metrics
- `simulations/` — 10-experiment systemic-risk simulation suite
- `experiments/` — Training, benchmarking, ablation, and figure-generation pipelines
- `models/` — Saved model weights and `model_card.md`
- `results/` — Metrics JSONs, CSV tables, statistical tests, and 15 PNG/PDF figures
- `paper/` — Complete LaTeX source, bibliography, and compiled conference PDF
- `tests/` — Unit and integration tests

## Research Integrity & Limitations
All synthetic institutions are clearly labeled (`is_synthetic=True`). No real bank names or confidential supervisory records are used. Simulation findings demonstrate methodological behavior under stated structural assumptions and do not constitute real-world regulatory validation.

## License
MIT License.
