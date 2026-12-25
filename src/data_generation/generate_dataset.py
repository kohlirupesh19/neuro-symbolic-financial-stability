"""Hybrid Dataset Generator for CNS-MAFSI (172,800 institution-time observations).

Combines:
  Part A: Real public macroeconomic time series from FRED (St. Louis Fed)
          saved in data/processed/fred_macro_monthly.csv.
  Part B: Synthetic, Basel-III-calibrated heterogeneous financial network
          (60 institutions x 48 monthly steps x 60 scenarios = 172,800 rows).

All synthetic institution records are explicitly tagged `is_synthetic=True`.
No real bank names or confidential supervisory data are used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import yaml

from src.agents.agents import (
    AdaptivePolicyAgent,
    ContagionPropagationAgent,
    InstitutionalVulnerabilityAgent,
    MacroFinancialShockAgent,
    MarketLiquidityAgent,
)
from src.agents.protocol import MessageBus
from src.causal_graph.knowledge_graph import (
    build_base_causal_graph,
    build_exposure_matrices,
    build_institution_registry,
    compute_network_metrics,
)
from src.optimisation.stability_opt import StabilityOptimiser
from src.symbolic_reasoning.rule_engine import FinancialRuleEngine


def _regime_params(regime: str) -> Dict[str, Any]:
    """Define shock profile and policy setting for each of the 7 stress regimes."""
    profiles = {
        "normal": {
            "macro_shock_scale": 0.25,
            "idiosyncratic_shock_prob": 0.015,
            "idiosyncratic_shock_mag": 0.04,
            "withdrawal_base": 0.005,
            "rate_add": 0.0,
            "vix_add": 0.0,
            "policy_mode": "none",
        },
        "moderate_stress": {
            "macro_shock_scale": 0.70,
            "idiosyncratic_shock_prob": 0.035,
            "idiosyncratic_shock_mag": 0.09,
            "withdrawal_base": 0.025,
            "rate_add": 0.8,
            "vix_add": 7.0,
            "policy_mode": "none",
        },
        "severe_market_stress": {
            "macro_shock_scale": 1.25,
            "idiosyncratic_shock_prob": 0.055,
            "idiosyncratic_shock_mag": 0.14,
            "withdrawal_base": 0.055,
            "rate_add": 1.6,
            "vix_add": 18.0,
            "policy_mode": "none",
        },
        "liquidity_crisis": {
            "macro_shock_scale": 1.05,
            "idiosyncratic_shock_prob": 0.045,
            "idiosyncratic_shock_mag": 0.12,
            "withdrawal_base": 0.160,
            "rate_add": 1.2,
            "vix_add": 15.0,
            "policy_mode": "none",
        },
        "interbank_contagion": {
            "macro_shock_scale": 0.90,
            "idiosyncratic_shock_prob": 0.080,
            "idiosyncratic_shock_mag": 0.22,
            "withdrawal_base": 0.075,
            "rate_add": 0.9,
            "vix_add": 12.0,
            "policy_mode": "none",
        },
        "combined_crisis": {
            "macro_shock_scale": 1.55,
            "idiosyncratic_shock_prob": 0.090,
            "idiosyncratic_shock_mag": 0.25,
            "withdrawal_base": 0.150,
            "rate_add": 2.2,
            "vix_add": 24.0,
            "policy_mode": "none",
        },
        "recovery_intervention": {
            "macro_shock_scale": 1.15,
            "idiosyncratic_shock_prob": 0.065,
            "idiosyncratic_shock_mag": 0.18,
            "withdrawal_base": 0.100,
            "rate_add": 1.2,
            "vix_add": 14.0,
            "policy_mode": "adaptive_mpc",
        },
    }
    return profiles[regime]


def _sample_macro_window(
    macro_df: pd.DataFrame,
    regime: str,
    T: int,
    rng: np.random.Generator,
) -> List[Dict[str, float]]:
    """Sample a T-month window grounded in real FRED observations with regime shocks."""
    p = _regime_params(regime)
    max_start = max(0, len(macro_df) - T - 1)
    # Bias window selection slightly toward higher-volatility periods for crisis regimes
    vix_col = macro_df["vix"].to_numpy(dtype=np.float32) if "vix" in macro_df.columns else np.full(len(macro_df), 18.0)
    if regime in ("combined_crisis", "severe_market_stress", "liquidity_crisis") and max_start > 10:
        win_scores = np.array([vix_col[s : s + T].mean() for s in range(max_start + 1)])
        probs = np.exp((win_scores - win_scores.mean()) / (win_scores.std() + 1e-6))
        probs = probs / probs.sum()
        start_idx = int(rng.choice(max_start + 1, p=probs))
    else:
        start_idx = int(rng.integers(0, max_start + 1))

    win = macro_df.iloc[start_idx : start_idx + T].reset_index(drop=True)
    vix_mean_all = float(macro_df["vix"].mean()) if "vix" in macro_df.columns else 19.5
    vix_std_all = float(macro_df["vix"].std()) if "vix" in macro_df.columns else 8.0

    # Smooth shock envelope peaking around t in [12, 26]
    t_grid = np.arange(T, dtype=np.float32)
    envelope = np.exp(-0.5 * ((t_grid - rng.uniform(14.0, 24.0)) / rng.uniform(5.0, 8.0)) ** 2)
    if regime == "normal":
        envelope *= 0.15

    series: List[Dict[str, float]] = []
    for t in range(T):
        row = win.iloc[min(t, len(win) - 1)]
        env = float(envelope[t])
        inf_yoy = float(row.get("inflation_yoy", 2.5)) + env * p["macro_shock_scale"] * float(rng.normal(1.2, 0.4))
        ff = max(0.05, float(row.get("fed_funds", 2.5)) + env * p["rate_add"] + float(rng.normal(0.0, 0.15)))
        unemp = max(2.5, float(row.get("unemployment", 5.0)) + env * p["macro_shock_scale"] * float(rng.normal(1.6, 0.5)))
        gdp = float(row.get("gdp_growth_yoy", 2.2)) - env * p["macro_shock_scale"] * float(rng.normal(1.8, 0.6))
        vix = max(9.0, float(row.get("vix", 18.0)) + env * p["vix_add"] + float(rng.normal(0.0, 1.8)))
        hy = max(1.8, float(row.get("hy_spread", 4.5)) + env * p["macro_shock_scale"] * float(rng.normal(2.2, 0.5)))
        rc = float(row.get("rate_change_1m", 0.0)) + (env * p["rate_add"] * 0.12 if t > 0 else 0.0)
        z = (vix - vix_mean_all) / max(vix_std_all, 1e-3)
        series.append(
            {
                "inflation_yoy": inf_yoy,
                "fed_funds": ff,
                "unemployment": unemp,
                "gdp_growth_yoy": gdp,
                "vix": vix,
                "hy_spread": hy,
                "rate_change_1m": rc,
                "market_stress_z": float(z),
            }
        )
    return series


def build_scenario_list(regime_counts: Dict[str, int], rng: np.random.Generator) -> List[Dict[str, Any]]:
    """Assign balanced train / val / test splits across all 7 stress regimes."""
    scenarios: List[Dict[str, Any]] = []
    sid = 0
    for regime, count in regime_counts.items():
        # Allocate 60% train, 20% val, 20% test within each regime (no scenario leakage)
        n_test = max(1, round(count * 0.20))
        n_val = max(1, round(count * 0.20))
        n_train = max(1, count - n_val - n_test)
        splits = (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)
        rng.shuffle(splits)
        for sp in splits:
            scenarios.append({"scenario_id": sid, "regime": regime, "split": sp})
            sid += 1
    return scenarios


def generate_full_dataset(root: Path | None = None) -> None:
    if root is None:
        root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / "configs" / "dataset_config.yaml").read_text())
    mcfg = yaml.safe_load((root / "configs" / "model_config.yaml").read_text())

    seed = int(cfg["random_seed"])
    rng = np.random.default_rng(seed)

    macro_path = root / "data" / "processed" / "fred_macro_monthly.csv"
    if not macro_path.exists():
        raise FileNotFoundError(f"Missing public macro panel: {macro_path}. Run fetch_public_data.py first.")
    macro_df = pd.read_csv(macro_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

    # Build synthetic institution registry and base directed graph
    registry = build_institution_registry(cfg["network"]["entity_counts"], rng)
    n_inst = len(registry)
    G_base = build_base_causal_graph(
        registry=registry,
        rng=rng,
        prob_core=float(cfg["network"]["core_periphery_prob_core"]),
        prob_mixed=float(cfg["network"]["core_periphery_prob_mixed"]),
        prob_periphery=float(cfg["network"]["core_periphery_prob_periphery"]),
    )
    W_causal_base, W_corr_base = build_exposure_matrices(G_base, n_inst)[1:]
    net_metrics_base = compute_network_metrics(W_causal_base + 0.15 * W_corr_base)

    # Save institution metadata & base edges
    syn_dir = root / "data" / "synthetic"
    syn_dir.mkdir(parents=True, exist_ok=True)
    inst_df = pd.DataFrame([inst.__dict__ for inst in registry])
    inst_df.to_csv(syn_dir / "institutions.csv", index=False)

    edge_rows = []
    for u, v, d in G_base.edges(data=True):
        edge_rows.append(
            {
                "src_id": u,
                "src_code": registry[u].code,
                "dst_id": v,
                "dst_code": registry[v].code,
                "edge_type": d["edge_type"],
                "causal_type": d["causal_type"],
                "weight": round(float(d["weight"]), 4),
                "is_synthetic": True,
            }
        )
    edge_df = pd.DataFrame(edge_rows)
    edge_df.to_csv(syn_dir / "base_edges.csv", index=False)

    # Instantiate modules & 5 interacting agents
    rule_engine = FinancialRuleEngine(cfg["regulatory_thresholds"])
    macro_agent = MacroFinancialShockAgent()
    vuln_agent = InstitutionalVulnerabilityAgent(rule_engine)
    liq_agent = MarketLiquidityAgent()
    cont_agent = ContagionPropagationAgent(recovery_rate=0.40, fire_sale_impact=0.06)
    opt_cfg = mcfg["optimisation"]
    optimiser = StabilityOptimiser(
        alpha_systemic=opt_cfg["alpha_systemic"],
        beta_contagion=opt_cfg["beta_contagion"],
        gamma_intervention=opt_cfg["gamma_intervention"],
        delta_liquidity=opt_cfg["delta_liquidity"],
        total_budget_fraction=opt_cfg["total_budget_fraction"],
        max_capital_injection_frac=opt_cfg["max_capital_injection_frac"],
        max_liquidity_support_frac=opt_cfg["max_liquidity_support_frac"],
        exposure_cap_ratio=opt_cfg["exposure_cap_ratio"],
    )
    policy_agent = AdaptivePolicyAgent()

    T = int(cfg["simulation"]["time_steps"])
    scenarios = build_scenario_list(cfg["simulation"]["scenario_regimes"], rng)
    num_scenarios = len(scenarios)

    base_assets = np.array([inst.base_assets for inst in registry], dtype=np.float32)
    base_eq_ratio = np.array([inst.base_equity_ratio for inst in registry], dtype=np.float32)
    base_lcr = np.array([inst.base_lcr for inst in registry], dtype=np.float32)
    entity_type_idx = {
        "commercial_bank": 0,
        "investment_institution": 1,
        "insurance_company": 2,
        "central_bank": 3,
        "financial_market": 4,
        "corporate_borrower": 5,
        "sovereign_entity": 6,
        "liquidity_provider": 7,
    }
    etype_vec = np.array([entity_type_idx[inst.entity_type] for inst in registry], dtype=np.int8)
    tier_map = {"core": 2, "mid": 1, "periphery": 0}
    tier_vec = np.array([tier_map[inst.tier] for inst in registry], dtype=np.int8)
    is_protected = np.array([inst.entity_type in ("central_bank", "sovereign_entity") for inst in registry], dtype=bool)

    records: List[Dict[str, Any]] = []
    # Store scenario-specific static-perturbation exposure matrices for efficient GNN loading
    W_causal_scen = np.zeros((num_scenarios, n_inst, n_inst), dtype=np.float32)
    W_corr_scen = np.zeros((num_scenarios, n_inst, n_inst), dtype=np.float32)
    # Also store compact tensor arrays for fast PyTorch TGNN training: (S, T, N, ...)
    total_messages = 0

    for sc in scenarios:
        sid = sc["scenario_id"]
        regime = sc["regime"]
        split = sc["split"]
        p = _regime_params(regime)
        macro_seq = _sample_macro_window(macro_df, regime, T, rng)

        # Scenario-specific graph perturbation reflecting evolving market relationships
        mult_c = rng.lognormal(0.0, 0.14, size=W_causal_base.shape).astype(np.float32)
        mult_r = rng.lognormal(0.0, 0.18, size=W_corr_base.shape).astype(np.float32)
        W_c = W_causal_base * mult_c
        W_r = W_corr_base * mult_r
        W_causal_scen[sid] = W_c
        W_corr_scen[sid] = W_r
        nm = compute_network_metrics(W_c + 0.15 * W_r)

        # Initialize institution balance sheets
        assets = base_assets * rng.uniform(0.92, 1.08, size=n_inst).astype(np.float32)
        rwa = assets * 0.72
        equity = assets * base_eq_ratio * rng.uniform(0.90, 1.12, size=n_inst).astype(np.float32)
        short_liab = assets * rng.uniform(0.22, 0.36, size=n_inst).astype(np.float32)
        liquid_assets = short_liab * base_lcr * rng.uniform(0.90, 1.10, size=n_inst).astype(np.float32)
        defaulted = np.zeros(n_inst, dtype=bool)
        prev_loss = np.zeros(n_inst, dtype=np.float32)
        funding_gap_ratio = np.zeros(n_inst, dtype=np.float32)

        bus = MessageBus(record_history=True)
        for t in range(T):
            bus.clear()
            m_out = macro_agent.step(bus, sid, t, macro_seq[t], enabled=True)

            state = {
                "assets": assets,
                "rwa": rwa,
                "equity": equity,
                "short_term_liab": short_liab,
                "liquid_assets": liquid_assets,
                "defaulted": defaulted,
                "prev_loss": prev_loss,
                "funding_gap_ratio": funding_gap_ratio,
            }

            v_out = vuln_agent.step(bus, sid, t, state, nm, use_symbolic=True, use_comm=True)
            l_out = liq_agent.step(
                bus,
                sid,
                t,
                state,
                rng=rng,
                regime_withdrawal_base=p["withdrawal_base"] * (0.4 + 0.6 * float(np.clip(m_out["macro_shock_intensity"], 0.0, 1.5))),
                use_liquidity_feedback=True,
                use_comm=True,
            )

            # Generate correlated macro + idiosyncratic credit shocks
            idio_mask = (rng.random(n_inst) < p["idiosyncratic_shock_prob"]) & (~is_protected) & (~defaulted)
            idio_shock = idio_mask.astype(np.float32) * equity * rng.uniform(0.4, 1.2, size=n_inst).astype(np.float32) * p["idiosyncratic_shock_mag"] * 2.5
            macro_credit_shock = (
                assets
                * 0.0022
                * max(0.0, m_out["macro_shock_intensity"])
                * (1.0 + 0.5 * (nm["centrality"]))
                * rng.uniform(0.6, 1.4, size=n_inst).astype(np.float32)
            )
            macro_credit_shock[is_protected] *= 0.15
            initial_shock = (idio_shock + macro_credit_shock).astype(np.float32)

            c_out = cont_agent.step(
                bus,
                sid,
                t,
                W_causal=W_c,
                W_corr=W_r,
                state=state,
                initial_shock=initial_shock,
                use_causal_edges=True,
                use_liquidity_feedback=True,
                use_comm=True,
            )

            # Agent 5 intervention
            pol_out = policy_agent.step(
                bus,
                sid,
                t,
                state=state,
                network_metrics=nm,
                optimiser=optimiser,
                policy_mode=p["policy_mode"],
                use_comm=True,
            )
            total_messages += len(bus.history)

            # Systemic instability summary at step t
            loss_ratio_i = np.clip(c_out["total_loss"] / np.maximum(equity, 1e-3), 0.0, 1.5)
            def_next = defaulted | c_out["new_defaults"]
            def_rate_sys = float(def_next.mean())
            sys_instability = float(
                np.clip(
                    0.35 * v_out["vulnerability_score"].mean()
                    + 0.30 * float(np.mean(l_out["liquidity_stress"]))
                    + 0.20 * float(np.clip(c_out["total_loss"].sum() / (equity.sum() + 1e-3), 0.0, 1.5))
                    + 0.15 * def_rate_sys * 3.0,
                    0.0,
                    1.0,
                )
            )

            # Next-step capital/liquidity/PD targets (for forecasting without current-step leakage)
            cap_i = v_out["capital_ratio"]
            lcr_i = v_out["liquidity_ratio"]
            lev_i = v_out["leverage_ratio"]
            sym_i = v_out["symbolic_score"]
            vuln_i = v_out["vulnerability_score"]
            w_row_max = W_c.max(axis=1) / np.maximum(equity, 1e-3)

            for i in range(n_inst):
                records.append(
                    {
                        "scenario_id": sid,
                        "step": t,
                        "institution_id": i,
                        "split": split,
                        "regime": regime,
                        "entity_type": int(etype_vec[i]),
                        "tier": int(tier_vec[i]),
                        "is_synthetic": True,
                        # Macro features
                        "inflation_yoy": round(float(m_out["inflation_yoy"]), 4),
                        "fed_funds": round(float(m_out["fed_funds"]), 4),
                        "unemployment": round(float(m_out["unemployment"]), 4),
                        "gdp_growth_yoy": round(float(m_out["gdp_growth_yoy"]), 4),
                        "vix": round(float(m_out["vix"]), 4),
                        "hy_spread": round(float(m_out["hy_spread"]), 4),
                        "rate_change_1m": round(float(m_out["rate_change_1m"]), 4),
                        "market_stress_z": round(float(m_out["market_stress_z"]), 4),
                        "volatility_regime": int(m_out["volatility_regime"]),
                        "macro_shock_intensity": round(float(m_out["macro_shock_intensity"]), 4),
                        # Institutional balance sheet
                        "assets": round(float(assets[i]), 3),
                        "equity": round(float(equity[i]), 3),
                        "capital_ratio": round(float(cap_i[i]), 5),
                        "leverage_ratio": round(float(lev_i[i]), 5),
                        "liquidity_ratio": round(float(lcr_i[i]), 5),
                        "liquid_assets": round(float(liquid_assets[i]), 3),
                        "short_term_liab": round(float(short_liab[i]), 3),
                        "max_single_exposure_ratio": round(float(np.clip(w_row_max[i], 0.0, 5.0)), 4),
                        # Network features
                        "in_degree": round(float(nm["in_degree"][i]), 5),
                        "out_degree": round(float(nm["out_degree"][i]), 5),
                        "pagerank": round(float(nm["pagerank"][i]), 5),
                        "betweenness": round(float(nm["betweenness"][i]), 5),
                        "hhi_concentration": round(float(nm["hhi_concentration"][i]), 5),
                        "centrality": round(float(nm["centrality"][i]), 5),
                        "total_out_exposure": round(float(nm["total_out_exposure"][i]), 3),
                        "total_in_exposure": round(float(nm["total_in_exposure"][i]), 3),
                        # Liquidity & symbolic features
                        "funding_withdrawal": round(float(l_out["funding_withdrawals"][i]), 3),
                        "funding_gap_ratio": round(float(l_out["funding_gap_ratio"][i]), 5),
                        "liquidity_stress": round(float(l_out["liquidity_stress"][i]), 5),
                        "symbolic_risk_score": round(float(sym_i[i]), 5),
                        # Contagion & policy features
                        "direct_loss": round(float(c_out["direct_loss"][i]), 4),
                        "indirect_loss": round(float(c_out["indirect_loss"][i]), 4),
                        "fire_sale_loss": round(float(c_out["fire_sale_loss"][i]), 4),
                        "contagion_loss": round(float(c_out["total_loss"][i]), 4),
                        "contagion_loss_ratio": round(float(loss_ratio_i[i]), 5),
                        "cascade_depth": int(c_out["cascade_depth"]),
                        "price_discount": round(float(c_out["price_discount"]), 5),
                        "capital_injection": round(float(pol_out["capital_injection"][i]), 4),
                        "liquidity_support": round(float(pol_out["liquidity_support"][i]), 4),
                        "exposure_cap_factor": round(float(pol_out["exposure_cap_factor"]), 4),
                        # Targets (current-step state & systemic outcomes)
                        "default_event": int(def_next[i]),
                        "new_default": int(c_out["new_defaults"][i]),
                        "systemic_vulnerability": round(float(vuln_i[i]), 5),
                        "system_instability": round(float(sys_instability), 5),
                    }
                )

            # Update balance sheets dynamically for step t+1 (with mild organic earnings & recovery)
            cap_inj = pol_out["capital_injection"]
            liq_sup = pol_out["liquidity_support"]
            earnings = np.where(~def_next, 0.008 * assets * (1.0 - 0.35 * max(0.0, m_out["macro_shock_intensity"])), 0.0)
            equity = np.maximum(0.0, equity - c_out["total_loss"] + cap_inj + earnings)
            assets = np.maximum(1.0, assets - 0.55 * c_out["total_loss"] + cap_inj + 0.5 * liq_sup + earnings)
            rwa = assets * 0.72
            liquid_assets = np.maximum(
                0.0,
                liquid_assets - 0.45 * l_out["funding_withdrawals"] + liq_sup + 0.03 * short_liab,
            )
            # Recovery rule if rescued by capital injection and liquidity
            rescued = def_next & (cap_inj > 0.0) & (equity > 0.055 * rwa)
            defaulted = def_next & (~rescued)
            prev_loss = c_out["total_loss"]
            funding_gap_ratio = l_out["funding_gap_ratio"]

    df = pd.DataFrame(records)
    # Create forward-looking 1-step-ahead forecasting targets per (scenario, institution)
    df = df.sort_values(["scenario_id", "institution_id", "step"]).reset_index(drop=True)
    grp = df.groupby(["scenario_id", "institution_id"], sort=False)
    df["target_default_next"] = grp["default_event"].shift(-1).fillna(df["default_event"]).astype(np.int8)
    df["target_vuln_next"] = grp["systemic_vulnerability"].shift(-1).fillna(df["systemic_vulnerability"]).astype(np.float32)
    df["target_loss_ratio_next"] = grp["contagion_loss_ratio"].shift(-1).fillna(df["contagion_loss_ratio"]).astype(np.float32)
    df["target_liq_stress_next"] = grp["liquidity_stress"].shift(-1).fillna(df["liquidity_stress"]).astype(np.float32)
    df["target_sys_instab_next"] = grp["system_instability"].shift(-1).fillna(df["system_instability"]).astype(np.float32)

    out_dir = root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "cns_mafsi_panel.parquet"
    df.to_parquet(parquet_path, index=False)

    np.savez_compressed(
        out_dir / "graph_snapshots.npz",
        W_causal=W_causal_scen,
        W_corr=W_corr_scen,
    )

    split_meta = {
        "random_seed": seed,
        "num_scenarios": num_scenarios,
        "time_steps_per_scenario": T,
        "num_institutions": n_inst,
        "total_institution_time_rows": int(len(df)),
        "total_agent_messages_logged": int(total_messages),
        "default_rate_overall": round(float(df["default_event"].mean()), 5),
        "target_default_next_rate": round(float(df["target_default_next"].mean()), 5),
        "base_graph_edges": int(G_base.number_of_edges()),
        "causal_structural_edges": int((edge_df["causal_type"] == "causal_structural").sum()),
        "statistical_correlation_edges": int((edge_df["causal_type"] == "statistical_correlation").sum()),
        "graph_density": round(float(nx_density(G_base)), 4),
        "splits": {
            sp: {
                "num_scenarios": int(sum(1 for s in scenarios if s["split"] == sp)),
                "rows": int((df["split"] == sp).sum()),
                "default_next_rate": round(float(df.loc[df["split"] == sp, "target_default_next"].mean()), 5),
                "scenario_ids": [s["scenario_id"] for s in scenarios if s["split"] == sp],
            }
            for sp in ("train", "val", "test")
        },
        "scenarios": scenarios,
    }
    (out_dir / "scenario_splits.json").write_text(json.dumps(split_meta, indent=2))
    print(f"[DONE] Generated dataset: {parquet_path}")
    print(f"       Rows={len(df):,} | Scenarios={num_scenarios} | Steps={T} | Institutions={n_inst}")
    print(f"       Base edges={G_base.number_of_edges()} (causal={split_meta['causal_structural_edges']}, corr={split_meta['statistical_correlation_edges']})")
    print(f"       Agent messages exchanged={total_messages:,}")
    print(f"       target_default_next positive rate={split_meta['target_default_next_rate']:.4%}")
    for sp, info in split_meta["splits"].items():
        print(f"       Split {sp:5s}: {info['num_scenarios']:2d} scenarios | {info['rows']:7,d} rows | default_rate={info['default_next_rate']:.4%}")


def nx_density(G) -> float:
    n = G.number_of_nodes()
    if n <= 1:
        return 0.0
    return G.number_of_edges() / (n * (n - 1))


if __name__ == "__main__":
    generate_full_dataset()
