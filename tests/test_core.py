"""Unit and integration tests for CNS-MAFSI core modules."""

from __future__ import annotations

import json
from pathlib import Path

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


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_schema_and_splits():
    df = pd.read_parquet(ROOT / "data" / "processed" / "cns_mafsi_panel.parquet")
    meta = json.loads((ROOT / "data" / "processed" / "scenario_splits.json").read_text())
    assert len(df) == 172800
    assert df["is_synthetic"].all()
    assert int(df.isna().sum().sum()) == 0
    tr = set(meta["splits"]["train"]["scenario_ids"])
    va = set(meta["splits"]["val"]["scenario_ids"])
    te = set(meta["splits"]["test"]["scenario_ids"])
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)


def test_causal_graph_edge_separation():
    cfg = yaml.safe_load((ROOT / "configs" / "dataset_config.yaml").read_text())
    rng = np.random.default_rng(7)
    reg = build_institution_registry(cfg["network"]["entity_counts"], rng)
    G = build_base_causal_graph(reg, rng)
    W_tot, W_c, W_r = build_exposure_matrices(G, len(reg))
    assert np.allclose(W_tot, W_c + W_r)
    assert W_c.sum() > 0 and W_r.sum() > 0
    nm = compute_network_metrics(W_tot)
    assert nm["pagerank"].shape == (len(reg),)


def test_symbolic_rule_engine_breach():
    eng = FinancialRuleEngine()
    res = eng.evaluate_institution({
        "capital_ratio": 0.02,
        "liquidity_ratio": 0.80,
        "leverage_ratio": 0.01,
        "max_single_exposure_ratio": 0.40,
        "contagion_loss_ratio": 0.05,
        "funding_gap_ratio": 0.12,
        "market_stress_z": 2.8,
        "hhi_concentration": 0.35,
    })
    assert res["is_vulnerable"] is True
    assert res["num_violations"] >= 6


def test_multi_agent_message_bus():
    cfg = yaml.safe_load((ROOT / "configs" / "dataset_config.yaml").read_text())
    rng = np.random.default_rng(11)
    reg = build_institution_registry(cfg["network"]["entity_counts"], rng)
    n = len(reg)
    G = build_base_causal_graph(reg, rng)
    _, W_c, W_r = build_exposure_matrices(G, n)
    nm = compute_network_metrics(W_c + 0.15 * W_r)
    bus = MessageBus(record_history=True)
    state = {
        "assets": np.array([r.base_assets for r in reg], dtype=np.float32),
        "rwa": np.array([r.base_assets * 0.72 for r in reg], dtype=np.float32),
        "equity": np.array([r.base_assets * 0.08 for r in reg], dtype=np.float32),
        "short_term_liab": np.array([r.base_assets * 0.25 for r in reg], dtype=np.float32),
        "liquid_assets": np.array([r.base_assets * 0.30 for r in reg], dtype=np.float32),
        "defaulted": np.zeros(n, dtype=bool),
        "prev_loss": np.zeros(n, dtype=np.float32),
        "funding_gap_ratio": np.zeros(n, dtype=np.float32),
    }
    MacroFinancialShockAgent().step(bus, 0, 0, {
        "inflation_yoy": 4.0, "fed_funds": 4.5, "unemployment": 6.0, "gdp_growth_yoy": -1.0,
        "vix": 35.0, "hy_spread": 6.0, "rate_change_1m": 0.5, "market_stress_z": 2.4,
    })
    InstitutionalVulnerabilityAgent(FinancialRuleEngine()).step(bus, 0, 0, state, nm)
    MarketLiquidityAgent().step(bus, 0, 0, state, rng=rng, regime_withdrawal_base=0.10)
    ContagionPropagationAgent().step(bus, 0, 0, W_c, W_r, state, np.zeros(n, dtype=np.float32))
    AdaptivePolicyAgent().step(bus, 0, 0, state, nm, StabilityOptimiser(), policy_mode="adaptive_mpc")
    assert len(bus.history) == 9
    assert "MacroFinancialShockAgent->InstitutionalVulnerabilityAgent:MACRO_REGIME_UPDATE" in bus.stats()


if __name__ == "__main__":
    test_dataset_schema_and_splits()
    test_causal_graph_edge_separation()
    test_symbolic_rule_engine_breach()
    test_multi_agent_message_bus()
    print("ALL TESTS PASSED")
