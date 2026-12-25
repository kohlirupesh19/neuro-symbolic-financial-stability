"""Executable systemic-risk simulation suite:
  - 10 required simulation experiments (10 independent seeds each)
  - Policy optimisation comparison (none, static_rule, heuristic_cent, rl_policy, adaptive_mpc)
  - Systemic ablations (no_multi_agent_comm, no_liquidity_feedback, no_macro_shock, no_causal_graph)
  - Sensitivity sweeps (network density, concentration, rate shock, capital buffer, withdrawals, severity)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List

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


def run_single_simulation(
    cfg: Dict[str, Any],
    mcfg: Dict[str, Any],
    seed: int,
    horizon: int = 24,
    policy_mode: str = "none",
    shock_severity: float = 1.0,
    rate_shock_bps: float = 150.0,
    withdrawal_base: float = 0.05,
    capital_buffer_adj: float = 0.0,
    density_scale: float = 1.0,
    concentration_alpha: float = 1.5,
    single_default_node: int | None = None,
    use_causal_edges: bool = True,
    use_symbolic: bool = True,
    use_comm: bool = True,
    use_liquidity_feedback: bool = True,
    use_macro: bool = True,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    registry = build_institution_registry(cfg["network"]["entity_counts"], rng)
    n = len(registry)
    G = build_base_causal_graph(
        registry,
        rng,
        prob_core=float(cfg["network"]["core_periphery_prob_core"]),
        prob_mixed=float(cfg["network"]["core_periphery_prob_mixed"]),
        prob_periphery=float(cfg["network"]["core_periphery_prob_periphery"]),
        density_scale=density_scale,
        concentration_alpha=concentration_alpha,
    )
    _, W_c, W_r = build_exposure_matrices(G, n)
    nm = compute_network_metrics(W_c + 0.15 * W_r)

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

    assets = np.array([inst.base_assets for inst in registry], dtype=np.float32)
    eq_ratio = np.clip(np.array([inst.base_equity_ratio for inst in registry], dtype=np.float32) + capital_buffer_adj, 0.03, 0.35)
    lcr_base = np.array([inst.base_lcr for inst in registry], dtype=np.float32)
    is_protected = np.array([inst.entity_type in ("central_bank", "sovereign_entity") for inst in registry], dtype=bool)
    rwa = assets * 0.72
    equity = assets * eq_ratio
    short_liab = assets * 0.28
    liquid_assets = short_liab * lcr_base
    defaulted = np.zeros(n, dtype=bool)
    prev_loss = np.zeros(n, dtype=np.float32)
    funding_gap_ratio = np.zeros(n, dtype=np.float32)

    bus = MessageBus(record_history=False)
    total_loss_cum = 0.0
    total_int_cost = 0.0
    total_shortfall = 0.0
    affected_ever = np.zeros(n, dtype=bool)
    cascade_depths: List[int] = []
    traj_risk: List[float] = []
    traj_loss: List[float] = []
    traj_def: List[float] = []
    traj_liq: List[float] = []
    peak_risk = 0.0
    recovery_step = horizon

    for t in range(horizon):
        env = float(np.exp(-0.5 * ((t - 6.0) / 4.0) ** 2))
        macro_state = {
            "inflation_yoy": 2.4 + env * 3.8 * shock_severity,
            "fed_funds": 2.5 + env * (rate_shock_bps / 100.0),
            "unemployment": 4.5 + env * 3.4 * shock_severity,
            "gdp_growth_yoy": 2.3 - env * 4.2 * shock_severity,
            "vix": 16.0 + env * 28.0 * shock_severity,
            "hy_spread": 3.5 + env * 4.8 * shock_severity,
            "rate_change_1m": env * (rate_shock_bps / 100.0) * 0.15,
            "market_stress_z": env * 3.1 * shock_severity,
        }
        m_out = macro_agent.step(bus, seed, t, macro_state, enabled=use_macro)
        state = {
            "assets": assets, "rwa": rwa, "equity": equity,
            "short_term_liab": short_liab, "liquid_assets": liquid_assets,
            "defaulted": defaulted, "prev_loss": prev_loss, "funding_gap_ratio": funding_gap_ratio,
        }
        v_out = vuln_agent.step(bus, seed, t, state, nm, use_symbolic=use_symbolic, use_comm=use_comm)
        l_out = liq_agent.step(
            bus, seed, t, state, rng=rng,
            regime_withdrawal_base=withdrawal_base * (0.3 + 0.7 * env),
            use_liquidity_feedback=use_liquidity_feedback, use_comm=use_comm,
        )
        initial_shock = np.zeros(n, dtype=np.float32)
        if single_default_node is not None and t == 2:
            initial_shock[single_default_node] = equity[single_default_node] * 1.35
        if shock_severity > 0.0:
            idio_mask = (rng.random(n) < 0.025 * shock_severity * env) & (~is_protected) & (~defaulted)
            initial_shock += idio_mask.astype(np.float32) * equity * 0.42 * shock_severity
            initial_shock += assets * 0.0012 * env * shock_severity * (1.0 + 0.5 * nm["centrality"])
            initial_shock[is_protected] *= 0.10

        c_out = cont_agent.step(
            bus, seed, t, W_causal=W_c, W_corr=W_r, state=state,
            initial_shock=initial_shock, use_causal_edges=use_causal_edges,
            use_liquidity_feedback=use_liquidity_feedback, use_comm=use_comm,
        )
        pol_out = policy_agent.step(
            bus, seed, t, state=state, network_metrics=nm, optimiser=optimiser,
            policy_mode=policy_mode, use_comm=use_comm,
        )

        step_loss = float(c_out["total_loss"].sum())
        total_loss_cum += step_loss
        total_int_cost += float(pol_out["capital_injection"].sum() + 0.65 * pol_out["liquidity_support"].sum())
        total_shortfall += float(l_out["total_shortfall"])
        affected_ever |= (c_out["total_loss"] > 0.02 * np.maximum(equity, 1.0))
        cascade_depths.append(int(c_out["cascade_depth"]))

        def_next = defaulted | c_out["new_defaults"]
        sys_r = float(np.clip(
            0.35 * v_out["vulnerability_score"].mean()
            + 0.30 * float(np.mean(l_out["liquidity_stress"]))
            + 0.20 * float(np.clip(step_loss / (equity.sum() + 1e-3), 0.0, 1.5))
            + 0.15 * float(def_next.mean()) * 3.0, 0.0, 1.0
        ))
        peak_risk = max(peak_risk, sys_r)
        traj_risk.append(sys_r)
        traj_loss.append(step_loss)
        traj_def.append(float(def_next.mean()))
        traj_liq.append(float(np.mean(l_out["liquidity_stress"])))

        # Dynamic state update
        cap_inj = pol_out["capital_injection"]
        liq_sup = pol_out["liquidity_support"]
        earnings = np.where(~def_next, 0.008 * assets * (1.0 - 0.3 * max(0.0, m_out["macro_shock_intensity"])), 0.0)
        equity = np.maximum(0.0, equity - c_out["total_loss"] + cap_inj + earnings)
        assets = np.maximum(1.0, assets - 0.55 * c_out["total_loss"] + cap_inj + 0.5 * liq_sup + earnings)
        rwa = assets * 0.72
        liquid_assets = np.maximum(0.0, liquid_assets - 0.45 * l_out["funding_withdrawals"] + liq_sup + 0.03 * short_liab)
        rescued = def_next & (cap_inj > 0.0) & (equity > 0.055 * rwa)
        defaulted = def_next & (~rescued)
        prev_loss = c_out["total_loss"]
        funding_gap_ratio = l_out["funding_gap_ratio"]

    # Recovery time: first step after peak (t>=8) where systemic risk drops below 0.25
    for t in range(8, horizon):
        if traj_risk[t] < 0.25:
            recovery_step = t - 6
            break

    return {
        "total_loss": total_loss_cum,
        "affected_institutions": int(affected_ever.sum()),
        "default_rate_final": float(defaulted.mean()),
        "mean_cascade_depth": float(np.mean(cascade_depths)),
        "peak_systemic_risk": peak_risk,
        "mean_systemic_risk": float(np.mean(traj_risk)),
        "total_liquidity_shortfall": total_shortfall,
        "total_intervention_cost": total_int_cost,
        "recovery_time": float(max(0, recovery_step)),
        "traj_risk": traj_risk,
        "traj_loss": traj_loss,
        "traj_def": traj_def,
        "traj_liq": traj_liq,
    }


def summarize_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = [
        "total_loss", "affected_institutions", "default_rate_final",
        "mean_cascade_depth", "peak_systemic_risk", "mean_systemic_risk",
        "total_liquidity_shortfall", "total_intervention_cost", "recovery_time",
    ]
    summary: Dict[str, Any] = {}
    for k in keys:
        arr = np.array([r[k] for r in runs], dtype=np.float64)
        summary[k] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4)}
    for tk in ("traj_risk", "traj_loss", "traj_def", "traj_liq"):
        mat = np.array([r[tk] for r in runs], dtype=np.float64)
        summary[tk + "_mean"] = [round(float(x), 4) for x in mat.mean(axis=0)]
        summary[tk + "_std"] = [round(float(x), 4) for x in mat.std(axis=0)]
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "dataset_config.yaml").read_text())
    mcfg = yaml.safe_load((root / "configs" / "model_config.yaml").read_text())
    seeds = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]

    # 1. All 10 required simulation experiments
    exp_specs = {
        "exp01_baseline_network": dict(policy_mode="none", shock_severity=0.10, rate_shock_bps=0, withdrawal_base=0.01),
        "exp02_individual_default": dict(policy_mode="none", shock_severity=0.20, rate_shock_bps=50, withdrawal_base=0.02, single_default_node=0),
        "exp03_interbank_contagion": dict(policy_mode="none", shock_severity=0.65, rate_shock_bps=100, withdrawal_base=0.05, single_default_node=0),
        "exp04_macro_shock": dict(policy_mode="none", shock_severity=0.90, rate_shock_bps=300, withdrawal_base=0.04),
        "exp05_liquidity_crisis": dict(policy_mode="none", shock_severity=0.65, rate_shock_bps=150, withdrawal_base=0.18),
        "exp06_fire_sale_feedback": dict(policy_mode="none", shock_severity=0.95, rate_shock_bps=200, withdrawal_base=0.16, use_liquidity_feedback=True),
        "exp07_combined_crisis": dict(policy_mode="none", shock_severity=1.15, rate_shock_bps=300, withdrawal_base=0.16, single_default_node=0),
        "exp08_adaptive_intervention": dict(policy_mode="adaptive_mpc", shock_severity=1.15, rate_shock_bps=300, withdrawal_base=0.16, single_default_node=0, use_comm=False),
        "exp09_multi_agent_coordination": dict(policy_mode="adaptive_mpc", shock_severity=1.15, rate_shock_bps=300, withdrawal_base=0.16, single_default_node=0, use_comm=True),
        "exp10_extreme_stress_recovery": dict(policy_mode="adaptive_mpc", shock_severity=1.65, rate_shock_bps=450, withdrawal_base=0.22, single_default_node=0),
    }
    sim_results = {}
    print("=== Running 10 Simulation Experiments (10 seeds each) ===")
    for ename, kwargs in exp_specs.items():
        runs = [run_single_simulation(cfg, mcfg, s, **kwargs) for s in seeds]
        sim_results[ename] = summarize_runs(runs)
        sr = sim_results[ename]
        print(f"  [{ename:30s}] Loss={sr['total_loss']['mean']:8.1f} | Def={sr['default_rate_final']['mean']:.3f} | PeakR={sr['peak_systemic_risk']['mean']:.3f} | Cost={sr['total_intervention_cost']['mean']:7.1f}")

    # 2. Optimisation strategy comparison under combined crisis
    print("\n=== Comparing Policy Optimisation Strategies ===")
    opt_results = {}
    for mode in ("none", "static_rule", "heuristic_cent", "rl_policy", "adaptive_mpc"):
        runs = [run_single_simulation(cfg, mcfg, s, policy_mode=mode, shock_severity=1.15, rate_shock_bps=300, withdrawal_base=0.16, single_default_node=0) for s in seeds]
        opt_results[mode] = summarize_runs(runs)
        sr = opt_results[mode]
        print(f"  [{mode:16s}] Loss={sr['total_loss']['mean']:8.1f} | Def={sr['default_rate_final']['mean']:.3f} | LiqSF={sr['total_liquidity_shortfall']['mean']:8.1f} | Cost={sr['total_intervention_cost']['mean']:7.1f} | Rec={sr['recovery_time']['mean']:4.1f}")

    # 3. Systemic ablations under combined crisis with adaptive_mpc
    print("\n=== Running Systemic Ablation Suite ===")
    abl_specs = {
        "full_cns_mafsi": dict(policy_mode="adaptive_mpc", use_causal_edges=True, use_symbolic=True, use_comm=True, use_liquidity_feedback=True, use_macro=True),
        "no_symbolic_reasoning": dict(policy_mode="adaptive_mpc", use_causal_edges=True, use_symbolic=False, use_comm=True, use_liquidity_feedback=True, use_macro=True),
        "no_causal_graph": dict(policy_mode="adaptive_mpc", use_causal_edges=False, use_symbolic=True, use_comm=True, use_liquidity_feedback=True, use_macro=True),
        "no_multi_agent_comm": dict(policy_mode="adaptive_mpc", use_causal_edges=True, use_symbolic=True, use_comm=False, use_liquidity_feedback=True, use_macro=True),
        "no_adaptive_optimisation": dict(policy_mode="none", use_causal_edges=True, use_symbolic=True, use_comm=True, use_liquidity_feedback=True, use_macro=True),
        "no_liquidity_feedback": dict(policy_mode="adaptive_mpc", use_causal_edges=True, use_symbolic=True, use_comm=True, use_liquidity_feedback=False, use_macro=True),
        "no_macro_shock": dict(policy_mode="adaptive_mpc", use_causal_edges=True, use_symbolic=True, use_comm=True, use_liquidity_feedback=True, use_macro=False),
    }
    sys_abl = {}
    for aname, kwargs in abl_specs.items():
        runs = [run_single_simulation(cfg, mcfg, s, shock_severity=1.15, rate_shock_bps=300, withdrawal_base=0.16, single_default_node=0, **kwargs) for s in seeds]
        sys_abl[aname] = summarize_runs(runs)
        sr = sys_abl[aname]
        print(f"  [{aname:26s}] Loss={sr['total_loss']['mean']:8.1f} | Def={sr['default_rate_final']['mean']:.3f} | PeakR={sr['peak_systemic_risk']['mean']:.3f}")

    # 4. Sensitivity sweeps (5 seeds each for crisp curves)
    print("\n=== Running Sensitivity Sweeps ===")
    sweeps_def = {
        "network_density": ("density_scale", [0.6, 1.0, 1.5, 2.0]),
        "interest_rate_shock_bps": ("rate_shock_bps", [0, 150, 300, 500]),
        "capital_buffer_adj": ("capital_buffer_adj", [-0.02, 0.0, 0.02, 0.05]),
        "liquidity_withdrawal": ("withdrawal_base", [0.05, 0.15, 0.25, 0.40]),
        "shock_severity": ("shock_severity", [0.5, 1.0, 1.5, 2.0]),
        "exposure_concentration": ("concentration_alpha", [1.1, 1.5, 2.2, 3.2]),
    }
    sens_results = {}
    for sname, (param, vals) in sweeps_def.items():
        entries = []
        for v in vals:
            kw = dict(policy_mode="adaptive_mpc", shock_severity=1.35, rate_shock_bps=250, withdrawal_base=0.18, single_default_node=0)
            kw[param] = v
            runs = [run_single_simulation(cfg, mcfg, s, **kw) for s in seeds[:5]]
            sm = summarize_runs(runs)
            entries.append({"value": v, "total_loss": sm["total_loss"]["mean"], "default_rate": sm["default_rate_final"]["mean"], "peak_risk": sm["peak_systemic_risk"]["mean"], "intervention_cost": sm["total_intervention_cost"]["mean"]})
        sens_results[sname] = entries
        print(f"  Sweep {sname}: done ({len(vals)} levels)")

    out_dir = root / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "simulation_experiments.json").write_text(json.dumps(sim_results, indent=2))
    (out_dir / "optimisation_comparison.json").write_text(json.dumps(opt_results, indent=2))
    (out_dir / "systemic_ablation.json").write_text(json.dumps(sys_abl, indent=2))
    (out_dir / "sensitivity_results.json").write_text(json.dumps(sens_results, indent=2))
    print("\n[DONE] Saved all simulation, optimisation, ablation, and sensitivity results.")


if __name__ == "__main__":
    main()
