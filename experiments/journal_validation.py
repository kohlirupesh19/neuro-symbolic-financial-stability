"""Advanced Journal-Grade Validation Experiments for Wiley Q2 Revision.

Executes four rigorous reviewer-requested studies (zero fabricated values):
  1. Controlled Multi-Agent Communication Ablation (20 paired seeds)
     isolating true MessageBus signaling value under identical liquidity shocks.
  2. Alternative Network Topology Robustness (Core-Periphery, Erdos-Renyi,
     Scale-Free; 20 paired seeds each) with 95% CI, Wilcoxon p, Cohen's d.
  3. Active-Only Early-Warning Lead-Time (1, 2, 3, 6 months prior to onset),
     false alarm rate, missed crisis rate, and ECE.
  4. BAMLH0A0HYM2 (hy_spread) backfill sensitivity + Systemic Instability
     Index weight sensitivity (Spearman rank correlation).
"""

from __future__ import annotations

import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.train_and_evaluate import FEATURE_COLS
from src.agents.agents import (
    AdaptivePolicyAgent,
    ContagionPropagationAgent,
    InstitutionalVulnerabilityAgent,
    MacroFinancialShockAgent,
    MarketLiquidityAgent,
)
from src.agents.protocol import MessageBus
from src.causal_graph.knowledge_graph import (
    EDGE_TYPES,
    _select_edge_type,
    build_base_causal_graph,
    build_exposure_matrices,
    build_institution_registry,
    compute_network_metrics,
)
from src.evaluation.metrics import (
    classification_metrics,
    expected_calibration_error,
    find_best_f1_threshold,
)
from src.optimisation.stability_opt import StabilityOptimiser
from src.symbolic_reasoning.rule_engine import FinancialRuleEngine


ROOT = Path(__file__).resolve().parents[1]


def build_topology_graph(registry, rng: np.random.Generator, topology: str = "core_periphery") -> nx.DiGraph:
    n = len(registry)
    if topology == "core_periphery":
        return build_base_causal_graph(registry, rng)

    G = nx.DiGraph()
    for inst in registry:
        G.add_node(inst.node_id, code=inst.code, entity_type=inst.entity_type, tier=inst.tier,
                   base_assets=inst.base_assets, is_synthetic=True)

    if topology == "erdos_renyi":
        # Match ~0.22 directed density of base core-periphery graph (787 / 3540)
        adj = nx.gnp_random_graph(n, 0.22, seed=int(rng.integers(1, 10**6)), directed=True)
        edge_list = list(adj.edges())
    elif topology == "scale_free":
        ba = nx.barabasi_albert_graph(n, 7, seed=int(rng.integers(1, 10**6)))
        edge_list = []
        for u, v in ba.edges():
            edge_list.append((u, v))
            if rng.random() < 0.85:
                edge_list.append((v, u))
    else:
        raise ValueError(f"Unknown topology: {topology}")

    for u, v in edge_list:
        if u == v:
            continue
        src, dst = registry[u], registry[v]
        etype = _select_edge_type(src, dst, rng)
        ctype = EDGE_TYPES[etype]
        raw_w = float(rng.pareto(1.5) + 0.2)
        scale = 0.04 * min(src.base_assets, dst.base_assets)
        weight = float(np.clip(raw_w * scale * 0.25, 0.5, 0.35 * src.base_assets))
        G.add_edge(u, v, edge_type=etype, causal_type=ctype, weight=weight, base_weight=weight)
    return G


def run_controlled_sim(
    cfg: Dict[str, Any],
    mcfg: Dict[str, Any],
    seed: int,
    topology: str = "core_periphery",
    policy_mode: str = "adaptive_mpc",
    use_macro_to_liq: bool = True,
    use_vuln_to_policy: bool = True,
    use_cont_to_policy: bool = True,
    use_macro_to_policy: bool = True,
    horizon: int = 24,
    shock_severity: float = 1.15,
    rate_shock_bps: float = 300.0,
    withdrawal_base: float = 0.16,
) -> Dict[str, float]:
    """Controlled simulation allowing per-channel MessageBus ablations."""
    rng = np.random.default_rng(seed)
    registry = build_institution_registry(cfg["network"]["entity_counts"], rng)
    n = len(registry)
    G = build_topology_graph(registry, rng, topology=topology)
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

    assets = np.array([r.base_assets for r in registry], dtype=np.float32)
    eq_ratio = np.array([r.base_equity_ratio for r in registry], dtype=np.float32)
    lcr_base = np.array([r.base_lcr for r in registry], dtype=np.float32)
    is_protected = np.array([r.entity_type in ("central_bank", "sovereign_entity") for r in registry], dtype=bool)
    rwa = assets * 0.72
    equity = assets * eq_ratio
    short_liab = assets * 0.28
    liquid_assets = short_liab * lcr_base
    defaulted = np.zeros(n, dtype=bool)
    prev_loss = np.zeros(n, dtype=np.float32)
    funding_gap_ratio = np.zeros(n, dtype=np.float32)

    bus = MessageBus(record_history=False)
    total_loss = 0.0
    total_cost = 0.0
    total_sf = 0.0
    peak_risk = 0.0
    budget_violations = 0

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
        m_out = macro_agent.step(bus, seed, t, macro_state, enabled=True)
        state = {
            "assets": assets, "rwa": rwa, "equity": equity,
            "short_term_liab": short_liab, "liquid_assets": liquid_assets,
            "defaulted": defaulted, "prev_loss": prev_loss, "funding_gap_ratio": funding_gap_ratio,
        }
        v_out = vuln_agent.step(bus, seed, t, state, nm, use_symbolic=True, use_comm=True)
        # Controlled Macro -> Liquidity channel
        if use_macro_to_liq:
            l_out = liq_agent.step(bus, seed, t, state, rng=rng,
                                   regime_withdrawal_base=withdrawal_base * (0.3 + 0.7 * env),
                                   use_liquidity_feedback=True, use_comm=True)
        else:
            # Consume message to avoid queue buildup but force neutral regime to Agent 4
            bus.receive(liq_agent.name, "MACRO_REGIME_UPDATE")
            l_out = liq_agent.step(bus, seed, t, state, rng=rng,
                                   regime_withdrawal_base=withdrawal_base * (0.3 + 0.7 * env),
                                   use_liquidity_feedback=True, use_comm=False)

        initial_shock = np.zeros(n, dtype=np.float32)
        if t == 2:
            initial_shock[0] = equity[0] * 1.35
        idio_mask = (rng.random(n) < 0.025 * shock_severity * env) & (~is_protected) & (~defaulted)
        initial_shock += idio_mask.astype(np.float32) * equity * 0.42 * shock_severity
        initial_shock += assets * 0.0012 * env * shock_severity * (1.0 + 0.5 * nm["centrality"])
        initial_shock[is_protected] *= 0.10

        c_out = cont_agent.step(bus, seed, t, W_c, W_r, state, initial_shock,
                                use_causal_edges=True, use_liquidity_feedback=True, use_comm=True)

        # Controlled Policy channels (keep identical shock/liquidity physics!)
        vuln_for_pol = v_out["vulnerability_score"] if use_vuln_to_policy else np.full(n, 0.25, dtype=np.float32)
        cont_for_pol = float(c_out["amplification_ratio"]) if use_cont_to_policy else 1.0
        macro_z_pol = float(m_out["market_stress_z"]) if use_macro_to_policy else 0.0
        pol_out = optimiser.compute_action(
            state=state, vulnerability=vuln_for_pol, centrality=nm["centrality"],
            funding_withdrawals=l_out["funding_withdrawals"],
            market_stress_z=macro_z_pol, cascade_risk=cont_for_pol, mode=policy_mode,
        )
        # Clear Agent 5 inbox
        for mtype in ("MACRO_REGIME_UPDATE", "VULNERABILITY_ALERT", "LIQUIDITY_STRESS_REPORT", "CONTAGION_CASCADE_EVENT"):
            bus.receive("AdaptivePolicyAgent", mtype)

        step_spend = float(pol_out["capital_injection"].sum() + pol_out["liquidity_support"].sum())
        if step_spend > opt_cfg["total_budget_fraction"] * float(assets.sum()) * 1.001:
            budget_violations += 1

        step_loss = float(c_out["total_loss"].sum())
        total_loss += step_loss
        total_cost += float(pol_out["capital_injection"].sum() + 0.65 * pol_out["liquidity_support"].sum())
        total_sf += float(l_out["total_shortfall"])
        def_next = defaulted | c_out["new_defaults"]
        sys_r = float(np.clip(
            0.35 * v_out["vulnerability_score"].mean()
            + 0.30 * float(np.mean(l_out["liquidity_stress"]))
            + 0.20 * float(np.clip(step_loss / (equity.sum() + 1e-3), 0.0, 1.5))
            + 0.15 * float(def_next.mean()) * 3.0, 0.0, 1.0
        ))
        peak_risk = max(peak_risk, sys_r)

        cap_inj, liq_sup = pol_out["capital_injection"], pol_out["liquidity_support"]
        earnings = np.where(~def_next, 0.008 * assets * (1.0 - 0.3 * max(0.0, m_out["macro_shock_intensity"])), 0.0)
        equity = np.maximum(0.0, equity - c_out["total_loss"] + cap_inj + earnings)
        assets = np.maximum(1.0, assets - 0.55 * c_out["total_loss"] + cap_inj + 0.5 * liq_sup + earnings)
        rwa = assets * 0.72
        liquid_assets = np.maximum(0.0, liquid_assets - 0.45 * l_out["funding_withdrawals"] + liq_sup + 0.03 * short_liab)
        rescued = def_next & (cap_inj > 0.0) & (equity > 0.055 * rwa)
        defaulted = def_next & (~rescued)
        prev_loss = c_out["total_loss"]
        funding_gap_ratio = l_out["funding_gap_ratio"]

    return {
        "total_loss": total_loss,
        "default_rate": float(defaulted.mean()),
        "intervention_cost": total_cost,
        "liquidity_shortfall": total_sf,
        "peak_risk": peak_risk,
        "budget_violations": float(budget_violations),
    }


def paired_stats(a: List[float], b: List[float]) -> Dict[str, float]:
    xa, xb = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    diff = xa - xb
    sd = float(diff.std(ddof=1))
    n = len(diff)
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    cohens_d = float(diff.mean() / max(sd, 1e-9))
    if np.allclose(diff, 0.0):
        pval = 1.0
    else:
        _, pval = stats.wilcoxon(xa, xb)
    return {
        "mean_a": round(float(xa.mean()), 4),
        "sd_a": round(float(xa.std(ddof=1)), 4),
        "mean_b": round(float(xb.mean()), 4),
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_low": round(float(diff.mean() - t_crit * se), 4),
        "ci95_high": round(float(diff.mean() + t_crit * se), 4),
        "cohens_d": round(cohens_d, 4),
        "wilcoxon_p": float(pval),
    }


def summarize_list(runs: List[Dict[str, float]]) -> Dict[str, Any]:
    out = {}
    for k in ("total_loss", "default_rate", "intervention_cost", "liquidity_shortfall", "peak_risk", "budget_violations"):
        arr = np.array([r[k] for r in runs], dtype=np.float64)
        se = arr.std(ddof=1) / np.sqrt(len(arr))
        t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1))
        out[k] = {
            "mean": round(float(arr.mean()), 4),
            "sd": round(float(arr.std(ddof=1)), 4),
            "ci95_low": round(float(arr.mean() - t_crit * se), 4),
            "ci95_high": round(float(arr.mean() + t_crit * se), 4),
        }
    return out


def study_lead_time_and_backfill() -> Dict[str, Any]:
    df = pd.read_parquet(ROOT / "data/processed/cns_mafsi_panel.parquet")
    meta = json.loads((ROOT / "data/processed/scenario_splits.json").read_text())
    tr_s = meta["splits"]["train"]["scenario_ids"]
    va_s = meta["splits"]["val"]["scenario_ids"]
    te_s = meta["splits"]["test"]["scenario_ids"]

    # 1. BAMLH0A0HYM2 backfill sensitivity (with vs. without hy_spread)
    active = df[df["default_event"] == 0].copy()
    tr = active[active["scenario_id"].isin(tr_s)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)
    va = active[active["scenario_id"].isin(va_s)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)
    te = active[active["scenario_id"].isin(te_s)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)

    backfill_res = {}
    for label, cols in [("with_hy_spread", FEATURE_COLS), ("without_hy_spread", [c for c in FEATURE_COLS if c != "hy_spread"])]:
        sc = StandardScaler().fit(tr[cols].to_numpy(np.float32))
        Xtr, Xva, Xte = sc.transform(tr[cols].to_numpy(np.float32)), sc.transform(va[cols].to_numpy(np.float32)), sc.transform(te[cols].to_numpy(np.float32))
        ytr, yva, yte = tr["target_default_next"].to_numpy(np.int32), va["target_default_next"].to_numpy(np.int32), te["target_default_next"].to_numpy(np.int32)
        sub = {}
        for mname, clf in [
            ("LogisticRegression", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
            ("XGBoost", xgb.XGBClassifier(n_estimators=180, max_depth=6, learning_rate=0.08, eval_metric="logloss", n_jobs=1, random_state=42)),
            ("LightGBM", lgb.LGBMClassifier(n_estimators=180, num_leaves=31, learning_rate=0.08, class_weight="balanced", n_jobs=1, random_state=42, verbose=-1)),
        ]:
            clf.fit(Xtr, ytr)
            thr = find_best_f1_threshold(yva, clf.predict_proba(Xva)[:, 1])
            p_te = clf.predict_proba(Xte)[:, 1]
            sub[mname] = classification_metrics(yte, p_te, threshold=thr)
        backfill_res[label] = sub

    # 2. Lead-time before default onset for CNS-MAFSI TGNN (1, 2, 3, 6 steps prior)
    full_te = df[df["scenario_id"].isin(te_s)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)
    npz = np.load(ROOT / "results/metrics/test_predictions.npz")
    cns_p = npz["CNS_MAFSI_TGNN"]
    full_te["cns_prob"] = cns_p
    act_mask = (full_te["default_event"] == 0).to_numpy()
    ece_active = expected_calibration_error(full_te.loc[act_mask, "target_default_next"].to_numpy(), full_te.loc[act_mask, "cns_prob"].to_numpy())
    cls_active = classification_metrics(full_te.loc[act_mask, "target_default_next"].to_numpy(), full_te.loc[act_mask, "cns_prob"].to_numpy(), threshold=0.5)

    # First default step per (scenario, institution) in test set
    lead_stats = {}
    first_def = full_te[full_te["default_event"] == 1].groupby(["scenario_id", "institution_id"])["step"].min()
    for h in (1, 2, 3, 6):
        hits, total = 0, 0
        for (sid, iid), d_step in first_def.items():
            if d_step >= h:
                row = full_te[(full_te["scenario_id"] == sid) & (full_te["institution_id"] == iid) & (full_te["step"] == d_step - h)]
                if len(row) == 1:
                    total += 1
                    if float(row["cns_prob"].iloc[0]) >= 0.50:
                        hits += 1
        lead_stats[f"t_minus_{h}"] = {"events": total, "detected": hits, "detection_rate": round(hits / max(total, 1), 4)}

    # 3. Systemic Instability Index weight sensitivity (Spearman rank rho)
    eq_loss = np.clip(df["contagion_loss"].to_numpy() / np.maximum(df["equity"].to_numpy(), 1e-3), 0.0, 1.5)
    v = df["systemic_vulnerability"].to_numpy()
    lq = df["liquidity_stress"].to_numpy()
    de = df["default_event"].to_numpy()
    si_orig = np.clip(0.35 * v + 0.30 * lq + 0.20 * eq_loss + 0.45 * de, 0.0, 1.0)
    si_equal = np.clip(0.25 * v + 0.25 * lq + 0.25 * eq_loss + 0.25 * de, 0.0, 1.0)
    si_solv = np.clip(0.20 * v + 0.15 * lq + 0.35 * eq_loss + 0.30 * de, 0.0, 1.0)
    idx_sens = {
        "orig_vs_equal_spearman": round(float(stats.spearmanr(si_orig, si_equal).statistic), 4),
        "orig_vs_solvency_heavy_spearman": round(float(stats.spearmanr(si_orig, si_solv).statistic), 4),
        "orig_saturated_at_1_pct": round(float(np.mean(si_orig >= 0.999) * 100.0), 3),
        "equal_saturated_at_1_pct": round(float(np.mean(si_equal >= 0.999) * 100.0), 3),
        "solv_saturated_at_1_pct": round(float(np.mean(si_solv >= 0.999) * 100.0), 3),
    }

    return {
        "hy_spread_backfill_sensitivity": backfill_res,
        "cns_active_early_warning_detail": {
            "ece": round(float(ece_active), 5),
            "false_alarm_rate_fpr": round(float(cls_active["fpr"]), 5),
            "missed_crisis_rate_fnr": round(float(cls_active["fnr"]), 5),
            "lead_time_detection": lead_stats,
        },
        "instability_index_weight_sensitivity": idx_sens,
    }


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/dataset_config.yaml").read_text())
    mcfg = yaml.safe_load((ROOT / "configs/model_config.yaml").read_text())
    seeds_20 = [42 + 17 * i for i in range(20)]

    print("=== 1. Controlled Multi-Agent Communication Ablation (20 paired seeds) ===")
    comm_specs = {
        "full_cns_mafsi": dict(use_macro_to_liq=True, use_vuln_to_policy=True, use_cont_to_policy=True, use_macro_to_policy=True),
        "no_vuln_to_policy": dict(use_macro_to_liq=True, use_vuln_to_policy=False, use_cont_to_policy=True, use_macro_to_policy=True),
        "no_cont_to_policy": dict(use_macro_to_liq=True, use_vuln_to_policy=True, use_cont_to_policy=False, use_macro_to_policy=True),
        "no_macro_to_policy": dict(use_macro_to_liq=True, use_vuln_to_policy=True, use_cont_to_policy=True, use_macro_to_policy=False),
        "no_policy_comm_all": dict(use_macro_to_liq=True, use_vuln_to_policy=False, use_cont_to_policy=False, use_macro_to_policy=False),
        "broken_macro_to_liq": dict(use_macro_to_liq=False, use_vuln_to_policy=True, use_cont_to_policy=True, use_macro_to_policy=True),
    }
    comm_raw, comm_sum = {}, {}
    for name, kw in comm_specs.items():
        runs = [run_controlled_sim(cfg, mcfg, s, topology="core_periphery", policy_mode="adaptive_mpc", **kw) for s in seeds_20]
        comm_raw[name] = runs
        comm_sum[name] = summarize_list(runs)
        sm = comm_sum[name]
        print(f"  [{name:20s}] Loss={sm['total_loss']['mean']:7.1f}±{sm['total_loss']['sd']:5.1f} | Def={sm['default_rate']['mean']:.3f} | Cost={sm['intervention_cost']['mean']:6.1f} | Viol={sm['budget_violations']['mean']:.1f}")

    comm_tests = {
        k: paired_stats([r["total_loss"] for r in comm_raw["full_cns_mafsi"]], [r["total_loss"] for r in comm_raw[k]])
        for k in comm_specs if k != "full_cns_mafsi"
    }

    print("\n=== 2. Network Topology Robustness (20 paired seeds each) ===")
    topo_out = {}
    for topo in ("core_periphery", "erdos_renyi", "scale_free"):
        topo_out[topo] = {}
        raw_t = {}
        for mode in ("none", "static_rule", "heuristic_cent", "rl_policy", "adaptive_mpc"):
            runs = [run_controlled_sim(cfg, mcfg, s, topology=topo, policy_mode=mode) for s in seeds_20]
            raw_t[mode] = runs
            topo_out[topo][mode] = summarize_list(runs)
            sm = topo_out[topo][mode]
            print(f"  [{topo:14s} | {mode:14s}] Loss={sm['total_loss']['mean']:8.1f}±{sm['total_loss']['sd']:6.1f} | Def={sm['default_rate']['mean']:.3f} | Cost={sm['intervention_cost']['mean']:6.1f}")
        topo_out[topo]["mpc_vs_static_loss_test"] = paired_stats(
            [r["total_loss"] for r in raw_t["adaptive_mpc"]],
            [r["total_loss"] for r in raw_t["static_rule"]],
        )
        topo_out[topo]["mpc_vs_rl_cost_test"] = paired_stats(
            [r["intervention_cost"] for r in raw_t["adaptive_mpc"]],
            [r["intervention_cost"] for r in raw_t["rl_policy"]],
        )

    print("\n=== 3. Lead-Time, Backfill Sensitivity & Index Weight Stability ===")
    diag = study_lead_time_and_backfill()
    print("  Lead-time detection:", diag["cns_active_early_warning_detail"]["lead_time_detection"])
    print("  Index weight sensitivity:", diag["instability_index_weight_sensitivity"])
    print("  hy_spread backfill (LightGBM PR-AUC):",
          "with=", round(diag["hy_spread_backfill_sensitivity"]["with_hy_spread"]["LightGBM"]["pr_auc"], 4),
          "without=", round(diag["hy_spread_backfill_sensitivity"]["without_hy_spread"]["LightGBM"]["pr_auc"], 4))

    payload = {
        "num_paired_seeds": len(seeds_20),
        "seeds": seeds_20,
        "controlled_comm_ablation": comm_sum,
        "controlled_comm_paired_tests": comm_tests,
        "topology_robustness": topo_out,
        "diagnostics": diag,
    }
    out_path = ROOT / "results/metrics/journal_validation.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE] Saved journal validation results to {out_path}")


if __name__ == "__main__":
    main()
