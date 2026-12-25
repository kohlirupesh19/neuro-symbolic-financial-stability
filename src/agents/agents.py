"""Module C: Five interacting financial intelligence agents in CNS-MAFSI.

Agents communicate exclusively through structured AgentMessage objects over
a MessageBus so their interactions are observable, auditable, and ablatable.
"""

from __future__ import annotations

from typing import Dict, Any, Optional

import numpy as np

from src.agents.protocol import AgentMessage, MessageBus
from src.contagion.engine import propagate_contagion
from src.symbolic_reasoning.rule_engine import FinancialRuleEngine


class MacroFinancialShockAgent:
    """Agent 1: Generates macro shocks and detects market volatility regimes."""

    name = "MacroFinancialShockAgent"

    def __init__(self, regime_vol_thresholds: tuple[float, float] = (20.0, 32.0)) -> None:
        self.elevated_thr, self.crisis_thr = regime_vol_thresholds

    def step(
        self,
        bus: MessageBus,
        scenario_id: int,
        step: int,
        macro_state: Dict[str, float],
        enabled: bool = True,
    ) -> Dict[str, Any]:
        if not enabled:
            out = {
                "inflation_yoy": 2.0,
                "fed_funds": 2.5,
                "unemployment": 4.5,
                "gdp_growth_yoy": 2.5,
                "vix": 15.0,
                "hy_spread": 3.5,
                "rate_change_1m": 0.0,
                "market_stress_z": 0.0,
                "volatility_regime": 0,
                "macro_shock_intensity": 0.0,
            }
        else:
            vix = float(macro_state["vix"])
            if vix >= self.crisis_thr:
                regime = 2  # Crisis
            elif vix >= self.elevated_thr:
                regime = 1  # Elevated
            else:
                regime = 0  # Normal

            z = float(macro_state["market_stress_z"])
            shock_intensity = float(
                np.clip(
                    0.30 * max(0.0, macro_state["inflation_yoy"] - 2.5) / 5.0
                    + 0.25 * max(0.0, macro_state["rate_change_1m"]) / 0.75
                    + 0.25 * max(0.0, macro_state["unemployment"] - 5.0) / 5.0
                    + 0.20 * max(0.0, -macro_state["gdp_growth_yoy"]) / 4.0
                    + 0.35 * max(0.0, z) / 3.0,
                    0.0,
                    2.5,
                )
            )
            out = {**macro_state, "volatility_regime": regime, "macro_shock_intensity": shock_intensity}

        priority = 3 if out["volatility_regime"] == 2 else (2 if out["volatility_regime"] == 1 else 1)
        for target in ("InstitutionalVulnerabilityAgent", "MarketLiquidityAgent", "AdaptivePolicyAgent"):
            bus.send(
                AgentMessage(
                    sender=self.name,
                    receiver=target,
                    step=step,
                    scenario_id=scenario_id,
                    msg_type="MACRO_REGIME_UPDATE",
                    payload=out,
                    priority=priority,
                )
            )
        return out


class InstitutionalVulnerabilityAgent:
    """Agent 2: Evaluates institution-level vulnerability via neuro-symbolic rules."""

    name = "InstitutionalVulnerabilityAgent"

    def __init__(self, rule_engine: FinancialRuleEngine) -> None:
        self.rule_engine = rule_engine

    def step(
        self,
        bus: MessageBus,
        scenario_id: int,
        step: int,
        state: Dict[str, np.ndarray],
        network_metrics: Dict[str, np.ndarray],
        use_symbolic: bool = True,
        use_comm: bool = True,
    ) -> Dict[str, Any]:
        macro_msgs = bus.receive(self.name, "MACRO_REGIME_UPDATE") if use_comm else []
        macro = macro_msgs[-1].payload if macro_msgs else {"market_stress_z": 0.0, "macro_shock_intensity": 0.0}

        market_z_vec = np.full(len(state["assets"]), float(macro["market_stress_z"]), dtype=np.float32)
        cap_ratio = state["equity"] / np.maximum(state["rwa"], 1e-3)
        lev_ratio = state["equity"] / np.maximum(state["assets"], 1e-3)
        lcr = state["liquid_assets"] / np.maximum(state["short_term_liab"], 1e-3)
        loss_ratio = state["prev_loss"] / np.maximum(state["equity"] + state["prev_loss"], 1e-3)

        if use_symbolic:
            sym_score = self.rule_engine.batch_risk_score(
                capital_ratio=cap_ratio,
                liquidity_ratio=lcr,
                leverage_ratio=lev_ratio,
                funding_gap_ratio=state["funding_gap_ratio"],
                market_stress_z=market_z_vec,
                hhi=network_metrics["hhi_concentration"],
                contagion_loss_ratio=loss_ratio,
            )
        else:
            # Purely heuristic capital/leverage proxy without symbolic rule suite
            sym_score = np.clip(0.5 * (0.10 - cap_ratio) / 0.08 + 0.5 * loss_ratio, 0.0, 1.0).astype(np.float32)

        # Combine institution vulnerability with network systemic centrality
        vuln_score = np.clip(
            0.70 * sym_score + 0.30 * network_metrics["centrality"] * (0.3 + 0.7 * float(np.clip(macro["macro_shock_intensity"], 0.0, 1.0))),
            0.0,
            1.0,
        ).astype(np.float32)
        vulnerable_idx = np.where((vuln_score >= 0.45) | state["defaulted"])[0].tolist()

        out = {
            "capital_ratio": cap_ratio,
            "leverage_ratio": lev_ratio,
            "liquidity_ratio": lcr,
            "symbolic_score": sym_score,
            "vulnerability_score": vuln_score,
            "vulnerable_indices": vulnerable_idx,
            "market_stress_z": float(macro["market_stress_z"]),
        }
        if use_comm:
            for target in ("ContagionPropagationAgent", "AdaptivePolicyAgent"):
                bus.send(
                    AgentMessage(
                        sender=self.name,
                        receiver=target,
                        step=step,
                        scenario_id=scenario_id,
                        msg_type="VULNERABILITY_ALERT",
                        payload={
                            "mean_vulnerability": float(vuln_score.mean()),
                            "max_vulnerability": float(vuln_score.max()),
                            "num_vulnerable": len(vulnerable_idx),
                            "vulnerable_indices": vulnerable_idx,
                            "vulnerability_score": vuln_score,
                        },
                        priority=3 if len(vulnerable_idx) >= 8 else (2 if len(vulnerable_idx) >= 3 else 1),
                    )
                )
        return out


class MarketLiquidityAgent:
    """Agent 4: Models funding withdrawals, liquidity shortages, and stress feedback."""

    name = "MarketLiquidityAgent"

    def step(
        self,
        bus: MessageBus,
        scenario_id: int,
        step: int,
        state: Dict[str, np.ndarray],
        rng: np.random.Generator,
        regime_withdrawal_base: float = 0.0,
        use_liquidity_feedback: bool = True,
        use_comm: bool = True,
    ) -> Dict[str, Any]:
        macro_msgs = bus.receive(self.name, "MACRO_REGIME_UPDATE") if use_comm else []
        macro = macro_msgs[-1].payload if macro_msgs else {"volatility_regime": 0, "market_stress_z": 0.0}

        n = len(state["assets"])
        if not use_liquidity_feedback:
            withdrawals = np.zeros(n, dtype=np.float32)
            gap_ratio = np.zeros(n, dtype=np.float32)
            liq_stress = np.zeros(n, dtype=np.float32)
        else:
            vol_mult = {0: 0.015, 1: 0.055, 2: 0.140}.get(int(macro["volatility_regime"]), 0.015)
            prev_loss_ratio = state["prev_loss"] / np.maximum(state["equity"] + state["prev_loss"], 1e-3)
            run_factor = np.clip(regime_withdrawal_base + vol_mult + 0.35 * prev_loss_ratio, 0.0, 0.55)
            noise = rng.uniform(0.7, 1.3, size=n).astype(np.float32)
            withdrawals = (state["short_term_liab"] * run_factor * noise).astype(np.float32)
            gap = np.maximum(withdrawals - state["liquid_assets"], 0.0)
            gap_ratio = (gap / np.maximum(state["short_term_liab"], 1e-3)).astype(np.float32)
            liq_stress = np.clip(withdrawals / np.maximum(state["liquid_assets"] + 1e-3, 1e-3), 0.0, 2.0) / 2.0

        out = {
            "funding_withdrawals": withdrawals,
            "funding_gap_ratio": gap_ratio,
            "liquidity_stress": liq_stress.astype(np.float32),
            "total_shortfall": float(np.maximum(withdrawals - state["liquid_assets"], 0.0).sum()),
        }
        if use_comm:
            for target in ("ContagionPropagationAgent", "AdaptivePolicyAgent"):
                bus.send(
                    AgentMessage(
                        sender=self.name,
                        receiver=target,
                        step=step,
                        scenario_id=scenario_id,
                        msg_type="LIQUIDITY_STRESS_REPORT",
                        payload=out,
                        priority=3 if out["total_shortfall"] > 50.0 else 1,
                    )
                )
        return out


class ContagionPropagationAgent:
    """Agent 3: Simulates direct, indirect, and fire-sale contagion cascades."""

    name = "ContagionPropagationAgent"

    def __init__(self, recovery_rate: float = 0.40, fire_sale_impact: float = 0.06) -> None:
        self.recovery_rate = recovery_rate
        self.fire_sale_impact = fire_sale_impact

    def step(
        self,
        bus: MessageBus,
        scenario_id: int,
        step: int,
        W_causal: np.ndarray,
        W_corr: np.ndarray,
        state: Dict[str, np.ndarray],
        initial_shock: np.ndarray,
        use_causal_edges: bool = True,
        use_liquidity_feedback: bool = True,
        use_comm: bool = True,
    ) -> Dict[str, Any]:
        liq_msgs = bus.receive(self.name, "LIQUIDITY_STRESS_REPORT") if use_comm else []
        _vuln_msgs = bus.receive(self.name, "VULNERABILITY_ALERT") if use_comm else []
        withdrawals = liq_msgs[-1].payload["funding_withdrawals"] if liq_msgs else np.zeros_like(initial_shock)

        res = propagate_contagion(
            W_causal=W_causal,
            W_corr=W_corr,
            equity=state["equity"],
            assets=state["assets"],
            liquid_assets=state["liquid_assets"],
            already_defaulted=state["defaulted"],
            initial_shock=initial_shock,
            funding_withdrawal=withdrawals,
            recovery_rate=self.recovery_rate,
            fire_sale_impact=self.fire_sale_impact,
            use_causal_edges=use_causal_edges,
            use_liquidity_feedback=use_liquidity_feedback,
        )

        out = {
            "direct_loss": res.direct_loss,
            "indirect_loss": res.indirect_loss,
            "fire_sale_loss": res.fire_sale_loss,
            "total_loss": res.total_loss,
            "new_defaults": res.new_defaults,
            "cascade_depth": res.cascade_depth,
            "price_discount": res.price_discount,
            "amplification_ratio": res.amplification_ratio,
        }
        if use_comm:
            bus.send(
                AgentMessage(
                    sender=self.name,
                    receiver="AdaptivePolicyAgent",
                    step=step,
                    scenario_id=scenario_id,
                    msg_type="CONTAGION_CASCADE_EVENT",
                    payload={
                        "total_loss": float(res.total_loss.sum()),
                        "indirect_loss": float(res.indirect_loss.sum()),
                        "fire_sale_loss": float(res.fire_sale_loss.sum()),
                        "new_default_count": int(res.new_defaults.sum()),
                        "cascade_depth": res.cascade_depth,
                        "amplification_ratio": res.amplification_ratio,
                    },
                    priority=3 if int(res.new_defaults.sum()) > 0 else 1,
                )
            )
        return out


class AdaptivePolicyAgent:
    """Agent 5: Dispatches constrained stability interventions based on agent alerts."""

    name = "AdaptivePolicyAgent"

    def step(
        self,
        bus: MessageBus,
        scenario_id: int,
        step: int,
        state: Dict[str, np.ndarray],
        network_metrics: Dict[str, np.ndarray],
        optimiser,
        policy_mode: str = "adaptive_mpc",
        use_comm: bool = True,
    ) -> Dict[str, Any]:
        macro_msgs = bus.receive(self.name, "MACRO_REGIME_UPDATE") if use_comm else []
        vuln_msgs = bus.receive(self.name, "VULNERABILITY_ALERT") if use_comm else []
        liq_msgs = bus.receive(self.name, "LIQUIDITY_STRESS_REPORT") if use_comm else []
        cont_msgs = bus.receive(self.name, "CONTAGION_CASCADE_EVENT") if use_comm else []

        if vuln_msgs:
            vuln = vuln_msgs[-1].payload["vulnerability_score"]
        else:
            cap_r = state["equity"] / np.maximum(state["rwa"], 1e-3)
            vuln = np.clip((0.09 - cap_r) / 0.06, 0.0, 1.0).astype(np.float32)

        withdrawals = liq_msgs[-1].payload["funding_withdrawals"] if liq_msgs else np.zeros(len(state["assets"]), dtype=np.float32)
        market_stress_z = float(macro_msgs[-1].payload["market_stress_z"]) if macro_msgs else 0.0
        cascade_risk = float(cont_msgs[-1].payload["amplification_ratio"]) if cont_msgs else 1.0

        decision = optimiser.compute_action(
            state=state,
            vulnerability=vuln,
            centrality=network_metrics["centrality"],
            funding_withdrawals=withdrawals,
            market_stress_z=market_stress_z,
            cascade_risk=cascade_risk,
            mode=policy_mode,
        )
        if use_comm:
            bus.send(
                AgentMessage(
                    sender=self.name,
                    receiver="ContagionPropagationAgent",
                    step=step,
                    scenario_id=scenario_id,
                    msg_type="POLICY_INTERVENTION_ACTION",
                    payload={
                        "mode": policy_mode,
                        "total_capital_injection": float(decision["capital_injection"].sum()),
                        "total_liquidity_support": float(decision["liquidity_support"].sum()),
                        "exposure_cap_active": bool(decision["exposure_cap_factor"] < 0.99),
                        "objective_cost": float(decision["objective_value"]),
                    },
                    priority=2 if decision["capital_injection"].sum() > 0 else 1,
                )
            )
        return decision
