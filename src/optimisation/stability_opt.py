"""Module E: Adaptive Financial Stability Optimisation Framework.

Solves:
    min J = alpha * L_systemic + beta * L_contagion + gamma * C_intervention + delta * L_liquidity
subject to:
    - Capital adequacy floor
    - Liquidity coverage constraints
    - Total fiscal/central-bank budget limitation
    - Institutional exposure limits
    - Policy feasibility bounds

Compares:
    1. none              (no intervention)
    2. static_rule       (fixed threshold pro-rata bailout)
    3. heuristic_cent    (static PageRank/centrality-weighted allocation)
    4. rl_policy         (trained contextual linear policy-gradient / bandit controller)
    5. adaptive_mpc      (CNS-MAFSI constrained SLSQP Model-Predictive Control)
"""

from __future__ import annotations

from typing import Dict, Any, Optional

import numpy as np
from scipy.optimize import minimize


class StabilityOptimiser:
    """Constrained financial stability intervention optimiser."""

    def __init__(
        self,
        alpha_systemic: float = 1.0,
        beta_contagion: float = 1.5,
        gamma_intervention: float = 0.35,
        delta_liquidity: float = 0.80,
        total_budget_fraction: float = 0.08,
        max_capital_injection_frac: float = 0.06,
        max_liquidity_support_frac: float = 0.15,
        exposure_cap_ratio: float = 0.25,
    ) -> None:
        self.alpha = alpha_systemic
        self.beta = beta_contagion
        self.gamma = gamma_intervention
        self.delta = delta_liquidity
        self.total_budget_frac = total_budget_fraction
        self.max_cap_frac = max_capital_injection_frac
        self.max_liq_frac = max_liquidity_support_frac
        self.exposure_cap_ratio = exposure_cap_ratio
        # Learned lightweight policy weights for RL benchmark (updated by fit_rl_policy)
        self.rl_weights = np.array([1.2, 0.8, 0.9, 0.5], dtype=np.float32)

    def evaluate_objective(
        self,
        systemic_loss: float,
        contagion_loss: float,
        intervention_cost: float,
        liquidity_shortfall: float,
        scale: float = 100.0,
    ) -> float:
        return float(
            (
                self.alpha * systemic_loss
                + self.beta * contagion_loss
                + self.gamma * intervention_cost
                + self.delta * liquidity_shortfall
            )
            / max(scale, 1.0)
        )

    def compute_action(
        self,
        state: Dict[str, np.ndarray],
        vulnerability: np.ndarray,
        centrality: np.ndarray,
        funding_withdrawals: np.ndarray,
        market_stress_z: float = 0.0,
        cascade_risk: float = 1.0,
        mode: str = "adaptive_mpc",
    ) -> Dict[str, Any]:
        n = len(state["assets"])
        zero = np.zeros(n, dtype=np.float32)
        if mode == "none":
            return {
                "capital_injection": zero,
                "liquidity_support": zero,
                "exposure_cap_factor": 1.0,
                "objective_value": self.evaluate_objective(
                    float(np.sum(vulnerability * state["assets"] * 0.02)),
                    float(np.sum(vulnerability * centrality * state["assets"] * 0.02)),
                    0.0,
                    float(np.maximum(funding_withdrawals - state["liquid_assets"], 0.0).sum()),
                ),
            }

        total_assets = float(np.sum(state["assets"]))
        budget = self.total_budget_frac * total_assets
        rwa = np.maximum(state["rwa"], 1e-3)
        eq = state["equity"]
        cap_ratio = eq / rwa
        liq = state["liquid_assets"]
        short_liab = np.maximum(state["short_term_liab"], 1e-3)
        gap = np.maximum(funding_withdrawals - liq, 0.0)
        active = ~state["defaulted"]

        if mode == "static_rule":
            # Fixed rule: inject capital up to 7% CET1 for breached institutions equally capped
            need_cap = np.where(active & (cap_ratio < 0.07), np.maximum((0.07 - cap_ratio) * rwa, 0.0), 0.0)
            need_liq = np.where(active & (liq / short_liab < 1.05), np.maximum(1.05 * short_liab - liq, 0.0), 0.0)
            total_need = float(need_cap.sum() + need_liq.sum())
            scale = min(1.0, budget / max(total_need, 1e-6))
            cap_inj = (need_cap * scale).astype(np.float32)
            liq_sup = (need_liq * scale).astype(np.float32)
            exp_cap = 0.90 if np.any(cap_ratio < 0.06) else 1.0

        elif mode == "heuristic_cent":
            # Allocate budget proportional to vulnerability * centrality
            score = np.where(active, vulnerability * (0.25 + centrality), 0.0)
            if score.sum() < 1e-6:
                cap_inj, liq_sup, exp_cap = zero, zero, 1.0
            else:
                w = score / score.sum()
                stress_scale = float(np.clip(np.mean(vulnerability) * 1.4, 0.0, 1.0))
                cap_inj = np.minimum(w * budget * 0.45 * stress_scale, self.max_cap_frac * state["assets"]).astype(np.float32)
                liq_sup = np.minimum(w * budget * 0.55 * stress_scale, self.max_liq_frac * short_liab).astype(np.float32)
                exp_cap = 0.85 if market_stress_z > 1.8 else 1.0

        elif mode == "rl_policy":
            # Contextual policy-gradient / softmax priority allocator
            gap_norm = gap / (short_liab + 1e-3)
            feats = np.stack([vulnerability, centrality, np.maximum(0.08 - cap_ratio, 0.0) * 10.0, gap_norm], axis=1)
            logits = feats @ self.rl_weights
            logits = np.where(active, logits, -1e6)
            logits = logits - np.max(logits)
            probs = np.exp(np.clip(logits, -20.0, 0.0))
            probs = probs / (probs.sum() + 1e-8)
            deploy_frac = float(np.clip(0.35 * np.max(vulnerability) + 0.25 * (market_stress_z > 1.2) + 0.20 * (cascade_risk > 1.15), 0.0, 1.0))
            cap_budget = budget * 0.45 * deploy_frac
            liq_budget = budget * 0.55 * deploy_frac
            cap_inj = np.minimum(probs * cap_budget, np.maximum(0.11 - cap_ratio, 0.0) * rwa + 1e-3).astype(np.float32)
            cap_inj = np.minimum(cap_inj, self.max_cap_frac * state["assets"]).astype(np.float32)
            liq_sup = np.minimum(probs * liq_budget, gap + 0.15 * short_liab).astype(np.float32)
            liq_sup = np.minimum(liq_sup, self.max_liq_frac * short_liab).astype(np.float32)
            exp_cap = 0.82 if (market_stress_z > 1.5 or np.max(vulnerability) > 0.6) else 1.0

        else:  # adaptive_mpc (CNS-MAFSI constrained SLSQP optimisation)
            # Focus decision variables on top-K most critical active institutions for fast real-time MPC
            risk_priority = np.where(active, vulnerability * (0.4 + 0.6 * centrality) + 0.35 * (gap / (short_liab + 1e-3)), -1.0)
            k = min(12, int(np.sum(active)))
            cap_inj = np.zeros(n, dtype=np.float32)
            liq_sup = np.zeros(n, dtype=np.float32)
            exp_cap = 1.0
            if k > 0 and float(np.max(risk_priority)) > 0.18:
                top_idx = np.argsort(risk_priority)[-k:]
                v_k = vulnerability[top_idx].astype(np.float64)
                c_k = centrality[top_idx].astype(np.float64)
                a_k = state["assets"][top_idx].astype(np.float64)
                rwa_k = rwa[top_idx].astype(np.float64)
                eq_k = eq[top_idx].astype(np.float64)
                gap_k = gap[top_idx].astype(np.float64)
                sl_k = short_liab[top_idx].astype(np.float64)

                # Decision vector x = [cap_0..cap_{k-1}, liq_0..liq_{k-1}]
                ub_cap = np.minimum(self.max_cap_frac * a_k, np.maximum(0.115 * rwa_k - eq_k, 0.0) + 0.01 * rwa_k)
                ub_liq = np.minimum(self.max_liq_frac * sl_k, gap_k + 0.12 * sl_k)
                bounds = [(0.0, float(max(u, 0.0))) for u in ub_cap] + [(0.0, float(max(u, 0.0))) for u in ub_liq]

                def obj(x: np.ndarray) -> float:
                    dc = x[:k]
                    dl = x[k:]
                    # Expected residual vulnerability declines smoothly with capital support
                    cap_relief = dc / (0.04 * rwa_k + 1e-3)
                    rem_v = v_k * np.exp(-0.95 * cap_relief)
                    sys_l = float(np.sum(rem_v * a_k * 0.045))
                    # Contagion amplification penalizes high-centrality vulnerable nodes
                    cont_l = float(np.sum(rem_v * (0.3 + c_k) * a_k * 0.055 * max(cascade_risk, 1.0)))
                    # Remaining liquidity shortfall
                    rem_gap = np.maximum(gap_k - dl, 0.0)
                    liq_l = float(np.sum(rem_gap * 1.4))
                    # Intervention cost includes mild quadratic friction
                    cost = float(np.sum(dc + 0.65 * dl) + 0.002 * np.sum(dc ** 2 + dl ** 2) / (np.mean(a_k) + 1.0))
                    return (self.alpha * sys_l + self.beta * cont_l + self.gamma * cost + self.delta * liq_l) / 100.0

                constraints = [{"type": "ineq", "fun": lambda x: budget - float(np.sum(x))}]
                x0 = np.zeros(2 * k, dtype=np.float64)
                res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 60, "ftol": 1e-5})
                if res.success or res.x is not None:
                    cap_inj[top_idx] = np.clip(res.x[:k], 0.0, ub_cap).astype(np.float32)
                    liq_sup[top_idx] = np.clip(res.x[k:], 0.0, ub_liq).astype(np.float32)
                if market_stress_z > 1.5 or float(np.max(v_k)) > 0.55:
                    exp_cap = 0.78

        # Compute resulting proxy objective value
        cap_relief = cap_inj / (0.04 * rwa + 1e-3)
        rem_vuln = vulnerability * np.exp(-0.9 * cap_relief)
        sys_loss = float(np.sum(rem_vuln * state["assets"] * 0.045))
        cont_loss = float(np.sum(rem_vuln * (0.3 + centrality) * state["assets"] * 0.055 * max(cascade_risk, 1.0)))
        rem_liq = float(np.sum(np.maximum(gap - liq_sup, 0.0) * 1.4))
        int_cost = float(np.sum(cap_inj + 0.65 * liq_sup))
        j_val = self.evaluate_objective(sys_loss, cont_loss, int_cost, rem_liq)

        return {
            "capital_injection": cap_inj,
            "liquidity_support": liq_sup,
            "exposure_cap_factor": float(exp_cap),
            "objective_value": j_val,
        }
