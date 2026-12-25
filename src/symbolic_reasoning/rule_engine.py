"""Module B: Neuro-Symbolic Financial Reasoning Engine.

Combines explicit Basel III / macroprudential symbolic rules with a
differentiable constraint penalty layer for PyTorch models, plus structured
human-readable explanations for systemic vulnerability classifications.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SymbolicViolation:
    rule_name: str
    category: str  # "regulatory_rule" | "structural_constraint" | "market_threshold"
    observed_value: float
    threshold: float
    severity: float  # [0, 1]
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FinancialRuleEngine:
    """Deterministic interpretable rule engine encoding 8 financial stability rules."""

    def __init__(self, thresholds: Dict[str, float] | None = None) -> None:
        t = thresholds or {}
        self.cet1_min = float(t.get("cet1_min", 0.045))
        self.cet1_buffer = float(t.get("cet1_buffer", 0.070))
        self.lcr_min = float(t.get("lcr_min", 1.00))
        self.lcr_warning = float(t.get("lcr_warning", 1.10))
        self.leverage_min = float(t.get("leverage_min", 0.03))
        self.large_exposure_limit = float(t.get("large_exposure_limit", 0.25))
        self.market_stress_z_threshold = float(t.get("market_stress_z_threshold", 2.0))
        self.concentration_hhi_threshold = float(t.get("concentration_hhi_threshold", 0.25))

    def evaluate_institution(self, state: Dict[str, float]) -> Dict[str, Any]:
        """Evaluate all 8 symbolic rules on a single institution-time state."""
        violations: List[SymbolicViolation] = []
        cet1 = float(state.get("capital_ratio", 0.10))
        lcr = float(state.get("liquidity_ratio", 1.25))
        lev = float(state.get("leverage_ratio", 0.06))
        max_exp_ratio = float(state.get("max_single_exposure_ratio", 0.10))
        cum_loss = float(state.get("contagion_loss_ratio", 0.0))
        funding_gap = float(state.get("funding_gap_ratio", 0.0))
        market_z = float(state.get("market_stress_z", 0.0))
        hhi = float(state.get("hhi_concentration", 0.10))

        # Rule 1: Capital Adequacy (Basel III CET1)
        if cet1 < self.cet1_min:
            sev = min(1.0, (self.cet1_min - cet1) / self.cet1_min + 0.5)
            violations.append(
                SymbolicViolation(
                    rule_name="R1_CAPITAL_ADEQUACY",
                    category="regulatory_rule",
                    observed_value=cet1,
                    threshold=self.cet1_min,
                    severity=sev,
                    explanation=f"CET1 capital ratio ({cet1:.3f}) breaches Basel III minimum ({self.cet1_min:.3f}).",
                )
            )
        elif cet1 < self.cet1_buffer:
            sev = (self.cet1_buffer - cet1) / (self.cet1_buffer - self.cet1_min) * 0.45
            violations.append(
                SymbolicViolation(
                    rule_name="R1_CAPITAL_BUFFER_WARNING",
                    category="regulatory_rule",
                    observed_value=cet1,
                    threshold=self.cet1_buffer,
                    severity=sev,
                    explanation=f"CET1 capital ratio ({cet1:.3f}) intrudes into conservation buffer ({self.cet1_buffer:.3f}).",
                )
            )

        # Rule 2: Liquidity Coverage Ratio (LCR)
        if lcr < self.lcr_min:
            sev = min(1.0, (self.lcr_min - lcr) / 0.40 + 0.4)
            violations.append(
                SymbolicViolation(
                    rule_name="R2_LIQUIDITY_COVERAGE",
                    category="regulatory_rule",
                    observed_value=lcr,
                    threshold=self.lcr_min,
                    severity=sev,
                    explanation=f"LCR ({lcr:.3f}) falls below regulatory floor ({self.lcr_min:.2f}).",
                )
            )
        elif lcr < self.lcr_warning:
            sev = (self.lcr_warning - lcr) / (self.lcr_warning - self.lcr_min) * 0.35
            violations.append(
                SymbolicViolation(
                    rule_name="R2_LIQUIDITY_WARNING",
                    category="regulatory_rule",
                    observed_value=lcr,
                    threshold=self.lcr_warning,
                    severity=sev,
                    explanation=f"LCR ({lcr:.3f}) enters early-warning zone (< {self.lcr_warning:.2f}).",
                )
            )

        # Rule 3: Leverage Ratio Constraint
        if lev < self.leverage_min:
            sev = min(1.0, (self.leverage_min - lev) / self.leverage_min + 0.35)
            violations.append(
                SymbolicViolation(
                    rule_name="R3_LEVERAGE_RATIO",
                    category="regulatory_rule",
                    observed_value=lev,
                    threshold=self.leverage_min,
                    severity=sev,
                    explanation=f"Tier-1 leverage ratio ({lev:.3f}) breaches floor ({self.leverage_min:.3f}).",
                )
            )

        # Rule 4: Large Exposure Limit
        if max_exp_ratio > self.large_exposure_limit:
            sev = min(1.0, (max_exp_ratio - self.large_exposure_limit) / 0.25 + 0.25)
            violations.append(
                SymbolicViolation(
                    rule_name="R4_LARGE_EXPOSURE_LIMIT",
                    category="regulatory_rule",
                    observed_value=max_exp_ratio,
                    threshold=self.large_exposure_limit,
                    severity=sev,
                    explanation=f"Single-counterparty exposure ratio ({max_exp_ratio:.3f}) exceeds limit ({self.large_exposure_limit:.2f}).",
                )
            )

        # Rule 5: Default Propagation Rule
        if cum_loss >= cet1 or cet1 <= 0.0:
            sev = 1.0
            violations.append(
                SymbolicViolation(
                    rule_name="R5_DEFAULT_PROPAGATION",
                    category="structural_constraint",
                    observed_value=cum_loss,
                    threshold=max(cet1, 0.0),
                    severity=sev,
                    explanation=f"Cumulative loss ratio ({cum_loss:.3f}) exhausts capital buffer ({cet1:.3f}).",
                )
            )

        # Rule 6: Liquidity Shortage Rule
        if funding_gap > 0.05:
            sev = min(1.0, funding_gap / 0.25)
            violations.append(
                SymbolicViolation(
                    rule_name="R6_LIQUIDITY_SHORTAGE",
                    category="structural_constraint",
                    observed_value=funding_gap,
                    threshold=0.05,
                    severity=sev,
                    explanation=f"Net funding gap ratio ({funding_gap:.3f}) indicates acute liquidity shortage.",
                )
            )

        # Rule 7: Market Stress Threshold
        if market_z > self.market_stress_z_threshold:
            sev = min(1.0, (market_z - self.market_stress_z_threshold) / 3.0)
            violations.append(
                SymbolicViolation(
                    rule_name="R7_MARKET_STRESS_THRESHOLD",
                    category="market_threshold",
                    observed_value=market_z,
                    threshold=self.market_stress_z_threshold,
                    severity=sev,
                    explanation=f"Market volatility z-score ({market_z:.2f}) exceeds crisis threshold ({self.market_stress_z_threshold:.2f}).",
                )
            )

        # Rule 8: Concentration Risk Rule
        if hhi > self.concentration_hhi_threshold:
            sev = min(1.0, (hhi - self.concentration_hhi_threshold) / 0.40)
            violations.append(
                SymbolicViolation(
                    rule_name="R8_CONCENTRATION_RISK",
                    category="structural_constraint",
                    observed_value=hhi,
                    threshold=self.concentration_hhi_threshold,
                    severity=sev,
                    explanation=f"Counterparty HHI concentration ({hhi:.3f}) exceeds limit ({self.concentration_hhi_threshold:.2f}).",
                )
            )

        total_score = float(np.clip(sum(v.severity for v in violations) / 3.0, 0.0, 1.0))
        return {
            "symbolic_risk_score": total_score,
            "num_violations": len(violations),
            "is_vulnerable": total_score >= 0.35,
            "violations": [v.to_dict() for v in violations],
        }

    def batch_risk_score(
        self,
        capital_ratio: np.ndarray,
        liquidity_ratio: np.ndarray,
        leverage_ratio: np.ndarray,
        funding_gap_ratio: np.ndarray,
        market_stress_z: np.ndarray,
        hhi: np.ndarray,
        contagion_loss_ratio: np.ndarray,
    ) -> np.ndarray:
        """Vectorized symbolic risk score in [0, 1] across arrays of institutions."""
        s1 = np.clip((self.cet1_buffer - capital_ratio) / max(self.cet1_buffer - self.cet1_min, 1e-4), 0.0, 1.5)
        s2 = np.clip((self.lcr_warning - liquidity_ratio) / 0.30, 0.0, 1.5)
        s3 = np.clip((self.leverage_min - leverage_ratio) / 0.03, 0.0, 1.2)
        s4 = np.clip((funding_gap_ratio - 0.02) / 0.18, 0.0, 1.2)
        s5 = np.clip((market_stress_z - self.market_stress_z_threshold) / 2.5, 0.0, 1.0)
        s6 = np.clip((hhi - self.concentration_hhi_threshold) / 0.35, 0.0, 1.0)
        s7 = np.clip((contagion_loss_ratio - 0.02) / 0.10, 0.0, 1.5)
        raw = 0.28 * s1 + 0.22 * s2 + 0.10 * s3 + 0.14 * s4 + 0.08 * s5 + 0.06 * s6 + 0.12 * s7
        return np.clip(raw, 0.0, 1.0).astype(np.float32)


class DifferentiableSymbolicLoss(nn.Module):
    """Differentiable neuro-symbolic constraint penalty for PyTorch training.

    Penalizes neural predictions that contradict explicit financial monotonicity
    and regulatory-breach implications:
      1. If capital ratio < CET1_min or LCR < LCR_min, predicted default probability
         and vulnerability must exceed a soft lower bound.
      2. Predicted vulnerability must correlate monotonically with symbolic risk score.
      3. Predicted contagion loss must be non-negative and bounded.
    """

    def __init__(self, cet1_min: float = 0.045, lcr_min: float = 1.00) -> None:
        super().__init__()
        self.cet1_min = cet1_min
        self.lcr_min = lcr_min

    def forward(
        self,
        default_logit: torch.Tensor,
        vuln_pred: torch.Tensor,
        loss_pred: torch.Tensor,
        symbolic_score: torch.Tensor,
        capital_ratio: torch.Tensor,
        liquidity_ratio: torch.Tensor,
    ) -> torch.Tensor:
        default_prob = torch.sigmoid(default_logit)

        # Constraint 1: severe regulatory breach implies high vulnerability floor
        cap_breach = torch.sigmoid((self.cet1_min - capital_ratio) * 40.0)
        lcr_breach = torch.sigmoid((self.lcr_min - liquidity_ratio) * 15.0)
        breach_flag = torch.clamp(cap_breach + lcr_breach, 0.0, 1.0)
        p_breach_floor = F.relu(0.60 * breach_flag - vuln_pred).pow(2).mean()

        # Constraint 2: alignment with interpretable symbolic risk score
        p_sym_align = F.mse_loss(vuln_pred, torch.clamp(0.65 * vuln_pred.detach() + 0.35 * symbolic_score, 0.0, 1.0))

        # Constraint 3: default probability consistency with severe vulnerability
        p_default_align = F.relu(symbolic_score - 0.70) * F.relu(0.45 - default_prob)
        p_default_consistency = p_default_align.pow(2).mean()

        # Constraint 4: non-negative contagion loss
        p_nonneg = F.relu(-loss_pred).pow(2).mean()

        return p_breach_floor + 0.5 * p_sym_align + p_default_consistency + p_nonneg
