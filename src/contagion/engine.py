"""Contagion Propagation Engine combining DebtRank-style network cascades,
direct counterparty losses, second-order amplification, and asset fire-sale feedback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

import numpy as np


@dataclass
class ContagionStepResult:
    direct_loss: np.ndarray
    indirect_loss: np.ndarray
    fire_sale_loss: np.ndarray
    total_loss: np.ndarray
    new_defaults: np.ndarray
    cascade_depth: int
    price_discount: float
    amplification_ratio: float


def propagate_contagion(
    W_causal: np.ndarray,
    W_corr: np.ndarray,
    equity: np.ndarray,
    assets: np.ndarray,
    liquid_assets: np.ndarray,
    already_defaulted: np.ndarray,
    initial_shock: np.ndarray,
    funding_withdrawal: np.ndarray,
    recovery_rate: float = 0.40,
    fire_sale_impact: float = 0.06,
    use_causal_edges: bool = True,
    use_liquidity_feedback: bool = True,
    max_rounds: int = 8,
) -> ContagionStepResult:
    """Simulate multi-round financial contagion propagation for one time step.

    Direct loss: exposure losses from defaulted counterparties: (1-R) * W[i, j].
    Indirect loss: DebtRank-style distress transmission along exposures.
    Fire-sale loss: forced asset liquidations depressing common asset prices.
    """
    n = len(equity)
    W_eff = W_causal.copy() if use_causal_edges else W_corr.copy()
    if use_causal_edges:
        # Correlation edges contribute smaller secondary mark-to-market channel
        W_eff = W_causal + 0.15 * W_corr

    safe_eq = np.maximum(equity, 1e-3)
    safe_assets = np.maximum(assets, 1e-3)

    # Round 0: exogenous shock
    direct_loss = np.maximum(initial_shock, 0.0).astype(np.float32)
    indirect_loss = np.zeros(n, dtype=np.float32)
    fire_sale_loss = np.zeros(n, dtype=np.float32)

    defaulted = already_defaulted.copy().astype(bool)
    distress = np.clip(direct_loss / safe_eq, 0.0, 1.0)
    prev_distress = np.zeros(n, dtype=np.float32)
    newly_defaulted = (equity - direct_loss <= 0.0) & (~defaulted)
    defaulted = defaulted | newly_defaulted

    cascade_depth = 0
    total_forced_sale = 0.0
    price_discount = 0.0

    # Iterative cascade rounds
    for r in range(1, max_rounds + 1):
        delta_h = np.clip(distress - prev_distress, 0.0, 1.0)
        if np.max(delta_h) < 1e-3 and not np.any(newly_defaulted):
            break

        # Direct counterparty default losses
        if np.any(newly_defaulted):
            d_loss = (1.0 - recovery_rate) * (W_eff @ newly_defaulted.astype(np.float32))
            direct_loss += d_loss

        # Second-order DebtRank distress transmission
        ind_round = 0.35 * (W_eff @ delta_h) / (1.0 + 0.1 * r)
        indirect_loss += ind_round

        # Liquidity withdrawal and fire-sale feedback
        fs_round = np.zeros(n, dtype=np.float32)
        if use_liquidity_feedback:
            cash_shortfall = np.maximum(funding_withdrawal - liquid_assets, 0.0)
            stressed_sale = 0.30 * delta_h * np.minimum(liquid_assets, 0.25 * safe_assets)
            forced_sale = cash_shortfall + stressed_sale
            round_sale = float(np.sum(forced_sale))
            total_forced_sale += round_sale
            # Exponential market price impact
            frac_sold = total_forced_sale / (float(np.sum(safe_assets)) + 1e-6)
            new_discount = float(1.0 - np.exp(-fire_sale_impact * 8.0 * frac_sold))
            delta_discount = max(0.0, new_discount - price_discount)
            price_discount = new_discount
            # Common-asset exposure amplifies mark-to-market losses
            corr_weight = W_corr.sum(axis=1) / (safe_assets + 1e-6)
            fs_round = delta_discount * safe_assets * (0.20 + 0.45 * np.clip(corr_weight, 0.0, 1.0))
            fire_sale_loss += fs_round

        prev_distress = distress.copy()
        cum_loss = direct_loss + indirect_loss + fire_sale_loss
        distress = np.clip(cum_loss / safe_eq, 0.0, 1.0)
        round_defaults = (equity - cum_loss <= 0.0) & (~defaulted)
        if np.any(round_defaults) or float(np.sum(ind_round + fs_round)) > 0.05:
            cascade_depth = r
        newly_defaulted = round_defaults
        defaulted = defaulted | round_defaults

    total_loss = direct_loss + indirect_loss + fire_sale_loss
    base_sum = float(np.sum(np.maximum(initial_shock, 0.0)))
    amp = float(np.sum(total_loss) / max(base_sum, 1.0)) if base_sum > 0.01 else 1.0

    return ContagionStepResult(
        direct_loss=direct_loss,
        indirect_loss=indirect_loss,
        fire_sale_loss=fire_sale_loss,
        total_loss=total_loss,
        new_defaults=defaulted & (~already_defaulted),
        cascade_depth=cascade_depth,
        price_discount=price_discount,
        amplification_ratio=amp,
    )
