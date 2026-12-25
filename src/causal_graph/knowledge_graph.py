"""Module A: Dynamic Causal Financial Knowledge Graph (G_t = (V, E_t, W_t)).

Models heterogeneous financial entities as directed weighted graph nodes and
distinguishes contractual/structural causal edges from statistical correlation
edges explicitly via edge attribute `causal_type`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import networkx as nx
import numpy as np
import torch


ENTITY_TYPES: List[str] = [
    "commercial_bank",
    "investment_institution",
    "insurance_company",
    "central_bank",
    "financial_market",
    "corporate_borrower",
    "sovereign_entity",
    "liquidity_provider",
]

EDGE_TYPES: Dict[str, str] = {
    # Contractual / balance-sheet mechanisms (domain-assumed causal_structural)
    "interbank_lending": "causal_structural",
    "credit_exposure": "causal_structural",
    "funding_dependency": "causal_structural",
    "asset_ownership": "causal_structural",
    "liquidity_dependency": "causal_structural",
    # Non-causal statistical co-movement edges
    "market_correlation": "statistical_correlation",
    "common_asset_exposure": "statistical_correlation",
}

ENTITY_TYPE_PREFIX: Dict[str, str] = {
    "commercial_bank": "CB",
    "investment_institution": "IB",
    "insurance_company": "IN",
    "central_bank": "CBK",
    "financial_market": "FM",
    "corporate_borrower": "CP",
    "sovereign_entity": "SV",
    "liquidity_provider": "LP",
}


@dataclass
class InstitutionMeta:
    node_id: int
    code: str
    entity_type: str
    tier: str  # "core" | "mid" | "periphery"
    base_assets: float
    base_equity_ratio: float
    base_lcr: float
    is_synthetic: bool = True


def build_institution_registry(entity_counts: Dict[str, int], rng: np.random.Generator) -> List[InstitutionMeta]:
    """Generate a synthetic registry of heterogeneous financial institutions."""
    registry: List[InstitutionMeta] = []
    node_id = 0
    for etype, count in entity_counts.items():
        prefix = ENTITY_TYPE_PREFIX[etype]
        for i in range(1, count + 1):
            if etype == "central_bank":
                tier = "core"
                base_assets = 2500.0
                eq_ratio = 0.25
                lcr = 3.50
            elif etype == "sovereign_entity":
                tier = "core"
                base_assets = float(rng.uniform(1200.0, 2200.0))
                eq_ratio = float(rng.uniform(0.18, 0.28))
                lcr = float(rng.uniform(1.80, 2.60))
            elif etype == "commercial_bank":
                tier = "core" if i <= 6 else ("mid" if i <= 12 else "periphery")
                base_assets = float(rng.lognormal(mean=6.0 if tier == "core" else 5.0, sigma=0.35))
                eq_ratio = float(np.clip(rng.normal(0.088, 0.016), 0.055, 0.145))
                lcr = float(np.clip(rng.normal(1.28, 0.18), 0.98, 1.85))
            elif etype == "investment_institution":
                tier = "core" if i <= 3 else ("mid" if i <= 7 else "periphery")
                base_assets = float(rng.lognormal(mean=5.4, sigma=0.40))
                eq_ratio = float(np.clip(rng.normal(0.082, 0.020), 0.050, 0.140))
                lcr = float(np.clip(rng.normal(1.18, 0.20), 0.92, 1.70))
            elif etype == "insurance_company":
                tier = "mid" if i <= 4 else "periphery"
                base_assets = float(rng.lognormal(mean=5.1, sigma=0.30))
                eq_ratio = float(np.clip(rng.normal(0.125, 0.025), 0.075, 0.200))
                lcr = float(np.clip(rng.normal(1.45, 0.20), 1.05, 2.00))
            elif etype == "financial_market":
                tier = "core"
                base_assets = float(rng.uniform(700.0, 1400.0))
                eq_ratio = float(rng.uniform(0.14, 0.22))
                lcr = float(rng.uniform(1.50, 2.10))
            elif etype == "liquidity_provider":
                tier = "mid"
                base_assets = float(rng.lognormal(mean=4.8, sigma=0.30))
                eq_ratio = float(np.clip(rng.normal(0.095, 0.018), 0.060, 0.150))
                lcr = float(np.clip(rng.normal(1.40, 0.22), 1.00, 1.95))
            else:  # corporate_borrower
                tier = "periphery"
                base_assets = float(rng.lognormal(mean=4.1, sigma=0.45))
                eq_ratio = float(np.clip(rng.normal(0.28, 0.08), 0.12, 0.48))
                lcr = float(np.clip(rng.normal(1.15, 0.25), 0.80, 1.80))

            registry.append(
                InstitutionMeta(
                    node_id=node_id,
                    code=f"{prefix}_{i:02d}",
                    entity_type=etype,
                    tier=tier,
                    base_assets=base_assets,
                    base_equity_ratio=eq_ratio,
                    base_lcr=lcr,
                )
            )
            node_id += 1
    return registry


def _select_edge_type(src: InstitutionMeta, dst: InstitutionMeta, rng: np.random.Generator) -> str:
    """Assign a financially plausible directed edge type between institutions."""
    if src.entity_type == "central_bank":
        return "liquidity_dependency"
    if dst.entity_type == "central_bank":
        return "funding_dependency"
    if src.entity_type == "commercial_bank" and dst.entity_type == "commercial_bank":
        return str(rng.choice(["interbank_lending", "funding_dependency", "common_asset_exposure"], p=[0.55, 0.25, 0.20]))
    if dst.entity_type == "corporate_borrower":
        return "credit_exposure"
    if src.entity_type == "liquidity_provider":
        return "liquidity_dependency"
    if src.entity_type == "financial_market" or dst.entity_type == "financial_market":
        return str(rng.choice(["market_correlation", "asset_ownership", "common_asset_exposure"], p=[0.45, 0.30, 0.25]))
    if dst.entity_type == "sovereign_entity":
        return str(rng.choice(["asset_ownership", "credit_exposure"], p=[0.65, 0.35]))
    if src.entity_type == "insurance_company" or src.entity_type == "investment_institution":
        return str(rng.choice(["asset_ownership", "common_asset_exposure", "market_correlation"], p=[0.45, 0.30, 0.25]))
    return str(rng.choice(["interbank_lending", "credit_exposure", "market_correlation"], p=[0.4, 0.35, 0.25]))


def build_base_causal_graph(
    registry: List[InstitutionMeta],
    rng: np.random.Generator,
    prob_core: float = 0.55,
    prob_mixed: float = 0.22,
    prob_periphery: float = 0.06,
    density_scale: float = 1.0,
    concentration_alpha: float = 1.5,
) -> nx.DiGraph:
    """Construct base directed financial dependency graph G_0."""
    G = nx.DiGraph()
    for inst in registry:
        G.add_node(
            inst.node_id,
            code=inst.code,
            entity_type=inst.entity_type,
            tier=inst.tier,
            base_assets=inst.base_assets,
            is_synthetic=True,
        )

    n = len(registry)
    for i in range(n):
        src = registry[i]
        for j in range(n):
            if i == j:
                continue
            dst = registry[j]
            if src.tier == "core" and dst.tier == "core":
                p = prob_core
            elif src.tier == "periphery" and dst.tier == "periphery":
                p = prob_periphery
            else:
                p = prob_mixed
            p = float(np.clip(p * density_scale, 0.01, 0.85))
            if rng.random() < p:
                etype = _select_edge_type(src, dst, rng)
                ctype = EDGE_TYPES[etype]
                # Heavy-tailed exposure weights reflecting real-world concentration
                raw_w = float(rng.pareto(concentration_alpha) + 0.2)
                scale = 0.04 * min(src.base_assets, dst.base_assets)
                weight = float(np.clip(raw_w * scale * 0.25, 0.5, 0.35 * src.base_assets))
                G.add_edge(
                    i,
                    j,
                    edge_type=etype,
                    causal_type=ctype,
                    weight=weight,
                    base_weight=weight,
                )

    return G


def build_exposure_matrices(G: nx.DiGraph, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (W_total, W_causal, W_corr) adjacency matrices of shape (n, n).

    W[i, j] represents financial exposure of node i to counterparty j
    (so if j defaults, i suffers direct loss proportional to W[i, j]).
    """
    W_total = np.zeros((n, n), dtype=np.float32)
    W_causal = np.zeros((n, n), dtype=np.float32)
    W_corr = np.zeros((n, n), dtype=np.float32)
    for u, v, data in G.edges(data=True):
        w = float(data["weight"])
        W_total[u, v] = w
        if data["causal_type"] == "causal_structural":
            W_causal[u, v] = w
        else:
            W_corr[u, v] = w
    return W_total, W_causal, W_corr


def compute_network_metrics(W: np.ndarray) -> Dict[str, np.ndarray]:
    """Fast vectorized + NetworkX node centrality metrics for dynamic graph state."""
    n = W.shape[0]
    row_sum = W.sum(axis=1)
    col_sum = W.sum(axis=0)
    in_deg = (W > 0).sum(axis=0).astype(np.float32) / max(n - 1, 1)
    out_deg = (W > 0).sum(axis=1).astype(np.float32) / max(n - 1, 1)

    # Exposure concentration (HHI per institution across its counterparties)
    denom = np.where(row_sum > 1e-6, row_sum, 1.0)
    shares = W / denom[:, None]
    hhi = (shares ** 2).sum(axis=1).astype(np.float32)

    # Weighted PageRank via power iteration (fast & deterministic)
    total_out = W.sum(axis=1, keepdims=True)
    P = np.divide(W, total_out, out=np.full_like(W, 1.0 / n), where=total_out > 1e-8)
    pr = np.full(n, 1.0 / n, dtype=np.float32)
    d = 0.85
    for _ in range(25):
        pr = (1.0 - d) / n + d * (P.T @ pr)
    pr = pr / (pr.sum() + 1e-8)

    # Approximate betweenness using undirected binary graph for speed
    adj_bin = ((W + W.T) > 0).astype(np.int8)
    np.fill_diagonal(adj_bin, 0)
    G_tmp = nx.from_numpy_array(adj_bin)
    bw_dict = nx.betweenness_centrality(G_tmp, normalized=True)
    betweenness = np.array([bw_dict[i] for i in range(n)], dtype=np.float32)

    # Systemic importance proxy combining normalized exposure size + PageRank
    size_norm = (row_sum + col_sum) / (np.max(row_sum + col_sum) + 1e-8)
    centrality = 0.5 * (pr / (pr.max() + 1e-8)) + 0.5 * size_norm

    return {
        "in_degree": in_deg,
        "out_degree": out_deg,
        "pagerank": pr * n,  # scaled around 1.0
        "betweenness": betweenness,
        "hhi_concentration": hhi,
        "centrality": centrality.astype(np.float32),
        "total_out_exposure": row_sum.astype(np.float32),
        "total_in_exposure": col_sum.astype(np.float32),
    }


def adjacency_to_pyg_edges(
    W: np.ndarray,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert dense weighted adjacency matrix (N, N) to PyG (edge_index, edge_weight)."""
    src, dst = np.nonzero(W > 1e-6)
    if len(src) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        edge_weight = torch.zeros((0,), dtype=torch.float32, device=device)
        return edge_index, edge_weight
    edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long, device=device)
    vals = W[src, dst].astype(np.float32)
    vals = vals / (vals.max() + 1e-6)
    edge_weight = torch.tensor(vals, dtype=torch.float32, device=device)
    return edge_index, edge_weight
