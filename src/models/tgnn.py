"""Module D: Temporal Graph Learning & Neural Architectures for CNS-MAFSI.

Implements:
  - CNSTGNN: Multi-task Causal Neuro-Symbolic Temporal Graph Neural Network
             (Graph Attention / GraphSAGE spatial encoder + GRU temporal encoder)
  - StaticGNN: Static Graph Attention Network baseline (no temporal recurrence)
  - LSTMBaseline: Sequence LSTM baseline (no graph message passing)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv


class CNSTGNN(nn.Module):
    """Multi-task Temporal GNN with selectable spatial encoder (GAT or GraphSAGE)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        gnn_type: str = "gat",
        gat_heads: int = 4,
        dropout: float = 0.20,
        use_temporal: bool = True,
        use_graph: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gnn_type = gnn_type
        self.use_temporal = use_temporal
        self.use_graph = use_graph

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        if gnn_type == "gat":
            head_dim = max(8, hidden_dim // gat_heads)
            self.gnn1 = GATConv(hidden_dim, head_dim, heads=gat_heads, dropout=dropout, edge_dim=1, add_self_loops=True)
            self.gnn2 = GATConv(head_dim * gat_heads, hidden_dim, heads=1, concat=False, dropout=dropout, edge_dim=1, add_self_loops=True)
        else:
            self.gnn1 = SAGEConv(hidden_dim, hidden_dim)
            self.gnn2 = SAGEConv(hidden_dim, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

        if use_temporal:
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        else:
            self.gru = None

        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 5 Multi-task Prediction Heads
        self.head_default = nn.Linear(hidden_dim, 1)      # logits for default_next
        self.head_vuln = nn.Linear(hidden_dim, 1)         # [0, 1] systemic vulnerability
        self.head_loss = nn.Linear(hidden_dim, 1)         # >= 0 expected contagion loss ratio
        self.head_liq = nn.Linear(hidden_dim, 1)          # [0, 1] liquidity stress
        self.head_sys = nn.Linear(hidden_dim, 1)          # [0, 1] system-wide instability

    def encode_step(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        """Encode a single graph snapshot (N, F) -> (N, H)."""
        h0 = self.in_proj(x)
        if (not self.use_graph) or edge_index.numel() == 0:
            return h0
        if self.gnn_type == "gat":
            e_attr = edge_weight.unsqueeze(-1)
            h = self.gnn1(h0, edge_index, edge_attr=e_attr)
            h = self.norm1(F.gelu(h) + h0)
            h = self.drop(h)
            h2 = self.gnn2(h, edge_index, edge_attr=e_attr)
            h = self.norm2(F.gelu(h2) + h)
        else:
            h = self.gnn1(h0, edge_index)
            h = self.norm1(F.gelu(h) + h0)
            h = self.drop(h)
            h2 = self.gnn2(h, edge_index)
            h = self.norm2(F.gelu(h2) + h)
        return h

    def forward_sequence(
        self,
        x_seq: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Forward pass over a scenario sequence.

        Args:
            x_seq: (T, N, F) node feature tensor
            edge_index: (2, E)
            edge_weight: (E,)
        Returns:
            Dict of predictions each shaped (T, N).
        """
        T, N, _ = x_seq.shape
        spatial = []
        for t in range(T):
            spatial.append(self.encode_step(x_seq[t], edge_index, edge_weight))
        S = torch.stack(spatial, dim=0)  # (T, N, H)

        if self.use_temporal and self.gru is not None:
            S_perm = S.permute(1, 0, 2)  # (N, T, H)
            Z_perm, _ = self.gru(S_perm)
            Z = Z_perm.permute(1, 0, 2)  # (T, N, H)
        else:
            Z = S

        H = self.fuse(torch.cat([S, Z], dim=-1))  # (T, N, H)

        default_logit = self.head_default(H).squeeze(-1)
        vuln_pred = torch.sigmoid(self.head_vuln(H).squeeze(-1))
        loss_pred = F.softplus(self.head_loss(H).squeeze(-1))
        liq_pred = torch.sigmoid(self.head_liq(H).squeeze(-1))
        # System instability pooled across nodes at each time step then broadcast
        sys_node = H.mean(dim=1, keepdim=True).expand(-1, N, -1)
        sys_pred = torch.sigmoid(self.head_sys(sys_node).squeeze(-1))

        return {
            "default_logit": default_logit,
            "vuln": vuln_pred,
            "loss_ratio": loss_pred,
            "liq_stress": liq_pred,
            "sys_instab": sys_pred,
        }


class LSTMBaseline(nn.Module):
    """Multi-task sequence LSTM baseline without graph message passing."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.20) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head_default = nn.Linear(hidden_dim, 1)
        self.head_vuln = nn.Linear(hidden_dim, 1)
        self.head_loss = nn.Linear(hidden_dim, 1)
        self.head_liq = nn.Linear(hidden_dim, 1)
        self.head_sys = nn.Linear(hidden_dim, 1)

    def forward(self, x_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        """x_seq: (B, T, F) -> predictions (B, T)."""
        h = F.gelu(self.in_proj(x_seq))
        out, _ = self.lstm(h)
        out = self.norm(out)
        return {
            "default_logit": self.head_default(out).squeeze(-1),
            "vuln": torch.sigmoid(self.head_vuln(out).squeeze(-1)),
            "loss_ratio": F.softplus(self.head_loss(out).squeeze(-1)),
            "liq_stress": torch.sigmoid(self.head_liq(out).squeeze(-1)),
            "sys_instab": torch.sigmoid(self.head_sys(out).squeeze(-1)),
        }
