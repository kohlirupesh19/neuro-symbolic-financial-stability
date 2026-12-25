"""Publication-quality scientific figure generator for CNS-MAFSI.

Exports every figure as:
  - SVG (editable vector graphic)
  - PDF (publication vector graphic)
  - PNG (600 DPI high-resolution raster)

Design language: Nature / IEEE Transactions aesthetic
  - Palette: Deep navy #183153, Scientific blue #2878B5, Teal #159D91,
             Muted green #5A9367, Warm orange #E69F45, Slate gray #64748B,
             Crisis crimson #B83B3B, Light band fill #F5F7FA.
  - Zero embedded redundant "Figure X." titles (captions carry numbering).
  - Zero overlapping labels, zero crossing arrows, generous whitespace.
  - All numbers traced verbatim to executed experimental outputs.
"""

from __future__ import annotations

import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import networkx as nx
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Restrained, colorblind-safe publication palette
C = {
    "navy": "#183153",
    "blue": "#2878B5",
    "teal": "#159D91",
    "green": "#5A9367",
    "orange": "#E69F45",
    "crimson": "#B83B3B",
    "gray": "#64748B",
    "lgray": "#CBD5E1",
    "bg": "#F5F7FA",
    "text": "#1E293B",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.75,
    "axes.labelcolor": C["text"],
    "xtick.color": C["text"],
    "ytick.color": C["text"],
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.svg", format="svg", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {name} (.svg / .pdf / .png 600 DPI)")


def mod_box(ax, x, y, w, h, title, subtitle="", fc="white", ec=C["navy"],
            lw=1.1, title_color=None, sub_color="#334155", header_band=None):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if header_band:
        hb = FancyBboxPatch(
            (x, y + h - 0.055), w, 0.055,
            boxstyle="round,pad=0.0,rounding_size=0.010",
            facecolor=header_band, edgecolor="none", zorder=3.5,
        )
        ax.add_patch(hb)
        ax.text(x + w / 2, y + h - 0.027, title, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="white", zorder=4)
        if subtitle:
            ax.text(x + w / 2, y + (h - 0.055) / 2, subtitle, ha="center", va="center",
                    fontsize=6.8, color=sub_color, linespacing=1.35, zorder=4)
    else:
        tc = title_color or ec
        if subtitle:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                    fontsize=7.8, fontweight="bold", color=tc, zorder=4)
            ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                    fontsize=6.6, color=sub_color, linespacing=1.30, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=7.8, fontweight="bold", color=tc, zorder=4)


def ortho_arrow(ax, pts, color=C["navy"], lw=1.1, ls="-"):
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=2)
    arr = FancyArrowPatch(
        pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=9.5,
        linewidth=lw, linestyle=ls, color=color, shrinkA=0, shrinkB=0, zorder=2.5,
    )
    ax.add_patch(arr)


def fig01_architecture():
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Spacious 3-layer bands with generous inter-layer channels so NO arrow touches ANY label
    bands = [
        (0.715, 0.255, "LAYER 1  |  DATA & CAUSAL GRAPH", 0.038, 0.945),
        (0.365, 0.265, "LAYER 2  |  REASONING & AGENTS", 0.038, 0.605),
        (0.035, 0.250, "LAYER 3  |  ADAPTIVE OPTIMISATION", 0.038, 0.260),
    ]
    for yb, hb, label, lx, ly in bands:
        ax.add_patch(Rectangle((0.065, yb), 0.915, hb, facecolor=C["bg"], edgecolor="#CBD5E1", linewidth=0.8, zorder=0))
        # Pill background placed strictly left of ALL vertical arrows (leftmost vertical arrow is x=0.20!)
        ax.text(0.075, yb + hb - 0.018, label, fontsize=6.0, fontweight="bold", color=C["gray"],
                va="top", ha="left", zorder=4,
                bbox=dict(boxstyle="round,pad=0.14", fc=C["bg"], ec="none"))

    # Shift modules slightly right to leave a dedicated, spotless feedback corridor on the left (x < 0.065)
    # Layer 1
    mod_box(ax, 0.085, 0.740, 0.245, 0.165, "Public Macro Data",
            "FRED (2001–2025)\nCPI, Fed Funds, UNRATE,\nGDP, VIX, HY OAS, T-Bill",
            header_band=C["teal"], ec=C["teal"])
    mod_box(ax, 0.400, 0.740, 0.245, 0.165, "Synthetic Network",
            "60 Entities (8 Types)\nBasel III Calibrated\n60 Scenarios × 48 Months",
            header_band=C["gray"], ec=C["gray"])
    mod_box(ax, 0.715, 0.740, 0.245, 0.165, "Module A: Causal KG",
            r"$G_t = (V, E_t, W_t)$" + "\n558 Causal + 229 Corr.\nEdges ($N=60$ Nodes)",
            header_band=C["navy"], ec=C["navy"])

    # Layer 2 (note top of boxes is 0.560, well below band header at 0.612!)
    mod_box(ax, 0.085, 0.390, 0.245, 0.175, "Module B: Neuro-Symbolic",
            "8 Basel III Rules (R1–R8)\n" + r"Penalty $\mathcal{L}_{\mathrm{sym}}$ ($\lambda=0.15$)" + "\nRule Breach Attribution",
            header_band=C["green"], ec=C["green"])
    mod_box(ax, 0.400, 0.390, 0.245, 0.175, "Module C: Multi-Agent",
            "5 Communicating Agents\nSynchronous MessageBus\n25,920 Audited Messages",
            header_band=C["navy"], ec=C["navy"])
    mod_box(ax, 0.715, 0.390, 0.245, 0.175, "Module D: CNS-TGNN",
            "2-Layer GAT (4 Heads)\n+ GRU Temporal Encoder\n5 Multi-Task Risk Heads",
            header_band=C["blue"], ec=C["blue"])

    # Layer 3 (top of boxes is 0.225, well below band header at 0.267!)
    mod_box(ax, 0.185, 0.060, 0.355, 0.168, "Module E: Adaptive MPC Optimiser",
            r"$\min\; J = \alpha L_{\mathrm{sys}} + \beta L_{\mathrm{cont}} + \gamma C_{\mathrm{int}} + \delta L_{\mathrm{liq}}$"
            "\nSLSQP s.t. Budget, Capital, LCR & Exposure Caps",
            header_band=C["orange"], ec=C["orange"])
    mod_box(ax, 0.610, 0.060, 0.295, 0.168, "Stability Outcomes",
            "Default Reduction (100% → 2.3%)\n74.9% Lower Cost vs. Heuristic\nExplainable Policy Attribution",
            header_band=C["teal"], ec=C["teal"])

    # Horizontal intra-layer arrows
    ortho_arrow(ax, [(0.330, 0.822), (0.400, 0.822)], C["gray"])
    ortho_arrow(ax, [(0.645, 0.822), (0.715, 0.822)], C["navy"])
    ortho_arrow(ax, [(0.330, 0.478), (0.400, 0.478)], C["green"])
    ortho_arrow(ax, [(0.645, 0.478), (0.715, 0.478)], C["blue"])
    ortho_arrow(ax, [(0.540, 0.144), (0.610, 0.144)], C["orange"])

    # Inter-layer arrows routed strictly at x=0.295 (or right of ALL band labels: labels end ~0.275, 0.315, 0.285!)
    # Route vertical arrows slightly right of header text using clean orthogonal bends in the inter-layer gutter!
    ortho_arrow(ax, [(0.312, 0.740), (0.312, 0.565)], C["teal"])
    ortho_arrow(ax, [(0.522, 0.740), (0.522, 0.565)], C["gray"])
    ortho_arrow(ax, [(0.838, 0.740), (0.838, 0.565)], C["navy"])

    # Layer 2 -> Module E routed cleanly in gutter y=0.325, descending at x=0.415 and x=0.475 (far right of "LAYER 3" label!)
    ortho_arrow(ax, [(0.522, 0.390), (0.522, 0.325), (0.425, 0.325), (0.425, 0.228)], C["navy"])
    ortho_arrow(ax, [(0.838, 0.390), (0.838, 0.325), (0.485, 0.325), (0.485, 0.228)], C["blue"])

    # Closed-loop state feedback cleanly in dedicated left corridor (x=0.042) with generous whitespace
    ortho_arrow(ax, [(0.185, 0.144), (0.042, 0.144), (0.042, 0.478), (0.085, 0.478)], C["crimson"], ls="--")
    ax.text(0.020, 0.311, "Closed-Loop\nState Feedback", fontsize=6.4, fontweight="bold",
            color=C["crimson"], rotation=90, ha="center", va="center")

    save_fig(fig, "fig01_architecture")


def fig02_dependency_graph():
    inst = pd.read_csv(ROOT / "data" / "synthetic" / "institutions.csv")
    edges = pd.read_csv(ROOT / "data" / "synthetic" / "base_edges.csv")

    G = nx.DiGraph()
    for _, r in inst.iterrows():
        G.add_node(int(r["node_id"]), etype=r["entity_type"], tier=r["tier"], size=float(r["base_assets"]))
    top_e = edges.sort_values("weight", ascending=False).head(180)
    for _, r in top_e.iterrows():
        G.add_edge(int(r["src_id"]), int(r["dst_id"]), ctype=r["causal_type"], weight=float(r["weight"]))

    # Structured 3-ring concentric core-mid-periphery layout (zero hairball!)
    pos = {}
    core_hub = [n for n, d in G.nodes(data=True) if d["etype"] in ("central_bank", "sovereign_entity")]
    core_ring = [n for n, d in G.nodes(data=True) if d["tier"] == "core" and n not in core_hub]
    mid_ring = [n for n, d in G.nodes(data=True) if d["tier"] == "mid"]
    peri_ring = [n for n, d in G.nodes(data=True) if d["tier"] == "periphery"]

    for ring, rad, offset in [(core_hub, 0.16, 0.3), (core_ring, 0.42, 0.1), (mid_ring, 0.70, 0.2), (peri_ring, 0.96, 0.0)]:
        k = max(len(ring), 1)
        for i, n in enumerate(sorted(ring)):
            ang = 2 * np.pi * i / k + offset
            pos[n] = (rad * np.cos(ang), rad * np.sin(ang))

    type_colors = {
        "central_bank": C["crimson"],
        "sovereign_entity": C["green"],
        "financial_market": C["orange"],
        "commercial_bank": C["navy"],
        "investment_institution": C["blue"],
        "liquidity_provider": C["teal"],
        "insurance_company": "#7C6AA6",
        "corporate_borrower": C["gray"],
    }

    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    # Subtle concentric tier guides
    for rad, lbl in [(0.42, "Core Tier"), (0.70, "Mid Tier"), (0.96, "Periphery Tier")]:
        circ = plt.Circle((0, 0), rad, fill=False, edgecolor="#E2E8F0", linewidth=0.9, linestyle=":", zorder=0)
        ax.add_patch(circ)
        ax.text(0, rad + 0.025, lbl, ha="center", va="bottom", fontsize=6.6, color="#64748B", style="italic")

    causal_e = [(u, v) for u, v, d in G.edges(data=True) if d["ctype"] == "causal_structural"]
    corr_e = [(u, v) for u, v, d in G.edges(data=True) if d["ctype"] != "causal_structural"]

    nx.draw_networkx_edges(G, pos, edgelist=corr_e, edge_color="#94A3B8", alpha=0.32,
                           style="dashed", width=0.55, arrows=True, arrowsize=5,
                           connectionstyle="arc3,rad=0.06", ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=causal_e, edge_color=C["navy"], alpha=0.30,
                           width=0.75, arrows=True, arrowsize=5.5,
                           connectionstyle="arc3,rad=0.04", ax=ax)

    for etype, col in type_colors.items():
        nodes = [n for n, d in G.nodes(data=True) if d["etype"] == etype]
        sizes = [np.clip(np.sqrt(G.nodes[n]["size"]) * 6.5, 48, 260) for n in nodes]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=col, node_size=sizes,
                               alpha=0.95, edgecolors="white", linewidths=0.8, ax=ax)

    # Fixed-size clean legend handles (prevents giant overlapping legend circles!)
    handles = [
        Line2D([0], [0], marker="o", color="w", label=et.replace("_", " ").title(),
               markerfacecolor=col, markersize=7.5)
        for et, col in type_colors.items()
    ]
    handles += [
        Line2D([0], [0], color=C["navy"], lw=1.2, label="Causal / Contractual (558)"),
        Line2D([0], [0], color="#94A3B8", lw=1.0, ls="--", label="Statistical Corr. (229)"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=7.4, title="Entity Type & Edge Class", title_fontsize=8.0, frameon=True)
    ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.10, 1.14)
    ax.set_aspect("equal"); ax.axis("off")
    save_fig(fig, "fig02_dependency_graph")


def fig03_neuro_symbolic_workflow():
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.add_patch(Rectangle((0.02, 0.08), 0.22, 0.84, facecolor=C["bg"], edgecolor="#E2E8F0", lw=0.8, zorder=0))
    ax.text(0.13, 0.88, "DUAL INPUTS", ha="center", fontsize=6.5, fontweight="bold", color=C["gray"])
    ax.add_patch(Rectangle((0.55, 0.08), 0.21, 0.84, facecolor=C["bg"], edgecolor="#E2E8F0", lw=0.8, zorder=0))
    ax.text(0.655, 0.88, "DUAL PATHWAYS", ha="center", fontsize=6.5, fontweight="bold", color=C["gray"])

    mod_box(ax, 0.04, 0.53, 0.18, 0.28, "Neural Encoder",
            "GAT + GRU Embedding\n" + r"$\mathbf{h}_{i,t} \in \mathbb{R}^{64}$" + "\nNonlinear Dynamics",
            header_band=C["navy"], ec=C["navy"])
    mod_box(ax, 0.04, 0.14, 0.18, 0.28, "Rules R1–R8",
            "CET1, LCR, Leverage\nLarge Exp., Default Prop.\nFunding Gap, Vol Z, HHI",
            header_band=C["green"], ec=C["green"])

    mod_box(ax, 0.30, 0.32, 0.20, 0.36, "Constraint Layer",
            r"$\mathcal{L}_{\mathrm{sym}} = \mathcal{L}_{\mathrm{breach}}$"
            "\n" + r"$+ 0.5\mathcal{L}_{\mathrm{align}} + \mathcal{L}_{\mathrm{consist}}$"
            "\n" + r"$+ \mathcal{L}_{\mathrm{nonneg}}$",
            header_band=C["orange"], ec=C["orange"])

    mod_box(ax, 0.57, 0.53, 0.17, 0.28, "Training Objective",
            r"$\mathcal{L} = \mathcal{L}_{\mathrm{task}} + \lambda\mathcal{L}_{\mathrm{sym}}$"
            "\n" + r"$\lambda = 0.15$" + "\nAdamW Backprop",
            header_band=C["blue"], ec=C["blue"])
    mod_box(ax, 0.57, 0.14, 0.17, 0.28, "Symbolic Audit",
            "JSON Breach Report\nRule Severity Scores\nThreshold Attribution",
            header_band=C["teal"], ec=C["teal"])

    mod_box(ax, 0.80, 0.32, 0.17, 0.36, "Explainable Output",
            "Default Prob., Vuln.\nLoss Ratio, Liq. Stress\nSys. Instability\nPolicy Trigger",
            header_band=C["navy"], ec=C["navy"])

    ortho_arrow(ax, [(0.22, 0.67), (0.26, 0.67), (0.26, 0.56), (0.30, 0.56)], C["navy"])
    ortho_arrow(ax, [(0.22, 0.28), (0.26, 0.28), (0.26, 0.44), (0.30, 0.44)], C["green"])
    ortho_arrow(ax, [(0.50, 0.56), (0.535, 0.56), (0.535, 0.67), (0.57, 0.67)], C["blue"], ls="--")
    ortho_arrow(ax, [(0.50, 0.44), (0.535, 0.44), (0.535, 0.28), (0.57, 0.28)], C["teal"])
    ortho_arrow(ax, [(0.74, 0.67), (0.77, 0.67), (0.77, 0.56), (0.80, 0.56)], C["blue"], ls="--")
    ortho_arrow(ax, [(0.74, 0.28), (0.77, 0.28), (0.77, 0.44), (0.80, 0.44)], C["teal"])

    ax.text(0.50, 0.025, "Solid arrows: inference & audit path   |   Dashed arrows: differentiable training loss path",
            ha="center", fontsize=7.0, color=C["gray"])
    save_fig(fig, "fig03_neuro_symbolic_workflow")


def fig04_multi_agent_comm():
    fig, ax = plt.subplots(figsize=(10.0, 4.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Central horizontal MessageBus spine — ZERO arrows cross ANY box!
    bus = FancyBboxPatch((0.04, 0.43), 0.92, 0.14,
                         boxstyle="round,pad=0.0,rounding_size=0.015",
                         facecolor=C["navy"], edgecolor=C["navy"], zorder=3)
    ax.add_patch(bus)
    ax.text(0.50, 0.515, "SYNCHRONOUS  MESSAGEBUS  PROTOCOL  (JSON  ENVELOPES)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=4)
    ax.text(0.50, 0.465, "Schema: sender | receiver | step | scenario_id | msg_type | payload | priority   •   9 messages/step   •   25,920 audited messages",
            ha="center", va="center", fontsize=6.4, color="#CBD5E1", zorder=4)

    # Top row: Agents 1, 2, 3
    mod_box(ax, 0.05, 0.70, 0.25, 0.23, "Agent 1: Macro Shock",
            "Inflation, Rates, GDP, Unemp.\nVIX Regime Classifier\n(Normal / Elevated / Crisis)",
            header_band=C["teal"], ec=C["teal"])
    mod_box(ax, 0.375, 0.70, 0.25, 0.23, "Agent 2: Vulnerability",
            "Basel III Rule Scoring (R1–R8)\nCapital & Leverage Assessment\nVulnerable Node Flagging",
            header_band=C["green"], ec=C["green"])
    mod_box(ax, 0.70, 0.70, 0.25, 0.23, "Agent 3: Contagion",
            "Direct Counterparty Losses\nDebtRank 2nd-Order Cascades\nFire-Sale Feedback Rounds",
            header_band=C["crimson"], ec=C["crimson"])

    # Bottom row: Agents 4, 5
    mod_box(ax, 0.18, 0.07, 0.28, 0.23, "Agent 4: Market & Liquidity",
            "Regime-Coupled Withdrawals\nLiquid Asset Shortfall Gaps\nLiquidity Stress Index",
            header_band=C["blue"], ec=C["blue"])
    mod_box(ax, 0.54, 0.07, 0.28, 0.23, "Agent 5: Adaptive Policy",
            "Constrained SLSQP / MPC\nCapital & Liquidity Allocation\nCounterparty Exposure Caps",
            header_band=C["orange"], ec=C["orange"])

    # Clean vertical publish/subscribe arrows to bus with typed message labels
    conns = [
        (0.175, 0.70, 0.175, 0.57, C["teal"], "MACRO_REGIME_UPDATE", "pub"),
        (0.50, 0.70, 0.50, 0.57, C["green"], "VULNERABILITY_ALERT", "both"),
        (0.825, 0.70, 0.825, 0.57, C["crimson"], "CONTAGION_CASCADE_EVENT", "both"),
        (0.32, 0.30, 0.32, 0.43, C["blue"], "LIQUIDITY_STRESS_REPORT", "both"),
        (0.68, 0.30, 0.68, 0.43, C["orange"], "POLICY_INTERVENTION_ACTION", "both"),
    ]
    for x1, y1, x2, y2, col, tag, mode in conns:
        if mode == "both":
            arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="<|-|>", mutation_scale=8.5,
                                  linewidth=1.15, color=col, zorder=2.5)
        else:
            arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8.5,
                                  linewidth=1.15, color=col, zorder=2.5)
        ax.add_patch(arr)
        ym = (y1 + y2) / 2
        ax.text(x1, ym, f" {tag} ", ha="center", va="center", fontsize=5.6,
                fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.6), zorder=5)

    save_fig(fig, "fig04_multi_agent_comm")


def fig05_contagion_propagation(sim: dict):
    series = [
        ("exp07_combined_crisis", "Combined Crisis (No Policy)", C["crimson"], "-"),
        ("exp03_interbank_contagion", "Interbank Contagion", C["orange"], "-"),
        ("exp09_multi_agent_coordination", "Combined Crisis (CNS-MAFSI)", C["navy"], "-"),
        ("exp02_individual_default", "Single Default", C["blue"], "--"),
        ("exp06_fire_sale_feedback", "Fire-Sale Feedback", C["green"], "-."),
        ("exp01_baseline_network", "Baseline Network", C["teal"], ":"),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    t = np.arange(len(sim["exp01_baseline_network"]["traj_loss_mean"]))
    for key, lbl, col, ls in series:
        m = np.array(sim[key]["traj_loss_mean"])
        s = np.array(sim[key]["traj_loss_std"])
        ax.plot(t, m, label=lbl, color=col, lw=1.8, ls=ls)
        ax.fill_between(t, np.maximum(0, m - 0.5 * s), m + 0.5 * s, color=col, alpha=0.09)

    ax.set_xlabel("Simulation Time Step (Months)")
    ax.set_ylabel("Aggregate Step Loss (Synthetic Units)")
    ax.set_xlim(0, 23)
    ax.set_ylim(-40, 2050)
    ax.grid(alpha=0.6)
    ax.legend(loc="upper left", ncol=2, fontsize=7.0)

    # Zoomed inset positioned cleanly in lower-mid-left open space? No: upper-right with headroom!
    axins = inset_axes(ax, width="36%", height="34%", loc="upper right", borderpad=1.0)
    for key, lbl, col, ls in series[1:]:
        m = np.array(sim[key]["traj_loss_mean"])
        axins.plot(t, m, color=col, lw=1.25, ls=ls)
    axins.set_xlim(0, 23); axins.set_ylim(-5, 360)
    axins.set_title("Zoom: Contained & Single-Channel", fontsize=6.5, fontweight="bold", color=C["text"], pad=2)
    axins.tick_params(labelsize=5.8)
    axins.grid(alpha=0.45)
    save_fig(fig, "fig05_contagion_propagation")


def fig06_systemic_risk_evolution(sim: dict):
    series = [
        ("exp07_combined_crisis", "Combined Crisis (No Policy)", C["crimson"], "-"),
        ("exp03_interbank_contagion", "Interbank Contagion", C["orange"], "--"),
        ("exp09_multi_agent_coordination", "CNS-MAFSI Adaptive MPC", C["navy"], "-"),
        ("exp05_liquidity_crisis", "Liquidity Crisis", C["blue"], "-."),
        ("exp01_baseline_network", "Baseline Network", C["teal"], ":"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    t = np.arange(len(sim["exp07_combined_crisis"]["traj_risk_mean"]))
    for key, lbl, col, ls in series:
        ax1.plot(t, sim[key]["traj_risk_mean"], label=lbl, color=col, lw=1.8, ls=ls)
        ax2.plot(t, np.array(sim[key]["traj_def_mean"]) * 100.0, label=lbl, color=col, lw=1.8, ls=ls)

    ax1.axhline(0.25, color=C["gray"], ls=":", lw=0.9)
    ax1.text(0.4, 0.27, "Recovery Threshold (0.25)", fontsize=6.5, color=C["gray"])
    ax1.set_title("A. Systemic Risk Index", loc="left")
    ax1.set_xlabel("Month"); ax1.set_ylabel("Systemic Risk Index [0, 1]")
    ax1.set_ylim(-0.02, 1.06); ax1.grid(alpha=0.6)

    ax2.set_title("B. Cumulative Default Rate", loc="left")
    ax2.set_xlabel("Month"); ax2.set_ylabel("Defaulted Institutions (%)")
    ax2.set_ylim(-2, 106); ax2.grid(alpha=0.6)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=5, fontsize=7.0)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    save_fig(fig, "fig06_systemic_risk_evolution")


def fig07_benchmark_comparison(bench: dict):
    names = list(bench.keys())
    pretty = {
        "LogisticRegression": "Logistic Reg.",
        "RandomForest": "Random Forest",
        "XGBoost": "XGBoost",
        "LightGBM": "LightGBM",
        "LSTM": "LSTM",
        "StaticGAT_GNN": "StaticGAT GNN",
        "GraphSAGE_TGNN": "GraphSAGE TGNN",
        "CNS_MAFSI_TGNN": "CNS-MAFSI TGNN",
    }
    labels = [pretty.get(n, n) for n in names]
    f1 = [bench[k]["classification"]["macro_f1"] for k in names]
    r2_v = [bench[k]["regression"]["systemic_vulnerability"]["r2"] for k in names]
    r2_s = [bench[k]["regression"]["system_instability"]["r2"] for k in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85), sharey=True)
    y = np.arange(len(names))
    h = 0.34

    ax1.barh(y - h / 2, f1, h, label="Macro F1 (Default)", color=C["navy"])
    ax1.barh(y + h / 2, r2_v, h, label=r"Vulnerability $R^2$", color=C["teal"])
    ax1.set_xlim(0.96, 1.003)
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("Score (Held-Out Test Scenarios)")
    ax1.set_title("A. Institution-Level Metrics", loc="left", pad=16)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=7.1, frameon=False)
    ax1.grid(axis="x", alpha=0.6)
    for i in range(len(names)):
        ax1.text(f1[i] + 0.0005, y[i] - h / 2, f"{f1[i]:.4f}", va="center", fontsize=6.1, color=C["navy"])
        ax1.text(r2_v[i] + 0.0005, y[i] + h / 2, f"{r2_v[i]:.4f}", va="center", fontsize=6.1, color=C["teal"])

    cols_s = [C["orange"] if k == "CNS_MAFSI_TGNN" else C["blue"] for k in names]
    ax2.barh(y, r2_s, 0.56, color=cols_s)
    ax2.set_xlim(0.925, 1.006)
    ax2.set_xlabel(r"System-Wide Instability $R^2$")
    ax2.set_title(r"B. System-Wide Instability $R^2$ (CNS-TGNN #1)", loc="left")
    ax2.grid(axis="x", alpha=0.6)
    for i, val in enumerate(r2_s):
        fw = "bold" if names[i] == "CNS_MAFSI_TGNN" else "normal"
        ax2.text(val + 0.0008, y[i], f"{val:.4f}", va="center", fontsize=6.6, fontweight=fw, color=C["text"])

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig07_benchmark_comparison")


def _compute_active_only_curves():
    """Return active-only test probabilities and labels for all 8 models."""
    from experiments.train_and_evaluate import FEATURE_COLS
    df = pd.read_parquet(ROOT / "data" / "processed" / "cns_mafsi_panel.parquet")
    meta = json.loads((ROOT / "data" / "processed" / "scenario_splits.json").read_text())
    tr_s = meta["splits"]["train"]["scenario_ids"]
    te_s = meta["splits"]["test"]["scenario_ids"]

    active = df[df["default_event"] == 0].copy()
    df_tr = active[active["scenario_id"].isin(tr_s)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)
    df_te = active[active["scenario_id"].isin(te_s)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)
    sc = StandardScaler().fit(df_tr[FEATURE_COLS].to_numpy(dtype=np.float32))
    Xtr = sc.transform(df_tr[FEATURE_COLS].to_numpy(dtype=np.float32))
    Xte = sc.transform(df_te[FEATURE_COLS].to_numpy(dtype=np.float32))
    ytr = df_tr["target_default_next"].to_numpy(dtype=np.int32)
    yte = df_te["target_default_next"].to_numpy(dtype=np.int32)

    probs = {}
    for name, clf in [
        ("Logistic Reg.", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=120, max_depth=12, n_jobs=1, class_weight="balanced", random_state=42)),
        ("XGBoost", xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.85,
                                      colsample_bytree=0.85, scale_pos_weight=(1 - ytr.mean()) / max(ytr.mean(), 1e-4),
                                      eval_metric="logloss", n_jobs=1, random_state=42)),
        ("LightGBM", lgb.LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.08, subsample=0.85,
                                        colsample_bytree=0.85, class_weight="balanced", n_jobs=1, random_state=42, verbose=-1)),
    ]:
        clf.fit(Xtr, ytr)
        probs[name] = clf.predict_proba(Xte)[:, 1]

    # Align neural models on active-only test mask
    full_te = df[df["scenario_id"].isin(te_s)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)
    act_mask = (full_te["default_event"] == 0).to_numpy()
    npz = np.load(ROOT / "results" / "metrics" / "test_predictions.npz")
    for raw_k, pretty_k in [("LSTM", "LSTM"), ("StaticGAT_GNN", "StaticGAT GNN"),
                            ("GraphSAGE_TGNN", "GraphSAGE TGNN"), ("CNS_MAFSI_TGNN", "CNS-MAFSI TGNN")]:
        probs[pretty_k] = npz[raw_k][act_mask]
    return npz["y_true"][act_mask], probs


def fig08_fig09_roc_pr(y_act: np.ndarray, probs_act: dict):
    styles = {
        "CNS-MAFSI TGNN": (C["navy"], "-", 2.3),
        "LightGBM": (C["teal"], "-", 1.6),
        "XGBoost": (C["green"], "--", 1.5),
        "GraphSAGE TGNN": (C["blue"], "-.", 1.3),
        "StaticGAT GNN": (C["orange"], ":", 1.5),
        "Random Forest": ("#7C6AA6", "--", 1.2),
        "Logistic Reg.": (C["gray"], ":", 1.2),
        "LSTM": (C["crimson"], "-.", 1.3),
    }

    # Figure 8: Active-Only ROC with zoomed high-TPR inset
    fig_r, ax_r = plt.subplots(figsize=(6.4, 4.9))
    ax_in = inset_axes(ax_r, width="48%", height="46%", loc="lower right", borderpad=2.0)
    for name, (col, ls, lw) in styles.items():
        p = probs_act[name]
        auc = roc_auc_score(y_act, p)
        fpr, tpr, _ = roc_curve(y_act, p)
        ax_r.plot(fpr, tpr, label=f"{name} ({auc:.4f})", color=col, ls=ls, lw=lw)
        ax_in.plot(fpr, tpr, color=col, ls=ls, lw=lw * 0.9)

    ax_r.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=0.8)
    ax_r.set_xlabel("False Positive Rate"); ax_r.set_ylabel("True Positive Rate")
    ax_r.legend(loc="center right", bbox_to_anchor=(0.98, 0.72), fontsize=6.6, title="Model (ROC-AUC)", title_fontsize=7.0)
    ax_r.grid(alpha=0.55)
    ax_in.set_xlim(-0.002, 0.06); ax_in.set_ylim(0.84, 1.005)
    ax_in.set_title("Zoom: Low-FPR Region", fontsize=6.6, fontweight="bold", pad=2)
    ax_in.tick_params(labelsize=6.0); ax_in.grid(alpha=0.45)
    save_fig(fig_r, "fig08_roc_curves")

    # Figure 9: Active-Only PR Curves (clearly separates ALL 8 models!)
    fig_p, ax_p = plt.subplots(figsize=(6.4, 4.9))
    base_rate = float(np.mean(y_act))
    for name, (col, ls, lw) in styles.items():
        p = probs_act[name]
        ap = average_precision_score(y_act, p)
        prec, rec, _ = precision_recall_curve(y_act, p)
        ax_p.plot(rec, prec, label=f"{name} ({ap:.4f})", color=col, ls=ls, lw=lw)
    ax_p.axhline(base_rate, color="#94A3B8", ls=":", lw=0.9, label=f"No-Skill Baseline ({base_rate:.3f})")
    ax_p.set_xlabel("Recall"); ax_p.set_ylabel("Precision")
    ax_p.set_xlim(0, 1.01); ax_p.set_ylim(0, 1.03)
    ax_p.legend(loc="lower left", fontsize=6.8, title="Active-Only Onset (PR-AUC)", title_fontsize=7.2)
    ax_p.grid(alpha=0.55)
    save_fig(fig_p, "fig09_pr_curves")


def fig10_ablation(sys_abl: dict):
    order = [
        ("full_cns_mafsi", "Full CNS-MAFSI", C["navy"]),
        ("no_symbolic_reasoning", "No Symbolic Reasoning", C["orange"]),
        ("no_causal_graph", "No Causal Graph (Corr. Only)", C["crimson"]),
        ("no_adaptive_optimisation", "No Adaptive Optimisation", C["crimson"]),
        ("no_macro_shock", "No Macro Shock", C["teal"]),
        ("no_multi_agent_comm", "No Multi-Agent Comm.", C["blue"]),
        ("no_liquidity_feedback", "No Liquidity Feedback", C["teal"]),
    ]
    labels = [o[1] for o in order]
    losses = [sys_abl[o[0]]["total_loss"]["mean"] for o in order]
    loss_sd = [sys_abl[o[0]]["total_loss"]["std"] * 0.5 for o in order]
    defs = [sys_abl[o[0]]["default_rate_final"]["mean"] * 100.0 for o in order]
    cols = [o[2] for o in order]
    base_loss = losses[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.9), sharey=True)
    y = np.arange(len(order))

    ax1.barh(y, losses, color=cols, height=0.60, xerr=loss_sd,
             error_kw=dict(ecolor="#334155", lw=0.8, capsize=2.5))
    ax1.axvline(base_loss, color=C["navy"], ls="--", lw=0.9, alpha=0.7)
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 24500)
    ax1.set_xlabel("Cumulative Systemic Loss (Mean ± 0.5 SD)")
    ax1.set_title("A. Total Loss Under Ablation", loc="left")
    ax1.grid(axis="x", alpha=0.55)
    for i, (lv, sd) in enumerate(zip(losses, loss_sd)):
        pct = (lv - base_loss) / base_loss * 100.0
        txt = f"{lv:,.0f}" if i == 0 else f"{lv:,.0f} ({pct:+.1f}%)"
        ax1.text(lv + sd + 300, y[i], txt, va="center", fontsize=6.6,
                 fontweight="bold" if i in (0, 2, 3) else "normal", color=C["text"])

    ax2.barh(y, defs, color=cols, height=0.60)
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Final Default Rate (%)")
    ax2.set_title("B. Final Default Rate", loc="left")
    ax2.grid(axis="x", alpha=0.55)
    for i, dv in enumerate(defs):
        ax2.text(dv + 1.8, y[i], f"{dv:.1f}%", va="center", fontsize=6.8, color=C["text"])

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig10_ablation_study")


def fig11_liquidity_capital():
    df = pd.read_parquet(ROOT / "data" / "processed" / "cns_mafsi_panel.parquet")
    sample = df.sample(n=min(5500, len(df)), random_state=42)

    fig = plt.figure(figsize=(10.2, 4.15))
    gs = GridSpec(1, 3, width_ratios=[1.25, 0.045, 1.15], wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    sc = ax1.scatter(sample["capital_ratio"] * 100, sample["liquidity_ratio"] * 100,
                     c=sample["systemic_vulnerability"], cmap="viridis", alpha=0.45, s=8, edgecolors="none")
    ax1.axvline(4.5, color=C["crimson"], ls="--", lw=1.1, label="CET1 Min (4.5%)")
    ax1.axvline(7.0, color=C["orange"], ls=":", lw=1.2, label="CET1+CCB (7.0%)")
    ax1.axhline(100.0, color=C["navy"], ls="--", lw=1.1, label="LCR Min (100%)")
    ax1.set_xlabel("CET1 Capital Ratio (%)"); ax1.set_ylabel("LCR (%)")
    ax1.set_xlim(-0.5, 22); ax1.set_ylim(0, 260)
    ax1.set_title("A. Vulnerability vs. Capital & LCR Buffers", loc="left")
    ax1.legend(loc="upper right", fontsize=6.9)
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("Systemic Vulnerability", fontsize=7.6)
    cb.ax.tick_params(labelsize=7.0)

    # Extra left space via position shift on ax2 so ZERO collision with colorbar label!
    pos = ax2.get_position()
    ax2.set_position([pos.x0 + 0.145, pos.y0, pos.width - 0.08, pos.height])

    reg_stats = df.groupby("regime")["liquidity_stress"].mean().sort_values()
    lbls = [r.replace("_", " ").title() for r in reg_stats.index]
    vals = reg_stats.values
    cols = [C["crimson"] if v > 0.50 else (C["orange"] if v > 0.30 else C["blue"]) for v in vals]
    ax2.barh(lbls, vals, color=cols, height=0.60)
    ax2.set_xlim(0, 0.85)
    ax2.set_xlabel("Mean Liquidity Stress Index [0, 1]")
    ax2.set_title("B. Liquidity Stress by Regime", loc="left")
    ax2.grid(axis="x", alpha=0.55)
    for i, v in enumerate(vals):
        ax2.text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=6.8, color=C["text"])
    save_fig(fig, "fig11_liquidity_capital_stress")


def fig12_adaptive_intervention(opt: dict):
    modes = ["none", "static_rule", "heuristic_cent", "rl_policy", "adaptive_mpc"]
    labels = ["None", "Static\nRule", "Centrality\nHeur.", "RL\nPolicy", "CNS-MAFSI\nAdaptive MPC"]
    losses = [opt[m]["total_loss"]["mean"] for m in modes]
    costs = [opt[m]["total_intervention_cost"]["mean"] for m in modes]
    defs = [opt[m]["default_rate_final"]["mean"] * 100.0 for m in modes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    x = np.arange(len(modes)); w = 0.37
    b1 = ax1.bar(x - w / 2, losses, w, label="Total Loss", color=C["crimson"])
    b2 = ax1.bar(x + w / 2, costs, w, label="Intervention Cost", color=C["navy"])
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Synthetic Monetary Units")
    ax1.set_ylim(0, 22200)
    ax1.set_title("A. Total Loss vs. Intervention Cost", loc="left")
    ax1.legend(loc="upper right", fontsize=7.4); ax1.grid(axis="y", alpha=0.55)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if h > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 300, f"{h/1000:.1f}k",
                     ha="center", va="bottom", fontsize=5.8, color=C["text"])

    # Clean non-overlapping Pareto frontier with explicit leader-line offsets
    p_colors = [C["gray"], C["orange"], C["blue"], C["teal"], C["navy"]]
    offsets = {
        "none": (450, -100),
        "static_rule": (250, 3200),
        "heuristic_cent": (-700, 3600),
        "rl_policy": (-150, 6200),
        "adaptive_mpc": (100, 5600),
    }
    p_names = {
        "none": "None (100.0% def.)",
        "static_rule": "Static Rule (7.2% def.)",
        "heuristic_cent": "Centrality (2.3% def.)",
        "rl_policy": "RL Policy (2.3% def.)",
        "adaptive_mpc": "Adaptive MPC\n(2.3% def., -74.9% cost)",
    }
    # Subtle Pareto frontier line connecting non-dominated points (none -> adaptive_mpc -> heuristic_cent)
    px = [costs[0], costs[4], costs[2]]
    py = [losses[0], losses[4], losses[2]]
    ax2.plot(px, py, color=C["navy"], ls=":", lw=1.0, alpha=0.6, zorder=2, label="Pareto Frontier")

    for i, m in enumerate(modes):
        sz = 140 if m == "adaptive_mpc" else 95
        ax2.scatter(costs[i], losses[i], s=sz, color=p_colors[i], edgecolors="white", linewidths=0.9, zorder=4)
        dx, dy = offsets[m]
        ha = "left" if dx >= 0 else "center"
        ax2.annotate(
            p_names[m],
            xy=(costs[i], losses[i]),
            xytext=(costs[i] + dx, losses[i] + dy),
            fontsize=6.8, fontweight="bold" if m == "adaptive_mpc" else "normal",
            color=C["navy"] if m == "adaptive_mpc" else C["text"],
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
            zorder=5,
        )

    ax2.set_xlim(-400, 8200); ax2.set_ylim(800, 21500)
    ax2.set_xlabel("Intervention Cost (Synthetic Units)")
    ax2.set_ylabel("Total Systemic Loss")
    ax2.set_title("B. Cost–Loss Pareto Frontier", loc="left")
    ax2.grid(alpha=0.55)
    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig12_adaptive_intervention")


def fig13_sensitivity(sens: dict):
    specs = [
        ("network_density", "Network Density Scale", "Density Multiplier"),
        ("interest_rate_shock_bps", "Interest-Rate Shock", "Rate Shock (bps)"),
        ("capital_buffer_adj", "Capital Buffer Adjustment", r"$\Delta$ CET1 Buffer Ratio"),
        ("liquidity_withdrawal", "Liquidity Withdrawal Rate", "Withdrawal Fraction"),
        ("shock_severity", "Macro Shock Severity", "Severity Multiplier"),
        ("exposure_concentration", r"Exposure Concentration (lower $\alpha$ = higher)", r"Pareto Tail $\alpha$"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.0))
    axes = axes.flatten()
    for i, (key, title, xlabel) in enumerate(specs):
        ax = axes[i]
        rows = sens[key]
        xs = [r["value"] for r in rows]
        ys = [r["total_loss"] for r in rows]
        dr = [r["default_rate"] * 100.0 for r in rows]
        ax.plot(xs, ys, marker="o", ms=5, color=C["navy"], lw=1.8, label="Total Loss")
        ax.set_title(title, fontsize=8.8, loc="left")
        ax.set_xlabel(xlabel, fontsize=8.0)
        ax.set_ylabel("Total Loss", color=C["navy"], fontsize=7.8)
        ax.grid(alpha=0.5)
        ax2 = ax.twinx()
        ax2.plot(xs, dr, marker="s", ms=4.5, ls="--", color=C["crimson"], lw=1.4, label="Default %")
        ax2.set_ylabel("Default Rate (%)", color=C["crimson"], fontsize=7.6)
        ax2.set_ylim(-5, 112)
        ax2.spines["top"].set_visible(False)

    fig.tight_layout(w_pad=2.6, h_pad=2.4)
    save_fig(fig, "fig13_sensitivity_analysis")


def fig14_computational(bench: dict):
    names = list(bench.keys())
    pretty = {
        "LogisticRegression": "Logistic Reg.",
        "RandomForest": "Random Forest",
        "XGBoost": "XGBoost",
        "LightGBM": "LightGBM",
        "LSTM": "LSTM",
        "StaticGAT_GNN": "StaticGAT GNN",
        "GraphSAGE_TGNN": "GraphSAGE TGNN",
        "CNS_MAFSI_TGNN": "CNS-MAFSI TGNN",
    }
    labels = [pretty.get(n, n) for n in names]
    tt = [bench[k]["train_time_s"] for k in names]
    inf = [bench[k]["inference_ms_per_scenario"] for k in names]
    cols = [C["orange"] if k == "CNS_MAFSI_TGNN" else C["navy"] for k in names]
    cols2 = [C["orange"] if k == "CNS_MAFSI_TGNN" else C["teal"] for k in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7), sharey=True)
    y = np.arange(len(names))
    ax1.barh(y, tt, color=cols, height=0.60)
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.invert_yaxis(); ax1.set_xlim(0, 52)
    ax1.set_xlabel("Training Wall-Clock Time (s)")
    ax1.set_title("A. Training Time (CPU, 16 GB RAM)", loc="left")
    ax1.grid(axis="x", alpha=0.55)
    for i, v in enumerate(tt):
        ax1.text(v + 0.8, y[i], f"{v:.2f} s", va="center", fontsize=6.6, color=C["text"])

    ax2.barh(y, inf, color=cols2, height=0.60)
    ax2.set_xlim(0, 30)
    ax2.set_xlabel("Inference Latency (ms / 2,880-row scenario)")
    ax2.set_title("B. Inference Latency", loc="left")
    ax2.grid(axis="x", alpha=0.55)
    for i, v in enumerate(inf):
        ax2.text(v + 0.5, y[i], f"{v:.2f} ms", va="center", fontsize=6.6, color=C["text"])

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig14_computational_performance")


def fig15_recovery_dynamics(opt: dict):
    modes = [
        ("none", "No Intervention", C["crimson"], "-"),
        ("adaptive_mpc", "CNS-MAFSI Adaptive MPC", C["navy"], "-"),
        ("static_rule", "Static Rule", C["orange"], "--"),
        ("heuristic_cent", "Centrality Heuristic", C["blue"], "-."),
        ("rl_policy", "RL Policy", C["teal"], ":"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    t = np.arange(len(opt["none"]["traj_liq_mean"]))
    for m, lbl, col, ls in modes:
        mu = np.array(opt[m]["traj_liq_mean"])
        sd = np.array(opt[m]["traj_liq_std"])
        ax1.plot(t, mu, label=lbl, color=col, lw=1.8, ls=ls)
        ax1.fill_between(t, np.maximum(0, mu - 0.35 * sd), np.minimum(1, mu + 0.35 * sd), color=col, alpha=0.08)
    ax1.set_xlabel("Month"); ax1.set_ylabel("Mean Liquidity Stress [0, 1]")
    ax1.set_title("A. Liquidity Stress Recovery Trajectory", loc="left")
    ax1.legend(loc="upper left", fontsize=7.0); ax1.grid(alpha=0.55)

    b_modes = ["none", "static_rule", "heuristic_cent", "rl_policy", "adaptive_mpc"]
    b_lbls = ["None", "Static\nRule", "Centrality\nHeur.", "RL\nPolicy", "Adaptive\nMPC"]
    b_vals = [opt[m]["recovery_time"]["mean"] for m in b_modes]
    b_cols = [C["crimson"], C["orange"], C["blue"], C["teal"], C["navy"]]
    bars = ax2.bar(b_lbls, b_vals, color=b_cols, width=0.58)
    ax2.set_ylim(0, 20.5)
    ax2.set_ylabel("Recovery Time After Peak (Months)")
    ax2.set_title("B. Time to Systemic Stability", loc="left")
    ax2.grid(axis="y", alpha=0.55)
    for bar, v in zip(bars, b_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f} mo",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C["text"])

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig15_recovery_dynamics")


def main() -> None:
    print("Regenerating all 15 publication-grade figures (SVG + PDF + 600 DPI PNG)...")
    fig01_architecture()
    fig02_dependency_graph()
    fig03_neuro_symbolic_workflow()
    fig04_multi_agent_comm()

    res_dir = ROOT / "results" / "metrics"
    sim = json.loads((res_dir / "simulation_experiments.json").read_text())
    opt = json.loads((res_dir / "optimisation_comparison.json").read_text())
    sys_abl = json.loads((res_dir / "systemic_ablation.json").read_text())
    sens = json.loads((res_dir / "sensitivity_results.json").read_text())
    bench = json.loads((res_dir / "benchmark_results.json").read_text())

    fig05_contagion_propagation(sim)
    fig06_systemic_risk_evolution(sim)
    fig07_benchmark_comparison(bench)

    print("  Computing exact active-only early-warning ROC/PR curves...")
    y_act, probs_act = _compute_active_only_curves()
    fig08_fig09_roc_pr(y_act, probs_act)

    fig10_ablation(sys_abl)
    fig11_liquidity_capital()
    fig12_adaptive_intervention(opt)
    fig13_sensitivity(sens)
    fig14_computational(bench)
    fig15_recovery_dynamics(opt)
    print(f"[DONE] Saved 15 redesigned figures (45 files: SVG + PDF + 600 DPI PNG) to {FIG_DIR}")


if __name__ == "__main__":
    main()
