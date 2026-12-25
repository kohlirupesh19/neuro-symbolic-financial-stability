"""Generate all 15 research-grade figures (300 DPI PNG + vector PDF) directly
from executed experimental outputs in results/metrics/ and data/processed/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "primary": "#1B4F72",
    "secondary": "#2E86C1",
    "accent": "#D35400",
    "danger": "#C0392B",
    "success": "#1E8449",
    "purple": "#6C3483",
    "muted": "#7F8C8D",
    "gold": "#B7950B",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [FIG] {name}.png / .pdf")


def draw_box(ax, x, y, w, h, title, body, fc="#EBF5FB", ec="#1B4F72", tc="#1B4F72"):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                         facecolor=fc, edgecolor=ec, linewidth=1.4)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=6.8, color="#2C3E50")


def draw_arrow(ax, x1, y1, x2, y2, color="#34495E", rad=0.0):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                          linewidth=1.2, color=color, connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(arr)


def fig01_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Figure 1. Overall CNS-MAFSI Architecture", pad=10, fontsize=12, fontweight="bold")

    # Top layer: Inputs
    draw_box(ax, 0.03, 0.78, 0.27, 0.16, "Real Public Macro Data", "FRED (CPI, Fed Funds, UNRATE,\nGDP, VIX, HY OAS, T-Bill)", fc="#EAFAF1", ec="#1E8449", tc="#1E8449")
    draw_box(ax, 0.36, 0.78, 0.28, 0.16, "Synthetic Financial Network", "60 Institutions (8 Types)\nBasel III Calibrated Exposures", fc="#FEF9E7", ec="#B7950B", tc="#7D6608")
    draw_box(ax, 0.70, 0.78, 0.27, 0.16, "Module A: Causal KG", "G_t = (V, E_t, W_t)\n558 Causal + 229 Corr. Edges", fc="#EBF5FB", ec="#1B4F72", tc="#1B4F72")

    # Middle layer: Core modules
    draw_box(ax, 0.03, 0.44, 0.29, 0.22, "Module B: Neuro-Symbolic\nReasoning Engine", "Rules R1–R8 (CET1, LCR, Lev.)\nDifferentiable Loss L_sym +\nHuman-Readable Explanations", fc="#F5EEF8", ec="#6C3483", tc="#6C3483")
    draw_box(ax, 0.36, 0.44, 0.28, 0.22, "Module C: Multi-Agent\nIntelligence (5 Agents)", "Macro, Vulnerability, Contagion,\nLiquidity & Policy Agents\nStructured MessageBus Protocol", fc="#FDEDEC", ec="#C0392B", tc="#C0392B")
    draw_box(ax, 0.68, 0.44, 0.29, 0.22, "Module D: Temporal GNN\n(CNS-TGNN)", "Causal GAT (2 Layers, 4 Heads)\n+ GRU Temporal Encoder\n5 Multi-Task Risk Heads", fc="#EBF5FB", ec="#2E86C1", tc="#1B4F72")

    # Bottom layer: Optimisation & Outputs
    draw_box(ax, 0.18, 0.10, 0.34, 0.21, "Module E: Adaptive Stability Optimisation", "Constrained SLSQP / MPC\nmin J = αL_sys + βL_cont + γC_int + δL_liq\ns.t. Capital, LCR, Budget & Exposure Caps", fc="#FEF5E7", ec="#D35400", tc="#A04000")
    draw_box(ax, 0.58, 0.10, 0.32, 0.21, "Systemic Stability Outcomes", "Default Prevention | Loss Reduction\nLiquidity Resilience | Recovery Time\nExplainable Policy Attribution", fc="#EAFAF1", ec="#1E8449", tc="#1E8449")

    draw_arrow(ax, 0.30, 0.86, 0.36, 0.86)
    draw_arrow(ax, 0.64, 0.86, 0.70, 0.86)
    draw_arrow(ax, 0.835, 0.78, 0.825, 0.66)
    draw_arrow(ax, 0.50, 0.78, 0.50, 0.66)
    draw_arrow(ax, 0.165, 0.78, 0.165, 0.66)
    draw_arrow(ax, 0.32, 0.55, 0.36, 0.55)
    draw_arrow(ax, 0.64, 0.55, 0.68, 0.55)
    draw_arrow(ax, 0.50, 0.44, 0.38, 0.31)
    draw_arrow(ax, 0.82, 0.44, 0.46, 0.31)
    draw_arrow(ax, 0.52, 0.205, 0.58, 0.205)
    # Feedback loop
    draw_arrow(ax, 0.18, 0.20, 0.08, 0.44, color="#D35400", rad=-0.22)
    ax.text(0.06, 0.29, "Closed-Loop\nFeedback", fontsize=7.2, color="#D35400", fontweight="bold", ha="center")

    save_fig(fig, "fig01_architecture")


def fig02_dependency_graph():
    inst = pd.read_csv(ROOT / "data" / "synthetic" / "institutions.csv")
    edges = pd.read_csv(ROOT / "data" / "synthetic" / "base_edges.csv")

    G = nx.DiGraph()
    for _, r in inst.iterrows():
        G.add_node(int(r["node_id"]), etype=r["entity_type"], tier=r["tier"], size=r["base_assets"])
    # Show strongest 220 edges for clarity
    top_e = edges.sort_values("weight", ascending=False).head(220)
    for _, r in top_e.iterrows():
        G.add_edge(int(r["src_id"]), int(r["dst_id"]), ctype=r["causal_type"], weight=r["weight"])

    pos = nx.spring_layout(G, seed=42, k=0.55, iterations=80)
    type_colors = {
        "commercial_bank": "#1B4F72",
        "investment_institution": "#2E86C1",
        "insurance_company": "#6C3483",
        "central_bank": "#C0392B",
        "financial_market": "#D35400",
        "corporate_borrower": "#7F8C8D",
        "sovereign_entity": "#1E8449",
        "liquidity_provider": "#B7950B",
    }

    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    causal_edges = [(u, v) for u, v, d in G.edges(data=True) if d["ctype"] == "causal_structural"]
    corr_edges = [(u, v) for u, v, d in G.edges(data=True) if d["ctype"] != "causal_structural"]

    nx.draw_networkx_edges(G, pos, edgelist=corr_edges, edge_color="#BDC3C7", alpha=0.45,
                           style="dashed", width=0.6, arrows=True, arrowsize=6, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=causal_edges, edge_color="#2C3E50", alpha=0.40,
                           width=0.9, arrows=True, arrowsize=7, ax=ax)
    for etype, col in type_colors.items():
        nodes = [n for n, d in G.nodes(data=True) if d["etype"] == etype]
        sizes = [np.clip(G.nodes[n]["size"] * 0.25, 45, 380) for n in nodes]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=col, node_size=sizes,
                               alpha=0.92, edgecolors="white", linewidths=0.7, label=etype.replace("_", " ").title(), ax=ax)

    ax.set_title("Figure 2. Dynamic Causal Financial Dependency Graph (Top 220 Weighted Edges)")
    ax.axis("off")
    leg = ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=True, title="Entity Type (60 Nodes)")
    ax.text(0.02, -0.02, "Solid edges: causal/contractual exposures (558 total)  |  Dashed edges: statistical correlations (229 total)",
            transform=ax.transAxes, fontsize=8, color="#34495E")
    save_fig(fig, "fig02_dependency_graph")


def fig03_neuro_symbolic_workflow():
    fig, ax = plt.subplots(figsize=(9.6, 4.1))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Figure 3. Neuro-Symbolic Financial Reasoning Workflow", pad=8, fontsize=11.5, fontweight="bold")

    draw_box(ax, 0.03, 0.54, 0.20, 0.30, "Neural Representation", "GAT + GRU Embedding\nh_{i,t} ∈ R^{64}\nNonlinear Dynamics", fc="#EBF5FB", ec="#1B4F72", tc="#1B4F72")
    draw_box(ax, 0.03, 0.14, 0.20, 0.30, "Explicit Rules R1–R8", "CET1 < 7% | LCR < 100%\nLev < 3% | Exp > 25%\nHHI > 0.25 | Vol Z > 2", fc="#F5EEF8", ec="#6C3483", tc="#6C3483")
    draw_box(ax, 0.31, 0.34, 0.22, 0.32, "Differentiable\nConstraint Layer", "L_sym = L_breach +\n0.5 L_align + L_consist\n+ L_nonneg", fc="#FEF9E7", ec="#B7950B", tc="#7D6608")
    draw_box(ax, 0.60, 0.54, 0.18, 0.30, "Joint Training Loss", "L = L_BCE + L_MSE\n+ λ L_sym  (λ = 0.15)\nEnd-to-End Backprop", fc="#FDEDEC", ec="#C0392B", tc="#C0392B")
    draw_box(ax, 0.60, 0.14, 0.18, 0.30, "Symbolic Audit", "Rule Severity Scores\nBreach Attribution\nCausal Traceability", fc="#EAFAF1", ec="#1E8449", tc="#1E8449")
    draw_box(ax, 0.83, 0.34, 0.15, 0.32, "Explainable\nRisk Output", "PD, Vuln, Loss,\nLiq. Stress &\nPolicy Trigger", fc="#EBF5FB", ec="#2E86C1", tc="#1B4F72")

    draw_arrow(ax, 0.23, 0.69, 0.31, 0.56)
    draw_arrow(ax, 0.23, 0.29, 0.31, 0.44)
    draw_arrow(ax, 0.53, 0.56, 0.60, 0.69)
    draw_arrow(ax, 0.53, 0.44, 0.60, 0.29)
    draw_arrow(ax, 0.78, 0.69, 0.83, 0.56)
    draw_arrow(ax, 0.78, 0.29, 0.83, 0.44)
    save_fig(fig, "fig03_neuro_symbolic_workflow")


def fig04_multi_agent_comm():
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Figure 4. Multi-Agent Communication Protocol & Coordination Topology", pad=8, fontsize=11.5, fontweight="bold")

    draw_box(ax, 0.04, 0.62, 0.24, 0.25, "Agent 1: Macro Shock", "FRED Scenarios, Rates,\nVIX Regime Detection", fc="#EAFAF1", ec="#1E8449", tc="#1E8449")
    draw_box(ax, 0.38, 0.68, 0.24, 0.22, "Agent 2: Vulnerability", "CET1/LCR/HHI Scoring\nSymbolic Breach Alerts", fc="#F5EEF8", ec="#6C3483", tc="#6C3483")
    draw_box(ax, 0.38, 0.36, 0.24, 0.22, "Agent 4: Market/Liq.", "Funding Withdrawals &\nShortfall Estimation", fc="#FEF9E7", ec="#B7950B", tc="#7D6608")
    draw_box(ax, 0.72, 0.50, 0.24, 0.26, "Agent 3: Contagion", "DebtRank Cascades,\nFire-Sale Feedback", fc="#FDEDEC", ec="#C0392B", tc="#C0392B")
    draw_box(ax, 0.38, 0.06, 0.24, 0.22, "Agent 5: Adaptive Policy", "Constrained MPC/SLSQP\nCapital/Liq./Exp. Caps", fc="#EBF5FB", ec="#1B4F72", tc="#1B4F72")

    draw_arrow(ax, 0.28, 0.78, 0.38, 0.78, color="#1E8449")
    draw_arrow(ax, 0.28, 0.68, 0.38, 0.48, color="#1E8449")
    draw_arrow(ax, 0.22, 0.62, 0.38, 0.18, color="#1E8449", rad=0.18)
    draw_arrow(ax, 0.62, 0.76, 0.72, 0.66, color="#6C3483")
    draw_arrow(ax, 0.62, 0.47, 0.72, 0.56, color="#B7950B")
    draw_arrow(ax, 0.84, 0.50, 0.62, 0.17, color="#C0392B", rad=-0.16)
    draw_arrow(ax, 0.50, 0.28, 0.72, 0.50, color="#1B4F72", rad=0.18)
    ax.text(0.50, 0.01, "Synchronous JSON MessageBus | 9 structured messages/step | 25,920 audited messages in dataset generation",
            ha="center", fontsize=8, color="#2C3E50")
    save_fig(fig, "fig04_multi_agent_comm")


def fig05_contagion_propagation(sim: dict):
    exps = [
        ("exp01_baseline_network", "Baseline Network", PALETTE["success"]),
        ("exp02_individual_default", "Single Default", PALETTE["secondary"]),
        ("exp03_interbank_contagion", "Interbank Contagion", PALETTE["purple"]),
        ("exp06_fire_sale_feedback", "Fire-Sale Feedback", PALETTE["accent"]),
        ("exp07_combined_crisis", "Combined Crisis (No Policy)", PALETTE["danger"]),
        ("exp09_multi_agent_coordination", "Combined Crisis (CNS-MAFSI)", PALETTE["primary"]),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    t = np.arange(len(sim["exp01_baseline_network"]["traj_loss_mean"]))
    for key, label, col in exps:
        m = np.array(sim[key]["traj_loss_mean"])
        s = np.array(sim[key]["traj_loss_std"])
        ax.plot(t, m, label=label, color=col, linewidth=2.0)
        ax.fill_between(t, np.maximum(0, m - s * 0.5), m + s * 0.5, color=col, alpha=0.10)
    ax.set_xlabel("Simulation Time Step (Months)")
    ax.set_ylabel("Aggregate Step Loss (Synthetic Units)")
    ax.set_title("Figure 5. Financial Contagion Loss Propagation Across Stress Experiments")
    ax.legend(loc="upper left", ncol=2, frameon=True)
    ax.grid(alpha=0.25)
    save_fig(fig, "fig05_contagion_propagation")


def fig06_systemic_risk_evolution(sim: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1))
    t = np.arange(len(sim["exp07_combined_crisis"]["traj_risk_mean"]))
    for key, label, col in [
        ("exp01_baseline_network", "Baseline", PALETTE["success"]),
        ("exp03_interbank_contagion", "Interbank Contagion", PALETTE["purple"]),
        ("exp05_liquidity_crisis", "Liquidity Crisis", PALETTE["gold"]),
        ("exp07_combined_crisis", "Combined Crisis (None)", PALETTE["danger"]),
        ("exp09_multi_agent_coordination", "CNS-MAFSI Adaptive MPC", PALETTE["primary"]),
    ]:
        m = np.array(sim[key]["traj_risk_mean"])
        ax1.plot(t, m, label=label, color=col, linewidth=2.0)
        d = np.array(sim[key]["traj_def_mean"]) * 100.0
        ax2.plot(t, d, label=label, color=col, linewidth=2.0)

    ax1.set_title("A. Systemic Risk Index Evolution")
    ax1.set_xlabel("Month"); ax1.set_ylabel("Systemic Risk Index [0, 1]")
    ax1.grid(alpha=0.25); ax1.legend(loc="upper left", fontsize=7.5)
    ax2.set_title("B. Cumulative Default Rate (%)")
    ax2.set_xlabel("Month"); ax2.set_ylabel("Defaulted Institutions (%)")
    ax2.grid(alpha=0.25)
    fig.suptitle("Figure 6. Dynamic Systemic Risk and Default Trajectories (10-Seed Mean)", fontweight="bold", y=1.02)
    save_fig(fig, "fig06_systemic_risk_evolution")


def fig07_benchmark_comparison(bench: dict):
    names = list(bench.keys())
    auc = [bench[k]["classification"]["roc_auc"] for k in names]
    f1 = [bench[k]["classification"]["macro_f1"] for k in names]
    r2_v = [bench[k]["regression"]["systemic_vulnerability"]["r2"] for k in names]
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    ax.bar(x - w, auc, w, label="ROC-AUC", color=PALETTE["primary"])
    ax.bar(x, f1, w, label="Macro F1", color=PALETTE["secondary"])
    ax.bar(x + w, r2_v, w, label="Vuln. R²", color=PALETTE["accent"])
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylim(max(0.0, min(min(auc), min(f1), min(r2_v)) - 0.08), 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Figure 7. Benchmark Model Predictive Comparison (Held-Out Test Scenarios)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, "fig07_benchmark_comparison")


def fig08_fig09_roc_pr(preds_npz):
    y_true = preds_npz["y_true"]
    models = [k for k in preds_npz.files if k not in ("y_true", "scenario_ids")]
    colors = [PALETTE["muted"], PALETTE["gold"], PALETTE["success"], PALETTE["secondary"],
              PALETTE["purple"], "#16A085", PALETTE["accent"], PALETTE["danger"]]

    fig_r, ax_r = plt.subplots(figsize=(6.8, 5.2))
    fig_p, ax_p = plt.subplots(figsize=(6.8, 5.2))
    for i, m in enumerate(models):
        prob = preds_npz[m]
        fpr, tpr, _ = roc_curve(y_true, prob)
        prec, rec, _ = precision_recall_curve(y_true, prob)
        col = PALETTE["primary"] if m == "CNS_MAFSI_TGNN" else colors[i % len(colors)]
        lw = 2.4 if m == "CNS_MAFSI_TGNN" else 1.3
        ls = "-" if m == "CNS_MAFSI_TGNN" else "--"
        ax_r.plot(fpr, tpr, label=m, color=col, linewidth=lw, linestyle=ls)
        ax_p.plot(rec, prec, label=m, color=col, linewidth=lw, linestyle=ls)

    ax_r.plot([0, 1], [0, 1], "k:", linewidth=0.8)
    ax_r.set_xlabel("False Positive Rate"); ax_r.set_ylabel("True Positive Rate")
    ax_r.set_title("Figure 8. ROC Curves on Held-Out Test Scenarios")
    ax_r.legend(loc="lower right", fontsize=8); ax_r.grid(alpha=0.25)
    save_fig(fig_r, "fig08_roc_curves")

    ax_p.set_xlabel("Recall"); ax_p.set_ylabel("Precision")
    ax_p.set_title("Figure 9. Precision–Recall Curves on Held-Out Test Scenarios")
    ax_p.legend(loc="lower left", fontsize=8); ax_p.grid(alpha=0.25)
    save_fig(fig_p, "fig09_pr_curves")


def fig10_ablation(sys_abl: dict):
    keys = list(sys_abl.keys())
    labels = [k.replace("_", " ").title() for k in keys]
    losses = [sys_abl[k]["total_loss"]["mean"] for k in keys]
    defs = [sys_abl[k]["default_rate_final"]["mean"] * 100.0 for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    y = np.arange(len(keys))
    cols = [PALETTE["primary"] if k == "full_cns_mafsi" else PALETTE["secondary"] for k in keys]
    ax1.barh(y, losses, color=cols)
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=8)
    ax1.invert_yaxis(); ax1.set_xlabel("Cumulative Systemic Loss")
    ax1.set_title("A. Total Loss Under Ablation")
    ax1.grid(axis="x", alpha=0.25)

    ax2.barh(y, defs, color=cols)
    ax2.set_yticks(y); ax2.set_yticklabels([""] * len(keys))
    ax2.invert_yaxis(); ax2.set_xlabel("Final Default Rate (%)")
    ax2.set_title("B. Final Default Rate Under Ablation")
    ax2.grid(axis="x", alpha=0.25)
    fig.suptitle("Figure 10. Systemic Ablation Study (Combined Crisis, 10-Seed Mean)", fontweight="bold", y=1.02)
    save_fig(fig, "fig10_ablation_study")


def fig11_liquidity_capital():
    df = pd.read_parquet(ROOT / "data" / "processed" / "cns_mafsi_panel.parquet")
    sample = df.sample(n=min(6000, len(df)), random_state=42)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    sc = ax1.scatter(sample["capital_ratio"] * 100, sample["liquidity_ratio"] * 100,
                     c=sample["systemic_vulnerability"], cmap="viridis", alpha=0.45, s=10)
    ax1.axvline(4.5, color=PALETTE["danger"], linestyle="--", linewidth=1.2, label="CET1 Min (4.5%)")
    ax1.axvline(7.0, color=PALETTE["accent"], linestyle=":", linewidth=1.2, label="CET1+CCB (7.0%)")
    ax1.axhline(100.0, color=PALETTE["primary"], linestyle="--", linewidth=1.2, label="LCR Min (100%)")
    ax1.set_xlabel("CET1 Capital Ratio (%)"); ax1.set_ylabel("LCR (%)")
    ax1.set_xlim(-0.5, 22); ax1.set_ylim(0, 260)
    ax1.set_title("A. Vulnerability vs. Capital & LCR Buffers")
    ax1.legend(loc="upper right", fontsize=7.5)
    plt.colorbar(sc, ax=ax1, label="Systemic Vulnerability")

    reg_stats = df.groupby("regime")["liquidity_stress"].mean().sort_values()
    ax2.barh([r.replace("_", " ").title() for r in reg_stats.index], reg_stats.values, color=PALETTE["secondary"])
    ax2.set_xlabel("Mean Liquidity Stress Index [0, 1]")
    ax2.set_title("B. Liquidity Stress by Crisis Regime")
    ax2.grid(axis="x", alpha=0.25)
    fig.suptitle("Figure 11. Liquidity and Capital Stress Analysis (172,800 Observations)", fontweight="bold", y=1.02)
    save_fig(fig, "fig11_liquidity_capital_stress")


def fig12_adaptive_intervention(opt: dict):
    modes = ["none", "static_rule", "heuristic_cent", "rl_policy", "adaptive_mpc"]
    labels = ["None", "Static Rule", "Centrality\nHeuristic", "RL Policy", "CNS-MAFSI\nAdaptive MPC"]
    losses = [opt[m]["total_loss"]["mean"] for m in modes]
    costs = [opt[m]["total_intervention_cost"]["mean"] for m in modes]
    defs = [opt[m]["default_rate_final"]["mean"] * 100.0 for m in modes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    x = np.arange(len(modes))
    w = 0.36
    ax1.bar(x - w / 2, losses, w, label="Total Loss", color=PALETTE["danger"])
    ax1.bar(x + w / 2, costs, w, label="Intervention Cost", color=PALETTE["primary"])
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Synthetic Monetary Units")
    ax1.set_title("A. Total Loss vs. Intervention Cost")
    ax1.legend(frameon=True); ax1.grid(axis="y", alpha=0.25)

    ax2.scatter(costs, losses, s=130, c=[PALETTE["muted"], PALETTE["gold"], PALETTE["secondary"], PALETTE["purple"], PALETTE["primary"]], zorder=4)
    for i, lbl in enumerate(["None", "Static", "Centrality", "RL", "Adaptive MPC"]):
        ax2.annotate(f"{lbl}\n({defs[i]:.1f}% def.)", (costs[i], losses[i]), textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax2.set_xlabel("Intervention Cost")
    ax2.set_ylabel("Total Systemic Loss")
    ax2.set_title("B. Cost–Loss Pareto Frontier")
    ax2.grid(alpha=0.25)
    fig.suptitle("Figure 12. Adaptive Intervention Effectiveness Comparison", fontweight="bold", y=1.02)
    save_fig(fig, "fig12_adaptive_intervention")


def fig13_sensitivity(sens: dict):
    items = list(sens.items())
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2))
    axes = axes.flatten()
    for i, (sname, rows) in enumerate(items[:6]):
        ax = axes[i]
        xs = [r["value"] for r in rows]
        ys = [r["total_loss"] for r in rows]
        dr = [r["default_rate"] * 100.0 for r in rows]
        ax.plot(xs, ys, marker="o", color=PALETTE["primary"], linewidth=2.0, label="Total Loss")
        ax.set_title(sname.replace("_", " ").title(), fontsize=10)
        ax.set_xlabel("Parameter Value"); ax.set_ylabel("Total Loss", color=PALETTE["primary"])
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        ax2.plot(xs, dr, marker="s", linestyle="--", color=PALETTE["danger"], linewidth=1.5, label="Default %")
        ax2.set_ylabel("Default Rate (%)", color=PALETTE["danger"])
        ax2.spines["top"].set_visible(False)
    fig.suptitle("Figure 13. Multi-Parameter Sensitivity Analysis (Adaptive MPC)", fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig13_sensitivity_analysis")


def fig14_computational(bench: dict):
    names = list(bench.keys())
    tt = [bench[k]["train_time_s"] for k in names]
    inf = [bench[k]["inference_ms_per_scenario"] for k in names]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    y = np.arange(len(names))
    ax1.barh(y, tt, color=PALETTE["primary"])
    ax1.set_yticks(y); ax1.set_yticklabels([n.replace("_", " ") for n in names], fontsize=8)
    ax1.invert_yaxis(); ax1.set_xlabel("Training Time (s)")
    ax1.set_title("A. Training Wall-Clock Time")
    ax1.grid(axis="x", alpha=0.25)

    ax2.barh(y, inf, color=PALETTE["accent"])
    ax2.set_yticks(y); ax2.set_yticklabels([""] * len(names))
    ax2.invert_yaxis(); ax2.set_xlabel("Inference Latency (ms / scenario)")
    ax2.set_title("B. Inference Latency (60 × 48 = 2,880 rows)")
    ax2.grid(axis="x", alpha=0.25)
    fig.suptitle("Figure 14. Computational Performance Comparison (CPU, 16 GB RAM)", fontweight="bold", y=1.02)
    save_fig(fig, "fig14_computational_performance")


def fig15_recovery_dynamics(sim: dict, opt: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    t = np.arange(len(opt["none"]["traj_risk_mean"]))
    for mode, label, col in [
        ("none", "No Intervention", PALETTE["danger"]),
        ("static_rule", "Static Rule", PALETTE["gold"]),
        ("heuristic_cent", "Centrality Heuristic", PALETTE["secondary"]),
        ("rl_policy", "RL Policy", PALETTE["purple"]),
        ("adaptive_mpc", "CNS-MAFSI Adaptive MPC", PALETTE["primary"]),
    ]:
        ax1.plot(t, opt[mode]["traj_liq_mean"], label=label, color=col, linewidth=2.0)
    ax1.set_xlabel("Month"); ax1.set_ylabel("Mean Liquidity Stress [0, 1]")
    ax1.set_title("A. Liquidity Stress Recovery Trajectory")
    ax1.legend(fontsize=7.5); ax1.grid(alpha=0.25)

    modes = ["none", "static_rule", "heuristic_cent", "rl_policy", "adaptive_mpc"]
    rec_t = [opt[m]["recovery_time"]["mean"] for m in modes]
    ax2.bar(["None", "Static", "Centr.", "RL", "Adaptive\nMPC"], rec_t,
            color=[PALETTE["danger"], PALETTE["gold"], PALETTE["secondary"], PALETTE["purple"], PALETTE["primary"]])
    ax2.set_ylabel("Recovery Time After Peak (Months)")
    ax2.set_title("B. Time to Systemic Stability Recovery")
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("Figure 15. Financial Network Recovery Dynamics Under Combined Crisis", fontweight="bold", y=1.02)
    save_fig(fig, "fig15_recovery_dynamics")


def main() -> None:
    print("Generating all 15 research-grade figures...")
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
    preds_npz = np.load(res_dir / "test_predictions.npz")

    fig05_contagion_propagation(sim)
    fig06_systemic_risk_evolution(sim)
    fig07_benchmark_comparison(bench)
    fig08_fig09_roc_pr(preds_npz)
    fig10_ablation(sys_abl)
    fig11_liquidity_capital()
    fig12_adaptive_intervention(opt)
    fig13_sensitivity(sens)
    fig14_computational(bench)
    fig15_recovery_dynamics(sim, opt)
    print(f"[DONE] Saved 15 figures (30 files: PNG + PDF) to {FIG_DIR}")


if __name__ == "__main__":
    main()
