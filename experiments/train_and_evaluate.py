"""Train and evaluate all predictive baselines and CNS-MAFSI TGNN on strict
scenario-disjoint splits (train=32, val=14, test=14 scenarios; 172,800 total rows).

No test-set leakage: scalers are fit on train only, thresholds & model selection
use validation only, and test metrics are reported once after training.
"""

from __future__ import annotations

import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import resource
import time
from pathlib import Path
from typing import Dict, List, Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
import yaml
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.causal_graph.knowledge_graph import adjacency_to_pyg_edges
from src.evaluation.metrics import (
    classification_metrics,
    find_best_f1_threshold,
    friedman_across_scenarios,
    holm_correction,
    paired_bootstrap_ci,
    regression_metrics,
    wilcoxon_paired,
)
from src.models.tgnn import CNSTGNN, LSTMBaseline
from src.symbolic_reasoning.rule_engine import DifferentiableSymbolicLoss


# Strict non-leaking feature set (excludes current-step default_event, new_default,
# all outcome variables, and all forward-looking target columns).
FEATURE_COLS: List[str] = [
    "entity_type",
    "tier",
    "inflation_yoy",
    "fed_funds",
    "unemployment",
    "gdp_growth_yoy",
    "vix",
    "hy_spread",
    "rate_change_1m",
    "market_stress_z",
    "volatility_regime",
    "macro_shock_intensity",
    "assets",
    "equity",
    "capital_ratio",
    "leverage_ratio",
    "liquidity_ratio",
    "liquid_assets",
    "short_term_liab",
    "max_single_exposure_ratio",
    "in_degree",
    "out_degree",
    "pagerank",
    "betweenness",
    "hhi_concentration",
    "centrality",
    "total_out_exposure",
    "total_in_exposure",
    "funding_withdrawal",
    "funding_gap_ratio",
    "liquidity_stress",
    "symbolic_risk_score",
    "cascade_depth",
    "price_discount",
    "capital_injection",
    "liquidity_support",
    "exposure_cap_factor",
]

# Feature indices for differentiable symbolic loss
IDX_CAP = FEATURE_COLS.index("capital_ratio")
IDX_LCR = FEATURE_COLS.index("liquidity_ratio")
IDX_SYM = FEATURE_COLS.index("symbolic_risk_score")


def get_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes, Linux returns KB
    return float(usage / (1024.0 * 1024.0)) if os.uname().sysname == "Darwin" else float(usage / 1024.0)


def load_scenario_tensors(
    df: pd.DataFrame,
    W_causal: np.ndarray,
    W_corr: np.ndarray,
    scaler: StandardScaler,
    scenario_ids: List[int],
    feature_cols: List[str],
    use_causal_edges: bool = True,
    device: torch.device = torch.device("cpu"),
) -> List[Dict[str, torch.Tensor]]:
    """Build per-scenario (T, N, F) tensors and PyG edges."""
    items: List[Dict[str, torch.Tensor]] = []
    sub = df[df["scenario_id"].isin(scenario_ids)].sort_values(["scenario_id", "step", "institution_id"])
    for sid in scenario_ids:
        sc_df = sub[sub["scenario_id"] == sid]
        T = int(sc_df["step"].nunique())
        N = int(sc_df["institution_id"].nunique())
        X_raw = sc_df[feature_cols].to_numpy(dtype=np.float32)
        X_std = scaler.transform(X_raw).astype(np.float32).reshape(T, N, -1)
        X_unstd = X_raw.reshape(T, N, -1)
        W = (W_causal[sid] + 0.15 * W_corr[sid]) if use_causal_edges else W_corr[sid]
        ei, ew = adjacency_to_pyg_edges(W, device=device)
        items.append(
            {
                "scenario_id": sid,
                "x": torch.tensor(X_std, dtype=torch.float32, device=device),
                "cap_ratio": torch.tensor(X_unstd[:, :, IDX_CAP], dtype=torch.float32, device=device),
                "lcr_ratio": torch.tensor(X_unstd[:, :, IDX_LCR], dtype=torch.float32, device=device),
                "sym_score": torch.tensor(X_unstd[:, :, IDX_SYM], dtype=torch.float32, device=device),
                "edge_index": ei,
                "edge_weight": ew,
                "y_def": torch.tensor(sc_df["target_default_next"].to_numpy(dtype=np.float32).reshape(T, N), device=device),
                "y_vuln": torch.tensor(sc_df["target_vuln_next"].to_numpy(dtype=np.float32).reshape(T, N), device=device),
                "y_loss": torch.tensor(sc_df["target_loss_ratio_next"].to_numpy(dtype=np.float32).reshape(T, N), device=device),
                "y_liq": torch.tensor(sc_df["target_liq_stress_next"].to_numpy(dtype=np.float32).reshape(T, N), device=device),
                "y_sys": torch.tensor(sc_df["target_sys_instab_next"].to_numpy(dtype=np.float32).reshape(T, N), device=device),
            }
        )
    return items


def train_tgnn_model(
    name: str,
    model: CNSTGNN,
    train_items: List[Dict[str, torch.Tensor]],
    val_items: List[Dict[str, torch.Tensor]],
    test_items: List[Dict[str, torch.Tensor]],
    epochs: int = 18,
    lr: float = 0.0025,
    weight_decay: float = 1e-4,
    symbolic_weight: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = train_items[0]["x"].device
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    sym_loss_fn = DifferentiableSymbolicLoss()

    # Compute class weight from train split
    pos_rate = float(torch.cat([it["y_def"].flatten() for it in train_items]).mean().item())
    pos_w = torch.tensor([min(10.0, (1.0 - pos_rate) / max(pos_rate, 1e-4))], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    t0 = time.perf_counter()
    best_val_loss = float("inf")
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(train_items))
        ep_loss = 0.0
        for idx in order:
            it = train_items[int(idx)]
            opt.zero_grad()
            out = model.forward_sequence(it["x"], it["edge_index"], it["edge_weight"])
            l_def = bce(out["default_logit"], it["y_def"])
            l_vuln = F.mse_loss(out["vuln"], it["y_vuln"])
            l_loss = F.mse_loss(out["loss_ratio"], it["y_loss"])
            l_liq = F.mse_loss(out["liq_stress"], it["y_liq"])
            l_sys = F.mse_loss(out["sys_instab"], it["y_sys"])
            loss = l_def + 1.5 * l_vuln + 0.8 * l_loss + 1.0 * l_liq + 1.2 * l_sys
            if symbolic_weight > 0.0:
                l_sym = sym_loss_fn(
                    out["default_logit"],
                    out["vuln"],
                    out["loss_ratio"],
                    it["sym_score"],
                    it["cap_ratio"],
                    it["lcr_ratio"],
                )
                loss = loss + symbolic_weight * l_sym
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for it in val_items:
                out = model.forward_sequence(it["x"], it["edge_index"], it["edge_weight"])
                v_def = bce(out["default_logit"], it["y_def"])
                v_vuln = F.mse_loss(out["vuln"], it["y_vuln"])
                v_sys = F.mse_loss(out["sys_instab"], it["y_sys"])
                val_loss += float((v_def + 1.5 * v_vuln + 1.2 * v_sys).item())
        val_loss /= max(len(val_items), 1)
        history.append({"epoch": ep, "train_loss": ep_loss / len(train_items), "val_loss": val_loss})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    def predict(items: List[Dict[str, torch.Tensor]]):
        model.eval()
        p_def, y_def, p_vuln, y_vuln, p_loss, y_loss, p_liq, y_liq, p_sys, y_sys = ([] for _ in range(10))
        scen_ids = []
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            for it in items:
                out = model.forward_sequence(it["x"], it["edge_index"], it["edge_weight"])
                prob = torch.sigmoid(out["default_logit"]).cpu().numpy().flatten()
                p_def.append(prob)
                y_def.append(it["y_def"].cpu().numpy().flatten())
                p_vuln.append(out["vuln"].cpu().numpy().flatten())
                y_vuln.append(it["y_vuln"].cpu().numpy().flatten())
                p_loss.append(out["loss_ratio"].cpu().numpy().flatten())
                y_loss.append(it["y_loss"].cpu().numpy().flatten())
                p_liq.append(out["liq_stress"].cpu().numpy().flatten())
                y_liq.append(it["y_liq"].cpu().numpy().flatten())
                p_sys.append(out["sys_instab"].cpu().numpy().flatten())
                y_sys.append(it["y_sys"].cpu().numpy().flatten())
                scen_ids.append(np.full_like(prob, it["scenario_id"], dtype=np.int32))
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(len(items), 1)
        return {
            "p_def": np.concatenate(p_def),
            "y_def": np.concatenate(y_def),
            "p_vuln": np.concatenate(p_vuln),
            "y_vuln": np.concatenate(y_vuln),
            "p_loss": np.concatenate(p_loss),
            "y_loss": np.concatenate(y_loss),
            "p_liq": np.concatenate(p_liq),
            "y_liq": np.concatenate(y_liq),
            "p_sys": np.concatenate(p_sys),
            "y_sys": np.concatenate(y_sys),
            "scen_ids": np.concatenate(scen_ids),
            "inf_ms_per_scenario": inf_ms,
        }

    val_pred = predict(val_items)
    thr = find_best_f1_threshold(val_pred["y_def"], val_pred["p_def"])
    test_pred = predict(test_items)

    cls_m = classification_metrics(test_pred["y_def"], test_pred["p_def"], threshold=thr)
    reg_vuln = regression_metrics(test_pred["y_vuln"], test_pred["p_vuln"])
    reg_loss = regression_metrics(test_pred["y_loss"], test_pred["p_loss"])
    reg_liq = regression_metrics(test_pred["y_liq"], test_pred["p_liq"])
    reg_sys = regression_metrics(test_pred["y_sys"], test_pred["p_sys"])

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{name:20s}] ROC-AUC={cls_m['roc_auc']:.4f} PR-AUC={cls_m['pr_auc']:.4f} "
        f"F1={cls_m['macro_f1']:.4f} Vuln-R2={reg_vuln['r2']:.4f} "
        f"Sys-R2={reg_sys['r2']:.4f} Time={train_time:.1f}s",
        flush=True,
    )
    return {
        "name": name,
        "threshold": thr,
        "train_time_s": round(train_time, 3),
        "inference_ms_per_scenario": round(test_pred["inf_ms_per_scenario"], 3),
        "params": int(n_params),
        "rss_mb": round(get_rss_mb(), 1),
        "classification": cls_m,
        "regression": {
            "systemic_vulnerability": reg_vuln,
            "contagion_loss_ratio": reg_loss,
            "liquidity_stress": reg_liq,
            "system_instability": reg_sys,
        },
        "history": history,
        "test_prob": test_pred["p_def"],
        "test_y": test_pred["y_def"],
        "test_vuln_pred": test_pred["p_vuln"],
        "test_scen_ids": test_pred["scen_ids"],
    }


def train_lstm_baseline(
    train_items: List[Dict[str, torch.Tensor]],
    val_items: List[Dict[str, torch.Tensor]],
    test_items: List[Dict[str, torch.Tensor]],
    in_dim: int,
    epochs: int = 16,
    lr: float = 0.003,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = train_items[0]["x"].device
    model = LSTMBaseline(in_dim=in_dim, hidden_dim=64, num_layers=2, dropout=0.20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_rate = float(torch.cat([it["y_def"].flatten() for it in train_items]).mean().item())
    pos_w = torch.tensor([min(10.0, (1.0 - pos_rate) / max(pos_rate, 1e-4))], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    def to_seq(items):
        xs, yd, yv, yl, yq, ys, sc = [], [], [], [], [], [], []
        for it in items:
            # (T, N, F) -> (N, T, F)
            xs.append(it["x"].permute(1, 0, 2))
            yd.append(it["y_def"].permute(1, 0))
            yv.append(it["y_vuln"].permute(1, 0))
            yl.append(it["y_loss"].permute(1, 0))
            yq.append(it["y_liq"].permute(1, 0))
            ys.append(it["y_sys"].permute(1, 0))
            sc.append(np.full((it["x"].shape[1], it["x"].shape[0]), it["scenario_id"], dtype=np.int32))
        return torch.cat(xs, 0), torch.cat(yd, 0), torch.cat(yv, 0), torch.cat(yl, 0), torch.cat(yq, 0), torch.cat(ys, 0), np.concatenate(sc, 0)

    Xtr, yd_tr, yv_tr, yl_tr, yq_tr, ys_tr, _ = to_seq(train_items)
    Xva, yd_va, yv_va, yl_va, yq_va, ys_va, _ = to_seq(val_items)
    Xte, yd_te, yv_te, yl_te, yq_te, ys_te, sc_te = to_seq(test_items)

    t0 = time.perf_counter()
    bs = 256
    best_val = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(Xtr.shape[0], device=device)
        for start in range(0, Xtr.shape[0], bs):
            idx = perm[start : start + bs]
            opt.zero_grad()
            out = model(Xtr[idx])
            loss = (
                bce(out["default_logit"], yd_tr[idx])
                + 1.5 * F.mse_loss(out["vuln"], yv_tr[idx])
                + 0.8 * F.mse_loss(out["loss_ratio"], yl_tr[idx])
                + 1.0 * F.mse_loss(out["liq_stress"], yq_tr[idx])
                + 1.2 * F.mse_loss(out["sys_instab"], ys_tr[idx])
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vo = model(Xva)
            vl = float((bce(vo["default_logit"], yd_va) + 1.5 * F.mse_loss(vo["vuln"], yv_va)).item())
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_time = time.perf_counter() - t0
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vp = torch.sigmoid(model(Xva)["default_logit"]).cpu().numpy().flatten()
        thr = find_best_f1_threshold(yd_va.cpu().numpy().flatten(), vp)
        t_inf0 = time.perf_counter()
        to = model(Xte)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(len(test_items), 1)
    p_def = torch.sigmoid(to["default_logit"]).cpu().numpy().flatten()
    y_def = yd_te.cpu().numpy().flatten()
    cls_m = classification_metrics(y_def, p_def, threshold=thr)
    reg_vuln = regression_metrics(yv_te.cpu().numpy().flatten(), to["vuln"].cpu().numpy().flatten())
    reg_loss = regression_metrics(yl_te.cpu().numpy().flatten(), to["loss_ratio"].cpu().numpy().flatten())
    reg_liq = regression_metrics(yq_te.cpu().numpy().flatten(), to["liq_stress"].cpu().numpy().flatten())
    reg_sys = regression_metrics(ys_te.cpu().numpy().flatten(), to["sys_instab"].cpu().numpy().flatten())
    print(
        f"[{'LSTM':20s}] ROC-AUC={cls_m['roc_auc']:.4f} PR-AUC={cls_m['pr_auc']:.4f} "
        f"F1={cls_m['macro_f1']:.4f} Vuln-R2={reg_vuln['r2']:.4f} "
        f"Sys-R2={reg_sys['r2']:.4f} Time={train_time:.1f}s"
    )
    return {
        "name": "LSTM",
        "threshold": thr,
        "train_time_s": round(train_time, 3),
        "inference_ms_per_scenario": round(inf_ms, 3),
        "params": int(sum(p.numel() for p in model.parameters())),
        "rss_mb": round(get_rss_mb(), 1),
        "classification": cls_m,
        "regression": {
            "systemic_vulnerability": reg_vuln,
            "contagion_loss_ratio": reg_loss,
            "liquidity_stress": reg_liq,
            "system_instability": reg_sys,
        },
        "test_prob": p_def,
        "test_y": y_def,
        "test_scen_ids": sc_te.flatten(),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    mcfg = yaml.safe_load((root / "configs" / "model_config.yaml").read_text())
    df = pd.read_parquet(root / "data" / "processed" / "cns_mafsi_panel.parquet")
    snaps = np.load(root / "data" / "processed" / "graph_snapshots.npz")
    W_causal, W_corr = snaps["W_causal"], snaps["W_corr"]
    split_meta = json.loads((root / "data" / "processed" / "scenario_splits.json").read_text())

    train_sids = split_meta["splits"]["train"]["scenario_ids"]
    val_sids = split_meta["splits"]["val"]["scenario_ids"]
    test_sids = split_meta["splits"]["test"]["scenario_ids"]

    # Sort consistently for tabular & sequence alignment
    df_tr = df[df["scenario_id"].isin(train_sids)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)
    df_va = df[df["scenario_id"].isin(val_sids)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)
    df_te = df[df["scenario_id"].isin(test_sids)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)

    scaler = StandardScaler().fit(df_tr[FEATURE_COLS].to_numpy(dtype=np.float32))
    Xtr = scaler.transform(df_tr[FEATURE_COLS].to_numpy(dtype=np.float32))
    Xva = scaler.transform(df_va[FEATURE_COLS].to_numpy(dtype=np.float32))
    Xte = scaler.transform(df_te[FEATURE_COLS].to_numpy(dtype=np.float32))
    ytr = df_tr["target_default_next"].to_numpy(dtype=np.int32)
    yva = df_va["target_default_next"].to_numpy(dtype=np.int32)
    yte = df_te["target_default_next"].to_numpy(dtype=np.int32)
    scen_te = df_te["scenario_id"].to_numpy(dtype=np.int32)

    all_results: Dict[str, Any] = {}
    saved_probs: Dict[str, np.ndarray] = {"y_true": yte, "scenario_ids": scen_te}

    # --- 1–4. Tabular Baselines ---
    tab_models = {
        "LogisticRegression": (
            LogisticRegression(max_iter=500, C=1.0, class_weight="balanced", random_state=42),
            Ridge(alpha=1.0),
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=120, max_depth=12, n_jobs=-1, class_weight="balanced", random_state=42),
            RandomForestRegressor(n_estimators=60, max_depth=10, n_jobs=-1, random_state=42),
        ),
        "XGBoost": (
            xgb.XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.85,
                colsample_bytree=0.85, eval_metric="logloss", n_jobs=-1, random_state=42,
            ),
            xgb.XGBRegressor(
                n_estimators=150, max_depth=5, learning_rate=0.08, subsample=0.85,
                colsample_bytree=0.85, n_jobs=-1, random_state=42,
            ),
        ),
        "LightGBM": (
            lgb.LGBMClassifier(
                n_estimators=200, num_leaves=31, learning_rate=0.08, subsample=0.85,
                colsample_bytree=0.85, n_jobs=-1, random_state=42, verbose=-1,
            ),
            lgb.LGBMRegressor(
                n_estimators=150, num_leaves=31, learning_rate=0.08, subsample=0.85,
                colsample_bytree=0.85, n_jobs=-1, random_state=42, verbose=-1,
            ),
        ),
    }

    for name, (clf, reg_proto) in tab_models.items():
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr)
        train_time = time.perf_counter() - t0
        p_va = clf.predict_proba(Xva)[:, 1]
        thr = find_best_f1_threshold(yva, p_va)
        t_inf0 = time.perf_counter()
        p_te = clf.predict_proba(Xte)[:, 1]
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(test_sids)
        cls_m = classification_metrics(yte, p_te, threshold=thr)

        reg_out = {}
        for tname, col in [
            ("systemic_vulnerability", "target_vuln_next"),
            ("contagion_loss_ratio", "target_loss_ratio_next"),
            ("liquidity_stress", "target_liq_stress_next"),
            ("system_instability", "target_sys_instab_next"),
        ]:
            # Clone regressor cleanly
            if name == "LogisticRegression":
                reg = Ridge(alpha=1.0)
            elif name == "RandomForest":
                reg = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
            elif name == "XGBoost":
                reg = xgb.XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.08, n_jobs=-1, random_state=42)
            else:
                reg = lgb.LGBMRegressor(n_estimators=120, num_leaves=31, learning_rate=0.08, n_jobs=-1, random_state=42, verbose=-1)
            reg.fit(Xtr, df_tr[col].to_numpy(dtype=np.float32))
            pred = reg.predict(Xte)
            reg_out[tname] = regression_metrics(df_te[col].to_numpy(dtype=np.float32), pred)

        print(
            f"[{name:20s}] ROC-AUC={cls_m['roc_auc']:.4f} PR-AUC={cls_m['pr_auc']:.4f} "
            f"F1={cls_m['macro_f1']:.4f} Vuln-R2={reg_out['systemic_vulnerability']['r2']:.4f} "
            f"Sys-R2={reg_out['system_instability']['r2']:.4f} Time={train_time:.1f}s"
        )
        all_results[name] = {
            "name": name,
            "threshold": thr,
            "train_time_s": round(train_time, 3),
            "inference_ms_per_scenario": round(inf_ms, 3),
            "params": None,
            "rss_mb": round(get_rss_mb(), 1),
            "classification": cls_m,
            "regression": reg_out,
        }
        saved_probs[name] = p_te

    # --- 5–8. Deep Learning & Graph Neural Network Models ---
    # CPU provides deterministic, rock-solid PyG scatter ops on macOS ARM64 with 16GB RAM
    device = torch.device("cpu")
    tr_items = load_scenario_tensors(df, W_causal, W_corr, scaler, train_sids, FEATURE_COLS, use_causal_edges=True, device=device)
    va_items = load_scenario_tensors(df, W_causal, W_corr, scaler, val_sids, FEATURE_COLS, use_causal_edges=True, device=device)
    te_items = load_scenario_tensors(df, W_causal, W_corr, scaler, test_sids, FEATURE_COLS, use_causal_edges=True, device=device)

    # LSTM Baseline
    lstm_res = train_lstm_baseline(tr_items, va_items, te_items, in_dim=len(FEATURE_COLS), epochs=14, lr=0.003, seed=42)
    _lstm_p = lstm_res.pop("test_prob").reshape(len(test_sids), 60, 48).transpose(0, 2, 1).reshape(-1)
    saved_probs["LSTM"] = _lstm_p
    lstm_res.pop("test_y", None)
    lstm_res.pop("test_scen_ids", None)
    all_results["LSTM"] = lstm_res

    # Static GAT GNN (no temporal GRU)
    static_gnn = CNSTGNN(in_dim=len(FEATURE_COLS), hidden_dim=64, gnn_type="gat", gat_heads=4, dropout=0.20, use_temporal=False, use_graph=True)
    res_sg = train_tgnn_model("StaticGAT_GNN", static_gnn, tr_items, va_items, te_items, epochs=16, lr=0.0025, symbolic_weight=0.0, seed=42)
    saved_probs["StaticGAT_GNN"] = res_sg.pop("test_prob")
    res_sg.pop("test_y", None)
    res_sg.pop("test_scen_ids", None)
    all_results["StaticGAT_GNN"] = res_sg

    # GraphSAGE Temporal GNN (variant comparison)
    sage_tgnn = CNSTGNN(in_dim=len(FEATURE_COLS), hidden_dim=64, gnn_type="sage", dropout=0.20, use_temporal=True, use_graph=True)
    res_sage = train_tgnn_model("GraphSAGE_TGNN", sage_tgnn, tr_items, va_items, te_items, epochs=18, lr=0.0025, symbolic_weight=0.0, seed=42)
    saved_probs["GraphSAGE_TGNN"] = res_sage.pop("test_prob")
    res_sage.pop("test_y", None)
    res_sage.pop("test_scen_ids", None)
    all_results["GraphSAGE_TGNN"] = res_sage

    # Proposed CNS-MAFSI TGNN (Causal GAT + GRU + Differentiable Symbolic Loss)
    cns_tgnn = CNSTGNN(in_dim=len(FEATURE_COLS), hidden_dim=64, gnn_type="gat", gat_heads=4, dropout=0.20, use_temporal=True, use_graph=True)
    res_cns = train_tgnn_model("CNS_MAFSI_TGNN", cns_tgnn, tr_items, va_items, te_items, epochs=20, lr=0.0022, symbolic_weight=0.15, seed=42)
    saved_probs["CNS_MAFSI_TGNN"] = res_cns.pop("test_prob")
    res_cns.pop("test_y", None)
    res_cns.pop("test_scen_ids", None)
    all_results["CNS_MAFSI_TGNN"] = res_cns

    # Save trained CNS-MAFSI TGNN weights
    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)
    torch.save(cns_tgnn.state_dict(), models_dir / "cns_mafsi_tgnn.pt")

    # --- Predictive Ablations of CNS-MAFSI TGNN ---
    abl_results: Dict[str, Any] = {"full_cns_mafsi": all_results["CNS_MAFSI_TGNN"]}

    # B. Without symbolic reasoning (drop symbolic feature & differentiable symbolic loss)
    feats_nosym = [c for c in FEATURE_COLS if c != "symbolic_risk_score"]
    sc_ns = StandardScaler().fit(df_tr[feats_nosym].to_numpy(dtype=np.float32))
    tr_ns = load_scenario_tensors(df, W_causal, W_corr, sc_ns, train_sids, feats_nosym, use_causal_edges=True, device=device)
    va_ns = load_scenario_tensors(df, W_causal, W_corr, sc_ns, val_sids, feats_nosym, use_causal_edges=True, device=device)
    te_ns = load_scenario_tensors(df, W_causal, W_corr, sc_ns, test_sids, feats_nosym, use_causal_edges=True, device=device)
    m_ns = CNSTGNN(in_dim=len(feats_nosym), hidden_dim=64, gnn_type="gat", gat_heads=4, dropout=0.20, use_temporal=True, use_graph=True)
    r_ns = train_tgnn_model("no_symbolic", m_ns, tr_ns, va_ns, te_ns, epochs=18, lr=0.0022, symbolic_weight=0.0, seed=42)
    r_ns.pop("test_prob", None); r_ns.pop("test_y", None); r_ns.pop("test_scen_ids", None)
    abl_results["no_symbolic_reasoning"] = r_ns

    # C. Without causal graph (correlation edges only)
    tr_nc = load_scenario_tensors(df, W_causal, W_corr, scaler, train_sids, FEATURE_COLS, use_causal_edges=False, device=device)
    va_nc = load_scenario_tensors(df, W_causal, W_corr, scaler, val_sids, FEATURE_COLS, use_causal_edges=False, device=device)
    te_nc = load_scenario_tensors(df, W_causal, W_corr, scaler, test_sids, FEATURE_COLS, use_causal_edges=False, device=device)
    m_nc = CNSTGNN(in_dim=len(FEATURE_COLS), hidden_dim=64, gnn_type="gat", gat_heads=4, dropout=0.20, use_temporal=True, use_graph=True)
    r_nc = train_tgnn_model("no_causal_graph", m_nc, tr_nc, va_nc, te_nc, epochs=18, lr=0.0022, symbolic_weight=0.15, seed=42)
    r_nc.pop("test_prob", None); r_nc.pop("test_y", None); r_nc.pop("test_scen_ids", None)
    abl_results["no_causal_graph"] = r_nc

    # E. Without temporal graph (no graph message passing & no GRU -> MLP-like)
    m_nt = CNSTGNN(in_dim=len(FEATURE_COLS), hidden_dim=64, gnn_type="gat", gat_heads=4, dropout=0.20, use_temporal=False, use_graph=False)
    r_nt = train_tgnn_model("no_temporal_graph", m_nt, tr_items, va_items, te_items, epochs=18, lr=0.0022, symbolic_weight=0.15, seed=42)
    r_nt.pop("test_prob", None); r_nt.pop("test_y", None); r_nt.pop("test_scen_ids", None)
    abl_results["no_temporal_graph"] = r_nt

    # --- Statistical Significance Testing (Paired Bootstrap, Friedman, Wilcoxon + Holm) ---
    stat_out: Dict[str, Any] = {"paired_bootstrap_vs_cns": {}, "scenario_brier_friedman": {}, "wilcoxon_vs_cns": {}}
    cns_p = saved_probs["CNS_MAFSI_TGNN"]
    raw_pvals = []
    comp_names = [k for k in all_results.keys() if k != "CNS_MAFSI_TGNN"]

    # Scenario-level Brier scores (lower is better)
    scen_briers: Dict[str, List[float]] = {}
    for mname in all_results.keys():
        pm = saved_probs[mname]
        b_list = []
        for sid in test_sids:
            mask = scen_te == sid
            b_list.append(float(np.mean((yte[mask] - pm[mask]) ** 2)))
        scen_briers[mname] = b_list

    stat_out["scenario_brier_friedman"] = friedman_across_scenarios(scen_briers)
    for mname in comp_names:
        bs_auc = paired_bootstrap_ci(yte, cns_p, saved_probs[mname], metric="roc_auc", n_resamples=400, seed=42)
        bs_brier = paired_bootstrap_ci(yte, cns_p, saved_probs[mname], metric="brier", n_resamples=400, seed=42)
        stat_out["paired_bootstrap_vs_cns"][mname] = {"roc_auc_diff_cns_minus_base": bs_auc, "brier_diff_cns_minus_base": bs_brier}
        w_res = wilcoxon_paired(scen_briers["CNS_MAFSI_TGNN"], scen_briers[mname])
        stat_out["wilcoxon_vs_cns"][mname] = w_res
        raw_pvals.append(w_res["p_value"])

    adj_pvals = holm_correction(raw_pvals)
    for mname, ap in zip(comp_names, adj_pvals):
        stat_out["wilcoxon_vs_cns"][mname]["holm_adjusted_p"] = float(ap)

    # Save everything cleanly
    res_dir = root / "results"
    (res_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (res_dir / "statistical_tests").mkdir(parents=True, exist_ok=True)
    (res_dir / "tables").mkdir(parents=True, exist_ok=True)

    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items() if not isinstance(v, np.ndarray)}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return obj

    (res_dir / "metrics" / "benchmark_results.json").write_text(json.dumps(_clean(all_results), indent=2))
    (res_dir / "metrics" / "predictive_ablation.json").write_text(json.dumps(_clean(abl_results), indent=2))
    (res_dir / "statistical_tests" / "predictive_tests.json").write_text(json.dumps(_clean(stat_out), indent=2))
    np.savez_compressed(res_dir / "metrics" / "test_predictions.npz", **saved_probs)

    # Write CSV summary table
    rows = []
    for k, v in all_results.items():
        c = v["classification"]
        rv = v["regression"]["systemic_vulnerability"]
        rs = v["regression"]["system_instability"]
        rows.append({
            "Model": k,
            "Accuracy": round(c["accuracy"], 4),
            "Precision": round(c["precision"], 4),
            "Recall": round(c["recall"], 4),
            "Macro_F1": round(c["macro_f1"], 4),
            "ROC_AUC": round(c["roc_auc"], 4),
            "PR_AUC": round(c["pr_auc"], 4),
            "Brier": round(c["brier"], 4),
            "ECE": round(c["ece"], 4),
            "Vuln_RMSE": round(rv["rmse"], 4),
            "Vuln_R2": round(rv["r2"], 4),
            "Sys_R2": round(rs["r2"], 4),
            "Train_s": v["train_time_s"],
            "Infer_ms": v["inference_ms_per_scenario"],
        })
    pd.DataFrame(rows).to_csv(res_dir / "tables" / "benchmark_summary.csv", index=False)
    print("\n[DONE] Saved benchmark metrics, ablations, predictions, and statistical tests.")


if __name__ == "__main__":
    main()
