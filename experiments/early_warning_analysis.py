"""Non-trivial Pre-Default Early-Warning Evaluation.

In full-panel next-step default forecasting, once an institution defaults
(equity == 0) it stays defaulted, inflating ROC-AUC across all models.
This script isolates strictly *active* (non-defaulted at step t) institutions
and evaluates genuine early-warning prediction of NEW default onset at t+1
using scenario-disjoint splits.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.train_and_evaluate import FEATURE_COLS
from src.evaluation.metrics import classification_metrics, find_best_f1_threshold


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    df = pd.read_parquet(root / "data" / "processed" / "cns_mafsi_panel.parquet")
    meta = json.loads((root / "data" / "processed" / "scenario_splits.json").read_text())

    # Filter strictly to institutions NOT yet defaulted at time t
    active = df[df["default_event"] == 0].copy()
    tr_sids = meta["splits"]["train"]["scenario_ids"]
    va_sids = meta["splits"]["val"]["scenario_ids"]
    te_sids = meta["splits"]["test"]["scenario_ids"]

    df_tr = active[active["scenario_id"].isin(tr_sids)].reset_index(drop=True)
    df_va = active[active["scenario_id"].isin(va_sids)].reset_index(drop=True)
    df_te = active[active["scenario_id"].isin(te_sids)].reset_index(drop=True)

    scaler = StandardScaler().fit(df_tr[FEATURE_COLS].to_numpy(dtype=np.float32))
    Xtr = scaler.transform(df_tr[FEATURE_COLS].to_numpy(dtype=np.float32))
    Xva = scaler.transform(df_va[FEATURE_COLS].to_numpy(dtype=np.float32))
    Xte = scaler.transform(df_te[FEATURE_COLS].to_numpy(dtype=np.float32))
    ytr = df_tr["target_default_next"].to_numpy(dtype=np.int32)
    yva = df_va["target_default_next"].to_numpy(dtype=np.int32)
    yte = df_te["target_default_next"].to_numpy(dtype=np.int32)

    print(f"Active-only Early-Warning rows: train={len(df_tr):,} (pos={ytr.mean():.3%}), "
          f"val={len(df_va):,} (pos={yva.mean():.3%}), test={len(df_te):,} (pos={yte.mean():.3%})")

    models = {
        "LogisticRegression": LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=120, max_depth=12, n_jobs=-1, class_weight="balanced", random_state=42),
        "XGBoost": xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.85,
                                     colsample_bytree=0.85, scale_pos_weight=(1 - ytr.mean()) / max(ytr.mean(), 1e-4),
                                     eval_metric="logloss", n_jobs=-1, random_state=42),
        "LightGBM": lgb.LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.08, subsample=0.85,
                                       colsample_bytree=0.85, class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1),
    }

    out = {
        "active_rows": {"train": int(len(df_tr)), "val": int(len(df_va)), "test": int(len(df_te))},
        "onset_rate": {"train": round(float(ytr.mean()), 5), "val": round(float(yva.mean()), 5), "test": round(float(yte.mean()), 5)},
        "models": {},
    }
    for name, clf in models.items():
        clf.fit(Xtr, ytr)
        thr = find_best_f1_threshold(yva, clf.predict_proba(Xva)[:, 1])
        p_te = clf.predict_proba(Xte)[:, 1]
        m = classification_metrics(yte, p_te, threshold=thr)
        out["models"][name] = m
        print(f"  [{name:18s}] ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} "
              f"F1={m['macro_f1']:.4f} Recall={m['recall']:.4f} Brier={m['brier']:.4f}")

    # Also evaluate saved CNS-MAFSI TGNN predictions strictly on active rows
    preds_path = root / "results" / "metrics" / "test_predictions.npz"
    if preds_path.exists():
        full_te = df[df["scenario_id"].isin(te_sids)].sort_values(["scenario_id", "step", "institution_id"]).reset_index(drop=True)
        act_mask = (full_te["default_event"] == 0).to_numpy()
        npz = np.load(preds_path)
        for mname in ("LSTM", "StaticGAT_GNN", "GraphSAGE_TGNN", "CNS_MAFSI_TGNN"):
            if mname in npz.files:
                prob = npz[mname][act_mask]
                y = npz["y_true"][act_mask]
                m = classification_metrics(y, prob, threshold=0.5)
                out["models"][mname] = m
                print(f"  [{mname:18s}] ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} "
                      f"F1={m['macro_f1']:.4f} Recall={m['recall']:.4f} Brier={m['brier']:.4f}")

    out_path = root / "results" / "metrics" / "early_warning_active_only.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved active-only early-warning results to {out_path}")


if __name__ == "__main__":
    main()
