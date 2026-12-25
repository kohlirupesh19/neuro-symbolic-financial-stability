"""Evaluation metrics and paired statistical hypothesis testing for CNS-MAFSI."""

from __future__ import annotations

from typing import Dict, Tuple, List

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(mask):
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(np.int32)

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)

    has_both = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": float(expected_calibration_error(y_true, y_prob)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.15, 0.85, 29):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def paired_bootstrap_ci(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    metric: str = "roc_auc",
    n_resamples: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI for metric(A) - metric(B)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs: List[float] = []
    fn = roc_auc_score if metric == "roc_auc" else (average_precision_score if metric == "pr_auc" else brier_score_loss)
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if metric != "brier" and len(np.unique(yt)) < 2:
            continue
        diffs.append(float(fn(yt, prob_a[idx]) - fn(yt, prob_b[idx])))
    arr = np.array(diffs, dtype=np.float64)
    return {
        "mean_diff": float(arr.mean()),
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "p_value_two_sided": float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0))),
    }


def holm_correction(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


def friedman_across_scenarios(scores_by_model: Dict[str, List[float]]) -> Dict[str, float]:
    """Friedman chi-square test across scenario-level model scores."""
    names = list(scores_by_model.keys())
    arrays = [scores_by_model[k] for k in names]
    stat, pval = stats.friedmanchisquare(*arrays)
    return {"statistic": float(stat), "p_value": float(pval), "k_models": len(names), "n_blocks": len(arrays[0])}


def wilcoxon_paired(a: List[float], b: List[float]) -> Dict[str, float]:
    diff = np.array(a) - np.array(b)
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0}
    stat, pval = stats.wilcoxon(a, b)
    return {"statistic": float(stat), "p_value": float(pval)}
