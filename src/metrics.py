"""PR-AUC, secondary ROC-AUC, calibration, and cost-sensitive decision metrics."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.protocol import PRIMARY_COST_RATIO, PRIMARY_PROB_THRESHOLD


def bayes_threshold(cost_ratio: float = PRIMARY_COST_RATIO) -> float:
    """τ = 1 / (1 + c), where c is the cost of a missed failure relative to a false alarm."""
    if cost_ratio <= 0:
        raise ValueError("cost_ratio must be positive")
    return 1.0 / (1.0 + float(cost_ratio))


def pr_auc(y_true, scores) -> Optional[float]:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s) & np.isfinite(y)
    y, s = y[mask], s[mask]
    if y.size == 0 or y.min() == y.max():
        return None
    return float(average_precision_score(y, s))


def roc_auc(y_true, scores) -> Optional[float]:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s) & np.isfinite(y)
    y, s = y[mask], s[mask]
    if y.size == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def decision_flags_from_proba(proba, cost_ratio: float = PRIMARY_COST_RATIO) -> np.ndarray:
    tau = bayes_threshold(cost_ratio)
    p = np.asarray(proba, dtype=float)
    return (p >= tau).astype(int)


def average_decision_cost(
    y_true,
    flags,
    cost_ratio: float = PRIMARY_COST_RATIO,
) -> Optional[float]:
    y = np.asarray(y_true, dtype=float)
    f = np.asarray(flags, dtype=float)
    mask = np.isfinite(y) & np.isfinite(f)
    y, f = y[mask], f[mask]
    if y.size == 0:
        return None
    missed = (y == 1) & (f == 0)
    false_alarm = (y == 0) & (f == 1)
    cost = missed * float(cost_ratio) + false_alarm * 1.0
    return float(cost.mean())


def confusion_counts(y_true, flags) -> dict[str, int]:
    y = np.asarray(y_true, dtype=int)
    f = np.asarray(flags, dtype=int)
    return {
        "n": int(y.size),
        "n_pos": int((y == 1).sum()),
        "tp": int(((y == 1) & (f == 1)).sum()),
        "fn": int(((y == 1) & (f == 0)).sum()),
        "fp": int(((y == 0) & (f == 1)).sum()),
        "tn": int(((y == 0) & (f == 0)).sum()),
    }


def expected_calibration_error(y_true, proba, n_bins: int = 10) -> Optional[float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if y.size == 0:
        return None
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    # Last edge inclusive.
    idx = np.digitize(p, bins[1:-1], right=False)
    ece = 0.0
    for b in range(n_bins):
        in_bin = idx == b
        if not in_bin.any():
            continue
        conf = p[in_bin].mean()
        acc = y[in_bin].mean()
        ece += (in_bin.mean()) * abs(acc - conf)
    return float(ece)


def reliability_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, bins[1:-1], right=False)
    rows = []
    for b in range(n_bins):
        in_bin = idx == b
        rows.append(
            {
                "bin": b,
                "edge_left": float(bins[b]),
                "edge_right": float(bins[b + 1]),
                "n": int(in_bin.sum()),
                "mean_predicted": float(p[in_bin].mean()) if in_bin.any() else np.nan,
                "mean_observed": float(y[in_bin].mean()) if in_bin.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def summarize_scores(
    y_true,
    scores,
    flags=None,
    proba=None,
    cost_ratio: float = PRIMARY_COST_RATIO,
    has_probability: bool = False,
) -> dict:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    result = {
        "n": int(np.isfinite(y).sum()),
        "n_pos": int((y == 1).sum()),
        "prevalence": float(np.nanmean(y)) if y.size else None,
        "pr_auc": pr_auc(y, s),
        "roc_auc": roc_auc(y, s),
    }
    if flags is not None:
        f = np.asarray(flags)
        result["avg_decision_cost"] = average_decision_cost(y, f, cost_ratio=cost_ratio)
        result.update({f"dec_{k}": v for k, v in confusion_counts(y, f).items() if k != "n"})
        result["dec_n"] = int(np.isfinite(y).sum())
    if has_probability and proba is not None:
        p = np.asarray(proba, dtype=float)
        result["ece"] = expected_calibration_error(y, p)
        result["prob_threshold"] = bayes_threshold(cost_ratio)
    result["cost_ratio"] = cost_ratio
    return result
