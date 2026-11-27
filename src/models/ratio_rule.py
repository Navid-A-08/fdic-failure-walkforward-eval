"""Predeclared CAMELS-style ratio rule."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.metrics import average_decision_cost
from src.protocol import (
    PRIMARY_COST_RATIO,
    RATIO_QUANTILE_END,
    RATIO_QUANTILE_START,
    RATIO_WEIGHT_BROR,
    RATIO_WEIGHT_EQR,
    RATIO_WEIGHT_NAASSETR,
)


def _scale(series: pd.Series) -> tuple[float, float]:
    x = pd.to_numeric(series, errors="coerce")
    median = float(x.median()) if x.notna().any() else 0.0
    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    iqr = float(q3 - q1) if pd.notna(q1) and pd.notna(q3) else 0.0
    if iqr == 0 or not np.isfinite(iqr):
        std = float(x.std(ddof=0)) if x.notna().any() else 0.0
        scale = std if std > 0 and np.isfinite(std) else 1.0
    else:
        scale = iqr
    return median, scale


class RatioRuleModel:
    """risk_score = -z_EQR + z_NAASSETR + 0.5 * z_BROR, with training-only cutoffs."""

    def __init__(self, cost_ratio: float = PRIMARY_COST_RATIO):
        self.cost_ratio = float(cost_ratio)
        self.stats_: dict[str, tuple[float, float]] = {}
        self.threshold_: Optional[float] = None
        self.fitted_ = False

    def fit(self, frame: pd.DataFrame, y: pd.Series | np.ndarray) -> "RatioRuleModel":
        self.stats_ = {
            "EQR": _scale(frame["EQR"]),
            "NAASSETR": _scale(frame["NAASSETR"]),
            "BROR": _scale(frame["BROR"]) if "BROR" in frame.columns else (0.0, 1.0),
        }
        scores = self.score(frame)
        y_arr = np.asarray(y, dtype=float)
        mask = np.isfinite(scores) & np.isfinite(y_arr)
        train_scores = scores[mask]
        train_y = y_arr[mask]
        self.threshold_ = self._choose_threshold(train_scores, train_y)
        self.fitted_ = True
        return self

    def _z(self, frame: pd.DataFrame, name: str, missing_as_zero: bool = False) -> np.ndarray:
        median, scale = self.stats_[name]
        if name not in frame.columns:
            values = np.full(len(frame), np.nan)
        else:
            values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        z = (values - median) / scale
        if missing_as_zero:
            z = np.where(np.isfinite(z), z, 0.0)
        return z

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.stats_:
            raise RuntimeError("RatioRuleModel must be fit before scoring")
        z_eqr = self._z(frame, "EQR", missing_as_zero=False)
        z_naa = self._z(frame, "NAASSETR", missing_as_zero=False)
        z_bro = self._z(frame, "BROR", missing_as_zero=True)
        scores = RATIO_WEIGHT_EQR * z_eqr + RATIO_WEIGHT_NAASSETR * z_naa + RATIO_WEIGHT_BROR * z_bro
        return scores

    def predict_flag(self, frame: pd.DataFrame) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("RatioRuleModel must be fit before predicting flags")
        scores = self.score(frame)
        flags = np.where(np.isfinite(scores) & (scores >= self.threshold_), 1, 0)
        flags = np.where(np.isfinite(scores), flags, np.nan)
        return flags

    def _choose_threshold(self, scores: np.ndarray, y: np.ndarray) -> float:
        if scores.size == 0:
            return np.inf
        qs = list(range(RATIO_QUANTILE_START, RATIO_QUANTILE_END + 1))
        candidates = np.unique(
            np.concatenate(
                [
                    [np.nanmin(scores), np.nanmax(scores)],
                    np.nanpercentile(scores, qs),
                ]
            )
        )
        candidates = candidates[np.isfinite(candidates)]
        if candidates.size == 0:
            return np.inf
        best_threshold = float(candidates[0])
        best_cost = np.inf
        for tau in candidates:
            flags = (scores >= tau).astype(int)
            cost = average_decision_cost(y, flags, cost_ratio=self.cost_ratio)
            if cost is None:
                continue
            if cost < best_cost or (cost == best_cost and tau < best_threshold):
                best_cost = cost
                best_threshold = float(tau)
        return best_threshold
