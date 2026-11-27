"""L2-regularized logistic regression with a training-only C grid."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.features import build_feature_matrix, reject_banned_features
from src.metrics import pr_auc
from src.protocol import (
    LOCKED_MODEL_FEATURES,
    LOGIT_C_GRID,
    LOGIT_DEFAULT_C,
    LOGIT_MAX_ITER,
    LOGIT_N_FOLDS,
    PRIMARY_COST_RATIO,
    PRIMARY_PROB_THRESHOLD,
    RANDOM_SEED,
)
from src.metrics import bayes_threshold


def _time_block_folds(origins: pd.Series, n_folds: int = LOGIT_N_FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    unique = pd.Index(sorted(pd.Series(origins).dropna().unique()))
    if unique.size < 2:
        return []
    n_folds = min(n_folds, unique.size)
    # Contiguous time blocks, earliest to latest, as validation folds.
    edges = np.linspace(0, unique.size, n_folds + 1).astype(int)
    folds = []
    for i in range(n_folds):
        val_origins = set(unique[edges[i] : edges[i + 1]])
        if not val_origins:
            continue
        val_mask = origins.isin(val_origins).to_numpy()
        train_mask = ~val_mask
        if train_mask.sum() == 0 or val_mask.sum() == 0:
            continue
        folds.append((np.where(train_mask)[0], np.where(val_mask)[0]))
    return folds


class LogitModel:
    def __init__(
        self,
        feature_list: Sequence[str] | None = None,
        cost_ratio: float = PRIMARY_COST_RATIO,
    ):
        self.feature_list = list(feature_list or LOCKED_MODEL_FEATURES)
        reject_banned_features(self.feature_list)
        self.cost_ratio = float(cost_ratio)
        self.threshold = bayes_threshold(self.cost_ratio)
        self.scaler_: Optional[StandardScaler] = None
        self.model_: Optional[LogisticRegression] = None
        self.chosen_C_: float = LOGIT_DEFAULT_C
        self.fitted_ = False

    def _select_C(self, X: np.ndarray, y: np.ndarray, origins: Optional[pd.Series]) -> float:
        if origins is None:
            return LOGIT_DEFAULT_C
        folds = _time_block_folds(origins.reset_index(drop=True))
        if not folds:
            return LOGIT_DEFAULT_C
        best_c = LOGIT_DEFAULT_C
        best_score = -np.inf
        scored_any = False
        for c in LOGIT_C_GRID:
            fold_scores = []
            for train_idx, val_idx in folds:
                y_tr, y_val = y[train_idx], y[val_idx]
                if y_tr.min() == y_tr.max() or y_val.min() == y_val.max():
                    continue
                model = self._new_model(c)
                model.fit(X[train_idx], y_tr)
                proba = model.predict_proba(X[val_idx])[:, 1]
                score = pr_auc(y_val, proba)
                if score is not None:
                    fold_scores.append(score)
            if not fold_scores:
                continue
            mean_score = float(np.mean(fold_scores))
            scored_any = True
            if mean_score > best_score:
                best_score = mean_score
                best_c = float(c)
        return best_c if scored_any else LOGIT_DEFAULT_C

    @staticmethod
    def _new_model(c: float) -> LogisticRegression:
        # Default penalty in current scikit-learn is L2; do not pass the
        # deprecated penalty="l2" keyword (removed in a future sklearn release).
        return LogisticRegression(
            C=float(c),
            solver="lbfgs",
            max_iter=LOGIT_MAX_ITER,
            class_weight=None,
            random_state=RANDOM_SEED,
        )

    def fit(
        self,
        frame: pd.DataFrame,
        y: pd.Series | np.ndarray,
        origins: Optional[pd.Series] = None,
    ) -> "LogitModel":
        matrix = build_feature_matrix(frame, self.feature_list)
        X = matrix.to_numpy(dtype=float)
        y_arr = np.asarray(y, dtype=int)
        if origins is not None:
            origins = pd.Series(origins).reset_index(drop=True)
        self.scaler_ = StandardScaler()
        # Zero-variance columns become 0 after scale; replace 0 scale internally via StandardScaler.
        Xs = self.scaler_.fit_transform(X)
        # Guard against 0 scale already handled; replace leftover non-finite.
        Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)
        if y_arr.min() == y_arr.max():
            self.chosen_C_ = LOGIT_DEFAULT_C
            self.model_ = self._new_model(self.chosen_C_)
            # Still fit so predict_proba is available; sklearn needs two classes.
            # If only one class is present, store a constant-probability fallback.
            self.model_ = None
            self.constant_proba_ = float(y_arr[0]) if y_arr.size else 0.0
            self.fitted_ = True
            return self
        self.constant_proba_ = None
        self.chosen_C_ = self._select_C(Xs, y_arr, origins)
        self.model_ = self._new_model(self.chosen_C_)
        self.model_.fit(Xs, y_arr)
        self.fitted_ = True
        return self

    def _transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.scaler_ is None:
            raise RuntimeError("LogitModel must be fit before scoring")
        matrix = build_feature_matrix(frame, self.feature_list)
        Xs = self.scaler_.transform(matrix.to_numpy(dtype=float))
        return np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("LogitModel must be fit before scoring")
        if self.model_ is None:
            return np.full(len(frame), float(self.constant_proba_))
        return self.model_.predict_proba(self._transform(frame))[:, 1]

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(frame)

    def predict_flag(self, frame: pd.DataFrame, cost_ratio: Optional[float] = None) -> np.ndarray:
        tau = bayes_threshold(cost_ratio if cost_ratio is not None else self.cost_ratio)
        return (self.predict_proba(frame) >= tau).astype(int)
