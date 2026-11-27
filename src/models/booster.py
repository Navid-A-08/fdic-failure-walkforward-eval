"""One LightGBM comparator, CPU only, with a small training-only grid."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src.features import build_feature_matrix, reject_banned_features
from src.metrics import bayes_threshold, pr_auc
from src.protocol import (
    BOOSTER_COLSAMPLE,
    BOOSTER_DEFAULT_MIN_CHILD_SAMPLES,
    BOOSTER_DEFAULT_NUM_LEAVES,
    BOOSTER_LEARNING_RATE,
    BOOSTER_MAX_DEPTH,
    BOOSTER_MIN_CHILD_SAMPLES_GRID,
    BOOSTER_MIN_VAL_POSITIVES,
    BOOSTER_N_ESTIMATORS,
    BOOSTER_NUM_LEAVES_GRID,
    BOOSTER_SUBSAMPLE,
    BOOSTER_VAL_TAIL_FRACTION,
    LOCKED_MODEL_FEATURES,
    PRIMARY_COST_RATIO,
    RANDOM_SEED,
)


class BoosterModel:
    def __init__(
        self,
        feature_list: Sequence[str] | None = None,
        cost_ratio: float = PRIMARY_COST_RATIO,
    ):
        self.feature_list = list(feature_list or LOCKED_MODEL_FEATURES)
        reject_banned_features(self.feature_list)
        self.cost_ratio = float(cost_ratio)
        self.model_: Optional[LGBMClassifier] = None
        self.chosen_params_: dict = {
            "num_leaves": BOOSTER_DEFAULT_NUM_LEAVES,
            "min_child_samples": BOOSTER_DEFAULT_MIN_CHILD_SAMPLES,
        }
        self.constant_proba_: Optional[float] = None
        self.fitted_ = False

    @staticmethod
    def _new_model(num_leaves: int, min_child_samples: int) -> LGBMClassifier:
        return LGBMClassifier(
            objective="binary",
            learning_rate=BOOSTER_LEARNING_RATE,
            n_estimators=BOOSTER_N_ESTIMATORS,
            max_depth=BOOSTER_MAX_DEPTH,
            num_leaves=int(num_leaves),
            min_child_samples=int(min_child_samples),
            subsample=BOOSTER_SUBSAMPLE,
            colsample_bytree=BOOSTER_COLSAMPLE,
            random_state=RANDOM_SEED,
            n_jobs=1,
            verbosity=-1,
        )

    def _validation_tail_masks(self, origins: pd.Series) -> Optional[tuple[np.ndarray, np.ndarray]]:
        unique = pd.Index(sorted(pd.Series(origins).dropna().unique()))
        if unique.size < 2:
            return None
        n_val = max(1, int(round(unique.size * BOOSTER_VAL_TAIL_FRACTION)))
        n_val = min(n_val, unique.size - 1)
        val_origins = set(unique[-n_val:])
        val_mask = origins.isin(val_origins).to_numpy()
        train_mask = ~val_mask
        if train_mask.sum() == 0 or val_mask.sum() == 0:
            return None
        return train_mask, val_mask

    def _select_params(self, X: np.ndarray, y: np.ndarray, origins: Optional[pd.Series]) -> dict:
        default = {
            "num_leaves": BOOSTER_DEFAULT_NUM_LEAVES,
            "min_child_samples": BOOSTER_DEFAULT_MIN_CHILD_SAMPLES,
        }
        if origins is None:
            return default
        masks = self._validation_tail_masks(origins.reset_index(drop=True))
        if masks is None:
            return default
        train_mask, val_mask = masks
        if int(y[val_mask].sum()) < BOOSTER_MIN_VAL_POSITIVES:
            return default
        best = default
        best_score = -np.inf
        scored_any = False
        for num_leaves in BOOSTER_NUM_LEAVES_GRID:
            for min_child in BOOSTER_MIN_CHILD_SAMPLES_GRID:
                model = self._new_model(num_leaves, min_child)
                model.fit(X[train_mask], y[train_mask])
                proba = model.predict_proba(X[val_mask])[:, 1]
                score = pr_auc(y[val_mask], proba)
                if score is None:
                    continue
                scored_any = True
                if score > best_score:
                    best_score = score
                    best = {"num_leaves": int(num_leaves), "min_child_samples": int(min_child)}
        return best if scored_any else default

    def fit(
        self,
        frame: pd.DataFrame,
        y: pd.Series | np.ndarray,
        origins: Optional[pd.Series] = None,
    ) -> "BoosterModel":
        matrix = build_feature_matrix(frame, self.feature_list)
        X = matrix.to_numpy(dtype=float)
        y_arr = np.asarray(y, dtype=int)
        if y_arr.size == 0 or y_arr.min() == y_arr.max():
            self.constant_proba_ = float(y_arr[0]) if y_arr.size else 0.0
            self.model_ = None
            self.fitted_ = True
            return self
        self.constant_proba_ = None
        self.chosen_params_ = self._select_params(X, y_arr, origins)
        self.model_ = self._new_model(
            self.chosen_params_["num_leaves"],
            self.chosen_params_["min_child_samples"],
        )
        self.model_.fit(X, y_arr)
        self.fitted_ = True
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("BoosterModel must be fit before scoring")
        if self.model_ is None:
            return np.full(len(frame), float(self.constant_proba_))
        matrix = build_feature_matrix(frame, self.feature_list)
        X = matrix.to_numpy(dtype=float)
        return self.model_.predict_proba(X)[:, 1]

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(frame)

    def predict_flag(self, frame: pd.DataFrame, cost_ratio: Optional[float] = None) -> np.ndarray:
        tau = bayes_threshold(cost_ratio if cost_ratio is not None else self.cost_ratio)
        return (self.predict_proba(frame) >= tau).astype(int)
