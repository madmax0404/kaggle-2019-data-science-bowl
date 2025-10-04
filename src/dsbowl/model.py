from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

try:  # prefer LightGBM; fall back to HistGradientBoosting if unavailable
    import lightgbm as lgb
except ModuleNotFoundError:  # pragma: no cover
    lgb = None

from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass(slots=True)
class ModelArtifacts:
    models: List[object]
    feature_columns: List[str]
    thresholds: Sequence[float]
    cv_kappa: float

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)


class OptimizedRounder:
    """Simple discrete optimizer for the accuracy-group thresholds."""

    def __init__(self) -> None:
        self.coef_: Sequence[float] = (0.5, 1.5, 2.5)

    def fit(self, predictions: Sequence[float], targets: Sequence[int]) -> "OptimizedRounder":
        preds = np.asarray(predictions)
        y = np.asarray(targets)
        best_score = -np.inf
        best = self.coef_
        # Coarse grid search that stays fast but informative
        for t1 in np.linspace(0.4, 1.2, 9):
            for t2 in np.linspace(1.2, 2.2, 9):
                if t2 <= t1:
                    continue
                for t3 in np.linspace(2.2, 2.9, 8):
                    if t3 <= t2:
                        continue
                    preds_int = self._apply_thresholds(preds, (t1, t2, t3))
                    score = cohen_kappa_score(y, preds_int, weights="quadratic")
                    if score > best_score:
                        best_score = score
                        best = (float(t1), float(t2), float(t3))
        self.coef_ = best
        return self

    def predict(self, predictions: Sequence[float]) -> np.ndarray:
        preds = np.asarray(predictions)
        return self._apply_thresholds(preds, self.coef_)

    @staticmethod
    def _apply_thresholds(preds: np.ndarray, coef: Sequence[float]) -> np.ndarray:
        t1, t2, t3 = coef
        return np.select(
            [preds < t1, preds < t2, preds < t3],
            [0, 1, 2],
            default=3,
        ).astype(int)


class ModelTrainer:
    """Cross-validated gradient boosted decision trees."""

    def __init__(self, n_splits: int = 5, random_state: int = 42) -> None:
        self.n_splits = n_splits
        self.random_state = random_state

    def train(self, X: pd.DataFrame, y: pd.Series) -> ModelArtifacts:
        feature_columns = X.columns.tolist()
        X_values = X.to_numpy(dtype=float)
        y_values = y.to_numpy(dtype=int)

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        oof_preds = np.zeros(len(X_values), dtype=float)
        models: List[object] = []

        for fold, (train_idx, valid_idx) in enumerate(skf.split(X_values, y_values), start=1):
            X_train, X_valid = X_values[train_idx], X_values[valid_idx]
            y_train, y_valid = y_values[train_idx], y_values[valid_idx]

            model = self._fit_single_model(X_train, y_train, X_valid, y_valid)
            models.append(model)
            oof_preds[valid_idx] = self._predict_raw(model, X_valid)

        rounder = OptimizedRounder().fit(oof_preds, y_values)
        blended_oof = rounder.predict(oof_preds)
        cv_kappa = cohen_kappa_score(y_values, blended_oof, weights="quadratic")

        return ModelArtifacts(
            models=models,
            feature_columns=feature_columns,
            thresholds=rounder.coef_,
            cv_kappa=float(cv_kappa),
        )

    # ------------------------------------------------------------------
    def predict(self, artifacts: ModelArtifacts, X: pd.DataFrame) -> np.ndarray:
        X_values = X[artifacts.feature_columns].to_numpy(dtype=float)
        raw_preds = np.mean([self._predict_raw(model, X_values) for model in artifacts.models], axis=0)
        rounder = OptimizedRounder()
        rounder.coef_ = artifacts.thresholds
        return rounder.predict(raw_preds)

    # ------------------------------------------------------------------
    def _fit_single_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_valid: np.ndarray,
        y_valid: np.ndarray,
    ) -> object:
        if lgb is None:
            model = HistGradientBoostingClassifier(
                max_depth=8,
                learning_rate=0.05,
                max_iter=500,
                random_state=self.random_state,
            )
            model.fit(X_train, y_train)
            return model

        train_dataset = lgb.Dataset(X_train, label=y_train)
        valid_dataset = lgb.Dataset(X_valid, label=y_valid)
        params = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.03,
            "num_leaves": 64,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "seed": self.random_state,
        }
        model = lgb.train(
            params,
            train_dataset,
            valid_sets=[valid_dataset],
            num_boost_round=2000,
            early_stopping_rounds=100,
            verbose_eval=False,
        )
        return model

    @staticmethod
    def _predict_raw(model: object, X: np.ndarray) -> np.ndarray:
        if hasattr(model, "predict"):
            preds = model.predict(X)
            if preds.ndim > 1:
                preds = preds[:, 0]
            return preds
        raise AttributeError("Model does not expose a predict method")
