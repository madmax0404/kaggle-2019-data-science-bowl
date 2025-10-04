from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from .data import DEFAULT_DATA_DIR, RawData, load_raw
from .features import FeatureBuilder
from .model import ModelArtifacts, ModelTrainer


@dataclass(slots=True)
class TrainingResult:
    artifacts: ModelArtifacts
    builder: FeatureBuilder
    train_features: pd.DataFrame
    train_target: pd.Series
    cv_report: str


def prepare_datasets(data_dir: str | Path = DEFAULT_DATA_DIR) -> tuple[RawData, FeatureBuilder, pd.DataFrame, pd.Series]:
    raw = load_raw(data_dir)
    builder = FeatureBuilder().fit(raw)
    X_train_full, y = builder.build_training_set(raw)
    numeric_cols = [c for c in X_train_full.columns if c not in {"installation_id", "game_session"}]
    X_train = X_train_full[numeric_cols]
    return raw, builder, X_train, y


def train_model(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model_path: Optional[str | Path] = "models/dsbowl_model.joblib",
) -> TrainingResult:
    raw, builder, X_train, y = prepare_datasets(data_dir)
    trainer = ModelTrainer()
    artifacts = trainer.train(X_train, y)

    if model_path:
        artifacts.save(model_path)

    cv_details = f"Quadratic Weighted Kappa (OOF): {artifacts.cv_kappa:.4f}"
    return TrainingResult(
        artifacts=artifacts,
        builder=builder,
        train_features=X_train,
        train_target=y,
        cv_report=cv_details,
    )


def generate_submission(
    result: TrainingResult,
    raw: RawData,
    output_path: str | Path = "outputs/submission.csv",
) -> pd.DataFrame:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    X_test_full = result.builder.build_inference_set(raw)
    numeric_cols = [c for c in X_test_full.columns if c not in {"installation_id", "game_session"}]
    X_test = X_test_full[numeric_cols]

    trainer = ModelTrainer()
    predictions = trainer.predict(result.artifacts, X_test)
    submission = raw.sample_submission.copy()
    submission["accuracy_group"] = predictions
    submission.to_csv(output_path, index=False)
    return submission
