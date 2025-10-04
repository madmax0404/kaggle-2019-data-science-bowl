from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import pandas as pd

from . import DEFAULT_DATA_DIR

DATASET_FILES: Dict[str, str] = {
    "train": "train.csv",
    "test": "test.csv",
    "train_labels": "train_labels.csv",
    "specs": "specs.csv",
    "sample_submission": "sample_submission.csv",
}


@dataclass(slots=True)
class RawData:
    """Container for the competition's canonical CSV files."""

    train: pd.DataFrame
    test: pd.DataFrame
    train_labels: pd.DataFrame
    specs: pd.DataFrame
    sample_submission: pd.DataFrame

    def as_dict(self) -> Dict[str, pd.DataFrame]:
        """Return data as a plain dictionary keyed by file stem."""

        return {
            "train": self.train,
            "test": self.test,
            "train_labels": self.train_labels,
            "specs": self.specs,
            "sample_submission": self.sample_submission,
        }


DATETIME_COLS = {
    "train": "timestamp",
    "test": "timestamp",
}


def get_data_paths(root: Path | str = DEFAULT_DATA_DIR) -> Dict[str, Path]:
    """Return absolute paths to each expected CSV under ``root``."""

    root_path = Path(root).expanduser().resolve()
    return {name: root_path / filename for name, filename in DATASET_FILES.items()}


def load_raw(root: Path | str = DEFAULT_DATA_DIR) -> RawData:
    """Load all official competition CSVs into a :class:`RawData` container.

    Raises ``FileNotFoundError`` if any required file is missing.
    """

    paths = get_data_paths(root)
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        missing_list = ", ".join(f"{name} ({paths[name]})" for name in missing)
        raise FileNotFoundError(
            "Missing competition files: " + missing_list + ". "
            "Run `python -m dsbowl.download` or the Kaggle download script first."
        )

    dfs: Dict[str, pd.DataFrame] = {}
    for name, path in paths.items():
        kwargs = {"low_memory": False}
        if name in DATETIME_COLS:
            kwargs["parse_dates"] = [DATETIME_COLS[name]]
            kwargs["infer_datetime_format"] = True
        dfs[name] = pd.read_csv(path, **kwargs)
    return RawData(**dfs)


def ensure_data_dir(root: Path | str = DEFAULT_DATA_DIR) -> Path:
    """Create the data directory (if needed) and return it."""

    root_path = Path(root).expanduser()
    root_path.mkdir(parents=True, exist_ok=True)
    return root_path
