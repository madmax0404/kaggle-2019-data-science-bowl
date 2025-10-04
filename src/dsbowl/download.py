from __future__ import annotations

import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

from .data import DATASET_FILES, ensure_data_dir

COMPETITION = "data-science-bowl-2019"


def download_competition_data(dest: Path | str = "data/raw", force: bool = False) -> Path:
    destination = ensure_data_dir(dest)
    api = KaggleApi()
    api.authenticate()

    for filename in DATASET_FILES.values():
        api.competition_download_file(
            COMPETITION,
            file_name=filename,
            path=destination,
            force=force,
            quiet=False,
        )

    for archive in destination.glob("*.zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(destination)
        archive.unlink()

    return destination
