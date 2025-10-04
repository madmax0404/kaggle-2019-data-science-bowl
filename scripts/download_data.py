#!/usr/bin/env python3
"""Download the 2019 Data Science Bowl data into ``data/raw`` using Kaggle's API."""

from __future__ import annotations

import argparse
from pathlib import Path

from dsbowl.download import COMPETITION, download_competition_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/raw"),
        help="Directory where the CSV files will be stored",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist",
    )
    args = parser.parse_args()

    destination = download_competition_data(dest=args.dest, force=args.force)
    print(f"Competition '{COMPETITION}' files stored in {destination}")


if __name__ == "__main__":
    main()
