from __future__ import annotations

import argparse
from pathlib import Path

from dsbowl.data import load_raw
from dsbowl.download import download_competition_data
from dsbowl.pipeline import generate_submission, train_model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="2019 Data Science Bowl CLI")
    subparsers = parser.add_subparsers(dest="command")

    parser_download = subparsers.add_parser("download-data", help="Fetch competition data via Kaggle API")
    parser_download.add_argument("--dest", type=Path, default=Path("data/raw"))
    parser_download.add_argument("--force", action="store_true")

    parser_train = subparsers.add_parser("train", help="Train the LightGBM model and optionally create a submission")
    parser_train.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser_train.add_argument("--model-path", type=Path, default=Path("models/dsbowl_model.joblib"))
    parser_train.add_argument("--submission", type=Path, help="Optional path to write kaggle submission CSV")

    args = parser.parse_args(argv)

    if args.command == "download-data":
        download_competition_data(dest=args.dest, force=args.force)
        return

    if args.command == "train":
        result = train_model(data_dir=args.data_dir, model_path=args.model_path)
        print(result.cv_report)
        if args.submission:
            raw = load_raw(args.data_dir)
            submission = generate_submission(result, raw, output_path=args.submission)
            print(f"Submission saved to {args.submission} ({len(submission)} rows)")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
