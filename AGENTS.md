# Repository Guidelines

## Project Structure & Module Organization
`src/dsbowl/` hosts the production code: data loaders, feature builder, model trainer, and Kaggle download helper. `main.py` (exposed as the `dsbowl` CLI) orchestrates downloads and training. Keep exploratory work inside `notebooks/`—the legacy Kaggle notebooks stay for reference, while new research notebooks should import from `dsbowl` instead of duplicating logic. Local data lands in `data/raw/` (gitignored), models in `models/`, and submissions in `outputs/`.

## Build, Test, and Development Commands
Create an isolated environment (Python 3.10+): `python -m venv .venv && source .venv/bin/activate`. Install the package in editable mode with `pip install -e .`. Retrieve the dataset via the Kaggle API: `dsbowl download-data --dest data/raw`. Train and optionally emit a submission: `dsbowl train --data-dir data/raw --submission outputs/submission.csv`. Run unit tests with `pytest`; add `-k` filters to scope while iterating.

## Coding Style & Naming Conventions
Use 4-space indentation, explicit imports, and type hints on public functions when they clarify dataframe schemas or model artifacts. Format with `black .` and lint with `ruff .` (settings live in `pyproject.toml`). Keep variables in `snake_case`, classes in `PascalCase`, and CLI commands verb-driven (`download-data`, `train`). Persist intermediate artifacts under gitignored directories (`data/`, `models/`, `outputs/`).

## Testing Guidelines
Tests mirror the package layout under `tests/`. Favor synthetic fixtures that exercise edge cases without external data. Name tests `test_<behavior>` and keep assertions focused on model-ready outputs (e.g., feature columns, thresholding). When adding new modules, ship at least one regression or shape test to guard the public API.

## Commit & Pull Request Guidelines
Write imperative commit subjects ≤72 characters (e.g., `Add feature builder snapshot metrics`). Include context in the body if data prerequisites or reproducibility steps change. Pull requests should summarize modeling intent, link to any Kaggle discussion or issue tracker, and post validation results (CV score, LB score, plots). Flag external downloads so reviewers can reproduce end-to-end.
