# 2019 Data Science Bowl – Learning Analytics Pipeline

https://www.kaggle.com/competitions/data-science-bowl-2019/overview

I turned a stack of competition notebooks into a portfolio-ready project that finished in the **bronze medal tier (top 8.7%)** on Kaggle. The repository now showcases how I audit community code, extract the strongest ideas, and deliver a reproducible modeling workflow that recruiters can browse in minutes and clone in an afternoon.

## What I Built
- Consolidated insights from CatBoost, XGBoost, LightGBM, and pseudo-labeling notebooks into a single Python package (`dsbowl`).
- Engineered assessment-level features: session histories, event-code frequencies, world/title usage, and win-code based outcome signals.
- Automated the training loop with stratified 5-fold LightGBM (HistGradientBoosting fallback) plus grid-based threshold tuning for Quadratic Weighted Kappa.
- Added a Kaggle API downloader, CLI entry point (`dsbowl`), and lightweight tests so the workflow runs end-to-end outside Kaggle notebooks.

<p align="center">
  <img src="images/blending.png" alt="blending" width="70%">
</p>
<p align="center">
  <em>Distribution alignment after LightGBM blend vs. balanced target</em>
</p>
<p align="center">
  <img src="images/feature_importance.png" alt="feature importance" width="85%">
</p>
<p align="center">
  <em>Feature importance snapshot from the final cross-validated model</em>
</p>

## Pipeline Overview
1. **Download** – `dsbowl download-data` authenticates with Kaggle and stores CSVs under `data/raw/`.
2. **Feature build** – `FeatureBuilder` aggregates raw event logs into assessment examples that match Kaggle's evaluation protocol.
3. **Model & evaluate** – `dsbowl train` runs cross-validated training, reports the out-of-fold QWK score, and persists model artifacts (`models/dsbowl_model.joblib`).
4. **Submit** – Opt into `--submission outputs/submission.csv` to emit a ready-to-upload file and compare with the public leaderboard.

## Tech Stack
- **Python 3.10+** for the runtime and packaging baseline.
- **pandas / numpy** to reshape long-form gameplay logs into feature matrices.
- **scikit-learn & LightGBM** for gradient-boosted modeling with Histogram-based fallback.
- **joblib** to persist cross-validated model artifacts and thresholds.
- **Kaggle API** for authenticated competition downloads via a CLI script.
- **pytest / black / ruff** to safeguard behavior and enforce formatting.

## Project Structure

```text
├── src/dsbowl/       # Package: data loaders, feature engineering, modeling, Kaggle download helper
├── scripts/          # Automation scripts (e.g. download_data.py)
├── notebooks/archive # Original Kaggle notebooks for reference
├── notebooks/README.md
├── tests/            # Synthetic regression/unit tests
├── data/             # Created locally (gitignored)
└── main.py           # CLI entry (`python -m dsbowl` or `dsbowl`)
```

## Getting Started
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
# set Kaggle credentials first (env vars or ~/.kaggle/kaggle.json)
dsbowl download-data --dest data/raw
dsbowl train --data-dir data/raw --submission outputs/submission.csv
```

The CLI prints the cross-validated QWK and, when requested, the submission path. Run `pytest` for synthetic regression tests and `black . && ruff .` to apply the documented formatting standards.

## Notebook Provenance
Each archived notebook carries a distinct idea:
- `new-features-…` explores richer gameplay statistics without leakage from installation IDs.
- `id-…` variants compare ID-aware versus ID-agnostic features and tune rank-based thresholds.
- `blending-…` and `pseudo-…` notebooks trial ensemble weightings, distribution predictions, and pseudo-label accuracy smoothing.

I distilled those experiments into the production modules so readers see the final approach without wading through 1,000+ cell notebooks, yet the research trail remains available for deep dives.

## Portfolio Extras
- `AGENTS.md` – contributor guide covering structure, commands, and review etiquette.
- `scripts/download_data.py` – minimal sample of authenticated Kaggle automation.
- `tests/test_features.py` – ensures the feature builder emits the expected assessment statistics on synthetic data.

## Acknowledgements
- Thanks to **Booz Allen Hamilton** for organizing the competition and releasing the learning analytics dataset.
- Gratitude to my teammate whose experimentation helped shape the blended feature set and validation flow.
- Appreciation for the open-source community behind pandas, numpy, scikit-learn, LightGBM, and the Kaggle API—this project stands on their shoulders.

## License
Code © 2025 Jongyun Han (Max). Released under the MIT License. See the LICENSE file for details.