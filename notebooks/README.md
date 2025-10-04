# Notebooks Archive

The notebooks in this directory are the original Kaggle downloads used as inspiration for the production pipeline. They keep the exploratory history intact, but they are **not** required to reproduce the current results.

Key guidance:
- Treat them as reference material only; all maintained code lives in `src/dsbowl`.
- Each title highlights the technique explored (ensembling, feature engineering tweaks, pseudo-labelling). Compare the corresponding module implementations for the cleaned-up version.
- When creating new research notebooks, prefer the pattern `YYYYMMDD-topic.ipynb` and interact with the package APIs (`from dsbowl.features import FeatureBuilder`, etc.) instead of copy/pasting logic.
