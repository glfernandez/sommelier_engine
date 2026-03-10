# Sommelier Engine (MVP Scaffold)

Spec-driven workspace for a lightweight AI sommelier recommendation engine.

## Run

```bash
python3 scripts/get_dataset.py --input /path/to/downloaded_wine_reviews.csv
python3 scripts/run_mvp.py
```

## Dashboard

```bash
streamlit run app/merchant_intelligence_dashboard.py
```

## What It Does
- Loads real wine dataset from `data/wine_reviews.csv` when present (sample fallback otherwise)
- Builds TF-IDF wine vectors from description + metadata
- Simulates customer purchases
- Builds customer preference vectors
- Generates top-3 recommendations
- Evaluates hit-rate@3 vs random baseline

## Project Layout

```text
data/
  sample_wine_reviews.csv
  purchases.csv                 # generated
outputs/
  wine_vectors.json             # generated
  recommendations.csv           # generated
  evaluation.json               # generated
scripts/
  get_dataset.py
  run_mvp.py
src/
  preprocess.py
  embed.py
  simulate.py
  customer_profile.py
  recommend.py
  evaluate.py
specs/
  001_mvp_sommelier_engine.md
```

## Dataset Notes
- Primary dataset path: `data/wine_reviews.csv`
- Required columns: `description`, `variety`, `country` (recommended also `points`, `price`)
- `scripts/get_dataset.py` validates and copies a locally downloaded CSV into the expected path.
- If licensing blocks direct download automation, place the file manually and re-run the pipeline.
- The full Kaggle dataset and generated outputs are intentionally not committed to git.
