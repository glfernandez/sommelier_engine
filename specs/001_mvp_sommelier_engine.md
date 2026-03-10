# Spec 001: Sommelier Engine MVP

## Objective
Create a lightweight recommendation engine that:
- Converts wine metadata and descriptions into taste vectors
- Builds customer preference vectors from purchase history
- Produces top-3 personalized recommendations
- Evaluates against a random baseline using holdout purchases

## Inputs
- `data/wine_reviews.csv` (required primary dataset, Kaggle-style wine reviews)
- `data/sample_wine_reviews.csv` (fallback demo dataset only when primary is unavailable)
- `data/purchases.csv` (generated for MVP)

## Outputs
- `outputs/wine_vectors.json`
- `outputs/recommendations.csv`
- `outputs/evaluation.json`

## Scope (MVP)
- Text preprocessing (lowercase, token cleanup, stopword removal)
- TF-IDF vectorization (cosine similarity)
- Simulated customers and purchase histories
- Weighted customer profile vector (purchase count)
- Top-N recommendation excluding already purchased wines
- Hit-rate@3 evaluation with last-purchase holdout

## Dataset Requirement (Explicit)
- The MVP must use a real wine-notes dataset for wine descriptions + metadata whenever available.
- `data/wine_reviews.csv` is the default input path and should be populated from a downloadable source (e.g., Wine Enthusiast-style review CSV).
- `data/sample_wine_reviews.csv` is only a local fallback to keep the pipeline runnable.
- Real customer purchase logs are not required in MVP; synthetic purchases are acceptable.

## Repro Steps
1. Place a real reviews CSV at `data/wine_reviews.csv` (or run `scripts/get_dataset.py` to validate/copy a local file).
2. Run `python3 scripts/run_mvp.py`.
3. Check outputs in `outputs/` and evaluation metrics in `outputs/evaluation.json`.

## Out of Scope
- UI / frontend
- Real-time inference
- Deep learning ranking models
- External scraping

## Acceptance Criteria
1. Pipeline runs via one command.
2. Primary run mode prefers `data/wine_reviews.csv`; if missing, pipeline prints a clear fallback warning and uses sample data.
3. At least one recommendation row per customer is produced.
4. Evaluation file includes `hit_rate_at_k`, random baseline, and a cold-start slice metric.
5. Code remains dependency-light and readable.

## Notes
- If `data/wine_reviews.csv` exists, prefer it over sample data and record the chosen path in outputs.
- Ranking quality matters more than exact flavor labeling.
