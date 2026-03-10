# Sommelier Engine

`sommelier_engine` is a backend recommendation and taste-profiling system for wine merchants. It uses a real corpus of roughly 130,000 wine reviews and tasting notes as a reference library, then builds customer taste profiles from purchase history and explains why specific wines are recommended. The goal is not perfect bottle identification; the goal is useful taste ranking, customer profiling, and merchant-facing explainability.

## What the system does

The current stack combines three layers:

1. `Catalog intelligence`
   It uses the Kaggle / Wine Enthusiast review dataset as a taste reference corpus. Wine descriptions plus metadata are vectorized with TF-IDF, and the system also extracts deterministic taste dimensions such as `dark_fruit`, `citrus`, `oak`, `earthy`, `tannin`, and `acidity`.

2. `Customer profiling`
   It aggregates a customer's purchase history into a taste profile. For short histories, this can be a simple blended preference profile. For longer histories, the system first estimates category distribution (`red`, `white`, `sparkling/champagne`, `rose`, `fortified`, `dessert/sweet`) and then builds taste profiles within the active category so red and white preferences are not averaged into noise.

3. `Recommendation and explainability`
   It retrieves wines by similarity against the 130k reference corpus, compares taste-profile similarity, and produces merchant-facing explanations such as shared dimensions, descriptor overlap, and adjacent exploration options.

## Why the 130k dataset matters

The 130k review corpus is not treated as the merchant's live inventory. It is used as a reference taste library. That means the system can still help when merchant inventory is sparse:

- If the merchant has full tasting notes, the engine uses them directly.
- If the merchant only has label name, grape, vintage, region, or country, the engine can try to enrich that wine by matching it to similar known wines in the reference corpus.
- If the match is weak, a local LLM fallback can infer minimum structured fields conservatively so the pipeline can continue.

This is the intended direction for real merchant use: sparse inventory in, enriched taste reference out.

## Current capabilities

- Kaggle-first wine corpus validation
- TF-IDF retrieval over the full review dataset
- Deterministic taste taxonomy and taste-profile extraction
- Category-aware customer profiling
- Explainable recommendation scoring
- Validation gates for leakage, neighbor shift, and unseen-wine grounding
- Streamlit demo dashboard for merchant-facing exploration
- Name-only / low-information enrichment path:
  local catalog title match first, optional Ollama fallback second

## Current limitations

- The recommender is retrieval-based, not a fine-tuned ranking model
- Taste extraction is still mostly deterministic taxonomy logic, so wording coverage can be incomplete
- Merchant inventory mapping from sparse metadata is only partially implemented
- LLM enrichment is fallback-only and should be treated as conservative assistance, not truth

## Repository structure

```text
app/
  merchant_intelligence_dashboard.py
data/
  sample_wine_reviews.csv
  pvg3_unseen_wines.csv
scripts/
  get_dataset.py
  run_mvp.py
  validate_pvg2.py
  validate_pvg3_unseen_wines.py
  classify_unknown_categories_ollama.py
src/
  preprocess.py
  embed.py
  customer_profile.py
  recommend.py
  evaluate.py
  taste_profile.py
  taste_taxonomy_v1.py
  wine_category.py
tests/
  test_mvp.py
  test_dataset_kaggle.py
  test_taste_profile.py
  test_wine_category.py
specs/
  001_mvp_sommelier_engine.md
```

## Setup

### 1. Dataset

The project expects a Kaggle-style wine review CSV at:

```text
data/wine_reviews.csv
```

Use:

```bash
python3 scripts/get_dataset.py --input /path/to/downloaded_wine_reviews.csv
```

Required columns:

- `description`
- `variety`
- `country`

Recommended columns:

- `points`
- `price`
- `province`
- `region_1`
- `title`

The full Kaggle dataset is not committed to this repo.

### 2. Run the MVP pipeline

```bash
python3 scripts/run_mvp.py
```

This:

- loads the wine corpus
- builds vector representations
- simulates customer purchases
- generates recommendations
- evaluates hit-rate against a random baseline

### 3. Run the dashboard

```bash
streamlit run app/merchant_intelligence_dashboard.py
```

The dashboard demonstrates:

- customer taste profiling
- category-first recommendation logic
- recommendation explanations
- manual name-only wine input
- local enrichment with optional Ollama fallback

### 4. Run tests

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

## How sparse input works

If the system only receives something like:

- `Chateau Latour`
- `Amarone`
- `Sauvignon Blanc`

it should not stop. The intended pipeline is:

1. classify the wine broadly by category and style
2. try exact or fuzzy match against the 130k reference corpus
3. inherit or derive likely taste priors from similar wines
4. build the customer taste profile from that enriched information

This is why the reference corpus is useful even when merchant inventory is incomplete.

## Local LLM fallback

The project supports a local Ollama fallback for low-information wines. The intended use is narrow:

- use deterministic rules first
- use local title / metadata match second
- use Ollama only when the wine is still under-specified

The fallback is designed to infer minimum structured fields, not to replace the core recommendation engine.

## Validation docs

- `HANDOFF_PIPELINE_VALIDATION.md`
- `PVG_2_VALIDATION.md`
- `PVG_3_1_VALIDATION.md`

These document the implemented formulas, validation gates, and explainability checks.
