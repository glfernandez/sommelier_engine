# PVG_3_1_VALIDATION

## Summary
PVG-3.1 is implemented and passes.

It adds a deterministic taste-profile extraction layer for:

- PVG-3 unseen query wines
- Kaggle catalog recommendations

This enables:

- profile-to-profile similarity (`rec_i_profile_sim`)
- shared top dimensions (merchant-friendly explanations)
- shared matched descriptors (merchant-friendly explanations)

## What Was Implemented

### Frozen taxonomy (v1)
Source of truth:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/taste_taxonomy_v1.py`

Dimensions (v1):

- `dark_fruit`
- `red_fruit`
- `citrus`
- `orchard_fruit`
- `tropical`
- `floral`
- `herbal`
- `spice`
- `oak`
- `vanilla`
- `earthy`
- `leather_tobacco`
- `chocolate`
- `coffee`
- `minerality`
- `acidity`
- `tannin`
- `sweetness`
- `body_light`
- `body_full`

Each dimension has deterministic `keywords` / `phrases` and a normalization constant `k`.

### Deterministic extractor
Implemented in:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/taste_profile.py`

Main functions:

- `extract_taste_profile(text) -> {dimension: score}`
- `extract_taste_profile_with_evidence(text) -> scores + matched_terms + top_descriptors`
- `taste_profile_similarity(p1, p2) -> cosine similarity`
- `compare_taste_profiles(...) -> similarity + shared dims + shared keywords`

### PVG-3 integration
Updated:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/scripts/validate_pvg3_unseen_wines.py`

Outputs now include taste profiles and explanations in:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation_pvg3/unseen_wine_grounding.csv`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation_pvg3/unseen_wine_examples.json`

## Extraction Logic (Deterministic)

Input:

- raw wine description (not token-injected vectorizer text)

Scoring:

1. Lowercase + basic punctuation normalization
2. Keyword / phrase match counting per dimension
3. `raw_d = number_of_matches`
4. `score_d = min(1.0, raw_d / k_d)`

Heuristic boosts (minimal v1):

- `full-bodied` -> `body_full`
- `light-bodied` -> `body_light`
- `firm tannins` / `high tannin` -> `tannin`
- `crisp acidity` -> `acidity`
- `off-dry` / `sweet` -> `sweetness`

All scores are bounded in `[0,1]`.

## Similarity Metric

Taste profile similarity is cosine similarity on dense vectors in fixed taxonomy order.

For profiles `p1`, `p2`:

- `sim = (p1 · p2) / (||p1|| ||p2||)`

Additional explainability outputs:

- `shared_top_dimensions` = intersection of top-3 non-zero dimensions
- `shared_keywords` = overlap of matched descriptor terms

## Validation Artifacts (PVG-3.1)

Directory:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation_pvg3/`

Key files:

- `unseen_wine_grounding.csv`
- `unseen_wine_examples.json`
- `token_dominance_check.json`
- `pvg3_runtime.json`

## Example Extraction + Comparison (from generated artifacts)

Example query:

- `Robert Mondavi Cabernet Sauvignon 2021`

Sample extracted query top dimensions:

- `dark_fruit`
- `sweetness`
- `earthy`

Sample query matched descriptors include:

- `blackberries`, `plums`, `spice`, `earthy`, `minerality`, `tannins`

Sample top recommendation:

- `Ded.Reckoning 2013 Plunder Cabernet Sauvignon (Columbia Valley (WA))`
- retrieval score: `0.243372`
- taste profile similarity: `0.6455`
- shared top dimensions: `dark_fruit`
- shared keywords: `blackberries`, `plums`

This is visible in:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation_pvg3/unseen_wine_grounding.csv`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation_pvg3/unseen_wine_examples.json`

## Token Dominance Sanity (PVG-3.1)

Artifact:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation_pvg3/token_dominance_check.json`

Observed on sampled queries:

- Description terms still dominate top weighted query features
- Metadata tokens appear but do not fully swamp the representation

This supports merchant-friendly explainability while preserving taste-note influence.

## Tests

Added:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/tests/test_taste_profile.py`

Validated:

1. `blackberry/oak/vanilla` activates expected dims
2. `mushroom/earth` activates `earthy`
3. Similar texts > dissimilar texts (profile cosine)
4. Scores bounded `[0,1]`

Full test suite result:

- `python3 -m unittest discover -s tests -p 'test_*.py'` ✅ (`12` tests)

## Acceptance Criteria (PVG-3.1)

1. PVG-3 script runs end-to-end and writes updated artifacts: `PASS`
2. Every query and recommended wine has taste profile JSON in JSON artifact / CSV fields: `PASS`
3. `rec_i_profile_sim` values computed and non-trivial (not all zero/identical): `PASS`
4. Tests pass: `PASS`

## Limitations (Expected for v1)

- Keyword-based, not semantic (cannot fully unify paraphrases like “dark fruit” vs rare stylistic wording unless keyword coverage includes them)
- No negation handling in v1 (e.g., “not sweet” still matches `sweet`)
- No intensity weighting beyond simple clipped counts
- `YEAR_BUCKET` still not available because no reliable vintage field exists in structured Kaggle columns

## Recommended Next Step

Run PVG-3 side-by-side:

- `--repr=text_only`
- `--repr=hybrid_tokens`

Then compare:

- human rating ease
- profile similarity distributions
- shared descriptor usefulness for merchant-facing explanations

