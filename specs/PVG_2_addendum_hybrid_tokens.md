# PVG-2 Addendum: Metadata-Aware Hybrid Tokens (Phase 2A)

## Purpose
Add a metadata-aware representation mode that preserves the Phase 1 evaluation protocol while increasing retrieval intelligence via controlled metadata token injection.

## New Feature

### Representation Flag
`scripts/run_mvp.py` must support:

- `--repr text_only` (default; Phase 1 baseline)
- `--repr hybrid_tokens` (Phase 2A)

The selected representation must be recorded in:

- `outputs/evaluation.json`
- PVG-2 vectorization summary artifacts in `outputs/validation_pvg2/`

## `hybrid_tokens` Definition (Exact)

### Base text
- `description` (preprocessed text used in Phase 1)

### Appended metadata tokens (whitespace-delimited)
Required:

- `VARIETY=<normalized_variety>`
- `COUNTRY=<normalized_country>`
- `REGION=<normalized_region>`

Region source:

- Prefer `province`
- Fallback to `region_1`

### Normalization Rules
- lowercase
- replace spaces/punctuation/non-alphanumeric with `_`
- collapse repeated `_`
- trim leading/trailing `_`
- if missing, use stable placeholder (e.g., `unknown`)

### `YEAR_BUCKET` (explicit requirement)
- Include only if a reliable vintage field exists in the dataset schema.
- If no reliable vintage field exists, omit `YEAR_BUCKET` and document omission.
- For Kaggle Wine Enthusiast CSV used in MVP, `YEAR_BUCKET` is omitted in Phase 2A.

## Controlled Comparison Constraint
To isolate metadata impact, keep TF-IDF hyperparameters unchanged from Phase 1:

- `min_df=5`
- `max_features=25000`
- `ngram_range=(1,2)`
- `stop_words='english'`

## Evaluation Protocol (Must Not Change)
No changes allowed to:

- time-based holdout (last purchase per customer)
- training profile construction (exclude holdout)
- candidate exclusion (exclude already purchased training items)
- hit-rate@3 vs random@3 reporting
- leakage checks

## Required PVG-2 Artifacts
Output directory:

- `outputs/validation_pvg2/`

Required files:

- `neighbor_shift_tests.json`
- `neighbor_shift_tests.csv`
- `leakage_checks_pvg2.json`
- `performance_profile_pvg2.json`

Recommended supporting files:

- `vectorization_summary_text_only.json`
- `vectorization_summary_hybrid_tokens.json`
- `vectorization_summary_hybrid_tokens_no_region.json`
- `per_customer_eval_pvg2.csv`

## Metadata Impact Tests (Required)
Run deterministic neighbor comparisons with top-10 nearest neighbors under:

- `text_only`
- `hybrid_tokens`
- ablation variant (`hybrid_tokens` without `REGION` token, or without `VARIETY`)

For each test, compute:

- `overlap@10 = |N_a ∩ N_b| / 10`

### Test A: Region Effect
- Query selected from a variety that appears across multiple regions.
- Show that `hybrid_tokens` increases region coherence among top-10 neighbors.

### Test B: Variety Effect
- Query selected from a region containing multiple varieties.
- Show that `hybrid_tokens` increases variety coherence among top-10 neighbors.

### Test C: Token Ablation Sanity
- Compare `hybrid_tokens` vs region-token ablation (or variety-token ablation).
- Show neighbor list shifts and reduced coherence for the ablated attribute.

## PVG-2 Acceptance Criteria (Pass/Fail)
PVG-2 passes only if:

1. `--repr=text_only` remains runnable and reproduces Phase 1 behavior within noise.
2. `--repr=hybrid_tokens` runs end-to-end on full corpus.
3. `leakage_checks_pvg2.json` reports zero leaks:
   - `recommendation_leak_rows = 0`
   - `holdout_in_train_rows = 0`
4. Neighbor-shift tests show measurable retrieval change:
   - `overlap@10` is not approximately `1.0`
   - qualitative neighbors reflect intended region/variety pull

