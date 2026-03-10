# PVG_2_VALIDATION

## Summary
Phase 2A (`hybrid_tokens`) is implemented and validated on the full Kaggle corpus.

- `--repr` is wired end-to-end in `scripts/run_mvp.py`
- `text_only` remains the Phase 1 baseline
- `hybrid_tokens` injects metadata tokens into TF-IDF input text
- evaluation protocol is unchanged (time-based holdout + exclusion + leakage checks)

## Implementation Delivered

### `--repr` flag (end-to-end)
Added to:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/scripts/run_mvp.py`

Supported values:

- `--repr text_only` (default)
- `--repr hybrid_tokens`

Recorded in outputs:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/evaluation.json`
  - fields: `repr`, `repr_mode`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation_pvg2/vectorization_summary_*.json`
  - fields: `repr`, `repr_mode`

### Hybrid token representation (`hybrid_tokens`)

Implemented in:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/preprocess.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/embed.py`

Vectorizer input = `description` plus appended metadata tokens (whitespace-delimited):

- `VARIETY=<normalized_variety>`
- `COUNTRY=<normalized_country>`
- `REGION=<normalized_region>`

Region source:

- `province` preferred, fallback `region_1`

Normalization:

- lowercase
- non-alphanumeric -> `_`
- collapse repeated underscores

`YEAR_BUCKET` status:

- omitted in Phase 2A
- reason: no reliable vintage column in Kaggle schema (vintage may appear in title text, but not as a clean field)

## Controlled Comparison (same TF-IDF params as Phase 1)

TF-IDF parameters remain unchanged for PVG-2:

- `min_df=5`
- `max_features=25000`
- `ngram_range=(1,2)`
- `stop_words='english'`

This keeps PVG-2 a representation-only change.

## Full-Corpus Run Checks

Validated on `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/data/wine_reviews.csv` (`129,971` rows).

`scripts/run_mvp.py` runs completed successfully for both modes:

- `--repr text_only` -> `HitRate@3 = 0.0833`
- `--repr hybrid_tokens` -> `HitRate@3 = 0.1667`

Same seed (`42`), same protocol.

## PVG-2 Artifacts (required)

Artifacts generated under:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation_pvg2/`

Key files:

- `neighbor_shift_tests.json`
- `neighbor_shift_tests.csv`
- `leakage_checks_pvg2.json`
- `performance_profile_pvg2.json`
- `vectorization_summary_text_only.json`
- `vectorization_summary_hybrid_tokens.json`
- `vectorization_summary_hybrid_tokens_no_region.json`
- `per_customer_eval_pvg2.csv`

## PVG-2 Acceptance Results (Pass/Fail)

### 1) `--repr=text_only` reproduces Phase 1 behavior (within noise)

PASS

- Full-corpus `text_only` run succeeds with expected Phase 1-style metrics (`HitRate@3 = 0.0833`, `Random@3 = 0.0`)
- PVG-2 artifact also records text-only eval on the same simulated purchases:
  - `text_only_eval_same_purchases.hit_rate_at_k = 0.0833`

Source:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation_pvg2/performance_profile_pvg2.json`

### 2) `--repr=hybrid_tokens` runs end-to-end on full corpus

PASS

- Full Kaggle corpus run completed
- Recommendations and evaluation outputs produced

### 3) Leakage checks remain zero

PASS

From `leakage_checks_pvg2.json`:

- `recommendation_leak_rows = 0`
- `holdout_in_train_rows = 0`
- `all_recommendations_exclude_train_purchases = true`
- `all_holdouts_unseen_in_train = true`

### 4) Neighbor-shift tests show measurable metadata impact

PASS

From `neighbor_shift_tests.csv`:

- `region_effect`: `overlap@10 = 0.0` (not ~1.0)
  - region coherence `0.0 -> 1.0`
- `variety_effect`: `overlap@10 = 0.0`
  - variety coherence `0.0 -> 1.0`
- `token_ablation_region` (`hybrid_tokens` vs `hybrid_tokens_no_region`): `overlap@10 = 0.6`
  - region coherence `1.0 -> 0.6`

This confirms metadata tokens materially change nearest-neighbor retrieval and that region-token ablation weakens region pull as intended.

## Runtime / Performance (PVG-2)

From `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation_pvg2/performance_profile_pvg2.json`:

- `vectorize_text_only_sec = 5.758`
- `vectorize_hybrid_tokens_sec = 7.051`
- `vectorize_hybrid_tokens_no_region_sec = 6.586`
- `recommendation_time_sec = 1.709`
- `evaluation_time_sec = 4.484`
- `total_runtime_sec = 27.503`

Note:

- PVG-2 runtime includes three vectorizations (text, hybrid, ablation) for validation, not just one production run.

## Files Updated (Phase 2A)

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/preprocess.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/embed.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/scripts/run_mvp.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/scripts/validate_pvg2.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/tests/test_hybrid_tokens.py`

## Recommendation

Phase 2A passes PVG-2. Keep `hybrid_tokens` as an approved representation mode while preserving `text_only` as the benchmark baseline.

