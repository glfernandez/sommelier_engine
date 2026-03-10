# HANDOFF_PIPELINE_VALIDATION

## Scope
This document validates the Phase 1 MVP pipeline implementation against the intended design:

- Kaggle wine notes dataset as primary corpus
- TF-IDF wine taste vectors
- Synthetic customer purchases
- Customer preference vectors
- Similarity ranking
- Time-based holdout evaluation with leakage checks

Validation artifacts referenced here are saved under:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/`

## 1) End-to-End Pipeline Diagram (mandatory)

### Block Diagram

```mermaid
flowchart LR
  A["data/wine_reviews.csv (Kaggle)"] --> B["src.preprocess.load_wine_dataset()"]
  B --> C["wine rows (stable wine_id + text + metadata)"]
  C --> D["src.embed.encode_wines_sklearn()"]
  D --> E["TF-IDF sparse matrix X (wines x vocab)"]
  C --> F["src.simulate.simulate_purchases()"]
  F --> G["data/purchases.csv"]
  G --> H["src.customer_profile.build_customer_matrix()"]
  E --> H
  H --> I["customer matrix U"]
  I --> J["src.recommend.batch_recommend_sparse()"]
  E --> J
  J --> K["outputs/recommendations.csv"]
  G --> L["src.evaluate.train_test_split_last_purchase()"]
  E --> M["src.evaluate.hit_rate_at_k_sparse()"]
  L --> M
  M --> N["outputs/evaluation.json"]
  L --> O["outputs/validation/per_customer_eval.csv"]
```

### `scripts/run_mvp.py` entrypoints used (`--embed=tfidf`)

Exact runtime path for the validated run:

1. `scripts/run_mvp.py::parse_args`
2. `scripts/run_mvp.py::resolve_wine_dataset`
3. `src.preprocess.load_wine_dataset`
4. `src.embed.encode_wines_sklearn`
5. `src.simulate.simulate_purchases`
6. `src.customer_profile.build_customer_matrix`
7. `src.recommend.batch_recommend_sparse`
8. `src.evaluate.hit_rate_at_k_sparse`
9. `src.preprocess.save_csv` / `scripts/run_mvp.py::save_json`

Relevant implementation files:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/scripts/run_mvp.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/preprocess.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/embed.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/simulate.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/customer_profile.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/recommend.py`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/evaluate.py`

## 2) Dataset Confirmation (Kaggle-first)

### Dataset used in the validated run

- Absolute path used:
  `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/data/wine_reviews.csv`
- Source file originally imported from:
  `/Users/gl_fernandez/Downloads/archive (6)/winemag-data-130k-v2.csv`

### Row counts by stage

From `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/dataset_validation_summary.json`:

- Raw rows: `129,971`
- Rows after dropping empty `description`: `129,971`
- Rows after any other filters: `129,971`
- Other filters applied: none

### Column validation results (required columns + null counts)

Validated by:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/src/validate_dataset.py`

Required logical columns resolved:

- `description` -> `description`
- `variety` -> `variety`
- `country` -> `country`
- `points` -> `points`

Null counts (raw CSV):

- `description`: `0`
- `variety`: `1`
- `country`: `63`
- `points`: `0`

Top-10 variety sanity check is included in:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/dataset_validation_summary.json`

## 3) Wine Representation: Exact Formula + Implementation

### Backend used

- `TF-IDF` via `sklearn.feature_extraction.text.TfidfVectorizer`
- Run backend: `--embed=tfidf`

### Text used for embedding

- Primary text field: `description`
- Metadata fields are preserved in rows (`variety`, `country`, `province`, `region_1`, `title`, `points`, `price`) but are **not injected into the TF-IDF vector** yet.

Reason:

- Phase 1 goal is a stable text baseline.
- Metadata injection is deferred to Phase 2 to avoid mixing modeling changes with pipeline validation.

### Preprocessing used before vectorization

In `src.preprocess.load_wine_dataset`:

- drops rows with empty/NaN-like `description`
- normalizes unicode (`NFKC`)
- trims and normalizes whitespace
- stores `text` from description (punctuation retained for sklearn tokenizer to handle)

### Stable `wine_id` rule (implemented)

If dataset has `id`, use it. Kaggle file does not.

Fallback base ID:

`wine_id_base = sha1(description || variety || country || province || title)[:16]`

Uniqueness fix (deterministic):

- if the same base ID appears again in file order, suffix with occurrence count:
  - first: `abcd1234...`
  - second: `abcd1234...-2`

This prevents duplicate recommendation IDs while remaining reproducible.

### TF-IDF definition (sklearn path)

For document `d` and term `t`:

- `tfidf(t, d) = tf(t, d) * idf(t)`
- sklearn smooth IDF (default): `idf(t) = log((1 + N) / (1 + df(t))) + 1`
- document vectors are L2-normalized (`norm="l2"`)

In practice, recommendation scoring uses the normalized sparse vectors, so dot product equals cosine similarity.

### Parameters used in validated full run

From `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/vectorization_summary.json`:

- `min_df = 5`
- `max_features = 25000`
- `ngram_range = (1, 2)`
- `stop_words = "english"`
- tokenizer: sklearn default word analyzer/token pattern
- matrix shape: `(129971, 25000)`
- nonzeros (`nnz`): `4,419,548`

### Sample wine vector (top 10 weighted terms)

Sample wine:

- `wine_id`: `c3f6c4f3eb6dce1f`
- Description starts: `"Aromas include tropical fruit, broom, brimstone..."`

Top weighted terms (validated artifact):

1. `expressive offering` = `0.269579`
2. `citrus dried` = `0.264191`
3. `herb palate` = `0.250723`
4. `palate isn` = `0.248746`
5. `brimstone` = `0.245584`
6. `alongside brisk` = `0.232169`
7. `sage alongside` = `0.224060`
8. `dried` = `0.220881`
9. `broom` = `0.215119`
10. `dried sage` = `0.210366`

Source artifact:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/vectorization_summary.json`

## 4) Customer Profile: Exact Formula + Correctness Checks

### Formula used (sparse TF-IDF path)

Let:

- `x_i` = L2-normalized wine TF-IDF vector for wine `i`
- `f_{c,i}` = purchase frequency of wine `i` for customer `c` in the **training set** (holdout excluded)

Then the raw customer profile is:

`u_raw(c) = (Σ_i f_{c,i} * x_i) / (Σ_i f_{c,i})`

Then it is L2-normalized:

`u(c) = u_raw(c) / ||u_raw(c)||_2`

### Weighting behavior

- Weighted by **frequency**
- Not weighted by recency (Phase 1)

### Worked example (validated)

From `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/customer_profile_example.json`:

- `customer_id`: `C00001`
- Train purchases (holdout excluded):  
  `d8dce52284e8aaad`, `a4e7072467682af4`, `e0e9a384b32bedf3`, `32a9422941a53aa2`, `c9f0afd04ed3cfa0`
- Frequency weights: all `1`

So for this customer:

`u_raw = (x1 + x2 + x3 + x4 + x5) / 5`

Resulting norm after normalization:

- `||u||_2 = 1.0`

Correctness checks:

- Holdout purchase is excluded from this list (verified via per-customer eval + leakage checks)
- Vector norm is exactly `1.0` (as expected after explicit normalization)

## 5) Recommendation Scoring: Exact Formula + Exclusions

### Formula used

For customer vector `u(c)` and candidate wine vector `x_w`:

`score(c, w) = u(c) · x_w`

Because both vectors are L2-normalized, this is equivalent to cosine similarity:

`score(c, w) = (u(c) · x_w) / (||u(c)|| ||x_w||)`

### Candidate exclusions

Production-style recommendation output (`outputs/recommendations.csv`):

- excludes all wines already purchased by the customer (`purchased` from full synthetic history)

Evaluation mode:

- customer profile built from train purchases only (all but last purchase)
- candidate set excludes only train purchases
- holdout last purchase remains eligible as the target to recover

### Top-k selection and tie handling

Implementation:

- sparse scores computed via matrix product (`wine_matrix.dot(customer_vec.T)`)
- top-k selected with `numpy.argpartition`
- selected k indices ordered descending via `argsort`

Tie behavior:

- exact score ties are allowed
- order among equal-score items is not guaranteed stable across ties

### Worked example (top 5)

From `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/recommendation_example.json`:

- `customer_id`: `C00001`
- Excluded purchased IDs count (full-history recommendation mode): `6`

Top 5 recommendations:

1. `32a9422941a53aa2-2` score `0.511146`
2. `b0e5607be574ff58` score `0.339824`
3. `3fb9c2015d97f492` score `0.318588`
4. `3fb9c2015d97f492-2` score `0.318588`
5. `9d7709d4ff8b0203` score `0.300942`

Note:

- `...` and `...-2` represent duplicated source rows with identical metadata/text content but now unique deterministic IDs. This is expected after the uniqueness fix.

## 6) Simulation Realism: Mechanism + Constraint Proof

### Mechanism (implemented in `src/simulate.py`)

Each synthetic customer gets a preference cluster:

- preferred `variety`
- preferred `country`
- preferred `region` (`province` / `region_1`)
- preferred taste tags (keyword-derived)
- budget anchor (`12`, `18`, `25`, `35`, `50`)

Scoring behavior for each simulated purchase candidate:

- positive score for matching variety/country/region
- positive score for overlap with inferred taste tags
- mild positive influence from `points`
- penalty for price distance from budget anchor
- noise term for stochasticity
- repeat penalty to avoid trivial loops

Exploration / repeats:

- exploration probability injected (`~20%`, lower on last order)
- repeats allowed on non-final orders under conditions

Holdout constraint:

- final purchase is forced to be an unseen wine when possible
- this preserves valid unseen-item evaluation for last-purchase holdout

### Summary stats (validated run)

From `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/simulation_summary.json`:

- Customers simulated: `48`
- Purchases/customer: min `5`, median `7`, p90 `11`, max `12`
- Distribution:
  - `5`: 7 customers
  - `6`: 11
  - `7`: 6
  - `8`: 6
  - `9`: 5
  - `10`: 6
  - `11`: 5
  - `12`: 2

Holdout feasibility (unseen):

- `48 / 48` customers (`100%`)

Most common simulated purchased varieties/regions are included in the same artifact.

## 7) Evaluation Protocol: Leak-Proofing Confirmation

### Protocol (implemented)

For each customer:

1. Sort purchases by `timestamp`
2. Hold out the last purchase as test item
3. Build profile from all prior purchases only
4. Recommend top-3 excluding already-purchased training wines
5. Hit = `1` if holdout wine appears in top-3, else `0`

Baseline:

- random top-3 sampled from same eligible candidate set (same exclusion rules)

### Leakage validation (artifact)

From `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/leakage_checks.json`:

- `all_recommendations_exclude_train_purchases = true`
- `all_holdouts_unseen_in_train = true`
- `recommendation_leak_rows = 0`
- `holdout_in_train_rows = 0`

### Required outputs

- Aggregate evaluation:
  `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/evaluation.json`
- Per-customer evaluation:
  `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/per_customer_eval.csv`

Per-customer evaluation CSV columns (as requested):

- `customer_id`
- `holdout_wine_id`
- `recommended_wine_ids` (pipe-delimited top-3)
- `hit` (`0`/`1`)

Example rows are in the CSV header preview.

## 8) Performance & Scalability Report (required)

### Bottleneck profile (current sklearn sparse baseline)

Validated full-run stage timings (wall clock):

- vectorization: `5.952s`
- simulation: `3.689s`
- recommendation: `3.018s`
- evaluation: `2.132s`
- total: `14.792s`

Primary bottleneck:

- **TF-IDF vectorization** is the largest single stage on the 130k corpus.
- Secondary costs: sparse scoring/recommendation and simulator candidate scoring.

Source:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/performance_profile.json`

### Runtime by dataset size (best-effort profiling)

Profiling used a fixed comparable setting (`48` simulated customers, top-3) to isolate scaling.

- **10k wines**
  - vectorize `0.498s`
  - recommend `0.135s`
  - eval `0.201s`
  - total `1.313s`
- **50k wines**
  - vectorize `2.317s`
  - recommend `0.609s`
  - eval `0.887s`
  - total `4.857s`
- **129,971 wines**
  - vectorize `6.068s`
  - recommend `1.535s`
  - eval `2.252s`
  - total `11.785s`

Detailed CSV/JSON:

- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/performance_profile.csv`
- `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/performance_profile.json`

### Optimization path (approved recommendation)

Current baseline (implemented and validated):

- `scikit-learn` TF-IDF + sparse matrix ops + `argpartition` top-k

Next step (Phase 1.5 / Phase 2 upgrade):

- sentence-transformers (`all-MiniLM-L6-v2`) embeddings
- ANN retrieval (`FAISS` or `hnswlib`)

Rationale:

- better semantic similarity for tasting-language paraphrases
- scalable retrieval without dense full-scan scoring

## 9) Reproducibility Checklist

### Commands

Dataset validation:

```bash
python3 -m src.validate_dataset
```

MVP run (validated backend, fixed seed):

```bash
python3 scripts/run_mvp.py --embed=tfidf --seed 42
```

Pipeline validation artifact generation (this document’s supporting artifacts):

```bash
python3 scripts/generate_pipeline_validation.py --seed 42 --top-k 3
```

Tests:

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

### Seed / key config parameters used

- Seed: `42`
- Embed backend: `tfidf` (sklearn sparse)
- Top-k: `3`
- TF-IDF params (full run): `min_df=5`, `max_features=25000`, `ngram_range=(1,2)`, English stopwords
- Simulated customers (full run): `48`
- Purchases per customer: `5..12`

### Environment (best-effort)

- Python: `3.11.4`
- `pip freeze` snapshot:
  `/Users/gl_fernandez/Library/CloudStorage/GoogleDrive-gary@dvaco.io/My Drive/sommelier_engine/outputs/validation/pip_freeze.txt`

## Acceptance Check (requested gate)

Required validation conditions status:

- Formulas + worked examples included: `PASS`
- Artifacts saved in `/outputs/validation/`: `PASS`
- Evaluation leakage/purchased-item exclusion proven: `PASS`

## Notes / Known Limitations

- Cold-start slice metrics are `0` in current validated config because simulator defaults require at least 5 purchases/customer. The cold-start evaluation code exists, but the simulated cohort does not include 1–2 purchase customers under this run configuration.
- Metadata is preserved but not yet injected into the vector representation. This is intentional for a clean TF-IDF text baseline.

