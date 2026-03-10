#!/usr/bin/env python3
"""Generate validation artifacts for the sommelier MVP pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from customer_profile import build_customer_matrix, purchased_wine_sets
from embed import encode_wines_sklearn, save_sparse_matrix_artifacts
from evaluate import train_test_split_last_purchase
from preprocess import get_dataset_schema, load_wine_dataset, save_csv
from recommend import batch_recommend_sparse
from simulate import simulate_purchases
from src.validate_dataset import REQUIRED_LOGICAL_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate pipeline validation artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--perf-customers", type=int, default=48)
    return parser.parse_args()


def resolve_dataset() -> Path:
    primary = ROOT / "data" / "wine_reviews.csv"
    fallback = ROOT / "data" / "sample_wine_reviews.csv"
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    raise FileNotFoundError("No dataset found in data/")


def raw_dataset_stats(path: Path) -> Dict[str, object]:
    schema = get_dataset_schema(path)
    fieldnames = schema["fieldnames"]
    resolved = schema["resolved"]
    null_counts = {col: 0 for col in REQUIRED_LOGICAL_COLUMNS}
    row_count = 0
    varieties = Counter()
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_count += 1
            for logical in REQUIRED_LOGICAL_COLUMNS:
                col = resolved.get(logical)
                value = "" if not col else str(row.get(col, "")).strip()
                if value == "" or value.lower() in {"nan", "none", "null"}:
                    null_counts[logical] += 1
            vcol = resolved.get("variety")
            variety = str(row.get(vcol, "")).strip() if vcol else ""
            if variety:
                varieties[variety] += 1
    return {
        "dataset_path": str(path.resolve()),
        "fieldnames": fieldnames,
        "resolved_columns": resolved,
        "raw_rows": row_count,
        "null_counts_required": null_counts,
        "top_10_varieties": varieties.most_common(10),
    }


def _min_df_max_features(num_rows: int) -> tuple[int, int]:
    return (2, 12000) if num_rows < 10000 else (5, 25000)


def _sim_customers(num_rows: int) -> int:
    return 48 if num_rows > 50000 else 120


def _top_terms_for_wine(sample_idx: int, matrix, vectorizer, top_n: int = 10) -> List[Dict[str, object]]:
    feature_names = np.array(vectorizer.get_feature_names_out(), dtype=object)
    row = matrix.getrow(sample_idx)
    if row.nnz == 0:
        return []
    data = row.data
    indices = row.indices
    order = np.argsort(data)[::-1][:top_n]
    return [
        {"term": str(feature_names[indices[i]]), "weight": round(float(data[i]), 6)}
        for i in order
    ]


def _per_customer_eval_sparse(
    purchases: List[Dict[str, object]],
    wine_ids: List[str],
    wine_matrix,
    top_k: int,
    seed: int,
) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    train, test = train_test_split_last_purchase(purchases)
    customer_ids, customer_matrix = build_customer_matrix(train, wine_ids, wine_matrix)
    customer_row_index = {cid: idx for idx, cid in enumerate(customer_ids)}
    purchased_train = purchased_wine_sets(train)
    rng = np.random.default_rng(seed)
    wine_id_arr = np.array(wine_ids, dtype=object)

    rows = []
    hits = 0
    random_hits = 0
    total = 0
    cold_total = 0
    cold_hits = 0
    cold_random_hits = 0
    train_counts = Counter(str(p["customer_id"]) for p in train)
    unseen_feasible = 0

    for row in test:
        customer_id = str(row["customer_id"])
        holdout_wine_id = str(row["wine_id"])
        row_idx = customer_row_index.get(customer_id)
        if row_idx is None:
            continue
        excluded = purchased_train.get(customer_id, set())
        if holdout_wine_id not in excluded:
            unseen_feasible += 1

        scores = wine_matrix.dot(customer_matrix.getrow(row_idx).T).toarray().ravel()
        if excluded:
            mask = np.isin(wine_id_arr, list(excluded))
            scores[mask] = -np.inf
        if scores.size == 0:
            continue
        kk = min(top_k, scores.size)
        top_idx = np.argpartition(scores, -kk)[-kk:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        recommended = [str(wine_ids[int(i)]) for i in top_idx if np.isfinite(scores[int(i)])]
        hit = int(holdout_wine_id in recommended)
        hits += hit
        total += 1

        candidates = [w for w in wine_ids if w not in excluded]
        random_hit = 0
        if candidates:
            random_recs = set(rng.choice(candidates, size=min(top_k, len(candidates)), replace=False).tolist())
            random_hit = int(holdout_wine_id in random_recs)
            random_hits += random_hit

        if train_counts[customer_id] <= 2:
            cold_total += 1
            cold_hits += hit
            cold_random_hits += random_hit

        rows.append(
            {
                "customer_id": customer_id,
                "holdout_wine_id": holdout_wine_id,
                "recommended_wine_ids": "|".join(recommended),
                "hit": hit,
            }
        )

    metrics = {
        "evaluated_customers": total,
        "hit_rate_at_k": round(hits / total, 4) if total else 0.0,
        "random_hit_rate_at_k": round(random_hits / total, 4) if total else 0.0,
        "cold_start_evaluated_customers": cold_total,
        "cold_start_hit_rate_at_k": round(cold_hits / cold_total, 4) if cold_total else 0.0,
        "cold_start_random_hit_rate_at_k": round(cold_random_hits / cold_total, 4) if cold_total else 0.0,
        "holdout_unseen_feasible_count": unseen_feasible,
        "holdout_unseen_feasible_pct": round(unseen_feasible / total, 4) if total else 0.0,
    }
    return rows, metrics


def _simulation_summary(purchases: List[Dict[str, object]], wines_by_id: Dict[str, Dict[str, str]]) -> Dict[str, object]:
    by_customer = defaultdict(list)
    variety_counter = Counter()
    region_counter = Counter()
    for p in purchases:
        cid = str(p["customer_id"])
        wid = str(p["wine_id"])
        by_customer[cid].append(p)
        wine = wines_by_id.get(wid, {})
        if wine.get("variety"):
            variety_counter[wine["variety"]] += 1
        region = wine.get("province") or wine.get("region_1") or ""
        if region:
            region_counter[region] += 1
    counts = sorted(len(v) for v in by_customer.values())
    return {
        "num_customers": len(by_customer),
        "purchase_count_min": min(counts) if counts else 0,
        "purchase_count_p50": int(statistics.median(counts)) if counts else 0,
        "purchase_count_p90": counts[max(0, math.ceil(len(counts) * 0.9) - 1)] if counts else 0,
        "purchase_count_max": max(counts) if counts else 0,
        "purchase_count_distribution": {str(k): v for k, v in Counter(counts).items()},
        "top_10_varieties_in_purchases": variety_counter.most_common(10),
        "top_10_regions_in_purchases": region_counter.most_common(10),
    }


def _performance_profile(wines: List[Dict[str, str]], seed: int, top_k: int, perf_customers: int) -> List[Dict[str, object]]:
    subsets = [10000, 50000, len(wines)]
    out = []
    for n in subsets:
        subset = wines[: min(n, len(wines))]
        label = len(subset)
        min_df, max_features = _min_df_max_features(label)

        t0 = time.perf_counter()
        wine_ids, wine_matrix, vectorizer = encode_wines_sklearn(subset, min_df=min_df, max_features=max_features)
        t1 = time.perf_counter()

        purchases = simulate_purchases(
            subset,
            num_customers=min(perf_customers, max(10, _sim_customers(label))),
            min_orders=5,
            max_orders=12,
            seed=seed,
        )
        t2 = time.perf_counter()

        customer_ids, customer_matrix = build_customer_matrix(purchases, wine_ids, wine_matrix)
        purchased = purchased_wine_sets(purchases)
        _ = batch_recommend_sparse(customer_ids, customer_matrix, wine_ids, wine_matrix, purchased, top_n=top_k)
        t3 = time.perf_counter()

        _, eval_metrics = _per_customer_eval_sparse(purchases, wine_ids, wine_matrix, top_k=top_k, seed=seed)
        t4 = time.perf_counter()

        out.append(
            {
                "dataset_rows": label,
                "num_customers_simulated": len(customer_ids),
                "vocab_size": int(len(vectorizer.vocabulary_)),
                "matrix_nnz": int(wine_matrix.nnz),
                "vectorize_sec": round(t1 - t0, 3),
                "simulate_sec": round(t2 - t1, 3),
                "recommend_sec": round(t3 - t2, 3),
                "eval_sec": round(t4 - t3, 3),
                "total_sec": round(t4 - t0, 3),
                "hit_rate_at_k": eval_metrics["hit_rate_at_k"],
                "random_hit_rate_at_k": eval_metrics["random_hit_rate_at_k"],
            }
        )
    return out


def main() -> int:
    args = parse_args()
    outdir = ROOT / "outputs" / "validation"
    outdir.mkdir(parents=True, exist_ok=True)

    dataset_path = resolve_dataset()
    raw_stats = raw_dataset_stats(dataset_path)
    wines = load_wine_dataset(dataset_path)
    rows_after_description_filter = len(wines)
    rows_after_other_filters = len(wines)  # no additional filters beyond empty-description drop
    min_df, max_features = _min_df_max_features(len(wines))

    t0 = time.perf_counter()
    wine_ids, wine_matrix, vectorizer = encode_wines_sklearn(wines, min_df=min_df, max_features=max_features)
    t1 = time.perf_counter()

    save_sparse_matrix_artifacts(
        ROOT / "outputs" / "wine_vectors.npz",
        wine_matrix,
        wine_ids,
        vectorizer.vocabulary_,
        metadata_path=ROOT / "outputs" / "wine_vectors_meta.json",
    )

    num_customers = _sim_customers(len(wines))
    purchases = simulate_purchases(wines, num_customers=num_customers, min_orders=5, max_orders=12, seed=args.seed)
    save_csv(ROOT / "data" / "purchases.csv", purchases, ["customer_id", "wine_id", "timestamp"])
    t2 = time.perf_counter()

    customer_ids, customer_matrix = build_customer_matrix(purchases, wine_ids, wine_matrix)
    purchased = purchased_wine_sets(purchases)
    recs_top3 = batch_recommend_sparse(customer_ids, customer_matrix, wine_ids, wine_matrix, purchased, top_n=args.top_k)
    recs_top5 = batch_recommend_sparse(customer_ids, customer_matrix, wine_ids, wine_matrix, purchased, top_n=5)
    save_csv(ROOT / "outputs" / "recommendations.csv", recs_top3, ["customer_id", "rank", "wine_id", "score"])
    t3 = time.perf_counter()

    per_customer_rows, eval_metrics = _per_customer_eval_sparse(
        purchases, wine_ids, wine_matrix, top_k=args.top_k, seed=args.seed
    )
    save_csv(outdir / "per_customer_eval.csv", per_customer_rows, ["customer_id", "holdout_wine_id", "recommended_wine_ids", "hit"])
    t4 = time.perf_counter()

    evaluation_payload = {
        **eval_metrics,
        "k": args.top_k,
        "hit_rate@3": eval_metrics["hit_rate_at_k"] if args.top_k == 3 else eval_metrics["hit_rate_at_k"],
        "random@3": eval_metrics["random_hit_rate_at_k"] if args.top_k == 3 else eval_metrics["random_hit_rate_at_k"],
        "dataset_rows_used": len(wines),
        "num_customers": len(customer_ids),
        "num_customers_evaluated": eval_metrics["evaluated_customers"],
        "num_recommendation_rows": len(recs_top3),
        "num_wines": len(wines),
        "wine_dataset_path": str(dataset_path.relative_to(ROOT)),
        "embed_backend": "tfidf",
        "seed": args.seed,
    }
    with (ROOT / "outputs" / "evaluation.json").open("w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2, sort_keys=True)

    stage_counts = {
        "raw_rows": raw_stats["raw_rows"],
        "rows_after_drop_empty_description": rows_after_description_filter,
        "rows_after_other_filters": rows_after_other_filters,
        "other_filters_applied": [],
    }

    sample_wine_idx = 0
    sample_terms = _top_terms_for_wine(sample_wine_idx, wine_matrix, vectorizer, top_n=10)
    sample_wine = wines[sample_wine_idx]

    # Worked customer example.
    train, _ = train_test_split_last_purchase(purchases)
    train_by_customer = defaultdict(list)
    for p in train:
        train_by_customer[str(p["customer_id"])].append(p)
    example_customer_id = customer_ids[0] if customer_ids else None
    if example_customer_id is None:
        raise RuntimeError("No customers generated for validation")
    customer_row_idx = {cid: i for i, cid in enumerate(customer_ids)}[example_customer_id]
    customer_vector_norm = float(np.sqrt(customer_matrix.getrow(customer_row_idx).multiply(customer_matrix.getrow(customer_row_idx)).sum()))
    purchase_weights = Counter(str(p["wine_id"]) for p in train_by_customer[example_customer_id])
    customer_example = {
        "customer_id": example_customer_id,
        "train_purchase_wine_ids": [str(p["wine_id"]) for p in sorted(train_by_customer[example_customer_id], key=lambda x: int(x["timestamp"]))],
        "wine_frequency_weights": dict(purchase_weights),
        "customer_vector_l2_norm": round(customer_vector_norm, 6),
    }

    top5_for_example = [r for r in recs_top5 if r["customer_id"] == example_customer_id][:5]
    recommendation_example = {
        "customer_id": example_customer_id,
        "top_5_recommendations": top5_for_example,
        "exclusion_count": len(purchased.get(example_customer_id, set())),
    }

    wines_by_id = {w["wine_id"]: w for w in wines}
    simulation_summary = _simulation_summary(purchases, wines_by_id)
    simulation_summary["holdout_unseen_feasible_pct"] = eval_metrics["holdout_unseen_feasible_pct"]
    simulation_summary["holdout_unseen_feasible_count"] = eval_metrics["holdout_unseen_feasible_count"]
    simulation_summary["evaluated_customers"] = eval_metrics["evaluated_customers"]

    stage_timings = {
        "vectorize_sec": round(t1 - t0, 3),
        "simulate_sec": round(t2 - t1, 3),
        "recommend_sec": round(t3 - t2, 3),
        "eval_sec": round(t4 - t3, 3),
        "total_sec": round(t4 - t0, 3),
    }
    perf_rows = _performance_profile(wines, seed=args.seed, top_k=args.top_k, perf_customers=args.perf_customers)

    with (outdir / "dataset_validation_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"raw_dataset": raw_stats, "stage_counts": stage_counts}, f, indent=2, sort_keys=True)
    with (outdir / "vectorization_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "backend": "sklearn_tfidf",
                "min_df": min_df,
                "max_features": max_features,
                "tokenizer": "sklearn TfidfVectorizer(word analyzer, token_pattern default, stop_words='english', ngram_range=(1,2))",
                "matrix_shape": [int(wine_matrix.shape[0]), int(wine_matrix.shape[1])],
                "matrix_nnz": int(wine_matrix.nnz),
                "sample_wine": {
                    "wine_id": sample_wine["wine_id"],
                    "description": sample_wine["description"],
                    "top_terms": sample_terms,
                },
            },
            f,
            indent=2,
            sort_keys=True,
        )
    with (outdir / "customer_profile_example.json").open("w", encoding="utf-8") as f:
        json.dump(customer_example, f, indent=2, sort_keys=True)
    with (outdir / "recommendation_example.json").open("w", encoding="utf-8") as f:
        json.dump(recommendation_example, f, indent=2, sort_keys=True)
    with (outdir / "simulation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(simulation_summary, f, indent=2, sort_keys=True)
    with (outdir / "performance_profile.json").open("w", encoding="utf-8") as f:
        json.dump({"stage_timings_full_run": stage_timings, "subset_profiles": perf_rows}, f, indent=2, sort_keys=True)

    save_csv(
        outdir / "performance_profile.csv",
        perf_rows,
        [
            "dataset_rows",
            "num_customers_simulated",
            "vocab_size",
            "matrix_nnz",
            "vectorize_sec",
            "simulate_sec",
            "recommend_sec",
            "eval_sec",
            "total_sec",
            "hit_rate_at_k",
            "random_hit_rate_at_k",
        ],
    )

    print("Validation artifacts generated in outputs/validation")
    print(f"Dataset rows used: {len(wines)}")
    print(f"Stage timings (full): {stage_timings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

