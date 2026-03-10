#!/usr/bin/env python3
"""Run the sommelier MVP pipeline end-to-end."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from customer_profile import build_customer_matrix, build_customer_vectors, purchased_wine_sets
from embed import encode_wines, encode_wines_sklearn, save_sparse_matrix_artifacts, save_vectors_json
from evaluate import hit_rate_at_k, hit_rate_at_k_sparse
from preprocess import load_wine_dataset, save_csv
from recommend import batch_recommend, batch_recommend_sparse
from simulate import simulate_purchases


def resolve_wine_dataset() -> Path:
    preferred = ROOT / "data" / "wine_reviews.csv"
    sample = ROOT / "data" / "sample_wine_reviews.csv"
    if preferred.exists():
        return preferred
    if sample.exists():
        print(
            "Dataset missing. Download it and place at data/wine_reviews.csv. "
            "Falling back to data/sample_wine_reviews.csv for demo mode.",
            file=sys.stderr,
        )
        return sample
    raise FileNotFoundError("Missing dataset: place wine_reviews.csv into data/")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the sommelier MVP pipeline")
    parser.add_argument(
        "--embed",
        choices=["tfidf", "st", "python"],
        default="tfidf",
        help="Embedding backend: tfidf (sklearn sparse), st (reserved), python (legacy stdlib TF-IDF)",
    )
    parser.add_argument(
        "--repr",
        dest="repr_mode",
        choices=["text_only", "hybrid_tokens"],
        default="text_only",
        help="Wine representation mode for vectorization",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for simulation/evaluation")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    wine_path = resolve_wine_dataset()
    wines = load_wine_dataset(wine_path)
    if not wines:
        raise SystemExit(f"No wines found in {wine_path}")

    min_df = 2 if len(wines) < 10000 else 5
    max_features = 12000 if len(wines) < 10000 else 25000

    # Keep runtime bounded for the stdlib baseline while still using the full real dataset as corpus.
    sim_customers = 48 if len(wines) > 50000 else 120
    sim_min_orders = 5
    sim_max_orders = 12
    purchases = simulate_purchases(
        wines,
        num_customers=sim_customers,
        min_orders=sim_min_orders,
        max_orders=sim_max_orders,
        seed=args.seed,
    )
    save_csv(
        ROOT / "data" / "purchases.csv",
        purchases,
        fieldnames=["customer_id", "wine_id", "timestamp"],
    )

    purchased = purchased_wine_sets(purchases)
    if args.embed == "st":
        raise NotImplementedError("--embed=st is reserved for sentence-transformers + FAISS/hnswlib")

    if args.embed == "tfidf":
        wine_ids, wine_matrix, vectorizer = encode_wines_sklearn(
            wines,
            min_df=min_df,
            max_features=max_features,
            repr_mode=args.repr_mode,
        )
        save_sparse_matrix_artifacts(
            ROOT / "outputs" / "wine_vectors.npz",
            wine_matrix,
            wine_ids,
            vectorizer.vocabulary_,
            metadata_path=ROOT / "outputs" / "wine_vectors_meta.json",
        )
        customer_ids, customer_matrix = build_customer_matrix(purchases, wine_ids, wine_matrix)
        recs = batch_recommend_sparse(customer_ids, customer_matrix, wine_ids, wine_matrix, purchased, top_n=3)
        metrics = hit_rate_at_k_sparse(purchases, wine_ids, wine_matrix, k=3, seed=args.seed)
        num_customers = len(customer_ids)
    else:
        wine_vectors, idf = encode_wines(
            wines,
            min_df=min_df,
            max_features=max_features,
            repr_mode=args.repr_mode,
        )
        save_vectors_json(
            ROOT / "outputs" / "wine_vectors.json",
            wine_vectors,
            vocab_size=len(idf),
            preview_limit=500 if len(wines) > 10000 else 2000,
        )
        customer_vectors = build_customer_vectors(purchases, wine_vectors)
        recs = batch_recommend(customer_vectors, wine_vectors, purchased, top_n=3)
        metrics = hit_rate_at_k(purchases, wine_vectors, k=3, seed=args.seed)
        num_customers = len(customer_vectors)

    save_csv(
        ROOT / "outputs" / "recommendations.csv",
        recs,
        fieldnames=["customer_id", "rank", "wine_id", "score"],
    )

    metrics["wine_dataset_path"] = str(wine_path.relative_to(ROOT))
    metrics["num_wines"] = len(wines)
    metrics["dataset_rows_used"] = len(wines)
    metrics["num_customers"] = num_customers
    metrics["num_customers_evaluated"] = metrics.get("evaluated_customers", 0)
    metrics["hit_rate@3"] = metrics.get("hit_rate_at_k")
    metrics["random@3"] = metrics.get("random_hit_rate_at_k")
    metrics["embed_backend"] = args.embed
    metrics["repr"] = args.repr_mode
    metrics["repr_mode"] = args.repr_mode
    metrics["seed"] = args.seed
    metrics["num_recommendation_rows"] = len(recs)
    save_json(ROOT / "outputs" / "evaluation.json", metrics)

    print("Sommelier MVP pipeline completed")
    print(f"Wines: {len(wines)} | Customers: {num_customers}")
    print(f"Embed backend: {args.embed}")
    print(f"Representation: {args.repr_mode}")
    print(f"Recommendations: {len(recs)} rows")
    print(
        "HitRate@3:",
        metrics["hit_rate_at_k"],
        "| Random@3:",
        metrics["random_hit_rate_at_k"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
