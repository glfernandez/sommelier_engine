"""Simple holdout evaluation (hit-rate@K) with random baseline."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Tuple

from customer_profile import build_customer_matrix, build_customer_vectors, purchased_wine_sets
from recommend import recommend_for_customer

try:
    import numpy as np
except Exception:  # pragma: no cover - optional fast path imports
    np = None  # type: ignore[assignment]


def train_test_split_last_purchase(
    purchases: List[Dict[str, object]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    by_customer: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for p in purchases:
        by_customer[str(p["customer_id"])].append(p)
    train: List[Dict[str, object]] = []
    test: List[Dict[str, object]] = []
    for customer_id, rows in by_customer.items():
        rows_sorted = sorted(rows, key=lambda r: int(r["timestamp"]))
        if len(rows_sorted) < 2:
            train.extend(rows_sorted)
            continue
        train.extend(rows_sorted[:-1])
        test.append(rows_sorted[-1])
    return train, test


def hit_rate_at_k(
    purchases: List[Dict[str, object]],
    wine_vectors: Dict[str, Dict[str, float]],
    k: int = 3,
    seed: int = 42,
) -> Dict[str, float]:
    train, test = train_test_split_last_purchase(purchases)
    customer_vectors = build_customer_vectors(train, wine_vectors)
    purchased_train = purchased_wine_sets(train)
    rng = random.Random(seed)
    all_wine_ids = list(wine_vectors.keys())

    total = 0
    model_hits = 0
    random_hits = 0
    cold_total = 0
    cold_model_hits = 0
    cold_random_hits = 0
    train_counts = defaultdict(int)
    for p in train:
        train_counts[str(p["customer_id"])] += 1

    for row in test:
        customer_id = str(row["customer_id"])
        actual_wine = str(row["wine_id"])
        if customer_id not in customer_vectors:
            continue
        recs = recommend_for_customer(
            customer_vector=customer_vectors[customer_id],
            wine_vectors=wine_vectors,
            exclude_wine_ids=sorted(purchased_train.get(customer_id, set())),
            top_n=k,
        )
        total += 1
        if actual_wine in {str(r["wine_id"]) for r in recs}:
            model_hits += 1

        candidates = [w for w in all_wine_ids if w not in purchased_train.get(customer_id, set())]
        if not candidates:
            continue
        sample_k = min(k, len(candidates))
        random_recs = set(rng.sample(candidates, k=sample_k))
        if actual_wine in random_recs:
            random_hits += 1

        if train_counts[customer_id] <= 2:
            cold_total += 1
            if actual_wine in {str(r["wine_id"]) for r in recs}:
                cold_model_hits += 1
            if actual_wine in random_recs:
                cold_random_hits += 1

    denom = total or 1
    cold_denom = cold_total or 1
    return {
        "evaluated_customers": total,
        "k": k,
        "hit_rate_at_k": round(model_hits / denom, 4),
        "random_hit_rate_at_k": round(random_hits / denom, 4),
        "cold_start_evaluated_customers": cold_total,
        "cold_start_hit_rate_at_k": round(cold_model_hits / cold_denom, 4) if cold_total else 0.0,
        "cold_start_random_hit_rate_at_k": round(cold_random_hits / cold_denom, 4) if cold_total else 0.0,
    }


def hit_rate_at_k_sparse(
    purchases: List[Dict[str, object]],
    wine_ids: List[str],
    wine_matrix,
    k: int = 3,
    seed: int = 42,
) -> Dict[str, float]:
    if np is None:
        raise RuntimeError("numpy is required for sparse evaluation fast path")
    train, test = train_test_split_last_purchase(purchases)
    customer_ids, customer_matrix = build_customer_matrix(train, wine_ids, wine_matrix)
    customer_row_index = {cid: idx for idx, cid in enumerate(customer_ids)}
    purchased_train = purchased_wine_sets(train)
    train_counts = defaultdict(int)
    for p in train:
        train_counts[str(p["customer_id"])] += 1

    rng = random.Random(seed)
    all_wine_ids = list(wine_ids)

    total = 0
    model_hits = 0
    random_hits = 0
    cold_total = 0
    cold_model_hits = 0
    cold_random_hits = 0

    wine_id_arr = np.array(wine_ids, dtype=object)
    for row in test:
        customer_id = str(row["customer_id"])
        actual_wine = str(row["wine_id"])
        row_idx = customer_row_index.get(customer_id)
        if row_idx is None:
            continue
        customer_vec = customer_matrix.getrow(row_idx)
        scores = wine_matrix.dot(customer_vec.T).toarray().ravel()
        excluded = purchased_train.get(customer_id, set())
        if excluded:
            mask = np.isin(wine_id_arr, list(excluded))
            scores[mask] = -np.inf
        if scores.size == 0:
            continue
        kk = min(k, scores.size)
        top_idx = np.argpartition(scores, -kk)[-kk:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        top_wines = {str(wine_ids[int(i)]) for i in top_idx if np.isfinite(scores[int(i)])}

        total += 1
        if actual_wine in top_wines:
            model_hits += 1

        candidates = [w for w in all_wine_ids if w not in excluded]
        if candidates:
            sample_k = min(k, len(candidates))
            random_recs = set(rng.sample(candidates, k=sample_k))
            if actual_wine in random_recs:
                random_hits += 1
        else:
            random_recs = set()

        if train_counts[customer_id] <= 2:
            cold_total += 1
            if actual_wine in top_wines:
                cold_model_hits += 1
            if actual_wine in random_recs:
                cold_random_hits += 1

    denom = total or 1
    cold_denom = cold_total or 1
    return {
        "evaluated_customers": total,
        "k": k,
        "hit_rate_at_k": round(model_hits / denom, 4),
        "random_hit_rate_at_k": round(random_hits / denom, 4),
        "cold_start_evaluated_customers": cold_total,
        "cold_start_hit_rate_at_k": round(cold_model_hits / cold_denom, 4) if cold_total else 0.0,
        "cold_start_random_hit_rate_at_k": round(cold_random_hits / cold_denom, 4) if cold_total else 0.0,
    }
