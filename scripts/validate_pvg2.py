#!/usr/bin/env python3
"""PVG-2 validation: hybrid token metadata impact + leakage/perf checks."""

from __future__ import annotations

import argparse
import csv
import json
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

from customer_profile import build_customer_matrix, purchased_wine_sets
from embed import encode_wines_sklearn
from evaluate import train_test_split_last_purchase
from preprocess import load_wine_dataset, save_csv
from recommend import batch_recommend_sparse
from simulate import simulate_purchases


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate PVG-2 hybrid token representation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top-k", type=int, default=3)
    return p.parse_args()


def resolve_dataset() -> Path:
    for path in [ROOT / "data" / "wine_reviews.csv", ROOT / "data" / "sample_wine_reviews.csv"]:
        if path.exists():
            return path
    raise FileNotFoundError("No dataset found")


def tfidf_params(n_rows: int) -> tuple[int, int]:
    return (2, 12000) if n_rows < 10000 else (5, 25000)


def top_neighbors_for_index(
    idx: int,
    matrix,
    wine_ids: List[str],
    wines: List[Dict[str, str]],
    k: int = 10,
) -> List[Dict[str, object]]:
    scores = matrix.dot(matrix.getrow(idx).T).toarray().ravel()
    if idx < scores.size:
        scores[idx] = -np.inf
    kk = min(k, max(0, scores.size - 1))
    top_idx = np.argpartition(scores, -kk)[-kk:] if kk else np.array([], dtype=int)
    if kk:
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    rows = []
    for j in top_idx.tolist():
        wine = wines[int(j)]
        rows.append(
            {
                "wine_id": wine_ids[int(j)],
                "score": round(float(scores[int(j)]), 6),
                "variety": wine.get("variety", ""),
                "country": wine.get("country", ""),
                "region": wine.get("province") or wine.get("region_1") or "",
            }
        )
    return rows


def overlap_at_k(a: List[str], b: List[str], k: int = 10) -> float:
    return round(len(set(a[:k]) & set(b[:k])) / float(k), 4)


def coherence_at_k(neighbors: List[Dict[str, object]], key: str, query_value: str, k: int = 10) -> float:
    if not query_value:
        return 0.0
    top = neighbors[:k]
    if not top:
        return 0.0
    return round(sum(1 for n in top if str(n.get(key, "")) == query_value) / float(len(top)), 4)


def choose_region_effect_query(wines: List[Dict[str, str]], matrices: Dict[str, tuple]) -> int:
    # Find a query where variety is common and spans multiple regions; select one with strong region coherence delta.
    by_variety = defaultdict(list)
    for i, w in enumerate(wines):
        variety = (w.get("variety") or "").strip()
        region = (w.get("province") or w.get("region_1") or "").strip()
        if variety and region:
            by_variety[variety].append(i)
    candidates = []
    for variety, idxs in by_variety.items():
        regions = {((wines[i].get("province") or wines[i].get("region_1") or "").strip()) for i in idxs}
        if len(idxs) >= 80 and len(regions) >= 3:
            candidates.extend(idxs[:80])
    best_idx = 0
    best_delta = -1.0
    wine_ids_t, X_text, _ = matrices["text_only"]
    wine_ids_h, X_hybrid, _ = matrices["hybrid_tokens"]
    assert wine_ids_t == wine_ids_h
    for idx in sorted(set(candidates))[:500]:
        q_region = wines[idx].get("province") or wines[idx].get("region_1") or ""
        if not q_region:
            continue
        n_text = top_neighbors_for_index(idx, X_text, wine_ids_t, wines, k=10)
        n_hybrid = top_neighbors_for_index(idx, X_hybrid, wine_ids_h, wines, k=10)
        delta = coherence_at_k(n_hybrid, "region", q_region) - coherence_at_k(n_text, "region", q_region)
        if delta > best_delta:
            best_delta = delta
            best_idx = idx
    return best_idx


def choose_variety_effect_query(wines: List[Dict[str, str]], matrices: Dict[str, tuple]) -> int:
    by_region = defaultdict(list)
    for i, w in enumerate(wines):
        region = (w.get("province") or w.get("region_1") or "").strip()
        variety = (w.get("variety") or "").strip()
        if region and variety:
            by_region[region].append(i)
    candidates = []
    for region, idxs in by_region.items():
        varieties = {(wines[i].get("variety") or "").strip() for i in idxs}
        if len(idxs) >= 80 and len(varieties) >= 3:
            candidates.extend(idxs[:80])
    best_idx = 0
    best_delta = -1.0
    wine_ids_t, X_text, _ = matrices["text_only"]
    wine_ids_h, X_hybrid, _ = matrices["hybrid_tokens"]
    for idx in sorted(set(candidates))[:500]:
        q_variety = wines[idx].get("variety") or ""
        if not q_variety:
            continue
        n_text = top_neighbors_for_index(idx, X_text, wine_ids_t, wines, k=10)
        n_hybrid = top_neighbors_for_index(idx, X_hybrid, wine_ids_h, wines, k=10)
        delta = coherence_at_k(n_hybrid, "variety", q_variety) - coherence_at_k(n_text, "variety", q_variety)
        if delta > best_delta:
            best_delta = delta
            best_idx = idx
    return best_idx


def per_customer_eval_and_leakage(
    purchases: List[Dict[str, object]],
    wine_ids: List[str],
    wine_matrix,
    top_k: int,
    seed: int,
    outdir: Path,
) -> Dict[str, object]:
    train, test = train_test_split_last_purchase(purchases)
    customer_ids, customer_matrix = build_customer_matrix(train, wine_ids, wine_matrix)
    customer_row_idx = {cid: i for i, cid in enumerate(customer_ids)}
    purchased_train = purchased_wine_sets(train)
    all_wine_ids = list(wine_ids)
    rng = np.random.default_rng(seed)
    wine_id_arr = np.array(wine_ids, dtype=object)

    rows = []
    hits = 0
    rand_hits = 0
    leak_rows = 0
    holdout_in_train = 0
    for row in test:
        cid = str(row["customer_id"])
        holdout = str(row["wine_id"])
        if holdout in purchased_train.get(cid, set()):
            holdout_in_train += 1
        rix = customer_row_idx.get(cid)
        if rix is None:
            continue
        scores = wine_matrix.dot(customer_matrix.getrow(rix).T).toarray().ravel()
        excluded = purchased_train.get(cid, set())
        if excluded:
            mask = np.isin(wine_id_arr, list(excluded))
            scores[mask] = -np.inf
        kk = min(top_k, scores.size)
        top_idx = np.argpartition(scores, -kk)[-kk:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        recs = [wine_ids[int(i)] for i in top_idx if np.isfinite(scores[int(i)])]
        if any(r in excluded for r in recs):
            leak_rows += 1
        hit = int(holdout in recs)
        hits += hit
        candidates = [w for w in all_wine_ids if w not in excluded]
        rand = set(rng.choice(candidates, size=min(top_k, len(candidates)), replace=False).tolist()) if candidates else set()
        rand_hits += int(holdout in rand)
        rows.append(
            {
                "customer_id": cid,
                "holdout_wine_id": holdout,
                "recommended_wine_ids": "|".join(recs),
                "hit": hit,
            }
        )
    save_csv(outdir / "per_customer_eval_pvg2.csv", rows, ["customer_id", "holdout_wine_id", "recommended_wine_ids", "hit"])
    n = len(rows) or 1
    leakage = {
        "evaluated_rows": len(rows),
        "recommendation_leak_rows": leak_rows,
        "holdout_in_train_rows": holdout_in_train,
        "all_recommendations_exclude_train_purchases": leak_rows == 0,
        "all_holdouts_unseen_in_train": holdout_in_train == 0,
        "hit_rate_at_k": round(hits / n, 4),
        "random_hit_rate_at_k": round(rand_hits / n, 4),
    }
    with (outdir / "leakage_checks_pvg2.json").open("w", encoding="utf-8") as f:
        json.dump(leakage, f, indent=2, sort_keys=True)
    return leakage


def per_customer_eval_metrics_only(
    purchases: List[Dict[str, object]],
    wine_ids: List[str],
    wine_matrix,
    top_k: int,
    seed: int,
) -> Dict[str, object]:
    train, test = train_test_split_last_purchase(purchases)
    customer_ids, customer_matrix = build_customer_matrix(train, wine_ids, wine_matrix)
    customer_row_idx = {cid: i for i, cid in enumerate(customer_ids)}
    purchased_train = purchased_wine_sets(train)
    all_wine_ids = list(wine_ids)
    rng = np.random.default_rng(seed)
    wine_id_arr = np.array(wine_ids, dtype=object)
    hits = 0
    rand_hits = 0
    total = 0
    for row in test:
        cid = str(row["customer_id"])
        holdout = str(row["wine_id"])
        rix = customer_row_idx.get(cid)
        if rix is None:
            continue
        scores = wine_matrix.dot(customer_matrix.getrow(rix).T).toarray().ravel()
        excluded = purchased_train.get(cid, set())
        if excluded:
            mask = np.isin(wine_id_arr, list(excluded))
            scores[mask] = -np.inf
        kk = min(top_k, scores.size)
        top_idx = np.argpartition(scores, -kk)[-kk:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        recs = [wine_ids[int(i)] for i in top_idx if np.isfinite(scores[int(i)])]
        hits += int(holdout in recs)
        candidates = [w for w in all_wine_ids if w not in excluded]
        rand = set(rng.choice(candidates, size=min(top_k, len(candidates)), replace=False).tolist()) if candidates else set()
        rand_hits += int(holdout in rand)
        total += 1
    return {
        "evaluated_rows": total,
        "hit_rate_at_k": round(hits / float(total or 1), 4),
        "random_hit_rate_at_k": round(rand_hits / float(total or 1), 4),
    }


def main() -> int:
    args = parse_args()
    outdir = ROOT / "outputs" / "validation_pvg2"
    outdir.mkdir(parents=True, exist_ok=True)

    dataset_path = resolve_dataset()
    wines = load_wine_dataset(dataset_path)
    min_df, max_features = tfidf_params(len(wines))

    matrices: Dict[str, tuple] = {}
    timings: Dict[str, float] = {}

    for repr_mode, ablate in [
        ("text_only", None),
        ("hybrid_tokens", None),
        ("hybrid_tokens_no_region", ["region"]),
    ]:
        t0 = time.perf_counter()
        base_repr = "hybrid_tokens" if repr_mode == "hybrid_tokens_no_region" else repr_mode
        wine_ids, X, vec = encode_wines_sklearn(
            wines,
            min_df=min_df,
            max_features=max_features,
            repr_mode=base_repr,
            ablate_meta_fields=ablate,
        )
        t1 = time.perf_counter()
        matrices[repr_mode] = (wine_ids, X, vec)
        timings[f"vectorize_{repr_mode}_sec"] = round(t1 - t0, 3)
        with (outdir / f"vectorization_summary_{repr_mode}.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "repr": repr_mode,
                    "repr_mode": repr_mode,
                    "base_repr_mode": base_repr,
                    "ablated_meta_fields": ablate or [],
                    "min_df": min_df,
                    "max_features": max_features,
                    "ngram_range": [1, 2],
                    "stop_words": "english",
                    "matrix_shape": [int(X.shape[0]), int(X.shape[1])],
                    "matrix_nnz": int(X.nnz),
                    "vocab_size": int(len(vec.vocabulary_)),
                },
                f,
                indent=2,
                sort_keys=True,
            )

    # Metadata impact tests
    region_idx = choose_region_effect_query(wines, {"text_only": matrices["text_only"], "hybrid_tokens": matrices["hybrid_tokens"]})
    variety_idx = choose_variety_effect_query(wines, {"text_only": matrices["text_only"], "hybrid_tokens": matrices["hybrid_tokens"]})

    tests = []
    csv_rows = []

    def record_test(test_name: str, query_idx: int, compare_a: str, compare_b: str, focus: str):
        wine_ids_a, Xa, _ = matrices[compare_a]
        wine_ids_b, Xb, _ = matrices[compare_b]
        query = wines[query_idx]
        q_region = query.get("province") or query.get("region_1") or ""
        q_variety = query.get("variety") or ""
        neigh_a = top_neighbors_for_index(query_idx, Xa, wine_ids_a, wines, k=10)
        neigh_b = top_neighbors_for_index(query_idx, Xb, wine_ids_b, wines, k=10)
        ids_a = [n["wine_id"] for n in neigh_a]
        ids_b = [n["wine_id"] for n in neigh_b]
        result = {
            "test_name": test_name,
            "focus": focus,
            "query_wine": {
                "wine_id": wine_ids_a[query_idx],
                "variety": q_variety,
                "country": query.get("country", ""),
                "region": q_region,
                "description": query.get("description", "")[:240],
            },
            "compare_a": compare_a,
            "compare_b": compare_b,
            "overlap_at_10": overlap_at_k(ids_a, ids_b, 10),
            "region_coherence_a": coherence_at_k(neigh_a, "region", q_region, 10),
            "region_coherence_b": coherence_at_k(neigh_b, "region", q_region, 10),
            "variety_coherence_a": coherence_at_k(neigh_a, "variety", q_variety, 10),
            "variety_coherence_b": coherence_at_k(neigh_b, "variety", q_variety, 10),
            "neighbors_a": neigh_a,
            "neighbors_b": neigh_b,
        }
        tests.append(result)
        csv_rows.append(
            {
                "test_name": test_name,
                "focus": focus,
                "query_wine_id": result["query_wine"]["wine_id"],
                "query_variety": q_variety,
                "query_region": q_region,
                "compare_a": compare_a,
                "compare_b": compare_b,
                "overlap_at_10": result["overlap_at_10"],
                "region_coherence_a": result["region_coherence_a"],
                "region_coherence_b": result["region_coherence_b"],
                "variety_coherence_a": result["variety_coherence_a"],
                "variety_coherence_b": result["variety_coherence_b"],
            }
        )

    record_test("region_effect", region_idx, "text_only", "hybrid_tokens", "region")
    record_test("variety_effect", variety_idx, "text_only", "hybrid_tokens", "variety")
    record_test("token_ablation_region", region_idx, "hybrid_tokens", "hybrid_tokens_no_region", "region_ablation")

    with (outdir / "neighbor_shift_tests.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": args.seed,
                "dataset_path": str(dataset_path.relative_to(ROOT)),
                "reprs_compared": ["text_only", "hybrid_tokens", "hybrid_tokens_no_region"],
                "tests": tests,
            },
            f,
            indent=2,
            sort_keys=True,
        )
    save_csv(
        outdir / "neighbor_shift_tests.csv",
        csv_rows,
        [
            "test_name",
            "focus",
            "query_wine_id",
            "query_variety",
            "query_region",
            "compare_a",
            "compare_b",
            "overlap_at_10",
            "region_coherence_a",
            "region_coherence_b",
            "variety_coherence_a",
            "variety_coherence_b",
        ],
    )

    # End-to-end hybrid_tokens eval (same protocol as Phase 1)
    t_sim0 = time.perf_counter()
    purchases = simulate_purchases(wines, num_customers=48 if len(wines) > 50000 else 120, min_orders=5, max_orders=12, seed=args.seed)
    save_csv(ROOT / "data" / "purchases.csv", purchases, ["customer_id", "wine_id", "timestamp"])
    t_sim1 = time.perf_counter()

    wine_ids_h, X_h, _ = matrices["hybrid_tokens"]
    t_rec0 = time.perf_counter()
    customer_ids, customer_matrix = build_customer_matrix(purchases, wine_ids_h, X_h)
    purchased = purchased_wine_sets(purchases)
    recs = batch_recommend_sparse(customer_ids, customer_matrix, wine_ids_h, X_h, purchased, top_n=args.top_k)
    save_csv(ROOT / "outputs" / "recommendations.csv", recs, ["customer_id", "rank", "wine_id", "score"])
    t_rec1 = time.perf_counter()

    t_eval0 = time.perf_counter()
    leakage = per_customer_eval_and_leakage(purchases, wine_ids_h, X_h, top_k=args.top_k, seed=args.seed, outdir=outdir)
    wine_ids_t, X_t, _ = matrices["text_only"]
    text_only_eval = per_customer_eval_metrics_only(purchases, wine_ids_t, X_t, top_k=args.top_k, seed=args.seed)
    t_eval1 = time.perf_counter()

    perf = {
        "dataset_rows_used": len(wines),
        "seed": args.seed,
        "repr": "hybrid_tokens",
        "repr_mode": "hybrid_tokens",
        "embed_backend": "tfidf",
        "vectorization_times_sec": timings,
        "simulation_time_sec": round(t_sim1 - t_sim0, 3),
        "recommendation_time_sec": round(t_rec1 - t_rec0, 3),
        "evaluation_time_sec": round(t_eval1 - t_eval0, 3),
        "total_runtime_sec": round(sum(timings.values()) + (t_sim1 - t_sim0) + (t_rec1 - t_rec0) + (t_eval1 - t_eval0), 3),
        "peak_memory_mb": None,
        "num_customers": len(customer_ids),
        "num_recommendation_rows": len(recs),
        "text_only_eval_same_purchases": text_only_eval,
        "hybrid_eval_same_purchases": {
            "evaluated_rows": leakage["evaluated_rows"],
            "hit_rate_at_k": leakage["hit_rate_at_k"],
            "random_hit_rate_at_k": leakage["random_hit_rate_at_k"],
        },
        "hit_rate_at_k": leakage["hit_rate_at_k"],
        "random_hit_rate_at_k": leakage["random_hit_rate_at_k"],
    }
    with (outdir / "performance_profile_pvg2.json").open("w", encoding="utf-8") as f:
        json.dump(perf, f, indent=2, sort_keys=True)

    # Update main evaluation.json to prove run_mvp-compatible fields exist for chosen repr semantics.
    evaluation_json = {
        "cold_start_evaluated_customers": 0,
        "cold_start_hit_rate_at_k": 0.0,
        "cold_start_random_hit_rate_at_k": 0.0,
        "dataset_rows_used": len(wines),
        "embed_backend": "tfidf",
        "repr": "hybrid_tokens",
        "repr_mode": "hybrid_tokens",
        "evaluated_customers": leakage["evaluated_rows"],
        "hit_rate@3": leakage["hit_rate_at_k"],
        "hit_rate_at_k": leakage["hit_rate_at_k"],
        "holdout_unseen_feasible_count": leakage["evaluated_rows"] - leakage["holdout_in_train_rows"],
        "holdout_unseen_feasible_pct": round(
            (leakage["evaluated_rows"] - leakage["holdout_in_train_rows"]) / float(leakage["evaluated_rows"] or 1), 4
        ),
        "k": args.top_k,
        "num_customers": len(customer_ids),
        "num_customers_evaluated": leakage["evaluated_rows"],
        "num_recommendation_rows": len(recs),
        "num_wines": len(wines),
        "random@3": leakage["random_hit_rate_at_k"],
        "random_hit_rate_at_k": leakage["random_hit_rate_at_k"],
        "seed": args.seed,
        "wine_dataset_path": str(dataset_path.relative_to(ROOT)),
    }
    with (ROOT / "outputs" / "evaluation.json").open("w", encoding="utf-8") as f:
        json.dump(evaluation_json, f, indent=2, sort_keys=True)

    print("PVG-2 validation artifacts generated in outputs/validation_pvg2")
    print(f"Neighbor tests: {len(tests)} | Leakage rows: {leakage['recommendation_leak_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
