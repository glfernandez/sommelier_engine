"""Recommendation engine (cosine similarity ranking)."""

from __future__ import annotations

from typing import Dict, List, Sequence

from embed import SparseVector, cosine_similarity

try:
    import numpy as np
except Exception:  # pragma: no cover - optional fast path imports
    np = None  # type: ignore[assignment]


def recommend_for_customer(
    customer_vector: SparseVector,
    wine_vectors: Dict[str, SparseVector],
    exclude_wine_ids: Sequence[str],
    top_n: int = 3,
) -> List[Dict[str, object]]:
    excluded = set(str(w) for w in exclude_wine_ids)
    scored: List[Dict[str, object]] = []
    for wine_id, wine_vec in wine_vectors.items():
        if wine_id in excluded:
            continue
        score = cosine_similarity(customer_vector, wine_vec)
        scored.append({"wine_id": wine_id, "score": round(score, 6)})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_n]


def batch_recommend(
    customer_vectors: Dict[str, SparseVector],
    wine_vectors: Dict[str, SparseVector],
    purchased: Dict[str, set],
    top_n: int = 3,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for customer_id, customer_vec in customer_vectors.items():
        recs = recommend_for_customer(
            customer_vector=customer_vec,
            wine_vectors=wine_vectors,
            exclude_wine_ids=sorted(purchased.get(customer_id, set())),
            top_n=top_n,
        )
        for rank, rec in enumerate(recs, start=1):
            rows.append(
                {
                    "customer_id": customer_id,
                    "rank": rank,
                    "wine_id": rec["wine_id"],
                    "score": rec["score"],
                }
            )
    return rows


def _top_k_indices(scores: "np.ndarray", k: int) -> List[int]:
    if np is None or scores.size == 0 or k <= 0:
        return []
    k = min(k, scores.size)
    idx = np.argpartition(scores, -k)[-k:]
    idx = idx[np.argsort(scores[idx])[::-1]]
    return [int(i) for i in idx]


def batch_recommend_sparse(
    customer_ids: List[str],
    customer_matrix,
    wine_ids: List[str],
    wine_matrix,
    purchased: Dict[str, set],
    top_n: int = 3,
) -> List[Dict[str, object]]:
    if np is None:
        raise RuntimeError("numpy is required for sparse recommendation fast path")
    rows: List[Dict[str, object]] = []
    wine_id_arr = np.array(wine_ids, dtype=object)
    for row_idx, customer_id in enumerate(customer_ids):
        customer_vec = customer_matrix.getrow(row_idx)
        scores = wine_matrix.dot(customer_vec.T).toarray().ravel()
        if scores.size == 0:
            continue
        excluded = purchased.get(customer_id, set())
        if excluded:
            mask = np.isin(wine_id_arr, list(excluded))
            scores[mask] = -np.inf
        top_idx = _top_k_indices(scores, top_n)
        for rank, idx in enumerate(top_idx, start=1):
            score = float(scores[idx])
            if not np.isfinite(score):
                continue
            rows.append(
                {
                    "customer_id": customer_id,
                    "rank": rank,
                    "wine_id": str(wine_ids[idx]),
                    "score": round(score, 6),
                }
            )
    return rows
