"""Customer preference profile builder."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from embed import SparseVector, average_sparse_vectors

try:
    import numpy as np
    from scipy.sparse import csr_matrix, vstack
    from sklearn.preprocessing import normalize
except Exception:  # pragma: no cover - optional fast path imports
    np = None
    csr_matrix = None  # type: ignore[assignment]
    vstack = None  # type: ignore[assignment]
    normalize = None  # type: ignore[assignment]


def build_customer_vectors(
    purchases: List[Dict[str, object]],
    wine_vectors: Dict[str, SparseVector],
) -> Dict[str, SparseVector]:
    per_customer: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for p in purchases:
        customer_id = str(p["customer_id"])
        wine_id = str(p["wine_id"])
        per_customer[customer_id][wine_id] += 1.0

    customer_vectors: Dict[str, SparseVector] = {}
    for customer_id, wine_weights in per_customer.items():
        weighted = []
        for wine_id, weight in wine_weights.items():
            vec = wine_vectors.get(wine_id)
            if vec:
                weighted.append((vec, weight))
        customer_vectors[customer_id] = average_sparse_vectors(weighted)
    return customer_vectors


def purchased_wine_sets(purchases: List[Dict[str, object]]) -> Dict[str, set]:
    out: Dict[str, set] = defaultdict(set)
    for p in purchases:
        out[str(p["customer_id"])].add(str(p["wine_id"]))
    return out


def build_customer_matrix(
    purchases: List[Dict[str, object]],
    wine_ids: List[str],
    wine_matrix: "csr_matrix",
) -> Tuple[List[str], "csr_matrix"]:
    if csr_matrix is None or np is None or vstack is None or normalize is None:
        raise RuntimeError("scipy/sklearn are required for sparse customer matrix profiles")

    wine_index = {wine_id: idx for idx, wine_id in enumerate(wine_ids)}
    per_customer: Dict[str, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for p in purchases:
        customer_id = str(p["customer_id"])
        wine_id = str(p["wine_id"])
        idx = wine_index.get(wine_id)
        if idx is None:
            continue
        per_customer[customer_id][idx] += 1.0

    customer_ids = sorted(per_customer.keys())
    rows = []
    for customer_id in customer_ids:
        weights = per_customer[customer_id]
        row = None
        total = 0.0
        for wine_idx, weight in weights.items():
            contrib = wine_matrix.getrow(wine_idx).multiply(weight)
            row = contrib if row is None else (row + contrib)
            total += weight
        if row is None:
            row = csr_matrix((1, wine_matrix.shape[1]), dtype=wine_matrix.dtype)
        elif total > 0:
            row = row.multiply(1.0 / total)
        rows.append(row)
    customer_matrix = vstack(rows).tocsr() if rows else csr_matrix((0, wine_matrix.shape[1]), dtype=wine_matrix.dtype)
    customer_matrix = normalize(customer_matrix, norm="l2", copy=False)
    return customer_ids, customer_matrix
