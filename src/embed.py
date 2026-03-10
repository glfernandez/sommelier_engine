"""Simple TF-IDF encoder using sparse dict vectors (stdlib only)."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from preprocess import build_text_for_vectorizer, tokenize

try:
    import numpy as np
    from scipy.sparse import csr_matrix, save_npz
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception:  # pragma: no cover - optional fast path imports
    np = None
    csr_matrix = None  # type: ignore[assignment]
    save_npz = None  # type: ignore[assignment]
    TfidfVectorizer = None  # type: ignore[assignment]


SparseVector = Dict[str, float]


def _compute_idf(
    docs_tokens: List[List[str]],
    min_df: int = 1,
    max_features: int | None = None,
) -> Dict[str, float]:
    df: Dict[str, int] = defaultdict(int)
    tf: Dict[str, int] = defaultdict(int)
    total_docs = len(docs_tokens)
    for tokens in docs_tokens:
        for term, count in Counter(tokens).items():
            tf[term] += count
        for term in set(tokens):
            df[term] += 1
    terms = [t for t, count in df.items() if count >= max(1, min_df)]
    if max_features is not None and len(terms) > max_features:
        terms.sort(key=lambda t: (tf[t], df[t], t), reverse=True)
        terms = terms[:max_features]
    selected = set(terms)
    return {
        term: math.log((1 + total_docs) / (1 + count)) + 1.0
        for term, count in df.items()
        if term in selected
    }


def _tfidf_vector(tokens: List[str], idf: Dict[str, float]) -> SparseVector:
    counts = Counter(tokens)
    total = sum(counts.values()) or 1
    vec: SparseVector = {}
    for term, count in counts.items():
        vec[term] = (count / total) * idf.get(term, 0.0)
    return vec


def encode_wines(
    wines: List[Dict[str, str]],
    *,
    min_df: int = 2,
    max_features: int = 20000,
    repr_mode: str = "text_only",
) -> Tuple[Dict[str, SparseVector], Dict[str, float]]:
    docs_tokens = [tokenize(build_text_for_vectorizer(w, repr_mode=repr_mode)) for w in wines]
    idf = _compute_idf(docs_tokens, min_df=min_df, max_features=max_features)
    vectors: Dict[str, SparseVector] = {}
    for wine, tokens in zip(wines, docs_tokens):
        vectors[wine["wine_id"]] = _tfidf_vector(tokens, idf)
    return vectors, idf


def encode_wines_sklearn(
    wines: List[Dict[str, str]],
    *,
    min_df: int = 5,
    max_features: int = 25000,
    repr_mode: str = "text_only",
    ablate_meta_fields: List[str] | None = None,
) -> Tuple[List[str], "csr_matrix", "TfidfVectorizer"]:
    if TfidfVectorizer is None:
        raise RuntimeError("scikit-learn fast path is unavailable; install sklearn/scipy/numpy")
    texts = [
        build_text_for_vectorizer(w, repr_mode=repr_mode, ablate_meta_fields=ablate_meta_fields)
        for w in wines
    ]
    wine_ids = [str(w["wine_id"]) for w in wines]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        min_df=min_df,
        max_features=max_features,
        ngram_range=(1, 2),
        norm="l2",
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    return wine_ids, matrix.tocsr(), vectorizer


def cosine_similarity(a: SparseVector, b: SparseVector) -> float:
    if not a or not b:
        return 0.0
    # Iterate on the smaller vector for efficiency.
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b.get(term, 0.0) for term, val in a.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def save_vectors_json(
    path: Path,
    vectors: Dict[str, SparseVector],
    *,
    vocab_size: int | None = None,
    preview_limit: int = 2000,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(vectors) > preview_limit:
        preview_items = list(vectors.items())[:preview_limit]
        payload = {
            "format": "sparse_tfidf_preview",
            "num_vectors": len(vectors),
            "vocab_size": vocab_size,
            "preview_limit": preview_limit,
            "vectors_preview": {wine_id: vec for wine_id, vec in preview_items},
        }
    else:
        payload = vectors
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def save_sparse_matrix_artifacts(
    matrix_path: Path,
    matrix: "csr_matrix",
    wine_ids: List[str],
    vocab: Dict[str, int],
    metadata_path: Path | None = None,
) -> None:
    if save_npz is None:
        raise RuntimeError("scipy is required to save sparse matrix artifacts")
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(matrix_path, matrix)
    if metadata_path is not None:
        payload = {
            "format": "sklearn_tfidf_csr",
            "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
            "num_nonzero": int(matrix.nnz),
            "wine_ids_preview": wine_ids[:50],
            "vocab_size": len(vocab),
        }
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)


def average_sparse_vectors(weighted_vectors: Iterable[Tuple[SparseVector, float]]) -> SparseVector:
    accum: Dict[str, float] = defaultdict(float)
    total_weight = 0.0
    for vec, weight in weighted_vectors:
        if weight <= 0:
            continue
        total_weight += weight
        for term, value in vec.items():
            accum[term] += value * weight
    if total_weight == 0:
        return {}
    return {term: value / total_weight for term, value in accum.items()}
