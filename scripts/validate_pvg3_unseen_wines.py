#!/usr/bin/env python3
"""PVG-3 unseen wine grounding validation using curated external notes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from embed import encode_wines_sklearn
from preprocess import build_text_for_vectorizer, load_wine_dataset, tokenize
from taste_profile import compare_taste_profiles, extract_taste_profile_with_evidence


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PVG-3 unseen wine grounding validator")
    p.add_argument("--repr", dest="repr_mode", choices=["text_only", "hybrid_tokens"], default="hybrid_tokens")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--input", default="data/pvg3_unseen_wines.csv")
    return p.parse_args()


def resolve_catalog() -> Path:
    for path in [ROOT / "data" / "wine_reviews.csv", ROOT / "data" / "sample_wine_reviews.csv"]:
        if path.exists():
            return path
    raise FileNotFoundError("Missing catalog dataset")


def tfidf_params(n_rows: int) -> tuple[int, int]:
    return (2, 12000) if n_rows < 10000 else (5, 25000)


def load_unseen_queries(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def keyword_set(text: str) -> set[str]:
    return set(tokenize(text))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b) or 1)


def top_k_neighbors(query_vec, wine_matrix, k: int) -> np.ndarray:
    scores = wine_matrix.dot(query_vec.T).toarray().ravel()
    if scores.size == 0:
        return np.array([], dtype=int), scores
    kk = min(k, scores.size)
    idx = np.argpartition(scores, -kk)[-kk:]
    idx = idx[np.argsort(scores[idx])[::-1]]
    return idx, scores


def main() -> int:
    args = parse_args()
    outdir = ROOT / "outputs" / "validation_pvg3"
    outdir.mkdir(parents=True, exist_ok=True)

    catalog_path = resolve_catalog()
    catalog_wines = load_wine_dataset(catalog_path)
    unseen_queries = load_unseen_queries((ROOT / args.input).resolve() if not Path(args.input).is_absolute() else Path(args.input))
    min_df, max_features = tfidf_params(len(catalog_wines))

    t0 = time.perf_counter()
    wine_ids, wine_matrix, vectorizer = encode_wines_sklearn(
        catalog_wines,
        min_df=min_df,
        max_features=max_features,
        repr_mode=args.repr_mode,
    )
    t1 = time.perf_counter()

    rows_out: List[Dict[str, object]] = []
    examples: List[Dict[str, object]] = []
    rating_template_rows: List[Dict[str, object]] = []
    feature_names = np.array(vectorizer.get_feature_names_out(), dtype=object)

    for q in unseen_queries:
        query_profile = extract_taste_profile_with_evidence(q.get("description", ""))
        query_wine = {
            "text": q.get("description", ""),
            "description": q.get("description", ""),
            "variety": q.get("variety", ""),
            "country": q.get("country", ""),
            "province": q.get("region", ""),
            "region_1": q.get("region", ""),
            "title": q.get("wine_name", ""),
        }
        text_for_vectorizer = build_text_for_vectorizer(query_wine, repr_mode=args.repr_mode)
        query_vec = vectorizer.transform([text_for_vectorizer]).tocsr()
        nn_idx, scores = top_k_neighbors(query_vec, wine_matrix, args.top_k)
        q_keywords = keyword_set(q.get("description", ""))

        recos = []
        keyword_overlaps = []
        for idx in nn_idx.tolist():
            wine = catalog_wines[int(idx)]
            rec_profile = extract_taste_profile_with_evidence(wine.get("description", ""))
            prof_cmp = compare_taste_profiles(query_profile, rec_profile)
            w_keywords = keyword_set(wine.get("description", ""))
            overlap = jaccard(q_keywords, w_keywords)
            keyword_overlaps.append(overlap)
            recos.append(
                {
                    "wine_id": wine_ids[int(idx)],
                    "title": wine.get("title", ""),
                    "variety": wine.get("variety", ""),
                    "country": wine.get("country", ""),
                    "region": wine.get("province") or wine.get("region_1") or "",
                    "score": round(float(scores[int(idx)]), 6),
                    "keyword_overlap_jaccard": round(overlap, 4),
                    "taste_profile": rec_profile["scores"],
                    "taste_top_dimensions": rec_profile["top_dimensions"],
                    "profile_similarity": prof_cmp["profile_similarity"],
                    "shared_top_dimensions": prof_cmp["shared_top_dimensions"],
                    "shared_keywords": prof_cmp["shared_keywords"],
                    "matching_keywords": sorted(list(q_keywords & w_keywords))[:12],
                }
            )

        avg_overlap = round(float(np.mean(keyword_overlaps)) if keyword_overlaps else 0.0, 4)
        top1_overlap = round(keyword_overlaps[0], 4) if keyword_overlaps else 0.0
        top_10_recos_str = " | ".join(
            [f"{r['wine_id']}::{r['title']}::{r['score']}" for r in recos]
        )

        row = {
            "external_wine_name": q.get("wine_name", ""),
            "source_url": q.get("source_url") or q.get("source") or "",
            "extracted_notes": q.get("description", ""),
            "top_10_recos": top_10_recos_str,
            "query_taste_profile_json": json.dumps(query_profile["scores"], sort_keys=True),
            "query_top_dimensions": "|".join(query_profile["top_dimensions"]),
            "avg_keyword_overlap_jaccard": avg_overlap,
            "top1_keyword_overlap_jaccard": top1_overlap,
            "human_rating_1_5": "",
            "human_notes": "",
        }
        for i in range(10):
            rec = recos[i] if i < len(recos) else None
            ii = i + 1
            row[f"rec_{ii}_wine_id"] = rec["wine_id"] if rec else ""
            row[f"rec_{ii}_title"] = rec["title"] if rec else ""
            row[f"rec_{ii}_score"] = rec["score"] if rec else ""
            row[f"rec_{ii}_taste_profile_json"] = json.dumps(rec["taste_profile"], sort_keys=True) if rec else ""
            row[f"rec_{ii}_profile_sim"] = rec["profile_similarity"] if rec else ""
            row[f"rec_{ii}_shared_top_dims"] = "|".join(rec["shared_top_dimensions"]) if rec else ""
            row[f"rec_{ii}_shared_keywords"] = "|".join(rec["shared_keywords"]) if rec else ""
        rows_out.append(row)
        rating_template_rows.append(row.copy())
        examples.append(
            {
                "external_wine_name": q.get("wine_name", ""),
                "region": q.get("region", ""),
                "country": q.get("country", ""),
                "variety": q.get("variety", ""),
                "source_url": q.get("source_url") or q.get("source") or "",
                "repr_mode": args.repr_mode,
                "query_text_for_vectorizer": text_for_vectorizer,
                "query_keywords": sorted(list(q_keywords)),
                "query_taste_profile": query_profile["scores"],
                "query_top_dimensions": query_profile["top_dimensions"],
                "query_top_descriptors": query_profile["top_descriptors"],
                "top_10_recommendations": recos,
            }
        )

    # Token dominance sanity: compare metadata-token presence in top weighted query features
    token_prefixes = ("variety", "country", "region")
    token_dominance = []
    for ex in examples[:5]:
        qvec = vectorizer.transform([ex["query_text_for_vectorizer"]]).tocsr().getrow(0)
        if qvec.nnz == 0:
            continue
        order = np.argsort(qvec.data)[::-1][:15]
        top_terms = [str(feature_names[qvec.indices[i]]) for i in order]
        metadata_term_count = sum(1 for t in top_terms if any(t.startswith(prefix) for prefix in token_prefixes))
        token_dominance.append(
            {
                "external_wine_name": ex["external_wine_name"],
                "top_terms": top_terms,
                "metadata_term_count_top15": metadata_term_count,
                "description_term_count_top15": len(top_terms) - metadata_term_count,
            }
        )

    runtime = {
        "catalog_dataset_path": str(catalog_path.relative_to(ROOT)),
        "catalog_rows": len(catalog_wines),
        "unseen_query_rows": len(unseen_queries),
        "repr": args.repr_mode,
        "repr_mode": args.repr_mode,
        "embed_backend": "tfidf",
        "top_k": args.top_k,
        "vectorization_time_sec": round(t1 - t0, 3),
        "total_runtime_sec": round(time.perf_counter() - t0, 3),
        "tfidf_min_df": min_df,
        "tfidf_max_features": max_features,
        "matrix_shape": [int(wine_matrix.shape[0]), int(wine_matrix.shape[1])],
        "matrix_nnz": int(wine_matrix.nnz),
        "token_dominance_samples": token_dominance,
    }

    # Structured outputs
    with (outdir / "unseen_wine_examples.json").open("w", encoding="utf-8") as f:
        json.dump({"queries": examples, "runtime": runtime}, f, indent=2, sort_keys=True)
    with (outdir / "pvg3_runtime.json").open("w", encoding="utf-8") as f:
        json.dump(runtime, f, indent=2, sort_keys=True)
    with (outdir / "token_dominance_check.json").open("w", encoding="utf-8") as f:
        json.dump({"samples": token_dominance}, f, indent=2, sort_keys=True)

    with (outdir / "unseen_wine_grounding.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "external_wine_name",
            "source_url",
            "extracted_notes",
            "top_10_recos",
            "query_taste_profile_json",
            "query_top_dimensions",
            "avg_keyword_overlap_jaccard",
            "top1_keyword_overlap_jaccard",
            "human_rating_1_5",
            "human_notes",
        ]
        for i in range(1, 11):
            fieldnames.extend(
                [
                    f"rec_{i}_wine_id",
                    f"rec_{i}_title",
                    f"rec_{i}_score",
                    f"rec_{i}_taste_profile_json",
                    f"rec_{i}_profile_sim",
                    f"rec_{i}_shared_top_dims",
                    f"rec_{i}_shared_keywords",
                ]
            )
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print("PVG-3 artifacts generated in outputs/validation_pvg3")
    print(f"Queries: {len(unseen_queries)} | Catalog rows: {len(catalog_wines)} | Repr: {args.repr_mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
