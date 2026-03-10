"""Deterministic taste profile extraction and similarity for PVG-3.1."""

from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

from taste_taxonomy_v1 import TASTE_DIMENSIONS_V1, TASTE_TAXONOMY_V1


def _normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalized_for_phrase_match(text: str) -> str:
    # Convert punctuation to spaces, hyphens to spaces to catch "full-bodied".
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return f" {text} "


def _tokens(text: str) -> List[str]:
    norm = _normalize_text(text)
    return re.findall(r"[a-z0-9]+", norm)


def _default_profile() -> Dict[str, float]:
    return {dim: 0.0 for dim in TASTE_DIMENSIONS_V1}


def extract_taste_profile_with_evidence(text: str) -> Dict[str, object]:
    """Return deterministic taste profile + matched descriptor evidence."""
    token_list = _tokens(text)
    token_counts: Dict[str, int] = {}
    for t in token_list:
        token_counts[t] = token_counts.get(t, 0) + 1
    phrase_text = _normalized_for_phrase_match(text)

    raw_counts = {dim: 0 for dim in TASTE_DIMENSIONS_V1}
    matched_terms: Dict[str, List[str]] = {dim: [] for dim in TASTE_DIMENSIONS_V1}

    for item in TASTE_TAXONOMY_V1:
        dim = item["dimension"]
        for kw in item.get("keywords", []):
            normalized_kw = kw.replace("_", " ").lower()
            if " " in normalized_kw:
                if f" {normalized_kw} " in phrase_text:
                    raw_counts[dim] += 1
                    matched_terms[dim].append(normalized_kw)
            elif token_counts.get(normalized_kw, 0) > 0:
                raw_counts[dim] += 1
                matched_terms[dim].append(normalized_kw)
        for phrase in item.get("phrases", []):
            normalized_phrase = phrase.lower().replace("_", " ")
            if f" {normalized_phrase} " in phrase_text:
                raw_counts[dim] += 1
                matched_terms[dim].append(normalized_phrase)

    # Minimal high-value heuristics (v1)
    heuristics = [
        ("body_full", [" full bodied ", " full body "]),
        ("body_light", [" light bodied ", " light body "]),
        ("tannin", [" high tannin ", " firm tannins "]),
        ("acidity", [" crisp acidity "]),
        ("sweetness", [" off dry ", " off dry ", " sweet "]),
    ]
    for dim, patterns in heuristics:
        for pattern in patterns:
            if pattern in phrase_text:
                raw_counts[dim] += 1
                matched_terms[dim].append(pattern.strip())

    scores = _default_profile()
    for item in TASTE_TAXONOMY_V1:
        dim = item["dimension"]
        k = max(1, int(item.get("k", 2)))
        scores[dim] = round(min(1.0, raw_counts[dim] / float(k)), 4)

    top_descriptors = []
    for dim, terms in matched_terms.items():
        if not terms:
            continue
        term_counts: Dict[str, int] = {}
        for t in terms:
            term_counts[t] = term_counts.get(t, 0) + 1
        for term, count in sorted(term_counts.items(), key=lambda x: (-x[1], x[0])):
            top_descriptors.append({"dimension": dim, "term": term, "count": count})
    top_descriptors = top_descriptors[:20]

    top_dimensions = [
        dim for dim, score in sorted(scores.items(), key=lambda x: (-x[1], x[0])) if score > 0
    ][:3]

    return {
        "scores": scores,
        "raw_counts": raw_counts,
        "matched_terms": {k: sorted(v) for k, v in matched_terms.items() if v},
        "top_descriptors": top_descriptors,
        "top_dimensions": top_dimensions,
    }


def extract_taste_profile(text: str) -> Dict[str, float]:
    return extract_taste_profile_with_evidence(text)["scores"]  # type: ignore[index]


def _vectorize_profile(profile: Dict[str, float]) -> List[float]:
    return [float(profile.get(dim, 0.0)) for dim in TASTE_DIMENSIONS_V1]


def taste_profile_similarity(p1: Dict[str, float], p2: Dict[str, float]) -> float:
    v1 = _vectorize_profile(p1)
    v2 = _vectorize_profile(p2)
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0 or n2 == 0:
        return 0.0
    return round(dot / (n1 * n2), 4)


def compare_taste_profiles(
    p1: Dict[str, object],
    p2: Dict[str, object],
) -> Dict[str, object]:
    s1 = p1["scores"]  # type: ignore[index]
    s2 = p2["scores"]  # type: ignore[index]
    sim = taste_profile_similarity(s1, s2)  # type: ignore[arg-type]
    top1 = set(p1.get("top_dimensions", [])[:3])  # type: ignore[index]
    top2 = set(p2.get("top_dimensions", [])[:3])  # type: ignore[index]
    shared_dims = sorted(top1 & top2)
    terms1 = set()
    for dim_terms in p1.get("matched_terms", {}).values():  # type: ignore[union-attr]
        terms1.update(dim_terms)
    terms2 = set()
    for dim_terms in p2.get("matched_terms", {}).values():  # type: ignore[union-attr]
        terms2.update(dim_terms)
    shared_keywords = sorted(list(terms1 & terms2))[:12]
    return {
        "profile_similarity": sim,
        "shared_top_dimensions": shared_dims,
        "shared_keywords": shared_keywords,
    }


def top_dimensions_from_scores(profile: Dict[str, float], top_n: int = 3) -> List[str]:
    return [d for d, s in sorted(profile.items(), key=lambda x: (-x[1], x[0])) if s > 0][:top_n]

