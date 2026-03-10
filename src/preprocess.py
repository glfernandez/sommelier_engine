"""Text preprocessing and wine record normalization for the MVP."""

from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

STOPWORDS = {
    "a",
    "an",
    "and",
    "the",
    "with",
    "of",
    "on",
    "to",
    "in",
    "for",
    "by",
    "from",
    "is",
    "are",
    "this",
    "that",
    "it",
}


ALIASES = {
    "description": ["description", "notes", "tasting_notes"],
    "variety": ["variety", "grape", "grape_variety"],
    "country": ["country", "nation"],
    "points": ["points", "score", "rating"],
    "price": ["price", "cost"],
    "province": ["province", "region", "region_1", "appellation"],
    "region_1": ["region_1", "region", "appellation"],
    "title": ["title", "name", "wine_name"],
    "id": ["id", "wine_id", "sku_id"],
}


def _normalize_scalar(value: object) -> str:
    text = "" if value is None else str(value)
    return unicodedata.normalize("NFKC", text).strip()


def _is_missing(value: object) -> bool:
    text = _normalize_scalar(value).lower()
    return text in {"", "nan", "none", "null"}


def resolve_column_name(fieldnames: List[str], logical_name: str) -> Optional[str]:
    normalized = {(_normalize_scalar(name).lower()): name for name in fieldnames}
    for alias in ALIASES.get(logical_name, [logical_name]):
        if alias.lower() in normalized:
            return normalized[alias.lower()]
    return None


def normalize_text(text: str) -> str:
    text = _normalize_scalar(text)
    return re.sub(r"\s+", " ", text)


def clean_text(text: str, remove_punctuation: bool = False) -> str:
    text = normalize_text(text).lower()
    if remove_punctuation:
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    cleaned = clean_text(text, remove_punctuation=False).lower()
    tokens = re.findall(r"[a-z0-9]+", cleaned)
    return [t for t in tokens if t and t not in STOPWORDS]


def normalize_token_value(value: object, *, fallback: str = "unknown") -> str:
    text = _normalize_scalar(value).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or fallback


def region_for_metadata_token(wine: Dict[str, str]) -> str:
    # Phase 2A chooses province first, then region_1 as fallback.
    return wine.get("province") or wine.get("region_1") or ""


def build_text_for_vectorizer(
    wine: Dict[str, str],
    repr_mode: str = "text_only",
    *,
    ablate_meta_fields: Optional[Sequence[str]] = None,
) -> str:
    base = wine.get("text") or wine.get("clean_text") or wine.get("description") or ""
    if repr_mode == "text_only":
        return base
    if repr_mode != "hybrid_tokens":
        raise ValueError(f"Unsupported repr_mode: {repr_mode}")

    disabled = {f.lower() for f in (ablate_meta_fields or [])}
    tokens: List[str] = []
    if "variety" not in disabled:
        tokens.append(f"VARIETY={normalize_token_value(wine.get('variety'))}")
    if "country" not in disabled:
        tokens.append(f"COUNTRY={normalize_token_value(wine.get('country'))}")
    if "region" not in disabled:
        tokens.append(f"REGION={normalize_token_value(region_for_metadata_token(wine))}")
    # YEAR_BUCKET intentionally omitted in Phase 2A: no reliable vintage column in Kaggle source schema.
    return " ".join([base] + tokens).strip()


def _stable_wine_id(raw: Dict[str, str], resolved: Dict[str, Optional[str]]) -> str:
    id_col = resolved.get("id")
    if id_col:
        raw_id = _normalize_scalar(raw.get(id_col, ""))
        if not _is_missing(raw_id):
            return raw_id
    parts = []
    for key in ["description", "variety", "country", "province", "title"]:
        col = resolved.get(key)
        if col:
            parts.append(_normalize_scalar(raw.get(col, "")))
    digest = hashlib.sha1("||".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]


def get_dataset_schema(path: Path) -> Dict[str, object]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
    resolved = {key: resolve_column_name(fieldnames, key) for key in ALIASES}
    return {"fieldnames": fieldnames, "resolved": resolved}


def load_wine_dataset(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        resolved = {key: resolve_column_name(fieldnames, key) for key in ALIASES}
        rows = []
        seen_wine_ids: Dict[str, int] = {}
        for raw in reader:
            desc_col = resolved.get("description")
            description = _normalize_scalar(raw.get(desc_col, "")) if desc_col else ""
            if _is_missing(description):
                continue
            variety = _normalize_scalar(raw.get(resolved.get("variety", ""), ""))
            country = _normalize_scalar(raw.get(resolved.get("country", ""), ""))
            points = _normalize_scalar(raw.get(resolved.get("points", ""), ""))
            price = _normalize_scalar(raw.get(resolved.get("price", ""), ""))
            province = _normalize_scalar(raw.get(resolved.get("province", ""), ""))
            region_1 = _normalize_scalar(raw.get(resolved.get("region_1", ""), ""))
            title = _normalize_scalar(raw.get(resolved.get("title", ""), ""))
            base_wine_id = _stable_wine_id(raw, resolved)
            seen_wine_ids[base_wine_id] = seen_wine_ids.get(base_wine_id, 0) + 1
            occurrence = seen_wine_ids[base_wine_id]
            wine_id = base_wine_id if occurrence == 1 else f"{base_wine_id}-{occurrence}"
            text = clean_text(description, remove_punctuation=False)
            rows.append(
                {
                    "wine_id": str(wine_id),
                    "description": description,
                    "text": text,
                    "variety": variety,
                    "country": country,
                    "province": province,
                    "region_1": region_1,
                    "title": title,
                    "points": str(points),
                    "price": str(price),
                    "clean_text": text,
                }
            )
    return rows


def save_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
