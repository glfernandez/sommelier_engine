"""Deterministic wine category classification (v1 heuristic)."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple


CATEGORY_ORDER = [
    "red",
    "white",
    "sparkling/champagne",
    "rose",
    "fortified",
    "dessert/sweet",
    "orange",
    "unknown/other",
]


RED_KEYWORDS = [
    "cabernet",
    "merlot",
    "pinot noir",
    "syrah",
    "shiraz",
    "malbec",
    "sangiovese",
    "tempranillo",
    "grenache",
    "zinfandel",
    "nebbiolo",
    "barbera",
    "mourvedre",
    "monastrell",
    "petite sirah",
    "gamay",
    "carmenere",
    "bordeaux-style red blend",
    "bordeaux-style blend",
    "red blend",
    "cabernet blend",
    "bordeaux blend",
    "fruit-forward red",
    "reserve red",
    "touriga",
    "aglianico",
    "dolcetto",
    "primitivo",
    "rhône-style red blend",
    "rhône style red blend",
    "shiraz",
]

WHITE_KEYWORDS = [
    "chardonnay",
    "sauvignon blanc",
    "riesling",
    "pinot grigio",
    "pinot gris",
    "chenin blanc",
    "gewurztraminer",
    "viognier",
    "albarino",
    "albariño",
    "verdicchio",
    "gruner veltliner",
    "grüner veltliner",
    "moscato",
    "white blend",
    "semillon",
    "sémillon",
    "arneis",
    "fiano",
    "vermentino",
    "garganega",
    "trebbiano",
    "marsanne",
    "roussanne",
    "torrontés",
    "torrontes",
    "picpoul",
    "assyrtiko",
]

SPARKLING_KEYWORDS = [
    "champagne",
    "sparkling",
    "cava",
    "prosecco",
    "crémant",
    "cremant",
    "franciacorta",
    "methode cap classique",
    "méthode cap classique",
    "spumante",
]

ROSE_KEYWORDS = ["rosé", "rose"]
FORTIFIED_KEYWORDS = ["port", "sherry", "madeira", "marsala", "vermouth"]
DESSERT_KEYWORDS = ["ice wine", "late harvest", "tokaji", "sauternes", "dessert", "passito"]
ORANGE_KEYWORDS = ["orange wine"]


def _norm(s: str) -> str:
    return (s or "").strip().lower()


def _title_variety_key(title: str, variety: str) -> str:
    return f"{_norm(title)}||{_norm(variety)}"


@lru_cache(maxsize=1)
def load_category_overrides() -> Dict[str, str]:
    """Load offline override labels for unknown categories (if present)."""
    root = Path(__file__).resolve().parents[1]
    path = root / "outputs" / "category_overrides.csv"
    if not path.exists():
        return {}
    allowed = set(CATEGORY_ORDER)
    out: Dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cat = _norm(str(row.get("predicted_category", "")))
            if cat not in allowed:
                continue
            wine_id = _norm(str(row.get("wine_id", "")))
            if wine_id:
                out[f"id::{wine_id}"] = cat
            key = _title_variety_key(str(row.get("title", "")), str(row.get("variety", "")))
            if key != "||":
                out[f"tv::{key}"] = cat
    return out


def clear_category_overrides_cache() -> None:
    load_category_overrides.cache_clear()


def classify_wine_category(
    *,
    variety: str = "",
    title: str = "",
    description: str = "",
) -> str:
    txt = " ".join([_norm(variety), _norm(title), _norm(description)])
    if any(k in txt for k in SPARKLING_KEYWORDS):
        return "sparkling/champagne"
    if any(k in txt for k in ROSE_KEYWORDS):
        return "rose"
    if any(k in txt for k in FORTIFIED_KEYWORDS):
        return "fortified"
    if any(k in txt for k in DESSERT_KEYWORDS):
        return "dessert/sweet"
    if any(k in txt for k in ORANGE_KEYWORDS):
        return "orange"
    # Blend fallback: classify common unlabeled "Blend" wines using strong red/white cues in title/description.
    if "blend" in txt:
        red_cues = [
            "tannin",
            "cassis",
            "cedar",
            "plum",
            "blackberry",
            "dark fruit",
            "graphite",
            "tobacco",
            "red wine",
            "fruit-forward red",
        ]
        white_cues = [
            "citrus",
            "lime",
            "green apple",
            "stone fruit",
            "pear",
            "white wine",
            "zesty",
            "crisp acidity",
        ]
        if any(k in txt for k in red_cues):
            return "red"
        if any(k in txt for k in white_cues):
            return "white"
    if any(k in txt for k in RED_KEYWORDS):
        return "red"
    if any(k in txt for k in WHITE_KEYWORDS):
        return "white"
    return "unknown/other"


def classify_wine_with_overrides(
    *,
    variety: str = "",
    title: str = "",
    description: str = "",
    wine_id: Optional[str] = None,
) -> str:
    overrides = load_category_overrides()
    if wine_id:
        hit = overrides.get(f"id::{_norm(str(wine_id))}")
        if hit:
            return hit
    hit = overrides.get(f"tv::{_title_variety_key(title, variety)}")
    if hit:
        return hit
    return classify_wine_category(variety=variety, title=title, description=description)


def classify_wine_with_source(
    *,
    variety: str = "",
    title: str = "",
    description: str = "",
    wine_id: Optional[str] = None,
) -> Tuple[str, str]:
    """Return (category, source) where source is 'override' or 'heuristic'."""
    overrides = load_category_overrides()
    if wine_id:
        hit = overrides.get(f"id::{_norm(str(wine_id))}")
        if hit:
            return hit, "override"
    hit = overrides.get(f"tv::{_title_variety_key(title, variety)}")
    if hit:
        return hit, "override"
    return classify_wine_category(variety=variety, title=title, description=description), "heuristic"


def classify_wine_row(wine: Dict[str, str]) -> str:
    return classify_wine_with_overrides(
        wine_id=str(wine.get("wine_id", "")),
        variety=str(wine.get("variety", "")),
        title=str(wine.get("title", "")),
        description=str(wine.get("description", "")),
    )
