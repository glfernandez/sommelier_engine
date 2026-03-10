#!/usr/bin/env python3
"""Streamlit MVP demo: Merchant Intelligence Dashboard (customer-history version)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Streamlit is not installed. Run: python3 -m pip install streamlit") from exc

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from embed import encode_wines_sklearn
from preprocess import build_text_for_vectorizer, load_wine_dataset
from taste_profile import compare_taste_profiles, extract_taste_profile_with_evidence
from taste_taxonomy_v1 import TASTE_DIMENSIONS_V1
from wine_category import CATEGORY_ORDER, classify_wine_row, classify_wine_with_overrides, classify_wine_with_source, load_category_overrides


RADAR_DIMS = [
    ("dark_fruit", "Dark Fruit"),
    ("red_fruit", "Red Fruit"),
    ("oak", "Oak"),
    ("spice", "Spice"),
    ("earthy", "Earthy"),
    ("acidity", "Acidity"),
    ("tannin", "Tannin"),
    ("sweetness", "Sweetness"),
]
RADAR_LABEL_MAP = {k: v for k, v in RADAR_DIMS}
for _dim in TASTE_DIMENSIONS_V1:
    RADAR_LABEL_MAP.setdefault(_dim, _dim.replace("_", " ").title())
CATEGORY_LABEL_MAP = {
    "red": "Red",
    "white": "White",
    "sparkling/champagne": "Sparkling / Champagne",
    "rose": "Rosé",
    "fortified": "Fortified",
    "dessert/sweet": "Dessert / Sweet",
    "orange": "Orange",
    "unknown/other": "Other",
}


@dataclass
class DemoWine:
    name: str
    variety: str
    region: str
    country: str
    description: str
    source: str


@dataclass
class DemoCustomer:
    customer_id: str
    name: str
    purchased_wine_names: List[str]


@dataclass
class HistoryWineInput:
    name: str
    variety: str
    region: str
    country: str
    description: str
    source: str = "Manual Input"
    enrichment_method: str = "provided"
    enrichment_confidence: float = 1.0


def dim_vector(profile: Dict[str, float], dims: List[str]) -> np.ndarray:
    return np.array([float(profile.get(d, 0.0)) for d in dims], dtype=np.float32)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec.copy()
    return (vec / norm).astype(np.float32)


def cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@st.cache_data(show_spinner=False)
def load_demo_wines() -> List[DemoWine]:
    path = ROOT / "data" / "pvg3_unseen_wines.csv"
    rows = pd.read_csv(path).to_dict(orient="records")
    base_wines = [
        DemoWine(
            name=str(r["wine_name"]),
            variety=str(r.get("variety", "")),
            region=str(r.get("region", "")),
            country=str(r.get("country", "")),
            description=str(r.get("description", "")),
            source=str(r.get("source_label", r.get("source_url", "PVG-3"))),
        )
        for r in rows
    ]
    # Add mixed-category demo wines so long-history customers can exercise category-first profiling.
    extra_wines = [
        DemoWine("Cloudy Bay Sauvignon Blanc", "Sauvignon Blanc", "Marlborough", "New Zealand", "Crisp and aromatic white wine with passionfruit, lime, fresh-cut grass, and a bright zesty finish.", "Demo"),
        DemoWine("Loire Sancerre Blanc", "Sauvignon Blanc", "Loire", "France", "Citrus peel, gooseberry, chalky minerality and high acidity with herbal notes.", "Demo"),
        DemoWine("Mosel Riesling Kabinett", "Riesling", "Mosel", "Germany", "Lime, green apple, jasmine and slate with off-dry sweetness and crisp acidity.", "Demo"),
        DemoWine("Napa Chardonnay Reserve", "Chardonnay", "California", "USA", "Golden apple, lemon curd, vanilla and oak with creamy texture and full body.", "Demo"),
        DemoWine("Chablis Premier Cru", "Chardonnay", "Burgundy", "France", "Lemon, green apple and oyster-shell minerality with taut acidity and no oak.", "Demo"),
        DemoWine("Prosecco Brut DOC", "Glera", "Veneto", "Italy", "Sparkling wine with pear, apple, citrus blossom and crisp refreshing acidity.", "Demo"),
        DemoWine("Grower Champagne Brut", "Champagne Blend", "Champagne", "France", "Fine bubbles, brioche, lemon zest and chalk with high acidity.", "Demo"),
        DemoWine("Cava Rosado", "Sparkling Blend", "Penedes", "Spain", "Sparkling rosé with strawberry, citrus and floral notes, dry finish.", "Demo"),
        DemoWine("Provence Rosé", "Rosé", "Provence", "France", "Dry rosé with strawberry, watermelon, herbs and bright acidity.", "Demo"),
        DemoWine("Tavel Rosé", "Rosé", "Rhône", "France", "Savory rosé with red berries, spice and fuller body.", "Demo"),
        DemoWine("Tawny Port 10 Year", "Port", "Douro", "Portugal", "Fortified wine with caramel, fig, walnut, toffee and sweet finish.", "Demo"),
        DemoWine("Sauternes Dessert Wine", "Sauternes", "Bordeaux", "France", "Honey, apricot, marmalade and botrytis richness with sweet acidity balance.", "Demo"),
        DemoWine("Amontillado Sherry", "Sherry", "Jerez", "Spain", "Nutty fortified wine with saline notes, dried citrus peel and caramel.", "Demo"),
        DemoWine("Comtes De Vogue Musigny Grand Cru VV", "", "", "", "", "Demo Name Only"),
        DemoWine("Jermann Where Dreams Have No End", "", "", "", "", "Demo Name Only"),
        DemoWine("Poggio Di Sotto Brunello Di Montalcino", "", "", "", "", "Demo Name Only"),
        DemoWine("Chateau Latour", "", "", "", "", "Demo Name Only"),
        DemoWine("Montresor Amarone", "", "", "", "", "Demo Name Only"),
        DemoWine("Primitivo", "", "", "", "", "Demo Name Only"),
    ]
    return base_wines + extra_wines


@st.cache_data(show_spinner=False)
def load_demo_customers() -> List[DemoCustomer]:
    # Demo set includes 3 small-history customers + 1 long-history mixed-category customer.
    return [
        DemoCustomer(
            customer_id="CUST_01",
            name="Customer 1 — Single Purchase (1 wine)",
            purchased_wine_names=["Robert Mondavi Cabernet Sauvignon 2021"],
        ),
        DemoCustomer(
            customer_id="CUST_02",
            name="Customer 2 — Developing Profile (3 wines)",
            purchased_wine_names=[
                "The Prisoner Unshackled Cabernet 2022",
                "Generic Cabernet Sauvignon",
                "Bordeaux-style Blend",
            ],
        ),
        DemoCustomer(
            customer_id="CUST_03",
            name="Customer 3 — Multi-Purchase Profile (4 wines)",
            purchased_wine_names=[
                "Syrah (Rhone/Australia style)",
                "Pinot Noir (Burgundy style)",
                "Old World Red Blend",
                "Modern Fruit-forward Red",
            ],
        ),
        DemoCustomer(
            customer_id="CUST_04",
            name="Customer 4 — Long History Mixed Categories (~30 wines)",
            purchased_wine_names=[
                # Reds (dominant)
                "Robert Mondavi Cabernet Sauvignon 2021",
                "The Prisoner Unshackled Cabernet 2022",
                "Generic Cabernet Sauvignon",
                "Bordeaux-style Blend",
                "Syrah (Rhone/Australia style)",
                "Pinot Noir (Burgundy style)",
                "Old World Red Blend",
                "Modern Fruit-forward Red",
                "Robert Mondavi Cabernet Sauvignon 2021",
                "Generic Cabernet Sauvignon",
                "Bordeaux-style Blend",
                "Old World Red Blend",
                "Syrah (Rhone/Australia style)",
                "Pinot Noir (Burgundy style)",
                # Whites
                "Cloudy Bay Sauvignon Blanc",
                "Loire Sancerre Blanc",
                "Mosel Riesling Kabinett",
                "Napa Chardonnay Reserve",
                "Chablis Premier Cru",
                "Cloudy Bay Sauvignon Blanc",
                "Loire Sancerre Blanc",
                # Sparkling
                "Prosecco Brut DOC",
                "Grower Champagne Brut",
                "Cava Rosado",
                "Prosecco Brut DOC",
                # Rosé
                "Provence Rosé",
                "Tavel Rosé",
                # Fortified / Dessert
                "Tawny Port 10 Year",
                "Sauternes Dessert Wine",
                "Amontillado Sherry",
            ],
        ),
        DemoCustomer(
            customer_id="CUST_05",
            name="Customer 5 — Name-Only Premium Bottles (3 wines)",
            purchased_wine_names=[
                "Comtes De Vogue Musigny Grand Cru VV",
                "Jermann Where Dreams Have No End",
                "Poggio Di Sotto Brunello Di Montalcino",
            ],
        ),
        DemoCustomer(
            customer_id="CUST_06",
            name="Customer 6 — Alvin (Name-Only Preferences)",
            purchased_wine_names=[
                "Chateau Latour",
                "Montresor Amarone",
                "Primitivo",
            ],
        ),
    ]


@st.cache_resource(show_spinner=True)
def load_catalog_index():
    dataset_path = ROOT / "data" / "wine_reviews.csv"
    if not dataset_path.exists():
        dataset_path = ROOT / "data" / "sample_wine_reviews.csv"
    wines = load_wine_dataset(dataset_path)
    min_df, max_features = ((2, 12000) if len(wines) < 10000 else (5, 25000))
    wine_ids, wine_matrix, vectorizer = encode_wines_sklearn(
        wines,
        min_df=min_df,
        max_features=max_features,
        repr_mode="hybrid_tokens",
    )
    return {
        "dataset_path": str(dataset_path),
        "wines": wines,
        "wine_ids": wine_ids,
        "wine_matrix": wine_matrix,
        "vectorizer": vectorizer,
    }


@st.cache_data(show_spinner=True)
def precompute_catalog_taste_profiles():
    idx = load_catalog_index()
    evidences = [extract_taste_profile_with_evidence(w.get("description", "")) for w in idx["wines"]]
    mat = np.array([[float(ev["scores"].get(dim, 0.0)) for dim in TASTE_DIMENSIONS_V1] for ev in evidences], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    norms[norms == 0] = 1.0
    mat_norm = (mat / norms[:, None]).astype(np.float32)
    return {"evidences": evidences, "profile_matrix_norm": mat_norm}


@st.cache_data(show_spinner=True)
def precompute_catalog_categories() -> List[str]:
    idx = load_catalog_index()
    return [classify_wine_row(w) for w in idx["wines"]]


def _normalize_lookup_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"\b(19|20)\d{2}\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


@st.cache_data(show_spinner=False)
def available_ollama_models() -> List[str]:
    try:
        proc = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return []
    if proc.returncode != 0:
        return []
    models = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split()
        if parts:
            models.append(parts[0].strip())
    return models


@st.cache_data(show_spinner=False)
def catalog_title_records() -> List[Dict[str, object]]:
    idx = load_catalog_index()
    records = []
    for wine in idx["wines"]:
        title = str(wine.get("title", ""))
        if not title:
            continue
        records.append({"title": title, "norm_title": _normalize_lookup_text(title), "wine": wine})
    return records


def _title_match_score(query_name: str, title: str) -> float:
    qn = _normalize_lookup_text(query_name)
    tn = _normalize_lookup_text(title)
    if not qn or not tn:
        return 0.0
    if qn == tn:
        return 1.0
    if qn in tn or tn in qn:
        return 0.97
    q_tokens = set(qn.split())
    t_tokens = set(tn.split())
    if not q_tokens or not t_tokens:
        return 0.0
    overlap = len(q_tokens & t_tokens) / max(len(q_tokens), 1)
    seq = SequenceMatcher(None, qn, tn).ratio()
    return (0.65 * overlap) + (0.35 * seq)


@st.cache_data(show_spinner=False)
def best_catalog_title_match(query_name: str) -> Dict[str, object]:
    best_score = 0.0
    best_row: Optional[Dict[str, object]] = None
    for rec in catalog_title_records():
        score = _title_match_score(query_name, str(rec["title"]))
        if score > best_score:
            best_score = score
            best_row = rec["wine"]
    return {"score": round(float(best_score), 4), "wine": best_row}


@st.cache_data(show_spinner=False)
def ollama_enrich_minimum_wine_info(wine_name: str, model: str) -> Dict[str, str]:
    prompt = f"""Infer the minimum structured wine information for this bottle name.

Return JSON only with these keys:
name, variety, region, country, category, description

Rules:
- Be conservative. If unknown, return empty string.
- `category` must be one of: red, white, sparkling/champagne, rose, fortified, dessert/sweet, orange, unknown/other
- `description` should be a short neutral style note, not marketing copy.

Wine name: {wine_name}
"""
    try:
        proc = subprocess.run(["ollama", "run", model, prompt], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return {}
    if proc.returncode != 0:
        return {}
    raw = proc.stdout.strip()
    try:
        obj = json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            return {}
        try:
            obj = json.loads(match.group(0))
        except Exception:
            return {}
    return {k: str(obj.get(k, "")).strip() for k in ["name", "variety", "region", "country", "category", "description"]}


def enrich_history_wines(
    history: List[HistoryWineInput | DemoWine],
    *,
    use_ollama_fallback: bool,
    ollama_model: str,
) -> List[HistoryWineInput]:
    enriched: List[HistoryWineInput] = []
    for wine in history:
        base = HistoryWineInput(
            name=getattr(wine, "name", ""),
            variety=getattr(wine, "variety", ""),
            region=getattr(wine, "region", ""),
            country=getattr(wine, "country", ""),
            description=getattr(wine, "description", ""),
            source=getattr(wine, "source", "Provided"),
            enrichment_method="provided",
            enrichment_confidence=1.0,
        )
        has_minimum = bool(base.variety or base.region or base.country or base.description)
        if has_minimum:
            enriched.append(base)
            continue
        match = best_catalog_title_match(base.name)
        match_row = match.get("wine")
        match_score = float(match.get("score", 0.0))
        if match_row and match_score >= 0.82:
            enriched.append(
                HistoryWineInput(
                    name=base.name,
                    variety=str(match_row.get("variety", "")),
                    region=str(match_row.get("province") or match_row.get("region_1") or ""),
                    country=str(match_row.get("country", "")),
                    description=str(match_row.get("description", "")),
                    source=base.source,
                    enrichment_method=f"catalog_match:{str(match_row.get('title', ''))[:80]}",
                    enrichment_confidence=match_score,
                )
            )
            continue
        if use_ollama_fallback and ollama_model:
            inferred = ollama_enrich_minimum_wine_info(base.name, ollama_model)
            if inferred and any(inferred.get(k, "") for k in ["variety", "region", "country", "description"]):
                enriched.append(
                    HistoryWineInput(
                        name=base.name,
                        variety=inferred.get("variety", ""),
                        region=inferred.get("region", ""),
                        country=inferred.get("country", ""),
                        description=inferred.get("description", ""),
                        source=base.source,
                        enrichment_method="ollama_fallback",
                        enrichment_confidence=0.55,
                    )
                )
                continue
        enriched.append(
            HistoryWineInput(
                name=base.name,
                variety=base.variety,
                region=base.region,
                country=base.country,
                description=base.description,
                source=base.source,
                enrichment_method="unresolved_name_only",
                enrichment_confidence=match_score,
            )
        )
    return enriched


def demo_wine_map() -> Dict[str, DemoWine]:
    return {w.name: w for w in load_demo_wines()}


def customer_history(customer: DemoCustomer) -> List[DemoWine]:
    wmap = demo_wine_map()
    return [wmap[name] for name in customer.purchased_wine_names if name in wmap]


def history_wine_category(wine: HistoryWineInput | DemoWine) -> str:
    return classify_wine_with_overrides(
        variety=getattr(wine, "variety", ""),
        title=getattr(wine, "name", ""),
        description=getattr(wine, "description", ""),
    )


def history_wine_category_with_source(wine: HistoryWineInput | DemoWine) -> Tuple[str, str]:
    return classify_wine_with_source(
        variety=getattr(wine, "variety", ""),
        title=getattr(wine, "name", ""),
        description=getattr(wine, "description", ""),
    )


def parse_manual_history_input(raw_text: str) -> Tuple[List[HistoryWineInput], List[str]]:
    """Parse manual lines: name | variety | region | country | [description]."""
    wines: List[HistoryWineInput] = []
    errors: List[str] = []
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    for idx, line in enumerate(lines, start=1):
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            errors.append(
                f"Line {idx}: expected at least 4 fields separated by '|': name | variety | region | country | [description]"
            )
            continue
        name, variety, region, country = parts[:4]
        description = "|".join(parts[4:]).strip() if len(parts) >= 5 else ""
        wines.append(
            HistoryWineInput(
                name=name or f"Manual Wine {idx}",
                variety=variety,
                region=region,
                country=country,
                description=description,
            )
        )
    return wines, errors


def aggregate_customer_profile(history: List[HistoryWineInput | DemoWine]) -> Dict[str, object]:
    if not history:
        empty = extract_taste_profile_with_evidence("")
        return {
            "profile": empty["scores"],
            "evidence_items": [],
            "top_descriptors": [],
            "top_dimensions": [],
            "matched_terms": {},
            "profile_coherence": 0.0,
            "profile_mode": "Sparse",
        }
    evidences = [extract_taste_profile_with_evidence(w.description) for w in history]
    avg_scores = {}
    for dim in TASTE_DIMENSIONS_V1:
        avg_scores[dim] = round(float(np.mean([ev["scores"].get(dim, 0.0) for ev in evidences])), 4)
    descriptor_counts: Dict[str, Tuple[str, int]] = {}
    for ev in evidences:
        for item in ev["top_descriptors"]:
            key = f"{item['dimension']}::{item['term']}"
            if key not in descriptor_counts:
                descriptor_counts[key] = (item["dimension"], 0)
            descriptor_counts[key] = (item["dimension"], descriptor_counts[key][1] + int(item.get("count", 1)))
    top_descriptors = []
    for key, (dim, count) in sorted(descriptor_counts.items(), key=lambda x: (-x[1][1], x[0])):
        term = key.split("::", 1)[1]
        top_descriptors.append({"dimension": dim, "term": term, "count": count})
    top_dimensions = [d for d, s in sorted(avg_scores.items(), key=lambda x: (-x[1], x[0])) if s > 0][:3]
    # Aggregate matched terms by dimension for shared-descriptor explanations.
    matched_terms_agg: Dict[str, List[str]] = {}
    for ev in evidences:
        for dim, terms in ev.get("matched_terms", {}).items():
            matched_terms_agg.setdefault(dim, []).extend(terms)
    matched_terms_agg = {dim: sorted(set(terms)) for dim, terms in matched_terms_agg.items()}
    # Profile coherence: average pairwise similarity among purchased wines' taste profiles.
    pair_sims: List[float] = []
    if len(evidences) >= 2:
        for i in range(len(evidences)):
            for j in range(i + 1, len(evidences)):
                cmp_ = compare_taste_profiles(evidences[i], evidences[j])
                pair_sims.append(float(cmp_["profile_similarity"]))
    coherence = round(float(np.mean(pair_sims)) if pair_sims else 1.0, 4)
    if len(history) == 1:
        profile_mode = "Focused (single purchase)"
    elif coherence >= 0.7:
        profile_mode = "Focused"
    elif coherence >= 0.45:
        profile_mode = "Mixed"
    else:
        profile_mode = "Exploratory"
    return {
        "profile": avg_scores,
        "evidence_items": evidences,
        "top_descriptors": top_descriptors[:12],
        "top_dimensions": top_dimensions,
        "matched_terms": matched_terms_agg,
        "profile_coherence": coherence,
        "profile_mode": profile_mode,
    }


def build_customer_category_profiles(history: List[HistoryWineInput | DemoWine]) -> Dict[str, object]:
    grouped: Dict[str, List[HistoryWineInput | DemoWine]] = {}
    history_rows = []
    source_counts = {"heuristic": 0, "override": 0}
    for wine in history:
        cat, source = history_wine_category_with_source(wine)
        grouped.setdefault(cat, []).append(wine)
        source_counts[source] = source_counts.get(source, 0) + 1
        history_rows.append(
            {
                "name": getattr(wine, "name", ""),
                "variety": getattr(wine, "variety", ""),
                "category": cat,
                "category_label": CATEGORY_LABEL_MAP.get(cat, cat.title()),
                "classification_source": source,
            }
        )
    counts = {cat: len(items) for cat, items in grouped.items()}
    total = sum(counts.values()) or 1
    shares = {cat: round(count / total, 4) for cat, count in counts.items()}
    profiles = {cat: aggregate_customer_profile(items) for cat, items in grouped.items()}
    available = sorted(
        grouped.keys(),
        key=lambda c: (-counts[c], CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else 999),
    )
    return {
        "counts": counts,
        "shares": shares,
        "profiles": profiles,
        "available_categories": available,
        "dominant_category": available[0] if available else "unknown/other",
        "history_category_rows": history_rows,
        "classification_source_counts": source_counts,
    }


def category_summary_text(category_info: Dict[str, object]) -> str:
    counts = category_info.get("counts", {}) or {}
    shares = category_info.get("shares", {}) or {}
    if not counts:
        return "No purchase history yet."
    ordered = sorted(counts.keys(), key=lambda c: (-counts[c], CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else 999))
    parts = []
    for cat in ordered[:3]:
        label = CATEGORY_LABEL_MAP.get(cat, cat.title())
        parts.append(f"{label} {int(round(float(shares.get(cat, 0.0)) * 100))}%")
    return "Customer category mix: " + " · ".join(parts)


def category_distribution_df(category_info: Dict[str, object]) -> pd.DataFrame:
    rows = []
    counts = category_info.get("counts", {}) or {}
    shares = category_info.get("shares", {}) or {}
    for cat in CATEGORY_ORDER:
        if cat not in counts:
            continue
        rows.append(
            {
                "category": cat,
                "category_label": CATEGORY_LABEL_MAP.get(cat, cat.title()),
                "count": int(counts.get(cat, 0)),
                "share": float(shares.get(cat, 0.0)),
            }
        )
    return pd.DataFrame(rows)


def build_customer_query_text(history: List[HistoryWineInput | DemoWine]) -> str:
    # Concatenate purchased notes + metadata so retrieval reflects observed purchase history.
    parts = []
    for w in history:
        pseudo = {
            "text": w.description,
            "description": w.description,
            "variety": w.variety,
            "country": w.country,
            "province": w.region,
            "region_1": w.region,
            "title": w.name,
        }
        parts.append(build_text_for_vectorizer(pseudo, repr_mode="hybrid_tokens"))
    return " ".join(parts)


def adjust_profile(base: Dict[str, float], sliders: Dict[str, float]) -> Dict[str, float]:
    p = dict(base)
    p["dark_fruit"] = float(np.clip(p.get("dark_fruit", 0.0) + 0.35 * sliders["more_fruity"], 0, 1))
    p["red_fruit"] = float(np.clip(p.get("red_fruit", 0.0) + 0.25 * sliders["more_fruity"], 0, 1))
    p["tannin"] = float(np.clip(p.get("tannin", 0.0) - 0.45 * sliders["less_tannin"], 0, 1))
    p["earthy"] = float(np.clip(p.get("earthy", 0.0) + 0.45 * sliders["more_earthy"], 0, 1))
    p["oak"] = float(np.clip(p.get("oak", 0.0) - 0.45 * sliders["less_oak"], 0, 1))
    return {k: round(v, 4) for k, v in p.items()}


def has_slider_adjustments(sliders: Dict[str, float]) -> bool:
    return any(abs(v) > 1e-9 for v in sliders.values())


def retrieve_and_rank_for_customer(
    customer: Optional[DemoCustomer],
    sliders: Dict[str, float],
    *,
    manual_history: Optional[List[HistoryWineInput]] = None,
    selected_category: Optional[str] = None,
    use_ollama_fallback: bool = False,
    ollama_model: str = "",
    top_n: int = 5,
    scatter_points: int = 220,
) -> Dict[str, object]:
    idx = load_catalog_index()
    prof = precompute_catalog_taste_profiles()
    history: List[HistoryWineInput | DemoWine]
    if manual_history is not None and len(manual_history) > 0:
        history = manual_history
    elif customer is not None:
        history = customer_history(customer)
    else:
        history = []
    history = enrich_history_wines(history, use_ollama_fallback=use_ollama_fallback, ollama_model=ollama_model)
    category_info = build_customer_category_profiles(history)
    active_category = selected_category or str(category_info.get("dominant_category", "unknown/other"))
    if active_category not in set(category_info.get("available_categories", [])):
        active_category = str(category_info.get("dominant_category", "unknown/other"))
    active_history = [h for h in history if history_wine_category(h) == active_category] or history

    overall_customer_prof_obj = aggregate_customer_profile(history)
    customer_prof_obj = category_info.get("profiles", {}).get(active_category) or aggregate_customer_profile(active_history)
    base_profile = customer_prof_obj["profile"]
    adjusted_profile = adjust_profile(base_profile, sliders)
    slider_mode = has_slider_adjustments(sliders)

    catalog_categories = precompute_catalog_categories()
    category_mask = np.array([c == active_category for c in catalog_categories], dtype=bool)
    if not category_mask.any():
        category_mask = np.ones(len(catalog_categories), dtype=bool)

    # 1) Model retrieval similarity from purchase-history query text (full 130k corpus)
    query_text = build_customer_query_text(active_history)
    qvec = idx["vectorizer"].transform([query_text]).tocsr()
    retrieval_scores = idx["wine_matrix"].dot(qvec.T).toarray().ravel().astype(np.float32)
    masked_retrieval = retrieval_scores[category_mask]
    retrieval_min = float(masked_retrieval.min()) if masked_retrieval.size else 0.0
    retrieval_max = float(masked_retrieval.max()) if masked_retrieval.size else 1.0
    retrieval_span = max(retrieval_max - retrieval_min, 1e-9)
    retrieval_norm = (retrieval_scores - retrieval_min) / retrieval_span
    retrieval_norm = np.clip(retrieval_norm, 0.0, 1.0).astype(np.float32)

    # 2) Full-catalog taste-profile similarity for slider-driven re-proposal
    target_vec = l2_normalize(dim_vector(adjusted_profile, TASTE_DIMENSIONS_V1))
    profile_sims = prof["profile_matrix_norm"].dot(target_vec).astype(np.float32)

    if slider_mode:
        final_score = (0.25 * retrieval_norm) + (0.75 * profile_sims)
        ranking_mode = "Adjusted Taste Mode (full catalog re-proposal)"
    else:
        final_score = retrieval_norm
        ranking_mode = "Similarity Mode (purchase-history retrieval)"

    # Exclude exact title matches to the customer's history from display to avoid obvious repeats from test set wording.
    purchased_titles = {w.name for w in history}
    candidate_idx = np.where(category_mask)[0]
    if candidate_idx.size == 0:
        candidate_idx = np.arange(len(final_score))
    top_pool_k = min(scatter_points, int(candidate_idx.size))
    masked_scores = final_score[candidate_idx]
    local_top = np.argpartition(masked_scores, -top_pool_k)[-top_pool_k:]
    scatter_idx = candidate_idx[local_top]
    scatter_idx = scatter_idx[np.argsort(final_score[scatter_idx])[::-1]]

    # Final top recommendations from full corpus
    display_idx = []
    for i in scatter_idx.tolist():
        title = idx["wines"][i].get("title", "")
        if title in purchased_titles:
            continue
        display_idx.append(i)
        if len(display_idx) >= top_n + 20:
            break
    if len(display_idx) < top_n:
        all_idx = candidate_idx[np.argsort(final_score[candidate_idx])[::-1]]
        for i in all_idx.tolist():
            title = idx["wines"][i].get("title", "")
            if title in purchased_titles or i in display_idx:
                continue
            display_idx.append(i)
            if len(display_idx) >= top_n + 20:
                break

    ranked = []
    for i in display_idx:
        wine = idx["wines"][i]
        rec_ev = prof["evidences"][i]
        cmp_ = compare_taste_profiles(
            {
                "scores": adjusted_profile,
                "top_dimensions": customer_prof_obj["top_dimensions"],
                "matched_terms": customer_prof_obj.get("matched_terms", {}),
            },
            rec_ev,
        )
        ranked.append(
            {
                "row_idx": i,
                "wine_id": idx["wine_ids"][i],
                "title": wine.get("title", f"Wine {idx['wine_ids'][i]}"),
                "variety": wine.get("variety", ""),
                "country": wine.get("country", ""),
                "region": wine.get("province") or wine.get("region_1") or "",
                "description": wine.get("description", ""),
                "category": catalog_categories[i],
                "retrieval_score": float(retrieval_scores[i]),
                "retrieval_norm": float(retrieval_norm[i]),
                "profile_similarity": float(profile_sims[i]),
                "final_score": float(final_score[i]),
                "taste_profile": rec_ev["scores"],
                "taste_top_dimensions": rec_ev["top_dimensions"],
                "shared_top_dimensions": cmp_["shared_top_dimensions"],
                "shared_keywords": cmp_["shared_keywords"],
            }
        )
    ranked.sort(key=lambda x: x["final_score"], reverse=True)
    top_recs = []
    seen_titles_top = set()
    for rec in ranked:
        title_key = str(rec["title"]).strip().lower()
        if title_key in seen_titles_top:
            continue
        seen_titles_top.add(title_key)
        top_recs.append(rec)
        if len(top_recs) >= top_n:
            break
    for r in top_recs:
        r["match_pct"] = int(round(r["final_score"] * 100))

    # Exploration suggestions: lower final score but different variety than dominant purchase variety.
    dominant_variety = ""
    if history:
        vc = {}
        for h in history:
            vc[h.variety] = vc.get(h.variety, 0) + 1
        dominant_variety = max(vc, key=vc.get)
    exploration = []
    seen_titles = {str(r["title"]).strip().lower() for r in top_recs}
    for rec in ranked[top_n:]:
        title_key = str(rec["title"]).strip().lower()
        if title_key in seen_titles:
            continue
        if dominant_variety and rec.get("variety") == dominant_variety:
            continue
        rec = dict(rec)
        extras = []
        if "spice" in rec["taste_top_dimensions"]:
            extras.append("more spice")
        if "earthy" in rec["taste_top_dimensions"]:
            extras.append("more earthy character")
        if "acidity" in rec["taste_top_dimensions"]:
            extras.append("brighter structure")
        rec["exploration_reason"] = ", ".join(extras[:2]) or "similar taste profile with a different style direction"
        exploration.append(rec)
        seen_titles.add(title_key)
        if len(exploration) >= 3:
            break

    scatter_rows = []
    top_ids = {r["wine_id"] for r in top_recs}
    for i in scatter_idx.tolist():
        wine = idx["wines"][i]
        scatter_rows.append(
            {
                "wine_id": idx["wine_ids"][i],
                "title": wine.get("title", ""),
                "variety": wine.get("variety", ""),
                "region": wine.get("province") or wine.get("region_1") or "",
                "category": catalog_categories[i],
                "retrieval_norm": float(retrieval_norm[i]),
                "profile_similarity": float(profile_sims[i]),
                "final_score": float(final_score[i]),
                "is_top_reco": idx["wine_ids"][i] in top_ids,
            }
        )

    return {
        "history": history,
        "active_history": active_history,
        "category_info": category_info,
        "active_category": active_category,
        "overall_customer_profile": overall_customer_prof_obj,
        "customer_profile": customer_prof_obj,
        "base_profile": base_profile,
        "adjusted_profile": adjusted_profile,
        "query_text": query_text,
        "ranking_mode": ranking_mode,
        "slider_mode": slider_mode,
        "top_recs": top_recs,
        "exploration": exploration,
        "scatter_df": pd.DataFrame(scatter_rows),
        "catalog_path": idx["dataset_path"],
        "customer": customer,
        "history_source": "manual" if manual_history is not None and len(manual_history) > 0 else "demo",
        "ollama_fallback_used": any(getattr(h, "enrichment_method", "") == "ollama_fallback" for h in history),
    }


def compute_baseline_adjusted_diff(
    customer: Optional[DemoCustomer],
    manual_history: Optional[List[HistoryWineInput]],
    sliders: Dict[str, float],
    selected_category: Optional[str],
    use_ollama_fallback: bool,
    ollama_model: str,
    top_n: int,
) -> Dict[str, object]:
    zero_sliders = {k: 0.0 for k in sliders}
    baseline = retrieve_and_rank_for_customer(
        customer,
        zero_sliders,
        manual_history=manual_history,
        selected_category=selected_category,
        use_ollama_fallback=use_ollama_fallback,
        ollama_model=ollama_model,
        top_n=top_n,
    )
    adjusted = retrieve_and_rank_for_customer(
        customer,
        sliders,
        manual_history=manual_history,
        selected_category=selected_category,
        use_ollama_fallback=use_ollama_fallback,
        ollama_model=ollama_model,
        top_n=top_n,
    )
    baseline_ids = [r["wine_id"] for r in baseline["top_recs"]]
    adjusted_ids = [r["wine_id"] for r in adjusted["top_recs"]]
    baseline_set = set(baseline_ids)
    adjusted_set = set(adjusted_ids)
    return {
        "baseline": baseline,
        "adjusted": adjusted,
        "new_ids": adjusted_set - baseline_set,
        "dropped_ids": baseline_set - adjusted_set,
        "baseline_ids": baseline_ids,
        "adjusted_ids": adjusted_ids,
    }


def summary_text(profile: Dict[str, float]) -> str:
    top = [(k, v) for k, v in sorted(profile.items(), key=lambda x: (-x[1], x[0])) if v > 0][:4]
    if not top:
        return "Customer taste is still sparse. Recommend broad styles to learn more."
    label_map = {k: label.lower() for k, label in RADAR_DIMS}
    parts = [label_map.get(k, k.replace("_", " ")) for k, _ in top]
    body = "structured" if profile.get("tannin", 0) > 0.45 else "softer"
    return f"This customer prefers {body} wines with {', '.join(parts[:3])}."


def choose_radar_dims(base_profile: Dict[str, float], adjusted_profile: Dict[str, float], max_dims: int = 8) -> List[str]:
    # Prefer the strongest active adjusted dimensions, then fill from default "merchant radar" dimensions.
    selected: List[str] = []
    for dim, score in sorted(adjusted_profile.items(), key=lambda x: (-x[1], x[0])):
        if score <= 0:
            continue
        selected.append(dim)
        if len(selected) >= max_dims:
            break
    for dim, _label in RADAR_DIMS:
        if dim not in selected:
            selected.append(dim)
        if len(selected) >= max_dims:
            break
    return selected[:max_dims]


def radar_chart(base_profile: Dict[str, float], adjusted_profile: Dict[str, float], radar_dims: List[str]) -> go.Figure:
    labels = [RADAR_LABEL_MAP.get(k, k.replace("_", " ").title()) for k in radar_dims]
    base_vals = [float(base_profile.get(k, 0.0)) for k in radar_dims]
    adj_vals = [float(adjusted_profile.get(k, 0.0)) for k in radar_dims]
    labels += [labels[0]]
    base_vals += [base_vals[0]]
    adj_vals += [adj_vals[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=base_vals, theta=labels, fill="toself", name="Customer Profile", line=dict(color="#0F766E", width=2), fillcolor="rgba(15,118,110,0.20)"))
    fig.add_trace(go.Scatterpolar(r=adj_vals, theta=labels, fill="toself", name="Adjusted Target", line=dict(color="#B45309", width=2), fillcolor="rgba(180,83,9,0.12)"))
    fig.update_layout(
        height=400,
        margin=dict(l=10, r=10, t=28, b=10),
        polar=dict(radialaxis=dict(visible=True, range=[0, 1]), bgcolor="rgba(255,255,255,0)"),
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"),
    )
    return fig


def candidate_scatter(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return go.Figure()
    fig = px.scatter(
        df,
        x="retrieval_norm",
        y="profile_similarity",
        color="is_top_reco",
        size="final_score",
        hover_data=["title", "variety", "region", "final_score"],
        color_discrete_map={True: "#B45309", False: "#94A3B8"},
        height=320,
    )
    fig.update_traces(marker=dict(opacity=0.78, line=dict(width=0)))
    fig.update_layout(
        margin=dict(l=6, r=6, t=10, b=6),
        xaxis_title="History Match (model similarity)",
        yaxis_title="Taste Match (profile similarity)",
        legend_title_text="Top recommendation",
    )
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])
    fig.add_annotation(x=0.96, y=0.98, text="Best fit zone", showarrow=False, font=dict(size=11, color="#9A3412"))
    return fig


def render_purchase_history(history: List[HistoryWineInput | DemoWine], category_info: Optional[Dict[str, object]] = None):
    st.markdown("### Purchase History (Known Wines)")
    if not history:
        st.info("No purchase history.")
        return
    hist_meta = {}
    if category_info:
        for row in category_info.get("history_category_rows", []) or []:
            hist_meta[str(row.get("name", ""))] = row
    for i, wine in enumerate(history, start=1):
        ev = extract_taste_profile_with_evidence(wine.description)
        top_dims = [d.replace("_", " ").title() for d in ev["top_dimensions"][:3]]
        top_kw = [d["term"] for d in ev["top_descriptors"][:5]]
        meta = hist_meta.get(wine.name, {})
        cat_label = meta.get("category_label", "Other")
        src_label = meta.get("classification_source", "heuristic")
        enrich_method = getattr(wine, "enrichment_method", "provided")
        enrich_conf = float(getattr(wine, "enrichment_confidence", 1.0))
        st.markdown(
            f"""
            <div class="history-card">
              <div><strong>{i}. {wine.name}</strong></div>
              <div class="muted">{wine.variety} • {wine.region} • {wine.country}</div>
              <div class="muted"><strong>Category:</strong> {cat_label} ({src_label})</div>
              <div class="muted"><strong>Info source:</strong> {enrich_method} ({enrich_conf:.2f})</div>
              <div class="muted"><strong>Taste profile:</strong> {' • '.join(top_dims) if top_dims else 'Low signal'}</div>
              <div class="muted"><strong>Descriptors:</strong> {', '.join(top_kw) if top_kw else 'None'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_recommendation_card(rec: Dict[str, object], rank: int):
    st.markdown(
        f"""
        <div class="wine-card">
          <div class="wine-card-header">
            <div class="wine-rank">#{rank}</div>
            <div class="wine-match">{rec['match_pct']} Rank Score</div>
          </div>
          <div class="wine-title">{rec['title']}</div>
          <div class="wine-meta">{rec.get('variety','')} • {rec.get('region','')} • {rec.get('country','')} • {CATEGORY_LABEL_MAP.get(rec.get('category','unknown/other'), 'Other')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns([1, 1])
    with c1:
        st.caption("Why this recommendation")
        shared_dims = rec.get("shared_top_dimensions", [])
        if shared_dims:
            st.write("• " + "\n• ".join([d.replace("_", " ").title() for d in shared_dims[:3]]))
        else:
            st.write("• Similar structure/taste profile (broader blend match)")
    with c2:
        st.caption("Shared descriptors")
        shared_kw = rec.get("shared_keywords", [])
        if shared_kw:
            st.write(", ".join(shared_kw[:6]))
        else:
            if float(rec.get("profile_similarity", 0.0)) == 0.0 and float(rec.get("retrieval_norm", 0.0)) > 0.7:
                st.write("Strong metadata/retrieval match; taste-profile keyword coverage is limited for this wording.")
            else:
                st.write("Style-adjacent match (similar profile shape, different wording/descriptors).")
    st.progress(float(np.clip(rec.get("final_score", 0.0), 0, 1)))
    st.caption(
        f"Model similarity: {rec['retrieval_norm']:.3f} | "
        f"Taste profile similarity: {rec['profile_similarity']:.3f} | "
        f"Final score: {rec['final_score']:.3f}"
    )


def compute_debug_checks(result: Dict[str, object], sliders: Dict[str, float]) -> Dict[str, object]:
    top_recs = result["top_recs"]
    ids = [r["wine_id"] for r in top_recs]
    final_scores = [float(r["final_score"]) for r in top_recs]
    retrieval_scores = [float(r["retrieval_norm"]) for r in top_recs]
    profile_scores = [float(r["profile_similarity"]) for r in top_recs]
    shared_kw_counts = [len(r.get("shared_keywords", [])) for r in top_recs]
    slider_mode = result["slider_mode"]
    return {
        "mode_expected_from_sliders": "Adjusted" if has_slider_adjustments(sliders) else "Similarity",
        "mode_actual": "Adjusted" if slider_mode else "Similarity",
        "mode_matches_slider_state": (slider_mode == has_slider_adjustments(sliders)),
        "top_recommendation_count": len(top_recs),
        "top_recommendations_unique_ids": len(ids) == len(set(ids)),
        "top_recommendations_sorted_by_final_score": all(final_scores[i] >= final_scores[i + 1] for i in range(len(final_scores) - 1)),
        "top_recommendations_avg_model_similarity": round(float(np.mean(retrieval_scores)) if retrieval_scores else 0.0, 4),
        "top_recommendations_avg_taste_profile_similarity": round(float(np.mean(profile_scores)) if profile_scores else 0.0, 4),
        "top_recommendations_avg_shared_keyword_count": round(float(np.mean(shared_kw_counts)) if shared_kw_counts else 0.0, 4),
        "customer_profile_coherence": result["customer_profile"].get("profile_coherence", 0.0),
        "customer_profile_mode": result["customer_profile"].get("profile_mode", ""),
        "active_category": result.get("active_category", ""),
        "category_distribution": result.get("category_info", {}).get("shares", {}),
        "history_source": result.get("history_source", ""),
    }


def apply_branding():
    st.set_page_config(page_title="AI Sommelier Assistant", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(180deg, #F7F3EC 0%, #FCFBF8 55%, #FFFFFF 100%); }
        .block-container { max-width: 1380px; padding-top: 1rem; }
        .hero { padding: 1rem 1.1rem; border-radius: 14px; border:1px solid #E7E5E4;
                background: linear-gradient(90deg, rgba(15,118,110,0.09), rgba(180,83,9,0.06)); margin-bottom: .85rem; }
        .hero-title { font-size: 1.55rem; font-weight: 700; color:#111827; letter-spacing:-0.02em; }
        .hero-sub { color:#4B5563; }
        .section-card { background:#fff; border:1px solid #E5E7EB; border-radius:14px; padding:.75rem .85rem; }
        .wine-card { background:#fff; border:1px solid #E5E7EB; border-radius:14px; padding:.7rem .85rem; }
        .wine-card-header { display:flex; justify-content:space-between; align-items:center; }
        .wine-rank { color:#0F766E; font-weight:700; }
        .wine-match { color:#B45309; font-weight:700; }
        .wine-title { font-weight:700; color:#111827; margin-top:.25rem; }
        .wine-meta { color:#6B7280; font-size:.92rem; }
        .history-card { background:#fff; border:1px solid #E5E7EB; border-radius:12px; padding:.55rem .65rem; margin-bottom:.35rem; }
        .muted { color:#6B7280; font-size:.88rem; margin-top:.15rem; }
        .pill { display:inline-block; border:1px solid #D1D5DB; border-radius:999px; padding:.15rem .45rem; margin:.08rem .16rem .08rem 0; font-size:.8rem; }
        .explore-card { background:#FFF7ED; border:1px solid #FED7AA; border-radius:12px; padding:.55rem .7rem; margin-bottom:.35rem; }
        .mode-pill { display:inline-block; background:#F1F5F9; color:#0F172A; border:1px solid #CBD5E1; border-radius:999px; padding:.15rem .55rem; font-size:.82rem; }
        .info-card { background:#F8FAFC; border:1px solid #E2E8F0; border-radius:12px; padding:.55rem .7rem; margin:.2rem 0 .4rem 0; }
        .delta-chip-new { display:inline-block; background:#ECFDF5; color:#065F46; border:1px solid #A7F3D0; border-radius:999px; padding:.12rem .45rem; font-size:.78rem; margin-right:.25rem;}
        .delta-chip-stay { display:inline-block; background:#EFF6FF; color:#1D4ED8; border:1px solid #BFDBFE; border-radius:999px; padding:.12rem .45rem; font-size:.78rem; margin-right:.25rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    apply_branding()
    customers = load_demo_customers()
    default_manual_text = (
        "Test Cabernet | Cabernet Sauvignon | Napa Valley | USA | dark fruit blackberry cassis cedar oak vanilla firm tannins spice\n"
    )

    st.markdown(
        """
        <div class="hero">
          <div class="hero-title">AI Sommelier Assistant</div>
          <div class="hero-sub">Customer-profile demo: build taste from purchase history, recommend from 130k wines, and explain why.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Demo Controls")
        ollama_models = available_ollama_models()
        input_mode = st.radio("Input Mode", ["Demo Customers", "Manual Wine List Test"], index=0)
        customer: Optional[DemoCustomer] = None
        manual_history: List[HistoryWineInput] = []
        parse_errors: List[str] = []
        if input_mode == "Demo Customers":
            customer_names = [c.name for c in customers]
            selected = st.selectbox("Choose Customer", customer_names, index=1)
            customer = next(c for c in customers if c.name == selected)
            st.caption(f"{customer.customer_id} • {len(customer.purchased_wine_names)} purchase(s) in history")
        else:
            st.caption("Paste 1 or more wines (one line each)")
            raw_manual = st.text_area(
                "Format: name | variety | region | country | [description]",
                value=default_manual_text,
                height=180,
                help="Use one line per wine. Description is optional; the system can still run on metadata (name/variety/region/country), but taste profile explainability will be weaker.",
            )
            manual_history, parse_errors = parse_manual_history_input(raw_manual)
            if parse_errors:
                for err in parse_errors[:5]:
                    st.error(err)
            st.caption(f"Parsed {len(manual_history)} wine(s) for manual history")
            no_desc_count = sum(1 for w in manual_history if not (w.description or "").strip())
            if no_desc_count:
                st.caption(
                    f"{no_desc_count} wine(s) missing description: system will continue using metadata retrieval/category matching; taste-profile chart/explanations may be sparse."
                )
            customer = DemoCustomer(
                customer_id="MANUAL_TEST",
                name=f"Manual Test Customer ({len(manual_history)} wine{'s' if len(manual_history)!=1 else ''})",
                purchased_wine_names=[],
            )
        st.markdown("---")
        override_count = len(load_category_overrides())
        st.caption(f"Category overrides loaded: {override_count}")
        st.subheader("Low-Info Enrichment")
        use_ollama_fallback = st.checkbox(
            "Use Ollama fallback for name-only / low-info wines",
            value=True,
            disabled=(len(ollama_models) == 0),
        )
        if ollama_models:
            default_idx = ollama_models.index("llama3.1:8b") if "llama3.1:8b" in ollama_models else 0
            ollama_model = st.selectbox("Ollama model", ollama_models, index=default_idx)
        else:
            ollama_model = ""
            st.caption("No local Ollama models found.")

        available_hist_categories = []
        history_for_category_ui: List[HistoryWineInput | DemoWine] = []
        if input_mode == "Demo Customers" and customer is not None:
            history_for_category_ui = enrich_history_wines(
                customer_history(customer),
                use_ollama_fallback=use_ollama_fallback,
                ollama_model=ollama_model,
            )
        elif manual_history:
            history_for_category_ui = enrich_history_wines(
                manual_history,
                use_ollama_fallback=use_ollama_fallback,
                ollama_model=ollama_model,
            )
        if history_for_category_ui:
            available_hist_categories = build_customer_category_profiles(history_for_category_ui).get("available_categories", [])
        category_options = ["Auto (dominant category)"] + [CATEGORY_LABEL_MAP.get(c, c) for c in available_hist_categories]
        selected_category_label = st.selectbox("Recommendation category", category_options, index=0)
        label_to_cat = {CATEGORY_LABEL_MAP.get(c, c): c for c in available_hist_categories}
        selected_category = label_to_cat.get(selected_category_label)
        st.subheader("Taste Adjustment")
        more_fruity = st.slider("More fruity", 0.0, 1.0, 0.0, 0.05)
        less_tannin = st.slider("Less tannin", 0.0, 1.0, 0.0, 0.05)
        more_earthy = st.slider("More earthy", 0.0, 1.0, 0.0, 0.05)
        less_oak = st.slider("Less oak", 0.0, 1.0, 0.0, 0.05)
        if st.button("Reset sliders", use_container_width=True):
            st.rerun()
        top_n = st.slider("Recommendations to show", 3, 5, 3)
        st.markdown("---")
        st.caption(f"Catalog: {Path(load_catalog_index()['dataset_path']).name}")
        st.caption("Similarity Mode: ranks by model/history match (x-axis)")
        st.caption("Adjusted Taste Mode: reranks full catalog using adjusted taste profile")
        show_debug = st.checkbox("Show debug checks", value=False)

    sliders = {
        "more_fruity": more_fruity,
        "less_tannin": less_tannin,
        "more_earthy": more_earthy,
        "less_oak": less_oak,
    }
    valid_manual = not (input_mode == "Manual Wine List Test" and (parse_errors or len(manual_history) == 0))
    if not valid_manual:
        st.error("Manual input has parsing issues or no wines. Fix the lines in the sidebar to continue.")
        st.stop()

    if has_slider_adjustments(sliders):
        diff_pack = compute_baseline_adjusted_diff(
            customer,
            manual_history,
            sliders,
            selected_category,
            use_ollama_fallback,
            ollama_model,
            top_n=top_n,
        )
        result = diff_pack["adjusted"]
        baseline_result = diff_pack["baseline"]
        diff_new_ids = diff_pack["new_ids"]
        diff_dropped_ids = diff_pack["dropped_ids"]
    else:
        result = retrieve_and_rank_for_customer(
            customer,
            sliders,
            manual_history=manual_history,
            selected_category=selected_category,
            use_ollama_fallback=use_ollama_fallback,
            ollama_model=ollama_model,
            top_n=top_n,
        )
        baseline_result = result
        diff_new_ids = set()
        diff_dropped_ids = set()
    debug_checks = compute_debug_checks(result, sliders)

    radar_dims = choose_radar_dims(result["base_profile"], result["adjusted_profile"], max_dims=8)
    hidden_active_dims = [
        d for d, s in sorted(result["adjusted_profile"].items(), key=lambda x: (-x[1], x[0]))
        if s > 0 and d not in radar_dims
    ]

    top = st.columns([1.0, 1.25], gap="large")
    with top[0]:
        st.subheader("Customer Taste Profile")
        cat_info = result.get("category_info", {})
        if cat_info.get("counts"):
            st.caption("Category-first profiling: customer category distribution is estimated first, then taste profile is built within the selected category.")
            cat_df = category_distribution_df(cat_info)
            if not cat_df.empty:
                fig_cat = px.bar(
                    cat_df,
                    x="category_label",
                    y="share",
                    text=cat_df["share"].map(lambda s: f"{int(round(s * 100))}%"),
                    color="category_label",
                    color_discrete_sequence=["#0F766E", "#2563EB", "#D97706", "#DB2777", "#7C3AED", "#DC2626", "#6B7280", "#94A3B8"],
                    height=170,
                )
                fig_cat.update_layout(margin=dict(l=6, r=6, t=6, b=6), showlegend=False, yaxis_title="", xaxis_title="")
                fig_cat.update_yaxes(range=[0, 1])
                st.plotly_chart(fig_cat, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                f"{category_summary_text(cat_info)} | Active recommendation category: "
                f"{CATEGORY_LABEL_MAP.get(result.get('active_category', 'unknown/other'), 'Other')}"
            )
            unknown_hist = [r for r in (cat_info.get("history_category_rows", []) or []) if r.get("category") == "unknown/other"]
            if unknown_hist:
                st.warning(
                    "Some purchased wines are still in 'Other'. "
                    "Patch rules or run offline Ollama fallback for unknowns to improve category-first profiling."
                )
                st.caption("Unknown in history: " + ", ".join([str(r.get("name", "")) for r in unknown_hist[:3]]))
        st.plotly_chart(
            radar_chart(result["base_profile"], result["adjusted_profile"], radar_dims),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown(f"""<span class="mode-pill">{result['ranking_mode']}</span>""", unsafe_allow_html=True)
        st.caption(
            f"Profile built from {len(result.get('active_history', result['history']))} purchased wine(s) in "
            f"{CATEGORY_LABEL_MAP.get(result.get('active_category','unknown/other'), 'Other')}. "
            f"Profile type: {result['customer_profile'].get('profile_mode','')} "
            f"(coherence {result['customer_profile'].get('profile_coherence',0):.2f})."
        )
        if len(result.get("active_history", result["history"])) > 1:
            st.markdown(
                f"""
                <div class="info-card">
                  <strong>Category-first profile:</strong> recommendations are filtered to the selected wine category first,
                  then ranked by taste/model similarity. This avoids red/white/sparkling preferences getting averaged together.
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("**Top Taste Summary**")
        st.write(summary_text(result["adjusted_profile"]))
        st.caption("Radar dimensions shown")
        st.write(" · ".join([RADAR_LABEL_MAP.get(d, d.replace("_", " ").title()) for d in radar_dims]))
        if hidden_active_dims:
            st.caption(
                "Active dimensions not shown on radar: "
                + ", ".join([RADAR_LABEL_MAP.get(d, d.replace("_", " ").title()) for d in hidden_active_dims[:4]])
            )
        top_desc = result["customer_profile"]["top_descriptors"]
        st.caption("Taste evidence from known purchase history")
        st.write(", ".join([d["term"] for d in top_desc[:10]]) if top_desc else "No strong descriptors extracted.")
        if any(getattr(h, "enrichment_method", "") != "provided" for h in result["history"]):
            st.caption("Name-only or low-info wines were enriched using local catalog matching first, then Ollama fallback if enabled.")

    with top[1]:
        st.subheader("Recommended Wines (Best Match)")
        if result["slider_mode"]:
            if diff_new_ids:
                st.markdown(
                    " ".join([f'<span class=\"delta-chip-new\">New from adjustment</span>' for _ in range(1)]),
                    unsafe_allow_html=True,
                )
                st.caption(f"{len(diff_new_ids)} recommendation(s) changed after slider adjustments.")
            else:
                st.caption("Sliders changed, but the same top recommendations remained (ranking scores may still shift).")
        for i, rec in enumerate(result["top_recs"], start=1):
            if result["slider_mode"]:
                badge = (
                    '<span class="delta-chip-new">New from adjustment</span>'
                    if rec["wine_id"] in diff_new_ids
                    else '<span class="delta-chip-stay">Stayed from baseline</span>'
                )
                st.markdown(badge, unsafe_allow_html=True)
            render_recommendation_card(rec, i)
            st.markdown("---")

    left, right = st.columns([0.95, 1.25], gap="large")
    with left:
        render_purchase_history(result["history"], result.get("category_info"))
        st.markdown("### You May Also Explore")
        for rec in result["exploration"]:
            st.markdown(
                f"""
                <div class="explore-card">
                  <strong>{rec['title']}</strong><br/>
                  <span class="muted">{rec.get('variety','')} • {rec.get('region','')}</span><br/>
                  <span style="color:#9A3412"><strong>Why explore:</strong></span> {rec.get('exploration_reason','')}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right:
        with st.expander("Why These Wines? Recommendation Space (130k catalog)", expanded=False):
            st.plotly_chart(candidate_scatter(result["scatter_df"]), use_container_width=True, config={"displayModeBar": False})
            if result["slider_mode"]:
                st.caption("Adjusted Taste Mode: orange points are selected by a blended score (taste profile weighted more heavily than model similarity).")
            else:
                st.caption("Similarity Mode: orange points are selected mostly by model/history similarity (x-axis).")
            st.caption("Top-right is the strongest combined zone. Orange points are the current top recommendations.")
            st.caption(
                f"Scatter points shown are filtered to category: {CATEGORY_LABEL_MAP.get(result.get('active_category','unknown/other'), 'Other')}."
            )
        if result["slider_mode"] and diff_dropped_ids:
            with st.expander("What changed from baseline?", expanded=False):
                baseline_map = {r["wine_id"]: r for r in baseline_result["top_recs"]}
                baseline_ids = [r["wine_id"] for r in baseline_result["top_recs"]]
                dropped = [baseline_map[i] for i in baseline_ids if i in diff_dropped_ids]
                if dropped:
                    for r in dropped:
                        st.write(f"- Dropped: {r['title']}")

    if show_debug:
        st.markdown("### Debug Checks")
        cdbg1, cdbg2 = st.columns([1, 1])
        with cdbg1:
            st.json(debug_checks)
        with cdbg2:
            debug_table = pd.DataFrame(
                [
                    {
                        "rank": i + 1,
                        "wine_id": r["wine_id"],
                        "title": r["title"][:70],
                        "model_sim": round(float(r["retrieval_norm"]), 4),
                        "taste_sim": round(float(r["profile_similarity"]), 4),
                        "final_score": round(float(r["final_score"]), 4),
                        "shared_kw_n": len(r.get("shared_keywords", [])),
                        "shared_top_dims": ", ".join(r.get("shared_top_dimensions", [])),
                    }
                    for i, r in enumerate(result["top_recs"])
                ]
            )
            st.dataframe(debug_table, use_container_width=True, hide_index=True)

    with st.expander("Internal debug (for tuning / demo prep)", expanded=False):
        st.json(
            {
                "customer_id": customer.customer_id,
                "history_count": len(result["history"]),
                "active_history_count": len(result.get("active_history", [])),
                "ranking_mode": result["ranking_mode"],
                "active_category": result.get("active_category"),
                "category_distribution": result.get("category_info", {}).get("shares", {}),
                "base_top_dimensions": result["customer_profile"]["top_dimensions"],
                "adjusted_profile": result["adjusted_profile"],
                "debug_checks": debug_checks,
                "history_category_rows": result.get("category_info", {}).get("history_category_rows", []),
                "classification_source_counts": result.get("category_info", {}).get("classification_source_counts", {}),
                "overrides_loaded_count": len(load_category_overrides()),
                "history_enrichment": [
                    {
                        "name": h.name,
                        "method": getattr(h, "enrichment_method", ""),
                        "confidence": round(float(getattr(h, "enrichment_confidence", 0.0)), 4),
                        "variety": h.variety,
                        "region": h.region,
                        "country": h.country,
                    }
                    for h in result["history"]
                ],
                "ollama_fallback_used": result.get("ollama_fallback_used", False),
            }
        )


if __name__ == "__main__":
    main()
