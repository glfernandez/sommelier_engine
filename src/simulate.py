"""Synthetic customer purchase generation with simple realism constraints."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List


def infer_taste_tags(clean_text: str) -> List[str]:
    text = (clean_text or "").lower()
    mapping = {
        "fruity": ["fruit", "apple", "pear", "peach", "apricot", "plum"],
        "citrus": ["citrus", "lemon", "lime", "zest"],
        "berry": ["berry", "blackberry", "raspberry", "strawberry", "blueberry", "cherry"],
        "oak": ["oak", "cedar", "toast", "smoky"],
        "vanilla": ["vanilla", "brioche", "butter", "creamy"],
        "earthy": ["earthy", "mineral", "minerality", "herbs"],
        "spicy": ["spice", "spicy", "pepper"],
        "tannin": ["tannin", "tannins", "structured"],
        "acidity": ["acid", "acidity", "crisp", "fresh"],
    }
    tags: List[str] = []
    for tag, keywords in mapping.items():
        if any(k in text for k in keywords):
            tags.append(tag)
    return tags or ["fruity"]


@dataclass
class CustomerCluster:
    customer_id: str
    preferred_variety: str
    preferred_country: str
    preferred_region: str
    preferred_tags: List[str]
    budget_anchor: float


def _safe_price(value: object) -> float:
    try:
        if value is None or str(value).strip() == "":
            return 20.0
        return float(value)
    except (TypeError, ValueError):
        return 20.0


def _pick_weighted(rng: random.Random, values: List[str]) -> str:
    if not values:
        return ""
    return rng.choice(values)


def _top_values(wines: List[Dict[str, str]], key: str, min_count: int = 20) -> List[str]:
    counts: Dict[str, int] = {}
    for w in wines:
        value = (w.get(key) or "").strip()
        if not value:
            continue
        counts[value] = counts.get(value, 0) + 1
    vals = [v for v, c in counts.items() if c >= min_count]
    if not vals:
        vals = sorted(counts, key=counts.get, reverse=True)[:100]
    return vals


def build_customer_clusters(num_customers: int, wines: List[Dict[str, str]], rng: random.Random) -> List[CustomerCluster]:
    variety_choices = _top_values(wines, "variety", min_count=30)
    country_choices = _top_values(wines, "country", min_count=30)
    region_choices = _top_values(wines, "province", min_count=20) or _top_values(wines, "region_1", min_count=20)

    clusters: List[CustomerCluster] = []
    for idx in range(1, num_customers + 1):
        preferred_variety = _pick_weighted(rng, variety_choices)
        preferred_country = _pick_weighted(rng, country_choices)
        preferred_region = _pick_weighted(rng, region_choices)
        preferred_tags = rng.sample(
            ["fruity", "citrus", "berry", "oak", "earthy", "spicy", "tannin", "acidity"],
            k=rng.choice([2, 3]),
        )
        clusters.append(
            CustomerCluster(
                customer_id=f"C{idx:05d}",
                preferred_variety=preferred_variety,
                preferred_country=preferred_country,
                preferred_region=preferred_region,
                preferred_tags=preferred_tags,
                budget_anchor=rng.choice([12.0, 18.0, 25.0, 35.0, 50.0]),
            )
        )
    return clusters


def _score_wine_for_customer(
    wine: Dict[str, str],
    tags: List[str],
    cluster: CustomerCluster,
    price: float,
    rng: random.Random,
    repeat_count: int,
) -> float:
    score = 0.0
    if cluster.preferred_variety and wine.get("variety") == cluster.preferred_variety:
        score += 2.5
    if cluster.preferred_country and wine.get("country") == cluster.preferred_country:
        score += 1.0
    if cluster.preferred_region and (
        wine.get("province") == cluster.preferred_region or wine.get("region_1") == cluster.preferred_region
    ):
        score += 0.75
    score += 0.45 * len(set(tags) & set(cluster.preferred_tags))
    score += (float(wine.get("points") or 0) / 100.0) * 0.3 if str(wine.get("points", "")).isdigit() else 0.0
    price_penalty = min(abs(price - cluster.budget_anchor) / max(cluster.budget_anchor, 1.0), 3.0) * 0.5
    score -= price_penalty
    score += rng.random() * 0.25
    score -= repeat_count * 0.2
    return score


def simulate_purchases(
    wines: List[Dict[str, str]],
    num_customers: int = 500,
    min_orders: int = 5,
    max_orders: int = 20,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Generate purchase events with style consistency, price bands, and some exploration.

    The last purchase per customer is forced to be an unseen wine (when possible) so
    time-based holdout evaluation remains valid for unseen-item recommendation.
    """

    rng = random.Random(seed)
    if not wines:
        return []

    wine_tags = {w["wine_id"]: infer_taste_tags(w.get("clean_text", "")) for w in wines}
    wine_prices = {w["wine_id"]: _safe_price(w.get("price", "")) for w in wines}
    wine_by_id = {w["wine_id"]: w for w in wines}
    clusters = build_customer_clusters(num_customers, wines, rng)
    purchases: List[Dict[str, object]] = []
    ts = 1

    # Lightweight indexes keep candidate scoring tractable on large catalogs.
    by_variety: Dict[str, List[str]] = {}
    by_country: Dict[str, List[str]] = {}
    by_region: Dict[str, List[str]] = {}
    for w in wines:
        for key, index in [("variety", by_variety), ("country", by_country), ("province", by_region)]:
            value = (w.get(key) or "").strip()
            if not value:
                continue
            index.setdefault(value, []).append(w["wine_id"])

    all_wine_ids = [w["wine_id"] for w in wines]

    for cluster in clusters:
        n_orders = rng.randint(min_orders, min(max_orders, max(min_orders, len(wines))))
        customer_events: List[str] = []
        unique_seen: set[str] = set()
        repeat_counts: Dict[str, int] = {}

        for order_idx in range(n_orders):
            is_last_order = order_idx == n_orders - 1
            explore_prob = 0.2 if not is_last_order else 0.1
            allow_repeat = not is_last_order and rng.random() < 0.35 and bool(customer_events)

            candidate_ids: List[str] = []
            candidate_ids.extend(rng.sample(all_wine_ids, k=min(120, len(all_wine_ids))))
            candidate_ids.extend(by_variety.get(cluster.preferred_variety, [])[:300])
            candidate_ids.extend(by_country.get(cluster.preferred_country, [])[:300])
            candidate_ids.extend(by_region.get(cluster.preferred_region, [])[:200])

            # Deduplicate while preserving order.
            seen = set()
            deduped_candidates = []
            for wine_id in candidate_ids:
                if wine_id in seen:
                    continue
                seen.add(wine_id)
                deduped_candidates.append(wine_id)

            scored: List[tuple[float, str]] = []
            for wine_id in deduped_candidates:
                if is_last_order and wine_id in unique_seen:
                    continue
                if (not allow_repeat or rng.random() > 0.5) and (not is_last_order) and wine_id in unique_seen:
                    continue
                wine = wine_by_id[wine_id]
                tags = wine_tags[wine_id]
                score = _score_wine_for_customer(
                    wine=wine,
                    tags=tags,
                    cluster=cluster,
                    price=wine_prices[wine_id],
                    rng=rng,
                    repeat_count=repeat_counts.get(wine_id, 0),
                )
                if rng.random() < explore_prob:
                    score += rng.random() * 0.3
                scored.append((score, wine_id))

            if not scored:
                fallback_unseen = [w for w in all_wine_ids if w not in unique_seen]
                if not fallback_unseen:
                    fallback_unseen = all_wine_ids
                selected_wine = rng.choice(fallback_unseen)
            else:
                scored.sort(reverse=True)
                top_pool = scored[: min(8, len(scored))]
                _, selected_wine = rng.choice(top_pool)

            customer_events.append(selected_wine)
            repeat_counts[selected_wine] = repeat_counts.get(selected_wine, 0) + 1
            unique_seen.add(selected_wine)

        for wine_id in customer_events:
            purchases.append({"customer_id": cluster.customer_id, "wine_id": wine_id, "timestamp": ts})
            ts += 1

    return purchases

