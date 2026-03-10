"""Frozen v1 taste taxonomy for deterministic profile extraction."""

from __future__ import annotations

TASTE_TAXONOMY_V1 = [
    {
        "dimension": "dark_fruit",
        "k": 2,
        "keywords": ["blackberry", "blackberries", "blackcurrant", "currant", "cassis", "plum", "plums", "blueberry", "blueberries", "black_cherry"],
        "phrases": ["dark fruit", "dark fruits", "black cherry"],
    },
    {
        "dimension": "red_fruit",
        "k": 2,
        "keywords": ["cherry", "cherries", "raspberry", "raspberries", "strawberry", "strawberries", "cranberry", "red_berry", "berries"],
        "phrases": ["red fruit", "red fruits", "red berry", "red berries"],
    },
    {
        "dimension": "citrus",
        "k": 2,
        "keywords": ["citrus", "lemon", "lime", "grapefruit", "orange", "zest", "zesty"],
        "phrases": ["lemon zest", "lime zest", "citrus zest"],
    },
    {
        "dimension": "orchard_fruit",
        "k": 2,
        "keywords": ["apple", "apples", "pear", "pears", "quince"],
        "phrases": ["green apple"],
    },
    {
        "dimension": "tropical",
        "k": 2,
        "keywords": ["pineapple", "mango", "papaya", "passionfruit", "passion", "guava", "tropical", "melon", "kiwi"],
        "phrases": ["tropical fruit", "tropical fruits", "passion fruit"],
    },
    {
        "dimension": "floral",
        "k": 2,
        "keywords": ["floral", "flower", "flowers", "violet", "violets", "rose", "roses", "blossom", "aromatic", "perfumed"],
        "phrases": ["dried rose", "white flowers"],
    },
    {
        "dimension": "herbal",
        "k": 2,
        "keywords": ["herb", "herbs", "herbal", "sage", "thyme", "mint", "eucalyptus", "olive", "olive_leaf", "grass", "grassy", "gooseberry"],
        "phrases": ["olive leaf", "fresh cut grass", "fresh-cut grass", "cut grass"],
    },
    {
        "dimension": "spice",
        "k": 2,
        "keywords": ["spice", "spices", "spicy", "pepper", "peppery", "clove", "cloves", "licorice", "anise"],
        "phrases": ["black pepper", "sweet spice", "baking spice", "baking spices"],
    },
    {
        "dimension": "oak",
        "k": 2,
        "keywords": ["oak", "oaky", "cedar", "toasty", "toast"],
        "phrases": ["oak aged", "new oak"],
    },
    {
        "dimension": "vanilla",
        "k": 2,
        "keywords": ["vanilla", "vanillin"],
        "phrases": [],
    },
    {
        "dimension": "earthy",
        "k": 2,
        "keywords": ["earth", "earthy", "mushroom", "mushrooms", "forest_floor", "savory"],
        "phrases": ["forest floor"],
    },
    {
        "dimension": "leather_tobacco",
        "k": 2,
        "keywords": ["leather", "tobacco", "graphite"],
        "phrases": [],
    },
    {
        "dimension": "chocolate",
        "k": 2,
        "keywords": ["chocolate", "cocoa", "mocha"],
        "phrases": ["dark chocolate"],
    },
    {
        "dimension": "coffee",
        "k": 2,
        "keywords": ["coffee", "espresso"],
        "phrases": [],
    },
    {
        "dimension": "minerality",
        "k": 2,
        "keywords": ["mineral", "minerality", "saline", "chalk", "chalky", "flint"],
        "phrases": [],
    },
    {
        "dimension": "acidity",
        "k": 2,
        "keywords": ["acidity", "acidic", "fresh", "bright", "zippy", "crisp", "lively"],
        "phrases": ["crisp acidity", "high acidity", "bright acidity", "zesty finish"],
    },
    {
        "dimension": "tannin",
        "k": 2,
        "keywords": ["tannin", "tannins", "structured"],
        "phrases": ["high tannin", "firm tannins", "fine grained tannins", "fine-grained tannins"],
    },
    {
        "dimension": "sweetness",
        "k": 2,
        "keywords": ["sweet", "jammy"],
        "phrases": ["off dry", "off-dry"],
    },
    {
        "dimension": "body_light",
        "k": 1,
        "keywords": ["delicate"],
        "phrases": ["light bodied", "light-bodied", "light body"],
    },
    {
        "dimension": "body_full",
        "k": 1,
        "keywords": ["rich", "dense"],
        "phrases": ["full bodied", "full-bodied", "full body"],
    },
]

TASTE_DIMENSIONS_V1 = [item["dimension"] for item in TASTE_TAXONOMY_V1]
