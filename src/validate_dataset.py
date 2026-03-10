"""Validate the primary Kaggle-style wine reviews CSV."""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from .preprocess import get_dataset_schema, resolve_column_name


REQUIRED_LOGICAL_COLUMNS = ["description", "variety", "country", "points"]


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    path = root / "data" / "wine_reviews.csv"

    if not path.exists():
        print("Missing dataset: data/wine_reviews.csv", file=sys.stderr)
        return 1

    schema = get_dataset_schema(path)
    fieldnames = schema["fieldnames"]
    resolved = schema["resolved"]

    missing = [col for col in REQUIRED_LOGICAL_COLUMNS if not resolved.get(col)]
    if missing:
        print(f"Dataset validation failed. Missing required columns: {', '.join(missing)}", file=sys.stderr)
        print(f"Available columns: {', '.join(fieldnames)}", file=sys.stderr)
        return 1

    null_counts = {col: 0 for col in REQUIRED_LOGICAL_COLUMNS}
    row_count = 0
    variety_counter: Counter[str] = Counter()

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_count += 1
            for logical in REQUIRED_LOGICAL_COLUMNS:
                col = resolved[logical]
                value = "" if col is None else str(row.get(col, "")).strip()
                if value == "" or value.lower() in {"nan", "none", "null"}:
                    null_counts[logical] += 1
            variety_col = resolved["variety"]
            variety = str(row.get(variety_col, "")).strip() if variety_col else ""
            if variety:
                variety_counter[variety] += 1

    if row_count == 0:
        print("Dataset validation failed. CSV has zero rows.", file=sys.stderr)
        return 1

    print(f"Dataset: {path}")
    print(f"Row count: {row_count}")
    print("Null counts (required fields):")
    for logical in REQUIRED_LOGICAL_COLUMNS:
        print(f"  {logical}: {null_counts[logical]}")
    print("Top 10 varieties:")
    for variety, count in variety_counter.most_common(10):
        print(f"  {variety}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

