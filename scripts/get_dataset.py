#!/usr/bin/env python3
"""Validate and copy a locally downloaded wine reviews CSV into data/wine_reviews.csv.

Direct automated download is not included here because many public datasets (e.g., Kaggle)
require authenticated access and may have licensing restrictions.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path


REQUIRED_COLUMNS = {"description", "variety", "country"}
RECOMMENDED_COLUMNS = {"points", "price"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a wine review CSV and copy it to data/wine_reviews.csv",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a downloaded wine reviews CSV (e.g., Wine Enthusiast Kaggle export).",
    )
    parser.add_argument(
        "--output",
        default="data/wine_reviews.csv",
        help="Destination path (default: data/wine_reviews.csv)",
    )
    return parser.parse_args()


def read_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            return next(reader)
        except StopIteration:
            raise SystemExit(f"CSV is empty: {path}")


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).resolve()

    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")

    header = [h.strip() for h in read_header(input_path)]
    header_set = set(header)
    missing = sorted(REQUIRED_COLUMNS - header_set)
    if missing:
        raise SystemExit(
            "Dataset validation failed. Missing required columns: "
            + ", ".join(missing)
            + f"\nFound columns: {', '.join(header)}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_path, output_path)

    present_recommended = sorted(RECOMMENDED_COLUMNS & header_set)
    missing_recommended = sorted(RECOMMENDED_COLUMNS - header_set)

    print(f"Copied dataset to {output_path}")
    print(f"Required columns present: {', '.join(sorted(REQUIRED_COLUMNS))}")
    if present_recommended:
        print(f"Recommended columns present: {', '.join(present_recommended)}")
    if missing_recommended:
        print(
            "Recommended columns missing (pipeline still runs): "
            + ", ".join(missing_recommended),
            file=sys.stderr,
        )
    print("Next step: python3 scripts/run_mvp.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
