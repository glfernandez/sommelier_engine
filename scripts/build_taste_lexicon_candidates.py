#!/usr/bin/env python3
"""Extract candidate taste terms/phrases from wine description corpus.

Purpose:
- Mine frequent unigrams/bigrams from Kaggle wine descriptions
- Produce a reviewable candidate list for taxonomy expansion
- Keep runtime deterministic (no LLM calls here)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from preprocess import load_wine_dataset, tokenize


DEFAULT_EXCLUDE = {
    "wine",
    "palate",
    "finish",
    "aromas",
    "aroma",
    "nose",
    "notes",
    "offers",
    "showing",
    "shows",
    "flavors",
    "flavor",
    "drink",
    "drinking",
    "texture",
    "mouth",
    "mouthfeel",
    "lingers",
    "alongside",
    "hint",
    "hints",
    "note",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build candidate taste lexicon from wine descriptions")
    p.add_argument("--input", default="data/wine_reviews.csv", help="Primary catalog CSV path")
    p.add_argument("--top-unigrams", type=int, default=800)
    p.add_argument("--top-bigrams", type=int, default=800)
    p.add_argument("--min-term-count", type=int, default=20)
    p.add_argument("--min-bigram-count", type=int, default=10)
    p.add_argument("--output-dir", default="outputs/lexicon_candidates")
    return p.parse_args()


def resolve_input(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    if p.exists():
        return p
    fallback = ROOT / "data" / "sample_wine_reviews.csv"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Input dataset not found: {p}")


def is_good_token(tok: str) -> bool:
    if len(tok) < 3:
        return False
    if tok.isdigit():
        return False
    if tok in DEFAULT_EXCLUDE:
        return False
    return True


def main() -> int:
    args = parse_args()
    input_path = resolve_input(args.input)
    outdir = Path(args.output_dir)
    if not outdir.is_absolute():
        outdir = ROOT / outdir
    outdir.mkdir(parents=True, exist_ok=True)

    wines = load_wine_dataset(input_path)
    unigram_counts: Counter[str] = Counter()
    bigram_counts: Counter[str] = Counter()

    for wine in wines:
        desc = wine.get("description", "")
        toks = [t for t in tokenize(desc) if is_good_token(t)]
        unigram_counts.update(toks)
        for a, b in zip(toks, toks[1:]):
            if not is_good_token(a) or not is_good_token(b):
                continue
            bigram = f"{a} {b}"
            bigram_counts[bigram] += 1

    unigrams = [
        {"term": term, "count": count}
        for term, count in unigram_counts.most_common(args.top_unigrams)
        if count >= args.min_term_count
    ]
    bigrams = [
        {"phrase": phrase, "count": count}
        for phrase, count in bigram_counts.most_common(args.top_bigrams)
        if count >= args.min_bigram_count
    ]

    with (outdir / "candidate_unigrams.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["term", "count"])
        w.writeheader()
        w.writerows(unigrams)
    with (outdir / "candidate_bigrams.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["phrase", "count"])
        w.writeheader()
        w.writerows(bigrams)

    summary = {
        "dataset_path": str(input_path.resolve()),
        "rows_used": len(wines),
        "top_unigrams_written": len(unigrams),
        "top_bigrams_written": len(bigrams),
        "min_term_count": args.min_term_count,
        "min_bigram_count": args.min_bigram_count,
        "exclude_tokens": sorted(DEFAULT_EXCLUDE),
        "top_25_unigrams_preview": unigrams[:25],
        "top_25_bigrams_preview": bigrams[:25],
    }
    with (outdir / "lexicon_candidates_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(f"Lexicon candidates written to {outdir}")
    print(f"Rows used: {len(wines)} | Unigrams: {len(unigrams)} | Bigrams: {len(bigrams)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

