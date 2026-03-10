#!/usr/bin/env python3
"""Offline fallback classifier for unknown wine categories using Ollama.

Usage:
  python3 scripts/classify_unknown_categories_ollama.py --model llama3.2:3b --limit 200

Writes overrides to outputs/category_overrides.csv for rows that the heuristic classifier
currently labels as unknown/other.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from preprocess import load_wine_dataset
from wine_category import CATEGORY_ORDER, classify_wine_category, clear_category_overrides_cache


ALLOWED = [c for c in CATEGORY_ORDER]
ALLOWED_SET = set(ALLOWED)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(ROOT / "data" / "wine_reviews.csv"))
    p.add_argument("--out", default=str(ROOT / "outputs" / "category_overrides.csv"))
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--replace", action="store_true", help="Rewrite output file instead of appending/merging.")
    return p.parse_args()


def build_prompt(row: Dict[str, str]) -> str:
    return f"""Classify this wine into exactly one category.

Allowed categories:
{", ".join(ALLOWED)}

Rules:
- Output JSON only: {{"category":"<one allowed category>","reason":"short reason"}}
- If uncertain, use "unknown/other".
- Prefer variety/title cues over noisy prose.

Wine:
title: {row.get("title","")}
variety: {row.get("variety","")}
country: {row.get("country","")}
province: {row.get("province","") or row.get("region_1","")}
description: {row.get("description","")}
"""


def run_ollama(model: str, prompt: str) -> Dict[str, str]:
    proc = subprocess.run(
        ["ollama", "run", model, prompt],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"ollama exited {proc.returncode}")
    text = proc.stdout.strip()
    # Try JSON first, then recover with regex.
    try:
        obj = json.loads(text)
        return {
            "category": str(obj.get("category", "unknown/other")).strip().lower(),
            "reason": str(obj.get("reason", "")).strip(),
            "raw": text,
        }
    except Exception:
        m = re.search(r'"?category"?\s*[:=]\s*"?(red|white|sparkling/champagne|rose|fortified|dessert/sweet|orange|unknown/other)"?', text, re.I)
        cat = m.group(1).lower() if m else "unknown/other"
        return {"category": cat, "reason": "", "raw": text}


def load_existing_overrides(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    out: Dict[str, Dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = str(row.get("wine_id", "")).strip() or f"tv::{row.get('title','')}||{row.get('variety','')}"
            out[key] = row
    return out


def main() -> int:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wines = load_wine_dataset(in_path)
    unknown_rows: List[Dict[str, str]] = []
    for row in wines:
        cat = classify_wine_category(
            variety=str(row.get("variety", "")),
            title=str(row.get("title", "")),
            description=str(row.get("description", "")),
        )
        if cat == "unknown/other":
            unknown_rows.append(row)

    if args.offset:
        unknown_rows = unknown_rows[args.offset:]
    if args.limit > 0:
        unknown_rows = unknown_rows[: args.limit]

    print(f"Loaded {len(wines)} wines; heuristic unknowns selected for fallback: {len(unknown_rows)}")
    if args.dry_run:
        for row in unknown_rows[:10]:
            print(f"- {row.get('wine_id')} | {row.get('title')} | {row.get('variety')}")
        return 0

    existing = {} if args.replace else load_existing_overrides(out_path)
    results = []
    for i, row in enumerate(unknown_rows, start=1):
        try:
            pred = run_ollama(args.model, build_prompt(row))
        except Exception as exc:
            print(f"[{i}/{len(unknown_rows)}] ERROR {row.get('title','')}: {exc}")
            continue
        cat = pred.get("category", "unknown/other")
        if cat not in ALLOWED_SET:
            cat = "unknown/other"
        rec = {
            "wine_id": str(row.get("wine_id", "")),
            "title": str(row.get("title", "")),
            "variety": str(row.get("variety", "")),
            "predicted_category": cat,
            "source": "ollama_fallback_unknown_only",
            "model": args.model,
            "reason": pred.get("reason", ""),
            "raw_output": pred.get("raw", "")[:500],
        }
        results.append(rec)
        key = rec["wine_id"].strip() or f"tv::{rec['title']}||{rec['variety']}"
        existing[key] = rec
        print(f"[{i}/{len(unknown_rows)}] {rec['title'][:70]} -> {cat}")

    fieldnames = ["wine_id", "title", "variety", "predicted_category", "source", "model", "reason", "raw_output"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in existing.values():
            writer.writerow({k: rec.get(k, "") for k in fieldnames})

    clear_category_overrides_cache()
    print(f"Wrote {len(existing)} overrides to {out_path}")
    print(f"New records in this run: {len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

