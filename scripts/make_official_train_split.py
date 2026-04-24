#!/usr/bin/env python3
"""
Generate and persist the official train/val tile-level manifest.

This script runs ONCE with a fixed --split_seed.  All model seeds load this
same manifest so they share an identical val partition.

The split is tile-level (never row-level) to prevent leakage.

Usage:
  python scripts/make_official_train_split.py \\
    --buildings_csv data/processed/buildings_v2_official.csv \\
    --split_seed 42 --val_fraction 0.2 \\
    --out_json data/processed/official_train_split_seed42.json

Output JSON:
  {
    "split_seed": 42,
    "val_fraction": 0.2,
    "train_tile_ids": [...],
    "val_tile_ids": [...],
    "val_class_support": {"no-damage": N, "minor-damage": N, ...},
    "n_train_buildings": N,
    "n_val_buildings": N
  }

Raises ValueError if val minority support is below thresholds:
  minor-damage >= --min_val_minor  (default 20)
  major-damage >= --min_val_major  (default 15)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

DAMAGE_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate official train/val tile split manifest"
    )
    p.add_argument(
        "--buildings_csv",
        default="data/processed/buildings_v2_official.csv",
        help="Combined buildings CSV (buildings_v2_official.csv from build_buildings_csv.py)",
    )
    p.add_argument(
        "--split_seed", type=int, default=42,
        help="RNG seed for tile shuffling (controls train_val partition, NOT model init; default 42)",
    )
    p.add_argument(
        "--val_fraction", type=float, default=0.2,
        help="Fraction of official-train tiles held for val (default 0.2)",
    )
    p.add_argument(
        "--out_json",
        default="data/processed/official_train_split_seed42.json",
        help="Output manifest JSON path",
    )
    p.add_argument(
        "--min_val_minor", type=int, default=20,
        help="Minimum minor-damage buildings required in val (default 20)",
    )
    p.add_argument(
        "--min_val_major", type=int, default=15,
        help="Minimum major-damage buildings required in val (default 15)",
    )
    args = p.parse_args()

    # -----------------------------------------------------------------------
    # Load buildings CSV — filter to official_split == "train"
    # -----------------------------------------------------------------------
    print(f"Reading: {args.buildings_csv}")
    all_rows: list[dict] = []
    with open(args.buildings_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            all_rows.append(row)

    train_rows = [r for r in all_rows if r.get("official_split", "") == "train"]
    print(f"Total rows in CSV:   {len(all_rows)}")
    print(f"Official-train rows: {len(train_rows)}")

    if not train_rows:
        print(
            "ERROR: No rows with official_split='train' found. "
            "Make sure to use buildings_v2_official.csv (built with --train_crops_dir).",
            file=sys.stderr,
        )
        sys.exit(1)

    dist = Counter(r["label"] for r in train_rows)
    print("Train class distribution:")
    for cls in DAMAGE_CLASSES:
        print(f"  {cls:20s}: {dist.get(cls, 0)}")

    # -----------------------------------------------------------------------
    # Collect unique tile IDs (split must be tile-level)
    # -----------------------------------------------------------------------
    tile_ids = sorted(set(r["tile_id"] for r in train_rows))
    print(f"\nUnique train tiles: {len(tile_ids)}")

    # -----------------------------------------------------------------------
    # Tile-level shuffle + split
    # -----------------------------------------------------------------------
    rng = random.Random(args.split_seed)
    shuffled = list(tile_ids)
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * args.val_fraction))
    val_tile_ids   = set(shuffled[:n_val])
    train_tile_ids = set(shuffled[n_val:])

    # Verify no overlap (sanity check)
    overlap = train_tile_ids & val_tile_ids
    assert not overlap, f"Tile overlap between train and val: {overlap}"

    # -----------------------------------------------------------------------
    # Compute val class support from buildings in val tiles
    # -----------------------------------------------------------------------
    val_rows   = [r for r in train_rows if r["tile_id"] in val_tile_ids]
    train_only_rows = [r for r in train_rows if r["tile_id"] in train_tile_ids]
    val_support = Counter(r["label"] for r in val_rows)

    print(f"\nVal tiles:     {len(val_tile_ids)}  (buildings: {len(val_rows)})")
    print(f"Train tiles:   {len(train_tile_ids)}  (buildings: {len(train_only_rows)})")
    print("Val class distribution:")
    for cls in DAMAGE_CLASSES:
        print(f"  {cls:20s}: {val_support.get(cls, 0)}")

    # -----------------------------------------------------------------------
    # Assert minimum minority support in val
    # -----------------------------------------------------------------------
    n_minor_val = val_support.get("minor-damage", 0)
    n_major_val = val_support.get("major-damage", 0)

    if n_minor_val < args.min_val_minor:
        raise ValueError(
            f"Val minor-damage support ({n_minor_val}) < minimum ({args.min_val_minor}). "
            f"Try a different --split_seed or reduce --val_fraction."
        )
    if n_major_val < args.min_val_major:
        raise ValueError(
            f"Val major-damage support ({n_major_val}) < minimum ({args.min_val_major}). "
            f"Try a different --split_seed or reduce --val_fraction."
        )

    print(
        f"\nClass support check PASSED: "
        f"minor={n_minor_val} >= {args.min_val_minor}  "
        f"major={n_major_val} >= {args.min_val_major}"
    )

    # -----------------------------------------------------------------------
    # Write manifest JSON
    # -----------------------------------------------------------------------
    manifest = {
        "split_seed":       args.split_seed,
        "val_fraction":     args.val_fraction,
        "train_tile_ids":   sorted(train_tile_ids),
        "val_tile_ids":     sorted(val_tile_ids),
        "val_class_support": {cls: val_support.get(cls, 0) for cls in DAMAGE_CLASSES},
        "n_train_buildings": len(train_only_rows),
        "n_val_buildings":   len(val_rows),
        "note": (
            "Split seed controls train_train/train_val tile partition only. "
            "Model seeds (--seed) control weight init, dataloader shuffle, augmentation."
        ),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nWrote {out_path}")
    print(f"  train_tile_ids: {len(train_tile_ids)} tiles")
    print(f"  val_tile_ids:   {len(val_tile_ids)} tiles")


if __name__ == "__main__":
    main()
