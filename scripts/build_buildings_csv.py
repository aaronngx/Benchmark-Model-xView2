#!/usr/bin/env python3
"""
Materialise the canonical building-level dataset file.

Legacy usage (test only, backward-compatible):
  python scripts/build_buildings_csv.py
  python scripts/build_buildings_csv.py \\
    --index_csv data/processed/index.csv \\
    --crops_dir data/processed/crops_oracle \\
    --out data/processed/buildings_v2.csv

Official protocol usage (combined train + test):
  python scripts/build_buildings_csv.py \\
    --index_csv data/processed/index_combined.csv \\
    --train_crops_dir data/processed/crops_oracle_train \\
    --test_crops_dir  data/processed/crops_oracle \\
    --out data/processed/buildings_v2_official.csv

Output columns (official):
  building_id   -- "{official_split}:{tile_id}:{uid}"
  tile_id       -- tile identifier (e.g. socal-fire_00000001)
  uid           -- per-tile polygon uid from label JSON
  disaster      -- disaster name derived from tile_id prefix
  official_split-- "train" or "test"
  pre_path      -- absolute path to pre_bbox.png crop
  post_path     -- absolute path to post_bbox.png crop
  label         -- damage class string
  label_idx     -- integer label (0/1/2/3)

Legacy output columns (no official_split):
  building_id   -- "{tile_id}:{uid}"
  (same remaining columns as above)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from disaster_bench.data.dataset import build_crop_records, DAMAGE_CLASSES


MANIFEST_PATH = Path("data/processed/dataset_manifest.json")
DATASET_VERSION = "v2_filtered_unclassified_removed"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_buildings_csv(records: list[dict], out_path: Path, official: bool = False) -> None:
    if official:
        fieldnames = ["building_id", "tile_id", "uid", "disaster", "official_split",
                      "pre_path", "post_path", "label", "label_idx"]
    else:
        fieldnames = ["building_id", "tile_id", "disaster", "uid",
                      "pre_path", "post_path", "label", "label_idx"]

    records_sorted = sorted(records, key=lambda r: (r.get("official_split", ""), r["tile_id"], r["uid"]))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records_sorted:
            tile_id = r["tile_id"]
            disaster = tile_id.rsplit("_", 1)[0]
            official_split = r.get("official_split", "test")
            if official:
                building_id = f"{official_split}:{tile_id}:{r['uid']}"
            else:
                building_id = f"{tile_id}:{r['uid']}"
            row = {
                "building_id":    building_id,
                "tile_id":        tile_id,
                "uid":            r["uid"],
                "disaster":       disaster,
                "pre_path":       r["pre_path"],
                "post_path":      r["post_path"],
                "label":          r["label"],
                "label_idx":      r["label_idx"],
            }
            if official:
                row["official_split"] = official_split
            writer.writerow(row)


def main() -> None:
    p = argparse.ArgumentParser(description="Build canonical building-level CSV")
    p.add_argument("--index_csv", default="data/processed/index.csv")
    p.add_argument("--crops_dir", default=None,
                   help="Crops directory for legacy single-split usage "
                        "(default: data/processed/crops_oracle when no --train/test_crops_dir)")
    p.add_argument("--train_crops_dir", default=None,
                   help="Crops directory for official train tiles "
                        "(data/processed/crops_oracle_train)")
    p.add_argument("--test_crops_dir",  default=None,
                   help="Crops directory for official test tiles "
                        "(data/processed/crops_oracle)")
    p.add_argument("--out",      default="data/processed/buildings_v2.csv")
    p.add_argument("--manifest", default=str(MANIFEST_PATH))
    args = p.parse_args()

    out_path      = Path(args.out)
    manifest_path = Path(args.manifest)
    index_path    = Path(args.index_csv)

    # -----------------------------------------------------------------------
    # Determine mode: official (separate train/test dirs) vs legacy (one dir)
    # -----------------------------------------------------------------------
    official_mode = (args.train_crops_dir is not None or args.test_crops_dir is not None)

    if official_mode:
        # Official protocol: walk train and test crops separately
        print(f"Mode: OFFICIAL (train+test combined)")
        print(f"Index:      {args.index_csv}")
        print(f"Train crops: {args.train_crops_dir}")
        print(f"Test crops:  {args.test_crops_dir}")

        all_records: list[dict] = []

        if args.train_crops_dir and Path(args.train_crops_dir).is_dir():
            print(f"\nBuilding train records from: {args.train_crops_dir}")
            train_recs = build_crop_records(args.index_csv, args.train_crops_dir)
            print(f"  Train buildings: {len(train_recs)}")
            # official_split is already set from index_csv by build_crop_records()
            all_records.extend(train_recs)
        else:
            print(f"  WARNING: train_crops_dir not found: {args.train_crops_dir}")

        if args.test_crops_dir and Path(args.test_crops_dir).is_dir():
            print(f"\nBuilding test records from: {args.test_crops_dir}")
            test_recs = build_crop_records(args.index_csv, args.test_crops_dir)
            print(f"  Test buildings: {len(test_recs)}")
            all_records.extend(test_recs)
        else:
            print(f"  WARNING: test_crops_dir not found: {args.test_crops_dir}")

        records = all_records

    else:
        # Legacy mode: single crops dir
        crops_dir = args.crops_dir or "data/processed/crops_oracle"
        print(f"Mode: LEGACY (single crops dir)")
        print(f"Index:  {args.index_csv}")
        print(f"Crops:  {crops_dir}")
        records = build_crop_records(args.index_csv, crops_dir)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    dist = Counter(r["label"] for r in records)
    n_total = len(records)
    n_tiles = len({r["tile_id"] for r in records})
    disasters = sorted({r["tile_id"].rsplit("_", 1)[0] for r in records})

    print(f"\nBuildings found: {n_total}")
    for cls in DAMAGE_CLASSES:
        print(f"  {cls:20s}: {dist.get(cls, 0)}")
    print(f"Tiles: {n_tiles}")
    print(f"Disasters: {disasters}")

    if official_mode:
        splits = sorted({r.get("official_split", "?") for r in records})
        print(f"Splits: {splits}")
        for s in splits:
            n_s = sum(1 for r in records if r.get("official_split", "") == s)
            print(f"  {s}: {n_s} buildings")

    # -----------------------------------------------------------------------
    # Write CSV
    # -----------------------------------------------------------------------
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_buildings_csv(records, out_path, official=official_mode)
    print(f"\nWrote {out_path}  ({out_path.stat().st_size:,} bytes)")

    # -----------------------------------------------------------------------
    # SHA256
    # -----------------------------------------------------------------------
    buildings_hash = sha256_file(out_path)
    hash_path = out_path.with_suffix(out_path.suffix + ".sha256")
    hash_path.write_text(buildings_hash + "\n", encoding="utf-8")
    print(f"SHA256: {buildings_hash}")
    print(f"Wrote  {hash_path}")

    index_hash = sha256_file(index_path)
    print(f"index SHA256: {index_hash}")

    # -----------------------------------------------------------------------
    # Manifest (only write for legacy mode to avoid overwriting existing lock)
    # -----------------------------------------------------------------------
    if not official_mode:
        cv_folds_path = Path("data/processed/cv_folds_k5_seed42.json")
        cv_folds_hash = sha256_file(cv_folds_path) if cv_folds_path.exists() else None
        if cv_folds_hash:
            print(f"cv_folds SHA256:  {cv_folds_hash}")

        with open(index_path, encoding="utf-8") as f:
            n_index_tiles = sum(1 for _ in csv.DictReader(f))

        manifest = {
            "_description": "Canonical dataset lock for xView2 wildfire benchmark.",
            "dataset_version":   DATASET_VERSION,
            "locked_date":       "2026-02-26",
            "index_csv":         str(index_path),
            "index_csv_sha256":  index_hash,
            "buildings_csv":     str(out_path),
            "buildings_csv_sha256": buildings_hash,
            "n_index_tiles":     n_index_tiles,
            "n_tiles_in_scope":  n_tiles,
            "disasters":         disasters,
            "n_buildings_total": n_total,
            "n_buildings_excluded_unclassified": 182,
            "class_distribution": {cls: dist.get(cls, 0) for cls in DAMAGE_CLASSES},
            "cv_folds_json":     str(cv_folds_path) if cv_folds_path.exists() else None,
            "cv_folds_sha256":   cv_folds_hash,
            "note": (
                "v2 = filtered scope: 182 'un-classified' label entries excluded."
            ),
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"\nWrote {manifest_path}")

    # -----------------------------------------------------------------------
    # Verify
    # -----------------------------------------------------------------------
    check_hash = sha256_file(out_path)
    assert check_hash == buildings_hash, "Hash verification failed!"
    print("\nVerification: OK — hash matches")


if __name__ == "__main__":
    main()
