#!/usr/bin/env python3
"""
Generate oracle pre/post crops from GT polygons.

Usage (test split, backward-compatible):
  python scripts/make_oracle_crops.py \\
    --index_csv data/processed/index.csv \\
    --out_dir data/processed/crops_oracle

Usage (train split only, combined index):
  python scripts/make_oracle_crops.py \\
    --index_csv data/processed/index_combined.csv \\
    --official_split train \\
    --out_dir data/processed/crops_oracle_train

Usage (test split only, combined index):
  python scripts/make_oracle_crops.py \\
    --index_csv data/processed/index_combined.csv \\
    --official_split test \\
    --out_dir data/processed/crops_oracle
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from disaster_bench.data.io import read_index_csv
from disaster_bench.data.crops import make_oracle_crops_for_tile


def main() -> None:
    p = argparse.ArgumentParser(description="Generate oracle pre/post crops from GT polygons")
    p.add_argument("--index_csv", default="data/processed/index_combined.csv",
                   help="Index CSV from build_index.py (default: index_combined.csv)")
    p.add_argument("--out_dir", default="data/processed/crops_oracle",
                   help="Output directory for crops (default: crops_oracle)")
    p.add_argument(
        "--official_split", default=None,
        help="Filter to tiles with this official_split value ('train' or 'test'). "
             "Default: process all tiles (backward-compatible when no official_split column).",
    )
    p.add_argument(
        "--pad_fraction", type=float, default=0.25,
        help="Bbox-relative padding on each side: pad = max(pad_fraction*max(w,h), 8) px "
             "(default 0.25)",
    )
    args = p.parse_args()

    rows = read_index_csv(args.index_csv)

    if args.official_split is not None:
        before = len(rows)
        rows = [r for r in rows if r.get("official_split", "test") == args.official_split]
        print(
            f"Filtered to official_split='{args.official_split}': "
            f"{len(rows)}/{before} tiles"
        )
    else:
        print(f"Processing all {len(rows)} tiles (no official_split filter)")

    total = 0
    for row in rows:
        if not row.get("label_json_path"):
            continue
        n = make_oracle_crops_for_tile(
            row["tile_id"],
            row["pre_path"],
            row["post_path"],
            row["label_json_path"],
            args.out_dir,
            pad_fraction=args.pad_fraction,
        )
        total += n

    print(f"Wrote {total} oracle crops to {args.out_dir}")


if __name__ == "__main__":
    main()
