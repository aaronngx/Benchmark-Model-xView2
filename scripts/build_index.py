#!/usr/bin/env python3
"""
Build combined dataset index from one or more dataset roots.

Each root is specified as 'path:split' — the split label ("train" or "test")
is written to the 'official_split' column.  On Windows, drive-letter colons
(e.g. D:/path) are handled correctly because we split on the LAST colon.

Usage (single root, backward-compatible):
  python scripts/build_index.py \\
    --roots "test_images_labels_targets:test" \\
    --out_csv data/processed/index.csv

Usage (combined train + test index):
  python scripts/build_index.py \\
    --roots \\
      "D:/Aaron/UTD/Spring 26/Capstone Project/Benchmark-Model-xView2/train:train" \\
      "test_images_labels_targets:test" \\
    --out_csv data/processed/index_combined.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from disaster_bench.data.io import scan_dataset, write_index_csv, SCOPE_DISASTERS


def main() -> None:
    p = argparse.ArgumentParser(description="Build dataset index (single or multi-root)")
    p.add_argument(
        "--roots", nargs="+", required=True,
        help="One or more 'path:split' pairs (e.g. 'train_dir:train'). "
             "If no ':split' suffix, defaults to 'test'. "
             "On Windows, D:/... drive-letter colons are handled correctly.",
    )
    p.add_argument("--out_csv", default="data/processed/index_combined.csv")
    p.add_argument(
        "--filter_disasters",
        default=",".join(sorted(SCOPE_DISASTERS)),
        help="Comma-separated disaster names to include (default: wildfire scope)",
    )
    p.add_argument(
        "--no_filter", action="store_true",
        help="Include all disaster types (override scope filter)",
    )
    args = p.parse_args()

    if args.no_filter:
        filt: set[str] | None = None
    elif args.filter_disasters:
        filt = set(d.strip() for d in args.filter_disasters.split(",") if d.strip())
    else:
        filt = SCOPE_DISASTERS

    print(f"Scope filter: {filt if filt else 'ALL (no filter)'}")

    all_rows: list[dict] = []
    tile_ids_seen: set[str] = set()

    for root_spec in args.roots:
        # Split on the LAST colon to handle Windows drive letters (D:/path:split)
        last_colon = root_spec.rfind(":")
        # A Windows drive letter colon is at position 1 (e.g. "D:") — only one char before it.
        # A valid split suffix colon is deeper in the string.
        if last_colon > 1:
            root_path = root_spec[:last_colon]
            split = root_spec[last_colon + 1:]
        else:
            root_path = root_spec
            split = "test"

        print(f"\nScanning: {root_path}  (split={split})")
        rows = scan_dataset(root_path, filter_disasters=filt, split=split)
        print(f"  Found {len(rows)} tiles")

        # Deduplicate tile_ids across roots
        for row in rows:
            tid = row["tile_id"]
            if tid in tile_ids_seen:
                print(f"  WARNING: duplicate tile_id '{tid}' — skipping")
            else:
                tile_ids_seen.add(tid)
                all_rows.append(row)

    # Sort: split first, then tile_id
    all_rows.sort(key=lambda r: (r.get("official_split", ""), r["tile_id"]))

    write_index_csv(all_rows, args.out_csv)

    splits = sorted(set(r.get("official_split", "") for r in all_rows))
    disasters = sorted(set(r.get("disaster", "") for r in all_rows))
    per_split = {}
    for r in all_rows:
        s = r.get("official_split", "")
        per_split[s] = per_split.get(s, 0) + 1

    print(f"\nTotal tiles: {len(all_rows)}")
    print(f"Splits: {splits}")
    for s, n in sorted(per_split.items()):
        print(f"  {s}: {n} tiles")
    print(f"Disasters: {disasters}")
    print(f"Wrote {args.out_csv}")


if __name__ == "__main__":
    main()
