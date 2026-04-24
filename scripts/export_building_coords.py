#!/usr/bin/env python3
"""
Extract lat/lon centroids from xBD label JSONs and join with CNN predictions.

Reads:
  - data/processed/index_combined.csv      (tile paths + official_split)
  - reports/fusion/cnn_probs_test.csv      (pre-computed damage predictions)

Writes:
  - reports/building_lookup.csv            (predictions + coordinates — handoff to backend)

Output columns:
  building_id, tile_id, uid, disaster, lat, lon,
  gt_label, gt_label_idx,
  p_nodmg, p_minor, p_major, p_dest,
  pred_label, pred_idx, confidence, margin

Usage:
  python scripts/export_building_coords.py
  python scripts/export_building_coords.py --index_csv data/processed/index_combined.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

DAMAGE_LABELS = ["no-damage", "minor-damage", "major-damage", "destroyed"]


def _parse_wkt_centroid(wkt: str) -> tuple[float, float]:
    """Parse POLYGON WKT → (lat, lon) centroid via coordinate mean."""
    nums = re.findall(r"[-+]?\d*\.?\d+", wkt)
    coords = [(float(nums[i]), float(nums[i + 1])) for i in range(0, len(nums) - 1, 2)]
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return sum(lats) / len(lats), sum(lons) / len(lons)


def main() -> None:
    p = argparse.ArgumentParser(description="Build building_lookup.csv with coordinates + predictions")
    p.add_argument("--index_csv", default="data/processed/index_combined.csv")
    p.add_argument("--preds_csv", default="reports/fusion/cnn_probs_test.csv")
    p.add_argument("--out_csv",   default="reports/building_lookup.csv")
    args = p.parse_args()

    # ------------------------------------------------------------------
    # Load predictions keyed by (tile_id, uid)
    # ------------------------------------------------------------------
    preds: dict[tuple[str, str], dict] = {}
    with open(args.preds_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["tile_id"], row["uid"])
            preds[key] = row
    print(f"Loaded {len(preds):,} predictions from {args.preds_csv}")

    # ------------------------------------------------------------------
    # Walk test tiles, parse label JSONs, extract centroids
    # ------------------------------------------------------------------
    with open(args.index_csv, encoding="utf-8") as f:
        index_rows = list(csv.DictReader(f))

    test_tiles = [r for r in index_rows if r.get("official_split", "test") == "test"]
    print(f"Test tiles: {len(test_tiles)}")

    out_rows: list[dict] = []
    missing = 0
    warnings = 0

    for tile_row in test_tiles:
        tile_id   = tile_row["tile_id"]
        label_path = tile_row["label_json_path"]
        disaster  = tile_id.rsplit("_", 1)[0]

        try:
            with open(label_path, encoding="utf-8") as f:
                label_json = json.load(f)
        except FileNotFoundError:
            print(f"  WARNING: label JSON not found: {label_path}", file=sys.stderr)
            warnings += 1
            continue

        buildings = label_json.get("features", {}).get("lng_lat", [])

        for bldg in buildings:
            uid  = bldg["properties"].get("uid", "")
            wkt  = bldg.get("wkt", "")
            if not uid or not wkt:
                continue

            try:
                lat, lon = _parse_wkt_centroid(wkt)
            except Exception:
                continue

            key = (tile_id, uid)
            pred = preds.get(key)
            if pred is None:
                missing += 1
                continue

            p_vals = [float(pred["p_nodmg"]), float(pred["p_minor"]),
                      float(pred["p_major"]), float(pred["p_dest"])]
            pred_idx    = int(pred["pred_argmax"])
            pred_label  = DAMAGE_LABELS[pred_idx]
            confidence  = float(pred["confidence_max"])
            margin      = float(pred["margin_top1_top2"])

            out_rows.append({
                "building_id":  pred["building_id"],
                "tile_id":      tile_id,
                "uid":          uid,
                "disaster":     disaster,
                "lat":          f"{lat:.8f}",
                "lon":          f"{lon:.8f}",
                "gt_label":     pred["gt_label"],
                "gt_label_idx": pred["gt_label_idx"],
                "p_nodmg":      f"{p_vals[0]:.6f}",
                "p_minor":      f"{p_vals[1]:.6f}",
                "p_major":      f"{p_vals[2]:.6f}",
                "p_dest":       f"{p_vals[3]:.6f}",
                "pred_label":   pred_label,
                "pred_idx":     pred_idx,
                "confidence":   f"{confidence:.6f}",
                "margin":       f"{margin:.6f}",
            })

    print(f"Buildings matched: {len(out_rows):,}")
    if missing:
        print(f"  WARNING: {missing} buildings in label JSONs had no matching prediction row")
    if warnings:
        print(f"  WARNING: {warnings} label JSON files not found")

    # ------------------------------------------------------------------
    # Write output
    # ------------------------------------------------------------------
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "building_id", "tile_id", "uid", "disaster", "lat", "lon",
        "gt_label", "gt_label_idx",
        "p_nodmg", "p_minor", "p_major", "p_dest",
        "pred_label", "pred_idx", "confidence", "margin",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"\nWrote {len(out_rows):,} rows to {out_path}")

    # ------------------------------------------------------------------
    # Quick sanity checks
    # ------------------------------------------------------------------
    lats = [float(r["lat"]) for r in out_rows]
    lons = [float(r["lon"]) for r in out_rows]
    print(f"Lat range : {min(lats):.4f} to {max(lats):.4f}  (expect ~33–39 N)")
    print(f"Lon range : {min(lons):.4f} to {max(lons):.4f}  (expect ~-122 to -117 W)")

    from collections import Counter
    dist = Counter(r["pred_label"] for r in out_rows)
    print("Prediction distribution:")
    for lbl in DAMAGE_LABELS:
        print(f"  {lbl:20s}: {dist.get(lbl, 0):,}")


if __name__ == "__main__":
    main()
