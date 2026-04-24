#!/usr/bin/env python3
"""
CLI tool to query disaster damage predictions by address or coordinates.

Looks up the nearest building(s) in the pre-computed building_lookup.csv
and prints a formatted damage report. Designed as a preprocessing layer
that feeds structured predictions to the backend / chat agent.

Usage:
  python scripts/query_damage.py --address "123 Main St, Santa Rosa, CA"
  python scripts/query_damage.py --latlon "38.440,-122.714"
  python scripts/query_damage.py --interactive
  python scripts/query_damage.py --address "..." --top_k 3

Dependencies:
  pip install geopy scipy pandas
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

LOOKUP_DEFAULT = "reports/building_lookup.csv"
MAX_DIST_KM    = 50.0   # warn if nearest building is farther than this
DAMAGE_LABELS  = ["no-damage", "minor-damage", "major-damage", "destroyed"]
DAMAGE_SEVERITY = ["LOW", "MODERATE", "HIGH", "SEVERE"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_lookup(path: str):
    import pandas as pd
    from scipy.spatial import KDTree
    df = pd.read_csv(path, dtype=str)
    for col in ["lat", "lon", "p_nodmg", "p_minor", "p_major", "p_dest",
                "confidence", "margin", "pred_idx", "gt_label_idx"]:
        df[col] = pd.to_numeric(df[col])
    tree = KDTree(df[["lat", "lon"]].values)
    return df, tree


# ---------------------------------------------------------------------------
# Geocoding
# ---------------------------------------------------------------------------

def _geocode(address: str) -> tuple[float, float]:
    try:
        from geopy.geocoders import Nominatim
        from geopy.extra.rate_limiter import RateLimiter
    except ImportError:
        print("ERROR: geopy not installed. Run: python -m pip install geopy", file=sys.stderr)
        sys.exit(1)
    geolocator = Nominatim(user_agent="xbd_damage_query_v1")
    geocode    = RateLimiter(geolocator.geocode, min_delay_seconds=1.0)
    location   = geocode(address)
    if location is None:
        raise ValueError(f"Could not geocode address: '{address}'")
    return location.latitude, location.longitude


def _parse_latlon(s: str) -> tuple[float, float]:
    parts = s.split(",")
    return float(parts[0].strip()), float(parts[1].strip())


def _is_latlon(s: str) -> bool:
    return bool(re.match(r"^-?\d+\.?\d*,\s*-?\d+\.?\d*$", s.strip()))


# ---------------------------------------------------------------------------
# Lookup + formatting
# ---------------------------------------------------------------------------

def _lookup(df, tree, lat: float, lon: float, top_k: int = 1):
    import numpy as np
    dists_deg, idxs = tree.query([lat, lon], k=min(top_k, len(df)))
    if top_k == 1:
        dists_deg = [dists_deg]
        idxs      = [idxs]
    results = []
    for dist_deg, idx in zip(dists_deg, idxs):
        dist_km = float(dist_deg) * 111.0
        results.append((dist_km, df.iloc[int(idx)]))
    return results


def _bar(prob: float, width: int = 20) -> str:
    filled = round(prob * width)
    return "|" * filled + "." * (width - filled)


def _print_result(dist_km: float, row, query_lat: float, query_lon: float) -> None:
    pred_idx   = int(row["pred_idx"])
    pred_label = DAMAGE_LABELS[pred_idx]
    probs      = [row["p_nodmg"], row["p_minor"], row["p_major"], row["p_dest"]]
    confidence = float(row["confidence"])
    margin     = float(row["margin"])

    print()
    if dist_km > MAX_DIST_KM:
        print(f"  WARNING: Nearest building is {dist_km:.1f} km away.")
        print("  Coverage: socal-fire (LA/Ventura Co.) and santa-rosa-wildfire (Santa Rosa, CA) areas only.")
        return

    print(f"  Nearest building ({dist_km:.2f} km away)")
    print("  " + "-" * 54)
    print(f"  Query coords  : {query_lat:.6f}, {query_lon:.6f}")
    print(f"  Building coords: {float(row['lat']):.6f}, {float(row['lon']):.6f}")
    print(f"  Disaster       : {row['disaster']}")
    print(f"  Tile           : {row['tile_id']}")
    print(f"  Building UID   : {row['uid'][:8]}...")
    if row.get("gt_label") and row["gt_label"] != "nan":
        print(f"  Ground truth   : {row['gt_label']}  (reference only)")
    print()
    print("  Damage Prediction")
    print("  " + "-" * 54)
    for i, (lbl, p) in enumerate(zip(DAMAGE_LABELS, probs)):
        marker = "  << PREDICTED" if i == pred_idx else ""
        short  = lbl.replace("-damage", "").replace("no-", "none").replace("destroyed", "destr")
        print(f"  {short:8s}  {_bar(p)}  {p*100:5.1f}%{marker}")
    print()
    print(f"  Confidence : {confidence:.2f}  |  Margin : {margin:.2f}")
    print(f"  Severity   : {DAMAGE_SEVERITY[pred_idx]}")
    print(f"  Result     : {pred_label.upper()}")
    print()


def _run_query(df, tree, query: str, top_k: int) -> None:
    try:
        if _is_latlon(query):
            lat, lon = _parse_latlon(query)
            print(f"\nCoordinates: {lat}, {lon}")
        else:
            print(f"\nGeocoding: '{query}' ...")
            lat, lon = _geocode(query)
            print(f"Resolved:  {lat:.6f}, {lon:.6f}")

        results = _lookup(df, tree, lat, lon, top_k=top_k)
        for dist_km, row in results:
            _print_result(dist_km, row, lat, lon)

    except ValueError as e:
        print(f"\n  ERROR: {e}", file=sys.stderr)
    except Exception as e:
        print(f"\n  ERROR: {e}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Query xBD wildfire damage predictions by address or coordinates",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/query_damage.py --address "3rd St, Santa Rosa, CA"
  python scripts/query_damage.py --latlon "38.440,-122.714"
  python scripts/query_damage.py --interactive
  python scripts/query_damage.py --address "..." --top_k 3

Coverage:
  socal-fire          Los Angeles / Ventura County, CA (2017)
  santa-rosa-wildfire Santa Rosa, CA (2017 Tubbs Fire)
        """,
    )
    p.add_argument("--address",     default=None, help="Street address to look up")
    p.add_argument("--latlon",      default=None, help="Coordinates as 'lat,lon'")
    p.add_argument("--interactive", action="store_true", help="Interactive query loop")
    p.add_argument("--top_k",       type=int, default=1, help="Show N nearest buildings (default 1)")
    p.add_argument("--lookup",      default=LOOKUP_DEFAULT, help="Path to building_lookup.csv")
    args = p.parse_args()

    if not Path(args.lookup).exists():
        print(f"ERROR: Lookup file not found: {args.lookup}", file=sys.stderr)
        print("Run first:  python scripts/export_building_coords.py", file=sys.stderr)
        sys.exit(1)

    print(f"Loading building database from {args.lookup} ...")
    df, tree = _load_lookup(args.lookup)
    print(f"  {len(df):,} buildings loaded  "
          f"({(df['disaster']=='santa-rosa-wildfire').sum():,} Santa Rosa, "
          f"{(df['disaster']=='socal-fire').sum():,} SoCal)")

    if args.address:
        _run_query(df, tree, args.address, args.top_k)
    elif args.latlon:
        _run_query(df, tree, args.latlon, args.top_k)
    elif args.interactive:
        print("\nInteractive mode — enter address or lat,lon (q to quit)")
        while True:
            try:
                query = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if query.lower() in ("q", "quit", "exit"):
                break
            if not query:
                continue
            _run_query(df, tree, query, args.top_k)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
