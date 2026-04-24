#!/usr/bin/env python3
"""
Watch runs/*/val_metrics.jsonl for training progress and collapse detection.

Usage:
    python scripts/watch_training.py                  # polls every 30s
    python scripts/watch_training.py --interval 60    # polls every 60s
    python scripts/watch_training.py --run condaug5_s1  # watch one run

Prints the latest epoch metrics for each active run.
Warns loudly if f1_minor stays 0.0 for 5+ consecutive epochs (collapse).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

COLLAPSE_EPOCHS = 5   # warn if f1_minor == 0 for this many consecutive epochs
RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


def _read_metrics(jsonl_path: Path) -> list[dict]:
    records = []
    try:
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    except FileNotFoundError:
        pass
    return records


def _summarize(run_id: str, records: list[dict]) -> str:
    if not records:
        return f"  {run_id}: no data yet"

    last = records[-1]
    epoch      = last.get("epoch", "?")
    total      = last.get("total_epochs", "?")
    macro_f1   = last.get("macro_f1", last.get("macro_F1", float("nan")))
    f1_minor   = last.get("f1_minor", float("nan"))
    f1_major   = last.get("f1_major", float("nan"))
    f1_dest    = last.get("f1_dest",  float("nan"))
    f1_nodmg   = last.get("f1_no", last.get("f1_nodmg", float("nan")))

    # Check for collapse: f1_minor == 0 for last N epochs
    tail = records[-COLLAPSE_EPOCHS:]
    collapse = (len(tail) >= COLLAPSE_EPOCHS
                and all(r.get("f1_minor", -1) == 0.0 for r in tail))

    status = "COLLAPSE WARNING" if collapse else ""
    return (
        f"  {run_id}  ep {epoch}/{total}"
        f"  macro={macro_f1:.4f}"
        f"  minor={f1_minor:.4f}"
        f"  major={f1_major:.4f}"
        f"  dest={f1_dest:.4f}"
        f"  nodmg={f1_nodmg:.4f}"
        + (f"  *** {status} — f1_minor=0 for {COLLAPSE_EPOCHS}+ epochs, investigate ***" if collapse else "")
    )


def _find_runs(run_filter: str | None) -> list[Path]:
    if not RUNS_DIR.exists():
        return []
    paths = sorted(RUNS_DIR.glob("*/val_metrics.jsonl"), key=os.path.getmtime)
    if run_filter:
        paths = [p for p in paths if run_filter in p.parent.name]
    return paths


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--interval", type=int, default=30,
                   help="Poll interval in seconds (default 30)")
    p.add_argument("--run", default=None,
                   help="Filter to runs containing this string in their name")
    p.add_argument("--once", action="store_true",
                   help="Print once and exit (no polling)")
    args = p.parse_args()

    print(f"Watching {RUNS_DIR}  (Ctrl+C to stop, interval={args.interval}s)\n")

    try:
        while True:
            paths = _find_runs(args.run)
            if not paths:
                print(f"[{_now()}] No runs found yet under {RUNS_DIR}")
            else:
                print(f"[{_now()}]")
                for path in paths:
                    records = _read_metrics(path)
                    print(_summarize(path.parent.name, records))
            print()

            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("Stopped.")


def _now() -> str:
    import datetime
    return datetime.datetime.now().strftime("%H:%M:%S")


if __name__ == "__main__":
    main()
