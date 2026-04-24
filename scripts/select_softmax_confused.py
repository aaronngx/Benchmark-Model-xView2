#!/usr/bin/env python3
"""
Select buildings where CNN sees minor/major probability mass but argmax overrides it.

Selection criteria:
  - p_minor + p_major > threshold  (CNN sees some rare-class signal)
  - pred_argmax in {0, 3}          (but argmax chose no-damage or destroyed)
  - p_dest <= 0.70                 (exclude visually destroyed; VLM cannot help)

Sorted by p_minor + p_major descending (most confused first).

Output: reports/vlm/softmax_confused_ids.txt (top-K buildings)

Usage:
  python scripts/select_softmax_confused.py \\
    --cnn_probs reports/fusion/cnn_probs.csv \\
    --topk 50 \\
    --min_signal 0.10
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Select softmax-confused buildings for VLM")
    parser.add_argument("--cnn_probs", default="reports/fusion/cnn_probs.csv")
    parser.add_argument("--topk", type=int, nargs="+", default=[50],
                        help="Sizes of output lists (default: 50)")
    parser.add_argument("--min_signal", type=float, default=0.10,
                        help="Min p_minor+p_major to qualify (default: 0.10)")
    parser.add_argument("--max_dest", type=float, default=0.70,
                        help="Max p_dest to qualify (default: 0.70)")
    parser.add_argument("--out_dir", default="reports/vlm")
    args = parser.parse_args()

    rows = []
    with open(args.cnn_probs, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    print(f"Loaded {len(rows)} val-split buildings from {args.cnn_probs}")

    # Apply selection criteria (no gt_label_idx used in filtering)
    confused = []
    for row in rows:
        p_minor = float(row["p_minor"])
        p_major = float(row["p_major"])
        p_dest  = float(row["p_dest"])
        argmax  = int(row["pred_argmax"])

        signal = p_minor + p_major
        if signal > args.min_signal and argmax in (0, 3) and p_dest <= args.max_dest:
            confused.append((signal, row))

    # Sort by signal descending (most confused first)
    confused.sort(key=lambda x: x[0], reverse=True)
    signal_vals = [s for s, _ in confused]
    confused_rows = [r for _, r in confused]

    print(f"Buildings passing filter (signal>{args.min_signal}, argmax in {{0,3}}, "
          f"p_dest<={args.max_dest}): {len(confused_rows)}")
    if confused_rows:
        print(f"  Signal range: [{min(signal_vals):.3f}, {max(signal_vals):.3f}]")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for k in sorted(args.topk):
        subset = confused_rows[:k]
        out_path = out_dir / "softmax_confused_ids.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            for row in subset:
                f.write(row["building_id"] + "\n")
        print(f"\nWrote {len(subset)} IDs to {out_path}")

        # GT breakdown (for information only — not used in selection)
        label_counts = Counter(row["gt_label"] for row in subset)
        print(f"  GT label breakdown: {dict(label_counts)}")
        n_rare = label_counts.get("minor-damage", 0) + label_counts.get("major-damage", 0)
        print(f"  True minor+major in set: {n_rare} / {len(subset)}")

        if n_rare == 0:
            print("  WARNING: 0 true minor/major buildings in selection.")
            print("  Consider lowering --min_signal or the set has no signal.")
        else:
            print(f"  Proceeding: {n_rare} true rare-class buildings available for VLM.")

        # Show top-10 with their probabilities
        print(f"\n  Top-10 most confused buildings:")
        print(f"  {'building_id':<55} {'p_minor':>8} {'p_major':>8} {'signal':>8} {'gt':>12}")
        for row in subset[:10]:
            pm = float(row["p_minor"])
            pM = float(row["p_major"])
            print(f"  {row['building_id']:<55} {pm:>8.4f} {pM:>8.4f} "
                  f"{pm+pM:>8.4f} {row['gt_label']:>12}")


if __name__ == "__main__":
    main()
