#!/usr/bin/env python3
"""
Reproduce Mode B (alpha=0, beta=0.1) predictions and identify all buildings
where Mode B predicts major-damage (class 2).

These are VLM audit targets for Strategy B: if VLM can veto the FPs, precision improves.

Reads:
  --cnn_probs    reports/fusion/cnn_probs.csv
  --major_scores models/binary_ensemble/major_cv/val_scores.csv

Output:
  reports/vlm/mode_b_major_ids.txt

Usage:
  python scripts/identify_mode_b_majors.py
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def _fuse_mode_b(p: np.ndarray, s_major: np.ndarray, beta: float) -> np.ndarray:
    """Mode B: logit-space boost on major only (alpha=0)."""
    eps = 1e-8
    logp = np.log(np.clip(p, eps, 1.0))
    logp[:, 2] += beta * np.log(s_major / (1.0 - s_major + eps) + eps)
    logp -= logp.max(axis=1, keepdims=True)
    p_fused = np.exp(logp)
    p_fused /= p_fused.sum(axis=1, keepdims=True)
    return p_fused.argmax(axis=1)


def main():
    parser = argparse.ArgumentParser(description="Identify Mode B major-damage predictions")
    parser.add_argument("--cnn_probs",    default="reports/fusion/cnn_probs.csv")
    parser.add_argument("--major_scores", default="models/binary_ensemble/major_cv/val_scores.csv")
    parser.add_argument("--beta",         type=float, default=0.1,
                        help="Mode B beta (major logit boost, default 0.1)")
    parser.add_argument("--out_dir",      default="reports/vlm")
    args = parser.parse_args()

    # Load CNN probs
    cnn_rows: dict[tuple[str, str], dict] = {}
    with open(args.cnn_probs, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["tile_id"], row["uid"])
            cnn_rows[key] = row
    print(f"CNN probs loaded: {len(cnn_rows)} val buildings")

    # Load major ensemble scores
    major_scores: dict[tuple[str, str], float] = {}
    with open(args.major_scores, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["tile_id"], row["uid"])
            major_scores[key] = float(row["calib_score"])
    print(f"Major ensemble scores loaded: {len(major_scores)} buildings")

    # Inner join
    matched_keys = sorted(k for k in cnn_rows if k in major_scores)
    print(f"Matched (inner join): {len(matched_keys)}")

    # Build arrays
    p = np.array([[float(cnn_rows[k]["p_nodmg"]),
                   float(cnn_rows[k]["p_minor"]),
                   float(cnn_rows[k]["p_major"]),
                   float(cnn_rows[k]["p_dest"])] for k in matched_keys])
    s_major = np.array([major_scores[k] for k in matched_keys])
    labels  = np.array([int(cnn_rows[k]["gt_label_idx"]) for k in matched_keys])

    # Reproduce Mode B
    mode_b_preds = _fuse_mode_b(p, s_major, beta=args.beta)
    cnn_preds    = p.argmax(axis=1)

    # Find buildings predicted as major by Mode B
    major_mask = mode_b_preds == 2
    n_major = major_mask.sum()
    print(f"\nMode B (alpha=0, beta={args.beta}) predicts major for: {n_major} buildings")

    # GT breakdown of Mode B major predictions (for audit purposes)
    IDX2LABEL = {0: "no-damage", 1: "minor-damage", 2: "major-damage", 3: "destroyed"}
    major_idxs = np.where(major_mask)[0]
    gt_labels_of_majors = labels[major_idxs]
    label_counts = Counter(IDX2LABEL[int(l)] for l in gt_labels_of_majors)
    print(f"GT breakdown of Mode B major predictions: {dict(label_counts)}")
    n_tp = label_counts.get("major-damage", 0)
    n_fp = n_major - n_tp
    print(f"  True positives: {n_tp}  |  False positives: {n_fp}")

    # Also show CNN's take on these buildings
    cnn_preds_of_majors = cnn_preds[major_idxs]
    cnn_label_counts = Counter(IDX2LABEL[int(p)] for p in cnn_preds_of_majors)
    print(f"  CNN argmax for Mode-B-major buildings: {dict(cnn_label_counts)}")

    # Show ensemble scores for these buildings
    s_major_of_majors = s_major[major_idxs]
    print(f"  Major ensemble score range for these buildings: "
          f"[{s_major_of_majors.min():.4f}, {s_major_of_majors.max():.4f}]")

    # Collect building IDs (not using gt in selection — just writing all mode_b_pred==major)
    building_ids = [cnn_rows[matched_keys[i]]["building_id"] for i in major_idxs]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mode_b_major_ids.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        for bid in building_ids:
            f.write(bid + "\n")
    print(f"\nWrote {len(building_ids)} building IDs to {out_path}")

    # Detail table
    print(f"\n  {'building_id':<55} {'s_major':>8} {'cnn_pred':>12} {'gt':>12}")
    for i in major_idxs:
        bid     = cnn_rows[matched_keys[i]]["building_id"]
        gt_lbl  = IDX2LABEL[int(labels[i])]
        cnn_lbl = IDX2LABEL[int(cnn_preds[i])]
        sm      = s_major[i]
        print(f"  {bid:<55} {sm:>8.4f} {cnn_lbl:>12} {gt_lbl:>12}")


if __name__ == "__main__":
    main()
