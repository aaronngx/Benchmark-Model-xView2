"""
Improvement 1: Per-class threshold optimization on validation logits.

Strategy: CNN argmax maximizes accuracy, not macro F1. Minor/major buildings are missed
because p_nodmg marginally beats p_minor/p_major. This script finds optimal thresholds
(t_minor, t_major) on the val set, then re-classifies the full test set probs CSV.

Override rule (conservative — only overrides no-damage predictions):
  If argmax=no-damage AND p_minor > t_minor  → predict minor
  If argmax=no-damage AND p_major > t_major  → predict major
  (minor override takes priority if both triggered)
  Otherwise: keep argmax

Usage:
  # Sweep thresholds on val, apply best to test probs:
  py scripts/optimize_thresholds.py \
      --val_logits  reports/fusion/val_logits_wildfire5_scratch.npy \
      --val_labels  reports/fusion/val_labels_wildfire5_scratch.npy \
      --test_probs  reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv \
      --out_csv     reports/fusion/cnn_probs_thresh_optimized.csv

  # Dry-run: only sweep val, no test output:
  py scripts/optimize_thresholds.py --val_only
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score


# ── helpers ────────────────────────────────────────────────────────────────────

LABEL_NAMES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
LABEL_IDX = {n: i for i, n in enumerate(LABEL_NAMES)}


def apply_thresholds(probs: np.ndarray, t_minor: float, t_major: float) -> np.ndarray:
    """
    probs: (N, 4) softmax probabilities [p_nodmg, p_minor, p_major, p_dest]
    Returns integer predictions (N,).
    Override rule applies only when argmax == 0 (no-damage).
    """
    argmax_preds = probs.argmax(axis=1).copy()
    nodmg_mask = argmax_preds == 0

    # Minor override (higher priority)
    minor_trigger = nodmg_mask & (probs[:, 1] > t_minor)
    argmax_preds[minor_trigger] = 1

    # Major override (only where minor didn't fire)
    major_trigger = nodmg_mask & ~minor_trigger & (probs[:, 2] > t_major)
    argmax_preds[major_trigger] = 2

    return argmax_preds


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2, 3], zero_division=0)


def per_class_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_logits",  default="reports/fusion/val_logits_wildfire5_scratch.npy")
    ap.add_argument("--val_labels",  default="reports/fusion/val_labels_wildfire5_scratch.npy")
    ap.add_argument("--test_probs",  default="reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv")
    ap.add_argument("--out_csv",     default="reports/fusion/cnn_probs_thresh_optimized.csv")
    ap.add_argument("--val_only",    action="store_true", help="Skip test re-classification")
    # Grid parameters
    ap.add_argument("--t_minor_range", nargs=3, type=float, default=[0.03, 0.35, 0.02],
                    metavar=("START", "STOP", "STEP"),
                    help="Grid for t_minor: start stop step")
    ap.add_argument("--t_major_range", nargs=3, type=float, default=[0.03, 0.35, 0.02],
                    metavar=("START", "STOP", "STEP"),
                    help="Grid for t_major: start stop step")
    args = ap.parse_args()

    # ── load val data ──────────────────────────────────────────────────────────
    logits = np.load(args.val_logits)          # (N, 4)
    labels = np.load(args.val_labels).astype(int)  # (N,)
    val_probs = softmax(logits, axis=1)        # (N, 4)

    n_val = len(labels)
    counts = {i: int((labels == i).sum()) for i in range(4)}
    print(f"\nVal set: {n_val} buildings")
    print("  ".join(f"{LABEL_NAMES[i]}={counts[i]}" for i in range(4)))

    # ── argmax baseline ────────────────────────────────────────────────────────
    baseline_pred = val_probs.argmax(axis=1)
    baseline_mf1  = macro_f1(labels, baseline_pred)
    baseline_pcf1 = per_class_f1(labels, baseline_pred)
    print(f"\nArgmax baseline  macro_F1={baseline_mf1:.4f} | "
          f"f1_minor={baseline_pcf1[1]:.4f} | f1_major={baseline_pcf1[2]:.4f} | "
          f"f1_dest={baseline_pcf1[3]:.4f}")

    # ── grid search ───────────────────────────────────────────────────────────
    t_minor_vals = np.arange(*args.t_minor_range)
    t_major_vals = np.arange(*args.t_major_range)

    best = dict(mf1=baseline_mf1, t_minor=0.0, t_major=0.0,
                pcf1=baseline_pcf1, pred=baseline_pred)

    print(f"\nSweeping {len(t_minor_vals)} x {len(t_major_vals)} = "
          f"{len(t_minor_vals)*len(t_major_vals)} threshold combinations...")

    rows = []
    for t_m in t_minor_vals:
        for t_M in t_major_vals:
            pred = apply_thresholds(val_probs, t_m, t_M)
            mf1  = macro_f1(labels, pred)
            pcf1 = per_class_f1(labels, pred)
            rows.append(dict(t_minor=round(float(t_m), 4),
                             t_major=round(float(t_M), 4),
                             macro_f1=round(mf1, 6),
                             f1_minor=round(float(pcf1[1]), 6),
                             f1_major=round(float(pcf1[2]), 6),
                             f1_dest=round(float(pcf1[3]), 6)))
            if mf1 > best["mf1"]:
                best = dict(mf1=mf1, t_minor=t_m, t_major=t_M, pcf1=pcf1, pred=pred)

    # Print top-10 by macro F1
    df_sweep = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    print("\nTop-10 threshold combos (val set):")
    print(df_sweep.head(10).to_string(index=False))

    # Report best
    b = best
    improved = b["t_minor"] != 0.0 or b["t_major"] != 0.0
    print(f"\n{'='*60}")
    if improved:
        print(f"Best thresholds  t_minor={b['t_minor']:.3f}  t_major={b['t_major']:.3f}")
        print(f"  val macro_F1  : {b['mf1']:.4f}  (baseline {baseline_mf1:.4f}, "
              f"delta={b['mf1']-baseline_mf1:+.4f})")
        print(f"  f1_minor      : {b['pcf1'][1]:.4f}  (baseline {baseline_pcf1[1]:.4f}, "
              f"delta={b['pcf1'][1]-baseline_pcf1[1]:+.4f})")
        print(f"  f1_major      : {b['pcf1'][2]:.4f}  (baseline {baseline_pcf1[2]:.4f}, "
              f"delta={b['pcf1'][2]-baseline_pcf1[2]:+.4f})")
        print(f"  f1_dest       : {b['pcf1'][3]:.4f}  (baseline {baseline_pcf1[3]:.4f}, "
              f"delta={b['pcf1'][3]-baseline_pcf1[3]:+.4f})")
    else:
        print(f"Argmax is already optimal on val set (no threshold combo beats baseline={baseline_mf1:.4f})")
        print(f"Best sweep result: macro_F1={df_sweep.iloc[0]['macro_f1']:.4f} "
              f"at t_minor={df_sweep.iloc[0]['t_minor']} t_major={df_sweep.iloc[0]['t_major']}")
        print("Conclusion: False-positive cost from 90%+ no-damage buildings swamps minority recall gain.")
    print(f"{'='*60}")

    # ── apply to test set ─────────────────────────────────────────────────────
    if args.val_only:
        print("\n--val_only: skipping test re-classification.")
        return

    if not improved:
        print("\nArgmax is already optimal on val — no test CSV written.")
        return

    print(f"\nApplying thresholds to test probs: {args.test_probs}")
    df_test = pd.read_csv(args.test_probs)

    test_probs = df_test[["p_nodmg", "p_minor", "p_major", "p_dest"]].values
    new_pred = apply_thresholds(test_probs, b["t_minor"], b["t_major"])

    df_test["pred_argmax"] = new_pred
    df_test["pred_label"]  = [LABEL_NAMES[p] for p in new_pred]

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_test.to_csv(out, index=False)
    print(f"Wrote {len(df_test)} rows → {out}")

    # Quick test-set label distribution check (ground truth vs predicted)
    if "gt_label_idx" in df_test.columns:
        gt = df_test["gt_label_idx"].values.astype(int)
        orig_pred = df_test["pred_argmax"].values  # already updated
        # Note: pred_argmax in original CSV was the old argmax; we overwrote it above
        print("\nTest set predicted class distribution (threshold-adjusted):")
        for i, name in enumerate(LABEL_NAMES):
            n_pred = int((orig_pred == i).sum())
            n_true = int((gt == i).sum())
            print(f"  {name:<15}  true={n_true:5d}  pred={n_pred:5d}")

        # If ground truth available evaluate test macro F1
        test_mf1  = macro_f1(gt, orig_pred)
        test_pcf1 = per_class_f1(gt, orig_pred)
        print(f"\nTest macro_F1={test_mf1:.4f} | "
              f"f1_minor={test_pcf1[1]:.4f} | f1_major={test_pcf1[2]:.4f} | "
              f"f1_dest={test_pcf1[3]:.4f}")


if __name__ == "__main__":
    main()
