#!/usr/bin/env python3
"""
Comprehensive metric evaluation for VLM / CNN / ensemble predictions.

Computes all 8 metric families:
  1. Accuracy
  2. Per-class Precision / Recall / F1
  3. Macro F1
  4. Confusion matrix
  5. ROC-AUC (one-vs-rest, requires prob columns)
  6. PR-AUC  (one-vs-rest, requires prob columns)
  7. Calibration (ECE + reliability diagram PNG, requires prob columns)
  8. Entropy / confidence distribution summary

Input CSV formats accepted:
  A) Hard-label only (VLM pred CSV):
       uid, gt_label, pred_label
  B) Soft-prob CSV (CNN probs or fuse_vlm_cnn.py --out_csv):
       uid, gt_label, pred_label, p_nodmg, p_minor, p_major, p_dest

Usage:
  # Hard labels only (metrics 1-4, 8 confidence proxy)
  python scripts/eval_vlm_comprehensive.py \\
      --preds reports/vlm/predictions_amp8_gpt41.csv

  # With soft probs (all metrics 1-8)
  python scripts/eval_vlm_comprehensive.py \\
      --preds reports/vlm/predictions_fused_amp8_w025.csv \\
      --calibration_plot reports/vlm/calibration_amp8_w025.png

  # CNN probs on the 191-building subsample (pass --sample to filter)
  python scripts/eval_vlm_comprehensive.py \\
      --preds reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv \\
      --uid_col uid --gt_col gt_label --pred_col pred_argmax \\
      --label_map 0:no-damage,1:minor-damage,2:major-damage,3:destroyed \\
      --sample_csv data/processed/vlm_eval_sample.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

CLASSES    = ["no-damage", "minor-damage", "major-damage", "destroyed"]
LABEL_IDX  = {c: i for i, c in enumerate(CLASSES)}
IDX_LABEL  = {i: c for i, c in enumerate(CLASSES)}
SHORT      = ["no-dmg", "minor", "major", "dest"]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_preds(
    path: str,
    uid_col: str = "uid",
    gt_col: str = "gt_label",
    pred_col: str = "pred_label",
    label_map: dict | None = None,        # {raw_val: class_name}
    sample_uids: set | None = None,
) -> tuple[list[int], list[int], np.ndarray | None, list[str]]:
    """
    Returns (y_true, y_pred, probs_or_None, uids).
    probs shape: (N, 4) or None if no prob columns.
    """
    rows = _load_csv(path)
    y_true, y_pred, probs_list, uids = [], [], [], []
    has_probs = all(c in rows[0] for c in ("p_nodmg", "p_minor", "p_major", "p_dest")) if rows else False

    for row in rows:
        uid = row.get(uid_col, "")
        if sample_uids is not None and uid not in sample_uids:
            continue

        gt_raw   = row.get(gt_col, "")
        pred_raw = row.get(pred_col, "")

        if label_map:
            gt_raw   = label_map.get(gt_raw,   gt_raw)
            pred_raw = label_map.get(pred_raw, pred_raw)

        if gt_raw not in LABEL_IDX or pred_raw not in LABEL_IDX:
            continue

        y_true.append(LABEL_IDX[gt_raw])
        y_pred.append(LABEL_IDX[pred_raw])
        uids.append(uid)

        if has_probs:
            probs_list.append([
                float(row["p_nodmg"]),
                float(row["p_minor"]),
                float(row["p_major"]),
                float(row["p_dest"]),
            ])

    probs = np.array(probs_list, dtype=np.float32) if has_probs else None
    return y_true, y_pred, probs, uids


# ---------------------------------------------------------------------------
# Metric computations
# ---------------------------------------------------------------------------

def basic_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    n = len(y_true)
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / max(n, 1)

    per_class = {}
    for ci in range(4):
        tp = sum(t == ci and p == ci for t, p in zip(y_true, y_pred))
        fp = sum(t != ci and p == ci for t, p in zip(y_true, y_pred))
        fn = sum(t == ci and p != ci for t, p in zip(y_true, y_pred))
        support = sum(t == ci for t in y_true)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[ci] = dict(tp=tp, fp=fp, fn=fn, support=support,
                             prec=prec, rec=rec, f1=f1)

    macro_f1 = np.mean([per_class[ci]["f1"] for ci in range(4)])
    macro_prec = np.mean([per_class[ci]["prec"] for ci in range(4)])
    macro_rec  = np.mean([per_class[ci]["rec"]  for ci in range(4)])

    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    return dict(accuracy=accuracy, per_class=per_class,
                macro_f1=macro_f1, macro_prec=macro_prec, macro_rec=macro_rec,
                cm=cm, n=n)


def roc_pr_auc(y_true: list[int], probs: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score, average_precision_score
    from sklearn.preprocessing import label_binarize

    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    roc, pr = {}, {}
    for ci in range(4):
        if y_bin[:, ci].sum() == 0:
            roc[ci] = float("nan")
            pr[ci]  = float("nan")
            continue
        roc[ci] = roc_auc_score(y_bin[:, ci], probs[:, ci])
        pr[ci]  = average_precision_score(y_bin[:, ci], probs[:, ci])

    macro_roc = float(np.nanmean([roc[ci] for ci in range(4)]))
    macro_pr  = float(np.nanmean([pr[ci]  for ci in range(4)]))
    return dict(roc_per_class=roc, pr_per_class=pr,
                macro_roc=macro_roc, macro_pr=macro_pr)


def calibration_metrics(
    y_true: list[int],
    probs: np.ndarray,
    n_bins: int = 10,
    plot_path: str | None = None,
) -> dict:
    """ECE and optional reliability diagram."""
    # Confidence = max prob, correctness = argmax == y_true
    confidences = probs.max(axis=1)
    correct     = (probs.argmax(axis=1) == np.array(y_true)).astype(float)

    bins   = np.linspace(0, 1, n_bins + 1)
    bin_acc, bin_conf, bin_count = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        bin_acc.append(correct[mask].mean())
        bin_conf.append(confidences[mask].mean())
        bin_count.append(mask.sum())

    ece = float(np.sum(
        np.abs(np.array(bin_acc) - np.array(bin_conf)) * np.array(bin_count)
    ) / max(len(y_true), 1))

    mce = float(np.max(np.abs(np.array(bin_acc) - np.array(bin_conf)))) if bin_acc else 0.0

    if plot_path:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.bar(bin_conf, bin_acc, width=0.08, alpha=0.7, label="Model")
            ax.plot([0, 1], [0, 1], "k--", label="Perfect")
            ax.set_xlabel("Confidence")
            ax.set_ylabel("Accuracy")
            ax.set_title(f"Reliability Diagram  (ECE={ece:.3f})")
            ax.legend()
            fig.tight_layout()
            fig.savefig(plot_path, dpi=120)
            plt.close(fig)
        except Exception as e:
            print(f"  [calibration plot skipped: {e}]")

    return dict(ece=ece, mce=mce,
                bin_acc=bin_acc, bin_conf=bin_conf, bin_count=bin_count)


def entropy_stats(probs: np.ndarray) -> dict:
    eps  = 1e-9
    ent  = -(probs * np.log(probs + eps)).sum(axis=1)
    conf = probs.max(axis=1)
    return dict(
        mean_entropy=float(ent.mean()),
        mean_confidence=float(conf.mean()),
        pct_high_conf=float((conf >= 0.8).mean()),
        pct_uncertain=float(((conf >= 0.4) & (conf < 0.7)).mean()),
    )


# ---------------------------------------------------------------------------
# Report printing
# ---------------------------------------------------------------------------

def print_report(
    label: str,
    bm: dict,
    soft: dict | None = None,
    cal: dict | None = None,
    ent: dict | None = None,
) -> None:
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  {label}")
    print(sep)
    print(f"  N = {bm['n']}  |  Accuracy = {bm['accuracy']:.1%}  |  Macro F1 = {bm['macro_f1']:.4f}")
    print(f"  Macro Prec = {bm['macro_prec']:.4f}  |  Macro Rec = {bm['macro_rec']:.4f}")
    if soft:
        print(f"  Macro ROC-AUC = {soft['macro_roc']:.4f}  |  Macro PR-AUC = {soft['macro_pr']:.4f}")
    if cal:
        print(f"  ECE = {cal['ece']:.4f}  |  MCE = {cal['mce']:.4f}")
    if ent:
        print(f"  Mean confidence = {ent['mean_confidence']:.3f}  "
              f"| High-conf (>=0.8) = {ent['pct_high_conf']:.1%}  "
              f"| Uncertain (0.4-0.7) = {ent['pct_uncertain']:.1%}")

    # Per-class table
    print()
    hdr = f"  {'Class':<16} {'N':>4}  {'Prec':>6}  {'Rec':>6}  {'F1':>6}"
    if soft:
        hdr += f"  {'ROC-AUC':>8}  {'PR-AUC':>7}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for ci in range(4):
        pc = bm["per_class"][ci]
        row = (f"  {CLASSES[ci]:<16} {pc['support']:>4}  "
               f"{pc['prec']:>6.3f}  {pc['rec']:>6.3f}  {pc['f1']:>6.3f}")
        if soft:
            roc_v = soft["roc_per_class"][ci]
            pr_v  = soft["pr_per_class"][ci]
            row += f"  {roc_v:>8.4f}  {pr_v:>7.4f}"
        print(row)

    # Confusion matrix
    cm = bm["cm"]
    print(f"\n  Confusion matrix (rows=GT, cols=Pred):")
    print(f"  {'':>16}  " + "  ".join(f"{s:>6}" for s in SHORT))
    for i, s in enumerate(SHORT):
        print(f"  {CLASSES[i]:<16}  " + "  ".join(f"{cm[i][j]:>6}" for j in range(4)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Comprehensive VLM/ensemble metric evaluation")
    p.add_argument("--preds",           required=True,
                   help="Predictions CSV (hard labels + optional prob columns)")
    p.add_argument("--uid_col",         default="uid")
    p.add_argument("--gt_col",          default="gt_label")
    p.add_argument("--pred_col",        default="pred_label")
    p.add_argument("--label_map",       default=None,
                   help="Comma-separated raw_val:class_name pairs, e.g. "
                        "'0:no-damage,1:minor-damage,2:major-damage,3:destroyed'")
    p.add_argument("--sample_csv",      default=None,
                   help="If set, restrict to UIDs in this CSV's 'uid' column")
    p.add_argument("--calibration_plot", default=None,
                   help="Path to save reliability diagram PNG (requires prob columns)")
    p.add_argument("--label",           default=None,
                   help="Display label for report header")
    args = p.parse_args()

    label_map = None
    if args.label_map:
        label_map = {}
        for pair in args.label_map.split(","):
            k, v = pair.split(":")
            label_map[k.strip()] = v.strip()

    sample_uids = None
    if args.sample_csv:
        sample_uids = {r["uid"] for r in _load_csv(args.sample_csv)}
        print(f"Sample filter: {len(sample_uids)} UIDs from {args.sample_csv}")

    y_true, y_pred, probs, uids = load_preds(
        args.preds, uid_col=args.uid_col, gt_col=args.gt_col,
        pred_col=args.pred_col, label_map=label_map, sample_uids=sample_uids,
    )

    if not y_true:
        print("ERROR: no valid rows loaded. Check column names and label values.", file=sys.stderr)
        sys.exit(1)

    bm   = basic_metrics(y_true, y_pred)
    soft = roc_pr_auc(y_true, probs) if probs is not None else None
    cal  = calibration_metrics(y_true, probs,
                               plot_path=args.calibration_plot) if probs is not None else None
    ent  = entropy_stats(probs) if probs is not None else None

    display_label = args.label or Path(args.preds).name
    print_report(display_label, bm, soft=soft, cal=cal, ent=ent)

    if cal and args.calibration_plot:
        print(f"\n  Reliability diagram saved to {args.calibration_plot}")


if __name__ == "__main__":
    main()
