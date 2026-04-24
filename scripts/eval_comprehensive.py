#!/usr/bin/env python3
"""
Comprehensive model evaluation: accuracy, per-class precision/recall/F1,
macro F1, ROC-AUC (one-vs-rest), PR-AUC, and confusion matrix.

Reads a CNN probs CSV (output of export_cnn_probs.py) and optionally a
fused probs CSV (with p_nodmg/p_minor/p_major/p_dest columns).

Usage:
  # Evaluate baseline
  python scripts/eval_comprehensive.py \
      --probs reports/fusion/cnn_probs.csv \
      --label "Baseline (sampler_noweights)"

  # Compare multiple models
  python scripts/eval_comprehensive.py \
      --probs reports/fusion/cnn_probs.csv \
              reports/fusion/cnn_probs_size192_tta4.csv \
      --labels "Baseline" "size192+TTA4"

  # Save to report file
  python scripts/eval_comprehensive.py \
      --probs reports/fusion/cnn_probs.csv \
      --out_txt reports/eval_comprehensive.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
SEP = "=" * 72


def evaluate_one(csv_path: str, label: str) -> dict:
    df = pd.read_csv(csv_path)
    y_true = df["gt_label_idx"].values.astype(int)
    probs = df[["p_nodmg", "p_minor", "p_major", "p_dest"]].values.astype(float)
    y_pred = probs.argmax(axis=1)
    n = len(df)

    # -----------------------------------------------------------------------
    # Accuracy
    # -----------------------------------------------------------------------
    accuracy = float((y_pred == y_true).mean())

    # -----------------------------------------------------------------------
    # Per-class precision, recall, F1, support
    # -----------------------------------------------------------------------
    from sklearn.metrics import precision_recall_fscore_support
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3], zero_division=0
    )
    macro_f1 = float(f1.mean())

    # -----------------------------------------------------------------------
    # ROC-AUC (one-vs-rest, per class + macro)
    # -----------------------------------------------------------------------
    from sklearn.metrics import roc_auc_score
    try:
        roc_per_class = roc_auc_score(
            y_true, probs, multi_class="ovr", average=None, labels=[0, 1, 2, 3]
        )
        roc_macro = float(roc_auc_score(
            y_true, probs, multi_class="ovr", average="macro"
        ))
    except ValueError as e:
        roc_per_class = [float("nan")] * 4
        roc_macro = float("nan")
        print(f"  [ROC-AUC warning]: {e}", file=sys.stderr)

    # -----------------------------------------------------------------------
    # PR-AUC (average precision, one-vs-rest, per class)
    # Preferred over ROC-AUC for severely imbalanced classes.
    # -----------------------------------------------------------------------
    from sklearn.metrics import average_precision_score
    pr_auc = []
    for c in range(4):
        y_bin = (y_true == c).astype(int)
        pr_auc.append(float(average_precision_score(y_bin, probs[:, c])))

    # -----------------------------------------------------------------------
    # Confusion matrix
    # -----------------------------------------------------------------------
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

    # -----------------------------------------------------------------------
    # Class support in val set
    # -----------------------------------------------------------------------
    class_counts = {CLASSES[c]: int((y_true == c).sum()) for c in range(4)}

    return {
        "label": label,
        "n": n,
        "class_counts": class_counts,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "roc_macro": roc_macro,
        "prec": prec.tolist(),
        "rec": rec.tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "roc_per_class": list(roc_per_class),
        "pr_auc": pr_auc,
        "confusion_matrix": cm.tolist(),
    }


def format_report(result: dict) -> str:
    lines = []
    r = result
    lines.append(SEP)
    lines.append(f"Model : {r['label']}")
    lines.append(f"N     : {r['n']}  |  Val distribution: " +
                 "  ".join(f"{cls}={cnt}" for cls, cnt in r["class_counts"].items()))
    lines.append(SEP)

    lines.append("")
    lines.append("OVERVIEW")
    lines.append(f"  Accuracy         : {r['accuracy']:.4f}  "
                 f"(NOTE: misleading for imbalanced data — use Macro F1)")
    lines.append(f"  Macro F1         : {r['macro_f1']:.4f}  "
                 f"(equal weight per class regardless of support)")
    lines.append(f"  ROC-AUC (macro)  : {r['roc_macro']:.4f}  "
                 f"(class separability across all thresholds, one-vs-rest)")

    lines.append("")
    lines.append("PER-CLASS METRICS")
    hdr = f"  {'Class':<18} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9} {'PR-AUC':>9} {'Support':>8}"
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    for i, cls in enumerate(CLASSES):
        lines.append(
            f"  {cls:<18} {r['prec'][i]:>10.4f} {r['rec'][i]:>8.4f} "
            f"{r['f1'][i]:>8.4f} {r['roc_per_class'][i]:>9.4f} "
            f"{r['pr_auc'][i]:>9.4f} {r['support'][i]:>8d}"
        )

    lines.append("")
    lines.append("MINORITY CLASS FOCUS  (the metrics that matter most for damage detection)")
    lines.append(f"  minor-damage  precision={r['prec'][1]:.4f}  recall={r['rec'][1]:.4f}  "
                 f"F1={r['f1'][1]:.4f}  PR-AUC={r['pr_auc'][1]:.4f}")
    lines.append(f"  major-damage  precision={r['prec'][2]:.4f}  recall={r['rec'][2]:.4f}  "
                 f"F1={r['f1'][2]:.4f}  PR-AUC={r['pr_auc'][2]:.4f}")
    lines.append("")
    lines.append("  Why PR-AUC matters here: ROC-AUC can be optimistic when negatives vastly")
    lines.append("  outnumber positives. PR-AUC directly measures precision vs recall trade-off")
    lines.append("  and is much lower when a model sparsely detects rare classes correctly.")

    lines.append("")
    lines.append("CONFUSION MATRIX  (rows = true class, cols = predicted class)")
    header_row = f"  {'':18}" + "".join(f"{c[:9]:>10}" for c in CLASSES)
    lines.append(header_row)
    cm = r["confusion_matrix"]
    for i, cls in enumerate(CLASSES):
        row = f"  {cls:<18}" + "".join(f"{cm[i][j]:>10d}" for j in range(4))
        lines.append(row)

    return "\n".join(lines)


def format_comparison_table(results: list[dict]) -> str:
    lines = []
    lines.append("\n" + SEP)
    lines.append("COMPARISON TABLE")
    lines.append(SEP)
    hdr = f"{'Model':<28} {'Accuracy':>9} {'MacroF1':>8} {'ROC-AUC':>8} {'F1-minor':>9} {'F1-major':>9} {'PR-AUC-min':>11} {'PR-AUC-maj':>11}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for r in results:
        lines.append(
            f"{r['label']:<28} {r['accuracy']:>9.4f} {r['macro_f1']:>8.4f} "
            f"{r['roc_macro']:>8.4f} {r['f1'][1]:>9.4f} {r['f1'][2]:>9.4f} "
            f"{r['pr_auc'][1]:>11.4f} {r['pr_auc'][2]:>11.4f}"
        )
    lines.append(SEP)
    lines.append("NOTE: Accuracy is shown only to illustrate why it misleads.")
    lines.append("      MacroF1, PR-AUC (minority) are the meaningful metrics here.")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Comprehensive model evaluation")
    p.add_argument("--probs", nargs="+", required=True,
                   help="One or more CNN probs CSV files (from export_cnn_probs.py)")
    p.add_argument("--labels", nargs="*", default=None,
                   help="Display labels for each CSV (defaults to filename)")
    p.add_argument("--out_txt", type=str, default=None,
                   help="Write report to text file in addition to stdout")
    args = p.parse_args()

    labels = args.labels or [Path(p).stem for p in args.probs]
    if len(labels) < len(args.probs):
        labels += [Path(p).stem for p in args.probs[len(labels):]]

    all_results = []
    all_lines = []

    for csv_path, label in zip(args.probs, labels):
        print(f"Evaluating: {csv_path}  [{label}]", file=sys.stderr)
        result = evaluate_one(csv_path, label)
        all_results.append(result)
        all_lines.append(format_report(result))
        all_lines.append("")

    if len(all_results) > 1:
        all_lines.append(format_comparison_table(all_results))

    output = "\n".join(all_lines)
    print(output)

    if args.out_txt:
        Path(args.out_txt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_txt).write_text(output, encoding="utf-8")
        print(f"\nSaved to {args.out_txt}", file=sys.stderr)


if __name__ == "__main__":
    main()
