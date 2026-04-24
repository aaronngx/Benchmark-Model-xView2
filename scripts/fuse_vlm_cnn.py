"""
Exp 4: Soft CNN + VLM ensemble.

Blends CNN softmax probabilities with VLM one-hot predictions:
    final_prob = (1 - w) * cnn_prob + w * vlm_one_hot

Sweeps w over a range and reports macro F1 for each weight.

Usage (sweep):
    python scripts/fuse_vlm_cnn.py \\
        --cnn_probs  reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv \\
        --vlm_preds  reports/vlm/predictions_diff_gpt41.csv \\
        --sweep

Usage (single weight, write output CSV):
    python scripts/fuse_vlm_cnn.py \\
        --cnn_probs  reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv \\
        --vlm_preds  reports/vlm/predictions_diff_gpt41.csv \\
        --vlm_weight 0.15 \\
        --out_csv    reports/vlm/predictions_fused_vlm_cnn.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def load_cnn_probs(path: str) -> dict[str, np.ndarray]:
    """Return {uid: np.array([p_nodmg, p_minor, p_major, p_dest])}."""
    probs: dict[str, np.ndarray] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = row["uid"]
            probs[uid] = np.array([
                float(row["p_nodmg"]),
                float(row["p_minor"]),
                float(row["p_major"]),
                float(row["p_dest"]),
            ], dtype=np.float32)
    return probs


def load_vlm_preds(path: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return ({uid: pred_label}, {uid: gt_label})."""
    preds: dict[str, str] = {}
    gts:   dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = row["uid"]
            preds[uid] = row["pred_label"]
            gts[uid]   = row["gt_label"]
    return preds, gts


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    per_class = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3],
                         zero_division=0)
    return {
        "macro_F1": round(macro, 4),
        "f1_nodmg": round(per_class[0], 4),
        "f1_minor": round(per_class[1], 4),
        "f1_major": round(per_class[2], 4),
        "f1_dest":  round(per_class[3], 4),
    }


def fuse(cnn_probs: dict[str, np.ndarray],
         vlm_preds: dict[str, str],
         gt_labels: dict[str, str],
         w: float) -> dict:
    """Blend CNN probs + VLM one-hot at weight w, return metrics on the overlap."""
    y_true, y_pred = [], []
    n_vlm_only = 0  # buildings in VLM preds but not in CNN probs (use VLM argmax)

    for uid, vlm_label in vlm_preds.items():
        gt = gt_labels.get(uid)
        if gt is None or gt not in LABEL_TO_IDX:
            continue
        vlm_idx = LABEL_TO_IDX.get(vlm_label, 0)

        cnn_p = cnn_probs.get(uid)
        if cnn_p is None:
            # No CNN probs for this uid — fall back to VLM argmax
            n_vlm_only += 1
            y_true.append(LABEL_TO_IDX[gt])
            y_pred.append(vlm_idx)
            continue

        # VLM one-hot
        vlm_oh = np.zeros(4, dtype=np.float32)
        vlm_oh[vlm_idx] = 1.0

        # Weighted blend
        blended = (1.0 - w) * cnn_p + w * vlm_oh
        y_true.append(LABEL_TO_IDX[gt])
        y_pred.append(int(np.argmax(blended)))

    if not y_true:
        return {}

    metrics = compute_metrics(y_true, y_pred)
    metrics["n_buildings"] = len(y_true)
    metrics["n_vlm_only"]  = n_vlm_only
    metrics["vlm_weight"]  = round(w, 3)
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Soft CNN+VLM ensemble (Exp 4)")
    p.add_argument("--cnn_probs",   required=True,
                   help="CSV with CNN softmax probs (uid, p_nodmg, p_minor, p_major, p_dest)")
    p.add_argument("--vlm_preds",   required=True,
                   help="CSV with VLM predictions (uid, pred_label, gt_label)")
    p.add_argument("--vlm_weight",  type=float, default=None,
                   help="VLM mixture weight w (0=CNN only, 1=VLM only). "
                        "Omit to use --sweep.")
    p.add_argument("--sweep",       action="store_true",
                   help="Sweep w over [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]")
    p.add_argument("--out_csv",     default=None,
                   help="If set, write fused predictions to this CSV (requires --vlm_weight).")
    args = p.parse_args()

    cnn_probs = load_cnn_probs(args.cnn_probs)
    vlm_preds, gt_labels = load_vlm_preds(args.vlm_preds)
    print(f"CNN probs:  {len(cnn_probs):,} buildings")
    print(f"VLM preds:  {len(vlm_preds):,} buildings")

    # Overlap
    overlap = [uid for uid in vlm_preds if uid in cnn_probs]
    print(f"Overlap:    {len(overlap):,} buildings\n")

    weights = (
        [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.0]
        if args.sweep else [args.vlm_weight if args.vlm_weight is not None else 0.15]
    )

    results = []
    for w in weights:
        m = fuse(cnn_probs, vlm_preds, gt_labels, w)
        if not m:
            continue
        results.append(m)

    # Print table
    hdr = f"{'w':>6} | {'macro_F1':>8} | {'f1_minor':>8} | {'f1_major':>8} | {'f1_dest':>7} | {'f1_nodmg':>8}"
    sep = "-" * len(hdr)
    print(hdr)
    print(sep)
    for m in results:
        marker = " <- BEST" if m["macro_F1"] == max(r["macro_F1"] for r in results) else ""
        print(f"{m['vlm_weight']:>6.2f} | {m['macro_F1']:>8.4f} | "
              f"{m['f1_minor']:>8.4f} | {m['f1_major']:>8.4f} | "
              f"{m['f1_dest']:>7.4f} | {m['f1_nodmg']:>8.4f}{marker}")

    # Write fused predictions CSV if requested
    if args.out_csv and args.vlm_weight is not None:
        w = args.vlm_weight
        out_path = Path(args.out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["uid", "gt_label", "pred_label",
                                                    "vlm_pred", "cnn_argmax",
                                                    "p_nodmg", "p_minor", "p_major", "p_dest"])
            writer.writeheader()
            for uid, vlm_label in vlm_preds.items():
                gt = gt_labels.get(uid, "")
                vlm_idx = LABEL_TO_IDX.get(vlm_label, 0)
                cnn_p = cnn_probs.get(uid)
                if cnn_p is None:
                    final_label = vlm_label
                    row_p = [0.0, 0.0, 0.0, 0.0]
                    cnn_argmax = vlm_label
                else:
                    vlm_oh = np.zeros(4, dtype=np.float32)
                    vlm_oh[vlm_idx] = 1.0
                    blended = (1.0 - w) * cnn_p + w * vlm_oh
                    final_label = CLASSES[int(np.argmax(blended))]
                    row_p = blended.tolist()
                    cnn_argmax = CLASSES[int(np.argmax(cnn_p))]
                writer.writerow({
                    "uid": uid, "gt_label": gt,
                    "pred_label": final_label,
                    "vlm_pred": vlm_label,
                    "cnn_argmax": cnn_argmax,
                    "p_nodmg": round(row_p[0], 4),
                    "p_minor": round(row_p[1], 4),
                    "p_major": round(row_p[2], 4),
                    "p_dest":  round(row_p[3], 4),
                })
        print(f"\nFused predictions written to {out_path}")


if __name__ == "__main__":
    main()
