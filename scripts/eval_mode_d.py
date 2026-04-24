#!/usr/bin/env python3
"""
Mode D: Mode B baseline + VLM gamma boost for high-confidence major predictions.

Mode D formula:
  logp = log(clip(p, eps, 1))
  logp[:, 2] += beta * log(s_major / (1 - s_major))   # Mode B component
  for buildings in softmax-confused set where VLM says "major-damage" at high conf:
      logp[i, 2] += gamma                              # additional VLM boost
  pred = argmax(softmax(logp))

Reads:
  --cnn_probs    reports/fusion/cnn_probs.csv
  --major_scores models/binary_ensemble/major_cv/val_scores.csv
  --vlm_preds    reports/vlm/predictions_confused_mm.csv

Usage:
  python scripts/eval_mode_d.py \\
    --cnn_probs    reports/fusion/cnn_probs.csv \\
    --major_scores models/binary_ensemble/major_cv/val_scores.csv \\
    --vlm_preds    reports/vlm/predictions_confused_mm.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from eval_utils import compute_metrics as _compute_metrics


LABEL2IDX = {
    "no-damage":    0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed":    3,
}
IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}

GAMMA_GRID = [0.5, 1.0, 1.5, 2.0, 3.0]


def _print_metrics(label: str, preds: np.ndarray, gts: np.ndarray):
    f1s, mf1, precs, recs = _compute_metrics(preds, gts)
    print(f"\n[{label}]  macro_F1={mf1:.4f}")
    cls = ["no-dmg", "minor", "major", "dest"]
    for i, c in enumerate(cls):
        print(f"  {c}: P={precs[i]:.3f} R={recs[i]:.3f} F1={f1s[i]:.3f}")
    return f1s, mf1


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

def _apply_mode_b_logits(p: np.ndarray, s_major: np.ndarray,
                          beta: float) -> np.ndarray:
    """Return log-prob array after Mode B major boost (before VLM gamma)."""
    eps = 1e-8
    logp = np.log(np.clip(p, eps, 1.0))
    logp[:, 2] += beta * np.log(s_major / (1.0 - s_major + eps) + eps)
    return logp


def _softmax_argmax(logp: np.ndarray) -> np.ndarray:
    lp = logp - logp.max(axis=1, keepdims=True)
    p_fused = np.exp(lp)
    p_fused /= p_fused.sum(axis=1, keepdims=True)
    return p_fused.argmax(axis=1)


# ---------------------------------------------------------------------------
# VLM parsing
# ---------------------------------------------------------------------------

def _parse_vlm_label(row: dict) -> int | None:
    for col in ("pred_label", "pred_label_idx", "vlm_pred", "prediction"):
        val = row.get(col, "").strip()
        if val:
            if val.isdigit():
                return int(val)
            if val in LABEL2IDX:
                return LABEL2IDX[val]
            for label, idx in LABEL2IDX.items():
                if label.startswith(val) or val in label:
                    return idx
    return None


def _parse_vlm_confidence(row: dict) -> str:
    """Return 'high', 'medium', 'low', or '' if not present."""
    for col in ("confidence", "vlm_confidence", "conf"):
        val = row.get(col, "").strip().lower()
        if val:
            return val
    return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate Mode D: Mode B + VLM gamma boost")
    parser.add_argument("--cnn_probs",    default="reports/fusion/cnn_probs.csv")
    parser.add_argument("--major_scores", default="models/binary_ensemble/major_cv/val_scores.csv")
    parser.add_argument("--vlm_preds",    default="reports/vlm/predictions_confused_mm.csv",
                        help="VLM predictions for softmax-confused buildings (minor_major mode)")
    parser.add_argument("--beta", type=float, default=0.1,
                        help="Mode B beta (major logit boost, default 0.1)")
    parser.add_argument("--gamma_grid", type=float, nargs="+", default=GAMMA_GRID,
                        help="Gamma values to sweep (VLM boost strength)")
    parser.add_argument("--require_high_conf", action="store_true", default=True,
                        help="Only apply gamma when VLM confidence == 'high' (default: True)")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load CNN probs
    # ------------------------------------------------------------------
    cnn_rows: dict[tuple[str, str], dict] = {}
    with open(args.cnn_probs, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["tile_id"], row["uid"])
            cnn_rows[key] = row
    print(f"CNN probs loaded: {len(cnn_rows)} val buildings")

    # ------------------------------------------------------------------
    # Load major ensemble scores
    # ------------------------------------------------------------------
    major_scores: dict[tuple[str, str], float] = {}
    with open(args.major_scores, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["tile_id"], row["uid"])
            major_scores[key] = float(row["calib_score"])
    print(f"Major ensemble scores loaded: {len(major_scores)} buildings")

    # Inner join
    matched_keys = sorted(k for k in cnn_rows if k in major_scores)
    print(f"Matched (inner join): {len(matched_keys)}")

    p       = np.array([[float(cnn_rows[k]["p_nodmg"]),
                         float(cnn_rows[k]["p_minor"]),
                         float(cnn_rows[k]["p_major"]),
                         float(cnn_rows[k]["p_dest"])] for k in matched_keys])
    s_major = np.array([major_scores[k] for k in matched_keys])
    labels  = np.array([int(cnn_rows[k]["gt_label_idx"]) for k in matched_keys])

    # Map building_id → row index
    bid_to_idx: dict[str, int] = {}
    for i, k in enumerate(matched_keys):
        bid = cnn_rows[k]["building_id"]
        bid_to_idx[bid] = i

    # ------------------------------------------------------------------
    # Load VLM predictions
    # ------------------------------------------------------------------
    if not Path(args.vlm_preds).exists():
        print(f"ERROR: VLM predictions file not found: {args.vlm_preds}", file=sys.stderr)
        print("Run Strategy A2 first:", file=sys.stderr)
        print("  python scripts/run_vlm.py --model openai/gpt-4o-mini "
              "--building_ids_path reports/vlm/softmax_confused_ids.txt "
              "--prompt_mode minor_major --masked_crops --grounded "
              "--out_csv reports/vlm/predictions_confused_mm.csv --resume", file=sys.stderr)
        sys.exit(1)

    vlm_raw: dict[str, dict] = {}
    with open(args.vlm_preds, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bid = row.get("building_id", "")
            if not bid:
                tid = row.get("tile_id", "")
                uid = row.get("uid", "")
                bid = f"{tid}:{uid}" if tid and uid else ""
            if bid:
                vlm_raw[bid] = row

    matched_vlm = {bid: row for bid, row in vlm_raw.items() if bid in bid_to_idx}
    print(f"VLM predictions: {len(vlm_raw)} total, {len(matched_vlm)} matched to val set")

    # Parse predictions + confidence
    vlm_major_high: set[str] = set()   # VLM says "major-damage" at high confidence
    vlm_major_any:  set[str] = set()   # VLM says "major-damage" at any confidence
    n_parse_fail = 0
    vlm_pred_counts: Counter = Counter()

    for bid, row in matched_vlm.items():
        vlm_idx  = _parse_vlm_label(row)
        vlm_conf = _parse_vlm_confidence(row)
        if vlm_idx is None:
            n_parse_fail += 1
            continue
        vlm_pred_counts[IDX2LABEL.get(vlm_idx, str(vlm_idx))] += 1
        if vlm_idx == 2:
            vlm_major_any.add(bid)
            if vlm_conf == "high":
                vlm_major_high.add(bid)

    if n_parse_fail:
        print(f"  WARNING: {n_parse_fail} VLM rows could not be parsed")

    print(f"VLM prediction distribution: {dict(vlm_pred_counts)}")
    print(f"VLM predicts major-damage: {len(vlm_major_any)} total, "
          f"{len(vlm_major_high)} at high confidence")

    # GT breakdown of softmax-confused subset
    subset_gts = [int(cnn_rows[matched_keys[bid_to_idx[bid]]]["gt_label_idx"])
                  for bid in matched_vlm if bid in bid_to_idx]
    gt_counts = Counter(IDX2LABEL[g] for g in subset_gts)
    print(f"GT breakdown of VLM-evaluated subset: {dict(gt_counts)}")

    # ------------------------------------------------------------------
    # Mode B baseline
    # ------------------------------------------------------------------
    logp_base  = _apply_mode_b_logits(p, s_major, beta=args.beta)
    mode_b_pred = _softmax_argmax(logp_base)
    f1s_base, mf1_base = _print_metrics("Mode B baseline (alpha=0, beta=0.1)", mode_b_pred, labels)

    n_mode_b_major = (mode_b_pred == 2).sum()
    print(f"  Mode B predicts major for {n_mode_b_major} buildings")

    # ------------------------------------------------------------------
    # Mode D sweep (VLM high-confidence major boost)
    # ------------------------------------------------------------------
    targets = vlm_major_high if args.require_high_conf else vlm_major_any
    target_desc = "high-confidence" if args.require_high_conf else "any-confidence"
    print(f"\nMode D: applying gamma boost to {len(targets)} {target_desc} VLM-major buildings")

    if len(targets) == 0:
        print("WARNING: No VLM-major predictions to boost. Mode D has no effect.")
        print("VERDICT: Mode D = Mode B (no change). Strategy A fails.")
        return

    print(f"\n{'gamma':>6}  {'macro_F1':>9}  {'f1_minor':>9}  {'f1_major':>9}  "
          f"{'n_changes':>10}  {'d_macro':>8}  {'d_f1_major':>10}")
    print("-" * 75)

    best = None
    for gamma in args.gamma_grid:
        logp_d = logp_base.copy()
        n_changes = 0
        for bid in targets:
            if bid not in bid_to_idx:
                continue
            i = bid_to_idx[bid]
            logp_d[i, 2] += gamma
            # Count as change if argmax flips
            if mode_b_pred[i] != np.argmax(logp_d[i]):
                n_changes += 1

        mode_d_pred = _softmax_argmax(logp_d)
        # Recount changes vs Mode B
        n_changes = int((mode_d_pred != mode_b_pred).sum())
        f1s, mf1, _, _ = _compute_metrics(mode_d_pred, labels)
        d_macro    = mf1 - mf1_base
        d_f1_major = f1s[2] - f1s_base[2]

        print(f"{gamma:>6.1f}  {mf1:>9.4f}  {f1s[1]:>9.3f}  {f1s[2]:>9.3f}  "
              f"{n_changes:>10}  {d_macro:>+8.4f}  {d_f1_major:>+10.3f}")

        if best is None or mf1 > best["mf1"]:
            best = dict(gamma=gamma, mf1=mf1, f1s=f1s, n_changes=n_changes,
                        d_macro=d_macro, d_f1_major=d_f1_major, preds=mode_d_pred)

    # ------------------------------------------------------------------
    # Best config detailed report
    # ------------------------------------------------------------------
    print(f"\n[Best Mode D config: gamma={best['gamma']}]")
    _print_metrics(f"Mode D (gamma={best['gamma']})", best["preds"], labels)
    print(f"  vs Mode B baseline: d_macro_F1={best['d_macro']:+.4f}  "
          f"d_f1_major={best['d_f1_major']:+.3f}  n_changes={best['n_changes']}")

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------
    print(f"\n[Verdict]")
    if best["mf1"] >= 0.525 and best["f1s"][2] >= 0.174:
        print("  SUCCESS: macro_F1 >= 0.525 AND f1_major >= 0.174 — Mode D beats Mode B.")
    elif best["mf1"] >= 0.523 and best["d_f1_major"] > 0:
        print("  MARGINAL: macro_F1 >= 0.523 and f1_major improved slightly.")
    else:
        print("  FAILURE: Mode D does not improve over Mode B at any gamma.")
        print("  VLM major-damage signal from softmax-confused buildings is not reliable.")

    # Audit key_evidence for any VLM-major predictions where GT is actually major
    print(f"\n[VLM major-prediction audit — GT label check]")
    for bid in sorted(targets):
        if bid not in bid_to_idx:
            continue
        i   = bid_to_idx[bid]
        gt  = IDX2LABEL[int(labels[i])]
        row = matched_vlm.get(bid, {})
        evidence = row.get("key_evidence", row.get("reasoning", ""))[:120]
        conf = _parse_vlm_confidence(row)
        print(f"  {bid}  gt={gt}  conf={conf}")
        if evidence:
            print(f"    evidence: {evidence}")


if __name__ == "__main__":
    main()
