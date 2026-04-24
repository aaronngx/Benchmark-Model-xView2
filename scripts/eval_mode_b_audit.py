#!/usr/bin/env python3
"""
Strategy B: VLM audit of Mode B false positives.

Mode B predicts major-damage for ~17 buildings (2 true TP, ~15 FP).
If VLM can correctly veto the FPs, precision improves without touching recall.

Veto rules (applied on top of Mode B predictions):
  V1 — Revert to CNN argmax when VLM says NOT major (any other class)
  V2 — Revert only when VLM says no-damage (strict; ignores minor/destroyed VLM preds)
  V3 — Revert only when VLM says no-damage AND confidence == "high"

Reports for each rule:
  n_vetoed, n_TP_preserved, n_FP_removed, d_macro_F1, d_f1_major

Prints VLM key_evidence for any TP major building that gets vetoed.

Reads:
  --cnn_probs    reports/fusion/cnn_probs.csv
  --major_scores models/binary_ensemble/major_cv/val_scores.csv
  --vlm_preds    reports/vlm/predictions_mode_b_majors.csv

Usage:
  python scripts/eval_mode_b_audit.py \\
    --cnn_probs    reports/fusion/cnn_probs.csv \\
    --major_scores models/binary_ensemble/major_cv/val_scores.csv \\
    --vlm_preds    reports/vlm/predictions_mode_b_majors.csv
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


def _print_metrics(label: str, preds: np.ndarray, gts: np.ndarray):
    f1s, mf1, precs, recs = _compute_metrics(preds, gts)
    print(f"\n[{label}]  macro_F1={mf1:.4f}")
    cls = ["no-dmg", "minor", "major", "dest"]
    for i, c in enumerate(cls):
        print(f"  {c}: P={precs[i]:.3f} R={recs[i]:.3f} F1={f1s[i]:.3f}")
    return f1s, mf1


# ---------------------------------------------------------------------------
# Fusion: Mode B (alpha=0, beta=0.1)
# ---------------------------------------------------------------------------

def _fuse_mode_b(p: np.ndarray, s_major: np.ndarray, beta: float) -> np.ndarray:
    eps = 1e-8
    logp = np.log(np.clip(p, eps, 1.0))
    logp[:, 2] += beta * np.log(s_major / (1.0 - s_major + eps) + eps)
    logp -= logp.max(axis=1, keepdims=True)
    p_fused = np.exp(logp)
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
    for col in ("confidence", "vlm_confidence", "conf"):
        val = row.get(col, "").strip().lower()
        if val:
            return val
    return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate VLM veto rules for Mode B FP audit")
    parser.add_argument("--cnn_probs",    default="reports/fusion/cnn_probs.csv")
    parser.add_argument("--major_scores", default="models/binary_ensemble/major_cv/val_scores.csv")
    parser.add_argument("--vlm_preds",    default="reports/vlm/predictions_mode_b_majors.csv",
                        help="VLM 4-class predictions for Mode B major-predicted buildings")
    parser.add_argument("--beta", type=float, default=0.1)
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

    bid_to_idx: dict[str, int] = {}
    for i, k in enumerate(matched_keys):
        bid = cnn_rows[k]["building_id"]
        bid_to_idx[bid] = i

    # ------------------------------------------------------------------
    # Reproduce Mode B
    # ------------------------------------------------------------------
    cnn_preds    = p.argmax(axis=1)
    mode_b_preds = _fuse_mode_b(p, s_major, beta=args.beta)
    f1s_base, mf1_base = _print_metrics("Mode B baseline (alpha=0, beta=0.1)", mode_b_preds, labels)

    mode_b_major_idxs = np.where(mode_b_preds == 2)[0]
    mode_b_major_bids = set(cnn_rows[matched_keys[i]]["building_id"] for i in mode_b_major_idxs)

    n_total_major = len(mode_b_major_idxs)
    n_tp = int((labels[mode_b_major_idxs] == 2).sum())
    n_fp = n_total_major - n_tp
    print(f"\nMode B major predictions: {n_total_major} total ({n_tp} TP, {n_fp} FP)")

    # ------------------------------------------------------------------
    # Load VLM predictions
    # ------------------------------------------------------------------
    if not Path(args.vlm_preds).exists():
        print(f"ERROR: VLM predictions file not found: {args.vlm_preds}", file=sys.stderr)
        print("Run Strategy B2 first:", file=sys.stderr)
        print("  python scripts/run_vlm.py --model openai/gpt-4o-mini "
              "--building_ids_path reports/vlm/mode_b_major_ids.txt "
              "--prompt_mode 4class --masked_crops "
              "--out_csv reports/vlm/predictions_mode_b_majors.csv --resume", file=sys.stderr)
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
    print(f"Coverage of Mode B major set: {len(matched_vlm)}/{n_total_major}")

    n_parse_fail = 0
    vlm_data: dict[str, tuple[int, str]] = {}  # bid → (label_idx, confidence)
    for bid, row in matched_vlm.items():
        vlm_idx  = _parse_vlm_label(row)
        vlm_conf = _parse_vlm_confidence(row)
        if vlm_idx is None:
            n_parse_fail += 1
        else:
            vlm_data[bid] = (vlm_idx, vlm_conf)

    if n_parse_fail:
        print(f"  WARNING: {n_parse_fail} VLM rows could not be parsed")

    vlm_pred_dist = Counter(IDX2LABEL[idx] for idx, _ in vlm_data.values())
    print(f"VLM prediction distribution: {dict(vlm_pred_dist)}")

    # ------------------------------------------------------------------
    # Veto rules
    # ------------------------------------------------------------------
    rules = [
        ("V1", "Revert to CNN when VLM says NOT major (any class)"),
        ("V2", "Revert only when VLM says no-damage"),
        ("V3", "Revert only when VLM says no-damage AND confidence == high"),
    ]

    print(f"\n{'Rule':<4}  {'n_vetoed':>9}  {'TP_preserved':>13}  {'FP_removed':>11}  "
          f"{'macro_F1':>9}  {'d_macro':>8}  {'d_f1_major':>11}")
    print("-" * 80)

    for rule_name, desc in rules:
        preds_override = mode_b_preds.copy()
        n_vetoed = 0
        n_tp_preserved = 0
        n_fp_removed   = 0

        for bid, (vlm_idx, vlm_conf) in vlm_data.items():
            if bid not in bid_to_idx:
                continue
            i  = bid_to_idx[bid]
            gt = int(labels[i])

            # Only act on buildings that Mode B predicts as major
            if mode_b_preds[i] != 2:
                continue

            veto = False
            if rule_name == "V1":
                veto = (vlm_idx != 2)
            elif rule_name == "V2":
                veto = (vlm_idx == 0)
            elif rule_name == "V3":
                veto = (vlm_idx == 0 and vlm_conf == "high")

            if veto:
                new_pred = int(cnn_preds[i])  # revert to CNN argmax
                preds_override[i] = new_pred
                n_vetoed += 1
                if gt == 2:
                    # This is a TP that we're vetoing — bad
                    n_tp_preserved -= 1  # will be adjusted below
                else:
                    n_fp_removed += 1

        # Count TP preserved (n_tp minus those vetoed)
        n_tp_vetoed = sum(
            1 for bid, (vlm_idx, vlm_conf) in vlm_data.items()
            if bid in bid_to_idx and mode_b_preds[bid_to_idx[bid]] == 2
            and labels[bid_to_idx[bid]] == 2
            and (
                (rule_name == "V1" and vlm_idx != 2) or
                (rule_name == "V2" and vlm_idx == 0) or
                (rule_name == "V3" and vlm_idx == 0 and vlm_conf == "high")
            )
        )
        n_tp_preserved = n_tp - n_tp_vetoed

        f1s, mf1, _, _ = _compute_metrics(preds_override, labels)
        d_macro    = mf1 - mf1_base
        d_f1_major = f1s[2] - f1s_base[2]

        print(f"{rule_name:<4}  {n_vetoed:>9}  {n_tp_preserved:>13}/{n_tp}  "
              f"{n_fp_removed:>11}/{n_fp}  "
              f"{mf1:>9.4f}  {d_macro:>+8.4f}  {d_f1_major:>+11.3f}")
        print(f"     {desc}")

        # If any TP was vetoed, show the VLM reasoning
        for bid, (vlm_idx, vlm_conf) in vlm_data.items():
            if bid not in bid_to_idx:
                continue
            i  = bid_to_idx[bid]
            gt = int(labels[i])
            if gt == 2 and mode_b_preds[i] == 2:
                veto = False
                if rule_name == "V1" and vlm_idx != 2:
                    veto = True
                elif rule_name == "V2" and vlm_idx == 0:
                    veto = True
                elif rule_name == "V3" and vlm_idx == 0 and vlm_conf == "high":
                    veto = True
                if veto:
                    row = matched_vlm[bid]
                    evidence = row.get("key_evidence", row.get("reasoning", ""))[:200]
                    print(f"     *** TP VETOED: {bid}")
                    print(f"         VLM pred={IDX2LABEL[vlm_idx]}  conf={vlm_conf}")
                    print(f"         evidence: {evidence}")

    # ------------------------------------------------------------------
    # Detailed audit: what did VLM say about each Mode B major building?
    # ------------------------------------------------------------------
    print(f"\n[Detailed VLM audit of Mode B major predictions]")
    print(f"{'building_id':<55} {'gt':>12} {'vlm_pred':>12} {'conf':>6} {'result':>8}")
    for i in mode_b_major_idxs:
        bid    = cnn_rows[matched_keys[i]]["building_id"]
        gt_lbl = IDX2LABEL[int(labels[i])]
        is_tp  = (labels[i] == 2)
        if bid in vlm_data:
            vlm_idx, vlm_conf = vlm_data[bid]
            vlm_lbl = IDX2LABEL[vlm_idx]
            result  = "TP" if is_tp else "FP"
        else:
            vlm_lbl = "(no VLM)"
            vlm_conf = ""
            result  = "TP" if is_tp else "FP"
        print(f"{bid:<55} {gt_lbl:>12} {vlm_lbl:>12} {vlm_conf:>6} {result:>8}")

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------
    print(f"\n[Verdict — Strategy B FP Audit]")
    # Best rule by f1_major
    best_rule = max(rules, key=lambda r: 0)  # placeholder; compute below
    best_mf1  = mf1_base  # start from baseline
    best_desc = ""

    for rule_name, desc in rules:
        preds_v = mode_b_preds.copy()
        for bid, (vlm_idx, vlm_conf) in vlm_data.items():
            if bid not in bid_to_idx:
                continue
            i = bid_to_idx[bid]
            if mode_b_preds[i] != 2:
                continue
            veto = (
                (rule_name == "V1" and vlm_idx != 2) or
                (rule_name == "V2" and vlm_idx == 0) or
                (rule_name == "V3" and vlm_idx == 0 and vlm_conf == "high")
            )
            if veto:
                preds_v[i] = int(cnn_preds[i])
        f1s_v, mf1_v, _, _ = _compute_metrics(preds_v, labels)
        if mf1_v > best_mf1:
            best_mf1  = mf1_v
            best_desc = rule_name

    # Count FPs removed in best rule
    best_fp_removed = 0
    if best_desc:
        for bid, (vlm_idx, vlm_conf) in vlm_data.items():
            if bid not in bid_to_idx:
                continue
            i  = bid_to_idx[bid]
            gt = int(labels[i])
            if mode_b_preds[i] != 2:
                continue
            veto = (
                (best_desc == "V1" and vlm_idx != 2) or
                (best_desc == "V2" and vlm_idx == 0) or
                (best_desc == "V3" and vlm_idx == 0 and vlm_conf == "high")
            )
            if veto and gt != 2:
                best_fp_removed += 1

    if best_fp_removed >= 5 and best_mf1 > mf1_base:
        print(f"  SUCCESS: Rule {best_desc} removes {best_fp_removed} FPs and improves macro_F1.")
        print(f"  f1_major target: >= 0.250 — check table above.")
    elif best_fp_removed >= 3 and best_mf1 >= mf1_base:
        print(f"  PARTIAL: Rule {best_desc} removes {best_fp_removed} FPs but marginal macro gain.")
    else:
        print(f"  FAILURE: No rule removes enough FPs while preserving TPs.")
        print(f"  VLM cannot reliably distinguish Mode B TP major from FP major.")
        print(f"  Satellite resolution ceiling confirmed for Strategy B.")


if __name__ == "__main__":
    main()
