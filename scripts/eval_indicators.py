#!/usr/bin/env python3
"""
Strategy D evaluation: indicator decomposition score fused with Mode B logits.

For each building in the VLM indicators CSV, compute a continuous damage score
from the 5 binary indicator answers, then fuse with Mode B logits via a gamma boost.

Scoring:
  roof_over_half_missing == "yes"     → +2.0
  wall_collapse_visible  == "yes"     → +2.0
  footprint_still_standing == "no"    → +1.0   (inverted: "no" means more damage)
  interior_exposed       == "yes"     → +1.5
  severity_assessment    == "major"   → +2.0
  Maximum possible: 8.5  → normalized to [0, 1]

Fusion: logp[major] += gamma * indicator_score(bid)
Sweep gamma in {0.5, 1.0, 2.0, 3.0}

Reads:
  --cnn_probs       reports/fusion/cnn_probs.csv
  --major_scores    models/binary_ensemble/major_cv/val_scores.csv
  --vlm_preds       reports/vlm/predictions_indicators.csv

Usage:
  python scripts/eval_indicators.py \\
    --cnn_probs    reports/fusion/cnn_probs.csv \\
    --major_scores models/binary_ensemble/major_cv/val_scores.csv \\
    --vlm_preds    reports/vlm/predictions_indicators.csv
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

GAMMA_GRID = [0.5, 1.0, 2.0, 3.0]
MAX_SCORE  = 8.5   # normalisation denominator


def _print_metrics(label: str, preds: np.ndarray, gts: np.ndarray):
    f1s, mf1, precs, recs = _compute_metrics(preds, gts)
    print(f"\n[{label}]  macro_F1={mf1:.4f}")
    cls = ["no-dmg", "minor", "major", "dest"]
    for i, c in enumerate(cls):
        print(f"  {c}: P={precs[i]:.3f} R={recs[i]:.3f} F1={f1s[i]:.3f}")
    return f1s, mf1


# ---------------------------------------------------------------------------
# Fusion helpers
# ---------------------------------------------------------------------------

def _apply_mode_b_logits(p: np.ndarray, s_major: np.ndarray, beta: float) -> np.ndarray:
    eps = 1e-8
    logp = np.log(np.clip(p, eps, 1.0))
    logp[:, 2] += beta * np.log(s_major / (1.0 - s_major + eps) + eps)
    return logp


def _softmax_argmax(logp: np.ndarray) -> np.ndarray:
    lp = logp - logp.max(axis=1, keepdims=True)
    p_ = np.exp(lp)
    p_ /= p_.sum(axis=1, keepdims=True)
    return p_.argmax(axis=1)


# ---------------------------------------------------------------------------
# Indicator scoring
# ---------------------------------------------------------------------------

def indicator_score(row: dict) -> float:
    """
    Compute a continuous damage severity score ∈ [0, 1] from indicator answers.
    Higher score → more structural damage → stronger major-damage signal.
    """
    score = 0.0
    if row.get("roof_over_half_missing", "").lower() == "yes":
        score += 2.0
    if row.get("wall_collapse_visible", "").lower() == "yes":
        score += 2.0
    if row.get("footprint_still_standing", "").lower() == "no":
        score += 1.0
    if row.get("interior_exposed", "").lower() == "yes":
        score += 1.5
    if row.get("severity_assessment", "").lower() == "major":
        score += 2.0
    return score / MAX_SCORE


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate indicator decomposition fused with Mode B (Strategy D)")
    parser.add_argument("--cnn_probs",    default="reports/fusion/cnn_probs.csv")
    parser.add_argument("--major_scores", default="models/binary_ensemble/major_cv/val_scores.csv")
    parser.add_argument("--vlm_preds",    default="reports/vlm/predictions_indicators.csv",
                        help="VLM indicator predictions CSV from run_vlm.py --prompt_mode indicators")
    parser.add_argument("--beta",         type=float, default=0.1,
                        help="Mode B beta (major logit boost, default 0.1)")
    parser.add_argument("--gamma_grid",   type=float, nargs="+", default=GAMMA_GRID,
                        help="Gamma values to sweep for indicator score boost")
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
    # Load VLM indicator predictions
    # ------------------------------------------------------------------
    if not Path(args.vlm_preds).exists():
        print(f"ERROR: VLM predictions file not found: {args.vlm_preds}", file=sys.stderr)
        print("Run Strategy D first:", file=sys.stderr)
        print("  python scripts/run_vlm.py --model openai/gpt-4o-mini "
              "--building_ids_path reports/vlm/mode_b_major_ids.txt "
              "--prompt_mode indicators --masked_crops "
              "--out_csv reports/vlm/predictions_indicators.csv --resume", file=sys.stderr)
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
    print(f"VLM indicator predictions: {len(vlm_raw)} total, {len(matched_vlm)} matched to val set")

    # Compute scores and GT breakdown
    ind_scores: dict[str, float] = {}
    for bid, row in matched_vlm.items():
        ind_scores[bid] = indicator_score(row)

    gt_of_subset = Counter(
        IDX2LABEL[int(labels[bid_to_idx[bid]])]
        for bid in matched_vlm
    )
    print(f"GT breakdown of indicator-evaluated subset: {dict(gt_of_subset)}")

    # ------------------------------------------------------------------
    # Indicator answer distribution
    # ------------------------------------------------------------------
    print(f"\n[Indicator answer distribution across {len(matched_vlm)} buildings]")
    for field in ["roof_over_half_missing", "wall_collapse_visible",
                  "footprint_still_standing", "interior_exposed", "severity_assessment"]:
        counts = Counter(row.get(field, "").lower() for row in matched_vlm.values())
        print(f"  {field}: {dict(counts)}")

    # Score distribution: TP majors vs FP majors
    logp_base   = _apply_mode_b_logits(p, s_major, beta=args.beta)
    mode_b_pred = _softmax_argmax(logp_base)
    f1s_base, mf1_base = _print_metrics("Mode B baseline (alpha=0, beta=0.1)", mode_b_pred, labels)

    mode_b_major_idxs = np.where(mode_b_pred == 2)[0]
    n_tp_mode_b = int((labels[mode_b_major_idxs] == 2).sum())
    n_fp_mode_b = len(mode_b_major_idxs) - n_tp_mode_b
    print(f"\nMode B major predictions: {len(mode_b_major_idxs)} total "
          f"({n_tp_mode_b} TP, {n_fp_mode_b} FP)")

    # Compare indicator scores for TP vs FP majors in evaluated subset
    tp_scores  = [ind_scores[bid] for bid in matched_vlm
                  if bid in bid_to_idx and labels[bid_to_idx[bid]] == 2]
    fp_scores  = [ind_scores[bid] for bid in matched_vlm
                  if bid in bid_to_idx and labels[bid_to_idx[bid]] != 2]

    print(f"\n[Indicator score discrimination]")
    if tp_scores:
        print(f"  TP major buildings (n={len(tp_scores)}): "
              f"mean={np.mean(tp_scores):.3f}  max={max(tp_scores):.3f}  min={min(tp_scores):.3f}")
    if fp_scores:
        print(f"  FP major buildings (n={len(fp_scores)}): "
              f"mean={np.mean(fp_scores):.3f}  max={max(fp_scores):.3f}  min={min(fp_scores):.3f}")
    if tp_scores and fp_scores:
        gap = np.mean(tp_scores) - np.mean(fp_scores)
        print(f"  Score gap (TP mean - FP mean): {gap:+.3f}  "
              f"{'(TP > FP: promising)' if gap > 0.05 else '(no discrimination)'}")

    # ------------------------------------------------------------------
    # Gamma sweep
    # ------------------------------------------------------------------
    print(f"\n[Mode D-Ind gamma sweep: logp[major] += gamma * indicator_score]")
    print(f"\n{'gamma':>6}  {'macro_F1':>9}  {'f1_minor':>9}  {'f1_major':>9}  "
          f"{'n_changes':>10}  {'d_macro':>8}  {'d_f1_major':>10}")
    print("-" * 75)

    best = None
    for gamma in args.gamma_grid:
        logp_d = logp_base.copy()
        for bid, score in ind_scores.items():
            if bid not in bid_to_idx:
                continue
            logp_d[bid_to_idx[bid], 2] += gamma * score

        mode_d_pred = _softmax_argmax(logp_d)
        n_changes   = int((mode_d_pred != mode_b_pred).sum())
        f1s, mf1, _, _ = _compute_metrics(mode_d_pred, labels)
        d_macro    = mf1 - mf1_base
        d_f1_major = f1s[2] - f1s_base[2]

        print(f"{gamma:>6.1f}  {mf1:>9.4f}  {f1s[1]:>9.3f}  {f1s[2]:>9.3f}  "
              f"{n_changes:>10}  {d_macro:>+8.4f}  {d_f1_major:>+10.3f}")

        if best is None or mf1 > best["mf1"]:
            best = dict(gamma=gamma, mf1=mf1, f1s=f1s, n_changes=n_changes,
                        d_macro=d_macro, d_f1_major=d_f1_major, preds=mode_d_pred)

    # ------------------------------------------------------------------
    # Detailed per-building report for evaluated subset
    # ------------------------------------------------------------------
    print(f"\n[Detailed indicator scores for evaluated buildings]")
    print(f"{'building_id':<55} {'gt':>12} {'score':>6} "
          f"{'roof':>6} {'wall':>6} {'stand':>6} {'int':>6} {'sev':>7} {'mode_b':>10}")
    for bid in sorted(matched_vlm):
        if bid not in bid_to_idx:
            continue
        i      = bid_to_idx[bid]
        gt_lbl = IDX2LABEL[int(labels[i])]
        mb_lbl = IDX2LABEL[int(mode_b_pred[i])]
        row    = matched_vlm[bid]
        score  = ind_scores[bid]
        roof   = row.get("roof_over_half_missing", "")[:1].upper()
        wall   = row.get("wall_collapse_visible", "")[:1].upper()
        stand  = row.get("footprint_still_standing", "")[:1].upper()
        intr   = row.get("interior_exposed", "")[:1].upper()
        sev    = row.get("severity_assessment", "")[:3]
        print(f"{bid:<55} {gt_lbl:>12} {score:>6.3f} "
              f"{roof:>6} {wall:>6} {stand:>6} {intr:>6} {sev:>7} {mb_lbl:>10}")

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------
    print(f"\n[Verdict — Strategy D Indicator Decomposition]")
    print(f"  Mode B baseline: macro_F1={mf1_base:.4f}  f1_major={f1s_base[2]:.3f}")
    print(f"  Best gamma={best['gamma']}: macro_F1={best['mf1']:.4f}  "
          f"f1_major={best['f1s'][2]:.3f}  d_macro={best['d_macro']:+.4f}")

    score_discriminates = (tp_scores and fp_scores
                           and np.mean(tp_scores) - np.mean(fp_scores) > 0.05)

    if best["mf1"] > mf1_base and best["d_f1_major"] > 0:
        print("  SUCCESS: Indicator fusion improves both macro_F1 and f1_major.")
        if score_discriminates:
            print("  Score discriminates TP from FP majors — indicator signal is valid.")
    elif score_discriminates and best["mf1"] >= mf1_base:
        print("  PARTIAL: Indicators discriminate TP/FP but fusion gain is marginal.")
        print("  Consider tuning gamma or threshold-based override instead of soft boost.")
    else:
        print("  FAILURE: Indicator scores do not discriminate TP from FP majors.")
        print("  Strategy D confirms satellite resolution ceiling: VLM cannot resolve "
              "minor vs major at oracle crop resolution regardless of prompt decomposition.")


if __name__ == "__main__":
    main()
