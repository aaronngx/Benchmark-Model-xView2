#!/usr/bin/env python3
"""
Hard-boundary evaluation for V1 boundary judge experiment.

Compares baseline CNN predictions against fused boundary-VLM predictions.

PRIMARY METRICS (full val set):
  - Overall 4-class macro_F1, per-class F1
  - Full confusion matrix

HARD-BOUNDARY PAIRWISE SLICES:
  Boundary A - no-damage vs minor-damage (GT in {no-damage, minor-damage}):
    pairwise accuracy, precision, recall, F1 for each class
  Boundary B - major-damage vs destroyed (GT in {major-damage, destroyed}):
    pairwise accuracy, precision, recall, F1 for each class

INTERVENTION METRICS (for buildings in the VLM shortlist):
  - Total shortlisted
  - VLM abstained count
  - Rule activation breakdown
  - Predictions changed (CNN -> fused)
  - Corrections: CNN wrong -> fused correct
  - Harms:       CNN correct -> fused wrong
  - Net fixes

VLM FIELD ANALYSIS:
  - Distribution of damage_visible_on_building, structure_still_coherent, severity_if_damaged
  - Abstain rate
  - Confidence band breakdown

Usage:
  python scripts/eval_boundary_vlm.py \\
    --cnn_probs   reports/fusion/cnn_probs.csv \\
    --fused_preds reports/vlm/boundary_fused.csv \\
    --vlm_preds   reports/vlm/predictions_boundary.csv

  # Skip VLM field analysis (e.g. Ablation 3 only has fused preds)
  python scripts/eval_boundary_vlm.py \\
    --cnn_probs   reports/fusion/cnn_probs.csv \\
    --fused_preds reports/vlm/boundary_fused.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_utils import compute_metrics


LABEL2IDX = {
    "no-damage":    0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed":    3,
}
IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_cnn_probs(csv_path: str) -> dict[str, dict]:
    store: dict[str, dict] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            store[row["building_id"]] = row
    return store


def _load_fused_preds(csv_path: str) -> dict[str, dict]:
    store: dict[str, dict] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bid = row.get("building_id", "")
            if bid:
                store[bid] = row
    return store


def _load_vlm_preds(csv_path: str) -> dict[str, dict]:
    """Load boundary_v1 VLM predictions, skipping filter_applied rows."""
    store: dict[str, dict] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("filter_applied", ""):
                continue
            tid = row.get("tile_id", "")
            uid = row.get("uid", "")
            bid = row.get("building_id", "") or (f"{tid}:{uid}" if tid and uid else "")
            if bid:
                store[bid] = row
    return store


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def _print_4class_metrics(label: str, preds: np.ndarray, gts: np.ndarray) -> dict:
    f1s, mf1, precs, recs, cm = compute_metrics(preds, gts, confusion_matrix=True)
    print(f"\n[{label}]  macro_F1={mf1:.4f}")
    cls = ["no-dmg", "minor", "major", "dest"]
    for i, c in enumerate(cls):
        print(f"  {c:<8}: P={precs[i]:.3f}  R={recs[i]:.3f}  F1={f1s[i]:.3f}")
    print(f"\n  Confusion matrix (rows=GT, cols=pred):")
    header = "  " + " ".join(f"{c:>7}" for c in cls)
    print(header)
    for i, c in enumerate(cls):
        row_str = "  ".join(f"{cm[i][j]:>7}" for j in range(4))
        print(f"  {c:<8}: {row_str}")
    return {"macro_f1": mf1, "f1s": f1s, "precs": precs, "recs": recs}


def _pairwise_metrics(
    label: str,
    preds: np.ndarray,
    gts: np.ndarray,
    class_a: int,
    class_b: int,
) -> dict:
    """Evaluate only buildings with GT in {class_a, class_b}.
    Predictions outside {class_a, class_b} are treated as the nearer class.
    """
    mask = (gts == class_a) | (gts == class_b)
    if mask.sum() == 0:
        print(f"\n[{label}]  No buildings in GT classes {class_a}/{class_b}. Skipping.")
        return {}

    sub_gts   = gts[mask]
    sub_preds = preds[mask].copy()

    # Map OOB predictions to the nearest boundary class by index distance
    for i in range(len(sub_preds)):
        if sub_preds[i] not in (class_a, class_b):
            # Choose whichever boundary class is closer by index
            if abs(sub_preds[i] - class_a) <= abs(sub_preds[i] - class_b):
                sub_preds[i] = class_a
            else:
                sub_preds[i] = class_b

    n = len(sub_gts)
    acc = (sub_preds == sub_gts).mean()

    # Per-class P/R/F1 for just these two classes
    tp_a = int(((sub_preds == class_a) & (sub_gts == class_a)).sum())
    fp_a = int(((sub_preds == class_a) & (sub_gts != class_a)).sum())
    fn_a = int(((sub_preds != class_a) & (sub_gts == class_a)).sum())
    prec_a = tp_a / (tp_a + fp_a) if tp_a + fp_a > 0 else 0.0
    rec_a  = tp_a / (tp_a + fn_a) if tp_a + fn_a > 0 else 0.0
    f1_a   = 2 * prec_a * rec_a / (prec_a + rec_a) if prec_a + rec_a > 0 else 0.0

    tp_b = int(((sub_preds == class_b) & (sub_gts == class_b)).sum())
    fp_b = int(((sub_preds == class_b) & (sub_gts != class_b)).sum())
    fn_b = int(((sub_preds != class_b) & (sub_gts == class_b)).sum())
    prec_b = tp_b / (tp_b + fp_b) if tp_b + fp_b > 0 else 0.0
    rec_b  = tp_b / (tp_b + fn_b) if tp_b + fn_b > 0 else 0.0
    f1_b   = 2 * prec_b * rec_b / (prec_b + rec_b) if prec_b + rec_b > 0 else 0.0

    name_a = IDX2LABEL[class_a]
    name_b = IDX2LABEL[class_b]

    print(f"\n[{label}]  n={n}  accuracy={acc:.3f}")
    print(f"  {name_a:<16}: P={prec_a:.3f}  R={rec_a:.3f}  F1={f1_a:.3f}  "
          f"(TP={tp_a} FP={fp_a} FN={fn_a})")
    print(f"  {name_b:<16}: P={prec_b:.3f}  R={rec_b:.3f}  F1={f1_b:.3f}  "
          f"(TP={tp_b} FP={fp_b} FN={fn_b})")

    return {
        "n": n, "accuracy": acc,
        f"f1_{name_a.replace('-','_')}": f1_a,
        f"f1_{name_b.replace('-','_')}": f1_b,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Hard-boundary evaluation for V1 boundary judge experiment"
    )
    p.add_argument("--cnn_probs",   default="reports/fusion/cnn_probs.csv",
                   help="CNN probs CSV from export_cnn_probs.py")
    p.add_argument("--fused_preds", required=True,
                   help="Fused predictions CSV from fuse_boundary_vlm.py")
    p.add_argument("--vlm_preds",   default=None,
                   help="(Optional) boundary_v1 VLM predictions CSV from run_vlm.py "
                        "for VLM field analysis")
    p.add_argument("--candidates",  default=None,
                   help="(Optional) boundary candidates CSV from select_boundary_candidates.py "
                        "for shortlist composition stats (Ablation 1)")
    args = p.parse_args()

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print(f"Loading CNN probs:   {args.cnn_probs}")
    cnn_data = _load_cnn_probs(args.cnn_probs)
    print(f"  {len(cnn_data)} buildings")

    print(f"Loading fused preds: {args.fused_preds}")
    fused_data = _load_fused_preds(args.fused_preds)
    print(f"  {len(fused_data)} buildings")

    all_ids = sorted(cnn_data.keys())
    n = len(all_ids)

    gts       = np.array([int(cnn_data[bid]["gt_label_idx"])  for bid in all_ids])
    cnn_preds = np.array([int(cnn_data[bid]["pred_argmax"])    for bid in all_ids])

    # Fused preds - fall back to CNN for buildings not in fused file
    fused_preds = np.array([
        int(fused_data[bid]["fused_pred"]) if bid in fused_data
        else int(cnn_data[bid]["pred_argmax"])
        for bid in all_ids
    ])

    # ------------------------------------------------------------------
    # Ablation 1: Candidate shortlist analysis (if provided)
    # ------------------------------------------------------------------
    if args.candidates and Path(args.candidates).exists():
        print(f"\n{'='*60}")
        print("ABLATION 1 - Candidate shortlist analysis")
        cand_rows = []
        with open(args.candidates, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cand_rows.append(row)
        print(f"Shortlist size: {len(cand_rows)}")
        gt_dist  = Counter(r["gt_label"] for r in cand_rows)
        pair_dist = Counter(r.get("boundary_pair", "?") for r in cand_rows)
        rule_dist = Counter()
        for r in cand_rows:
            for rule in r.get("candidate_rules", "").split(";"):
                if rule:
                    rule_dist[rule] += 1
        print(f"GT distribution: {dict(gt_dist)}")
        n_rare = gt_dist.get("minor-damage", 0) + gt_dist.get("major-damage", 0)
        print(f"True rare-class (minor+major): {n_rare} / {len(cand_rows)}")
        print(f"Boundary pair:   {dict(pair_dist)}")
        print(f"Rule activations: {dict(rule_dist)}")
        margins = [float(r["margin_top1_top2"]) for r in cand_rows
                   if r.get("margin_top1_top2", "")]
        if margins:
            print(f"Margin range:    [{min(margins):.4f}, {max(margins):.4f}]  "
                  f"mean={sum(margins)/len(margins):.4f}")

    # ------------------------------------------------------------------
    # VLM field analysis (Ablation 2, if vlm_preds provided)
    # ------------------------------------------------------------------
    vlm_data: dict[str, dict] = {}
    if args.vlm_preds and Path(args.vlm_preds).exists():
        print(f"\n{'='*60}")
        print("ABLATION 2 - VLM boundary judge field analysis")
        vlm_data = _load_vlm_preds(args.vlm_preds)
        print(f"VLM-reviewed buildings: {len(vlm_data)}")

        dvb_counts  = Counter(v.get("damage_visible_on_building", "unclear") for v in vlm_data.values())
        ssc_counts  = Counter(v.get("structure_still_coherent",   "unclear") for v in vlm_data.values())
        sev_counts  = Counter(v.get("severity_if_damaged",        "unclear") for v in vlm_data.values())
        conf_counts = Counter(v.get("confidence_band", "low")                for v in vlm_data.values())

        def _to_bool(val) -> bool:
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in ("true", "1", "yes")

        n_abstain = sum(1 for v in vlm_data.values() if _to_bool(v.get("abstain", False)))

        print(f"abstain:                     {n_abstain}/{len(vlm_data)}")
        print(f"damage_visible_on_building:  {dict(dvb_counts)}")
        print(f"structure_still_coherent:    {dict(ssc_counts)}")
        print(f"severity_if_damaged:         {dict(sev_counts)}")
        print(f"confidence_band:             {dict(conf_counts)}")

        # VLM standalone accuracy on shortlisted subset
        vlm_ids_in_val = [bid for bid in vlm_data if bid in cnn_data]
        if vlm_ids_in_val:
            sub_idxs  = [all_ids.index(bid) for bid in vlm_ids_in_val if bid in all_ids]
            # Infer VLM implied label from boundary fields for evaluation
            # (boundary_v1 doesn't produce a direct damage_level; skip label accuracy here)
            print(f"\nVLM shortlisted buildings in val set: {len(vlm_ids_in_val)}")
            sub_gts  = gts[[all_ids.index(bid) for bid in vlm_ids_in_val if bid in all_ids]]
            sub_cnn  = cnn_preds[[all_ids.index(bid) for bid in vlm_ids_in_val if bid in all_ids]]
            sub_fus  = fused_preds[[all_ids.index(bid) for bid in vlm_ids_in_val if bid in all_ids]]
            if len(sub_gts) > 0:
                f1s_c, mf1_c, _, _ = compute_metrics(sub_cnn, sub_gts)
                f1s_f, mf1_f, _, _ = compute_metrics(sub_fus, sub_gts)
                print(f"  CNN on shortlist:   macro_F1={mf1_c:.4f}  "
                      f"f1_minor={f1s_c[1]:.3f}  f1_major={f1s_c[2]:.3f}")
                print(f"  Fused on shortlist: macro_F1={mf1_f:.4f}  "
                      f"f1_minor={f1s_f[1]:.3f}  f1_major={f1s_f[2]:.3f}")
                gt_sub_dist = Counter(IDX2LABEL[int(g)] for g in sub_gts)
                print(f"  Shortlist GT: {dict(gt_sub_dist)}")

    # ------------------------------------------------------------------
    # Primary evaluation: full val set
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"PRIMARY EVALUATION - full val set  ({n} buildings)")
    print(f"GT distribution: { {IDX2LABEL[i]: int((gts==i).sum()) for i in range(4)} }")

    m_cnn   = _print_4class_metrics("CNN Baseline", cnn_preds, gts)
    m_fused = _print_4class_metrics("Fused (boundary V1)", fused_preds, gts)

    d_macro = m_fused["macro_f1"] - m_cnn["macro_f1"]
    d_minor = m_fused["f1s"][1]   - m_cnn["f1s"][1]
    d_major = m_fused["f1s"][2]   - m_cnn["f1s"][2]
    d_nodmg = m_fused["f1s"][0]   - m_cnn["f1s"][0]
    d_dest  = m_fused["f1s"][3]   - m_cnn["f1s"][3]

    print(f"\nDelta (fused - CNN):")
    print(f"  d_macro_F1 = {d_macro:+.4f}")
    print(f"  d_f1_nodmg = {d_nodmg:+.4f}")
    print(f"  d_f1_minor = {d_minor:+.4f}")
    print(f"  d_f1_major = {d_major:+.4f}")
    print(f"  d_f1_dest  = {d_dest:+.4f}")

    # ------------------------------------------------------------------
    # Hard-boundary pairwise slices
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("HARD-BOUNDARY PAIRWISE SLICES")

    print("\n--- Boundary A: no-damage vs minor-damage ---")
    _pairwise_metrics("CNN",   cnn_preds,   gts, 0, 1)
    _pairwise_metrics("Fused", fused_preds, gts, 0, 1)

    print("\n--- Boundary B: major-damage vs destroyed ---")
    _pairwise_metrics("CNN",   cnn_preds,   gts, 2, 3)
    _pairwise_metrics("Fused", fused_preds, gts, 2, 3)

    # ------------------------------------------------------------------
    # Intervention metrics (from fused preds CSV)
    # ------------------------------------------------------------------
    if fused_data:
        print(f"\n{'='*60}")
        print("INTERVENTION METRICS")

        n_touched = sum(1 for r in fused_data.values() if int(r.get("vlm_touched", 0)))
        n_changed = sum(1 for r in fused_data.values() if int(r.get("changed", 0)))

        # Per-rule breakdown
        rule_counts = Counter(r.get("rule_fired", "") for r in fused_data.values()
                              if int(r.get("vlm_touched", 0)))
        print(f"VLM-touched buildings: {n_touched}")
        print(f"Predictions changed:   {n_changed}")
        print(f"Rule activations:      {dict(rule_counts)}")

        # Corrections vs harms (only among changed predictions)
        cnn_lookup  = {bid: int(cnn_data[bid]["pred_argmax"]) for bid in all_ids}
        gt_lookup   = {bid: int(cnn_data[bid]["gt_label_idx"]) for bid in all_ids}
        n_corrections = 0
        n_harms       = 0
        for bid, row in fused_data.items():
            if not int(row.get("changed", 0)):
                continue
            cnn_p   = int(row["cnn_pred"])
            fused_p = int(row["fused_pred"])
            gt      = gt_lookup.get(bid, -1)
            was_correct = (cnn_p == gt)
            now_correct = (fused_p == gt)
            if not was_correct and now_correct:
                n_corrections += 1
            elif was_correct and not now_correct:
                n_harms += 1

        net_fix = n_corrections - n_harms
        print(f"Corrections (wrong->right): {n_corrections}")
        print(f"Harms       (right->wrong): {n_harms}")
        print(f"Net fix:                   {net_fix:+d}")
        if n_changed > 0:
            print(f"Cost per correction:       {n_changed/max(n_corrections,1):.1f} changes/correction")

    # ------------------------------------------------------------------
    # Summary verdict
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("VERDICT")

    # Success criteria from VLM_BOUNDARY_PLAN.md
    improves_macro    = d_macro > 0.001
    improves_minor    = d_minor > 0.005
    improves_major    = d_major > 0.005
    harms_stable      = (d_nodmg < -0.005) or (d_dest < -0.005)

    if improves_macro and not harms_stable:
        print("  PROMISING: improves overall macro_F1 without harming stable classes.")
    elif (improves_minor or improves_major) and not harms_stable:
        print("  PARTIAL: improves rare-class F1 without harming stable classes.")
    elif harms_stable:
        print("  NEGATIVE: harms stable classes (no-damage or destroyed F1 dropped).")
    else:
        print("  NEUTRAL: no clear improvement. Consider tuning alpha/beta or candidate set.")

    print(f"\n  d_macro={d_macro:+.4f}  d_minor={d_minor:+.4f}  "
          f"d_major={d_major:+.4f}  d_nodmg={d_nodmg:+.4f}  d_dest={d_dest:+.4f}")
    print(f"\n  Per plan success criteria:")
    print(f"    improves macro_F1:             {'YES' if improves_macro else 'NO'}")
    print(f"    improves minor or major F1:    {'YES' if (improves_minor or improves_major) else 'NO'}")
    print(f"    harms no-damage or destroyed:  {'YES (FAIL)' if harms_stable else 'NO (OK)'}")


if __name__ == "__main__":
    main()
