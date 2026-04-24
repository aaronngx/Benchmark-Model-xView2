#!/usr/bin/env python3
"""
Conservative logit-nudge fusion: CNN softmax probs + V1 boundary judge VLM outputs.

Fusion logic from VLM_BOUNDARY_PLAN.md (Rules 0-5):

  Rule 0: abstain=True or any required field unclear → skip building entirely.

  Rule 1: damage_visible_on_building=no
    → logit[no-damage]    += alpha
    → logit[minor-damage] -= beta

  Rule 2: damage_visible_on_building=yes, structure_still_coherent=no
    → logit[destroyed]    += alpha
    → logit[major-damage] -= beta

  Rule 3: damage_visible_on_building=yes, structure_still_coherent=yes, severity=major
    → logit[major-damage] += alpha
    → logit[destroyed]    -= beta

  Rule 4: damage_visible_on_building=yes, structure_still_coherent=yes, severity=minor
    → logit[minor-damage] += alpha
    → logit[no-damage]    -= beta

  Rule 5 - Confidence gating:
    confidence_band=high or medium → full alpha/beta
    confidence_band=low            → alpha*conf_scale, beta*conf_scale (default 0.5)

  Evidence consistency guard (optional, --require_evidence_consistent):
    Rule 1: do not fire if ev_change_localized_to_building=True AND ev_roof_damage_visible=True
    Rule 2: do not fire if ev_building_outline_discernible=True
    Rule 3/4: do not fire if ev_surroundings_only_change=True

Only shortlisted buildings (those present in --vlm_preds) are touched.
All other buildings keep their CNN argmax.

Input:
  --cnn_probs   CSV from export_cnn_probs.py
                columns: building_id, p_nodmg, p_minor, p_major, p_dest, pred_argmax, gt_label_idx
  --vlm_preds   CSV from run_vlm.py --prompt_mode boundary_v1
                columns: tile_id, uid, damage_visible_on_building, structure_still_coherent,
                         severity_if_damaged, abstain, confidence_band, ev_*

Output:
  --out_csv   Fused predictions CSV, one row per val building.
              Columns: building_id, gt_label_idx, cnn_pred, fused_pred,
                       vlm_touched, rule_fired, alpha_used, beta_used, changed

Usage:
  # Single run
  python scripts/fuse_boundary_vlm.py \\
    --cnn_probs  reports/fusion/cnn_probs.csv \\
    --vlm_preds  reports/vlm/predictions_boundary.csv \\
    --out_csv    reports/vlm/boundary_fused.csv

  # Sweep alpha/beta grid
  python scripts/fuse_boundary_vlm.py \\
    --cnn_probs  reports/fusion/cnn_probs.csv \\
    --vlm_preds  reports/vlm/predictions_boundary.csv \\
    --out_csv    reports/vlm/boundary_fused.csv \\
    --sweep

  # With evidence consistency guard
  python scripts/fuse_boundary_vlm.py \\
    --cnn_probs  reports/fusion/cnn_probs.csv \\
    --vlm_preds  reports/vlm/predictions_boundary.csv \\
    --out_csv    reports/vlm/boundary_fused.csv \\
    --require_evidence_consistent
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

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
    """Return {building_id: row_dict} from CNN probs CSV."""
    store: dict[str, dict] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            store[row["building_id"]] = row
    return store


def _load_vlm_preds(csv_path: str) -> dict[str, dict]:
    """Return {building_id: row_dict} from boundary_v1 VLM predictions CSV.
    Skips rows where filter_applied is set (no VLM call was made).
    """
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
# Core fusion logic
# ---------------------------------------------------------------------------

def _to_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    return bool(val)


def apply_fusion(
    cnn_probs: list[float],
    vlm: dict,
    alpha: float,
    beta: float,
    conf_scale: float = 0.5,
    require_evidence_consistent: bool = False,
) -> tuple[int, str, float, float]:
    """
    Apply boundary V1 fusion rules to one building.

    Args:
        cnn_probs: [p_nodmg, p_minor, p_major, p_dest]
        vlm: parsed VLM row dict
        alpha: logit boost magnitude
        beta:  logit suppression magnitude
        conf_scale: multiplier for low-confidence predictions (Rule 5)
        require_evidence_consistent: apply evidence guard (Rule 5 extension)

    Returns:
        (fused_argmax, rule_fired_str, alpha_used, beta_used)
    """
    # Convert probs to logits (log-odds, safe)
    eps = 1e-7
    logits = [math.log(max(p, eps) / max(1.0 - p, eps)) for p in cnn_probs]

    dvb    = vlm.get("damage_visible_on_building", "unclear")
    ssc    = vlm.get("structure_still_coherent",   "unclear")
    sev    = vlm.get("severity_if_damaged",         "unclear")
    abstain = _to_bool(vlm.get("abstain", True))
    conf   = vlm.get("confidence_band", "low")

    # Evidence booleans
    ev_roof    = _to_bool(vlm.get("ev_roof_damage_visible",          False))
    ev_outline = _to_bool(vlm.get("ev_building_outline_discernible", True))
    ev_local   = _to_bool(vlm.get("ev_change_localized_to_building", False))
    ev_surr    = _to_bool(vlm.get("ev_surroundings_only_change",     False))

    # Rule 0: abstain or unclear → do nothing
    if abstain or dvb == "unclear":
        return int(cnn_probs.index(max(cnn_probs))), "R0_abstain", 0.0, 0.0

    # Rule 5: confidence gating
    scale = 1.0 if conf in ("medium", "high") else conf_scale
    a = alpha * scale
    b = beta  * scale

    rule = "none"

    if dvb == "no":
        # Rule 1: no visible building damage → support no-damage
        if require_evidence_consistent:
            # Skip if evidence strongly suggests damage was localized to building
            if ev_local and ev_roof:
                return int(cnn_probs.index(max(cnn_probs))), "R1_blocked_evidence", 0.0, 0.0
        logits[0] += a   # no-damage
        logits[1] -= b   # minor-damage
        rule = "R1_no_damage"

    elif dvb == "yes" and ssc == "no":
        # Rule 2: damaged and structure incoherent → support destroyed
        if require_evidence_consistent:
            if ev_outline:   # building outline still discernible → not fully destroyed
                return int(cnn_probs.index(max(cnn_probs))), "R2_blocked_evidence", 0.0, 0.0
        logits[3] += a   # destroyed
        logits[2] -= b   # major-damage
        rule = "R2_destroyed"

    elif dvb == "yes" and ssc == "yes":
        if sev == "unclear":
            return int(cnn_probs.index(max(cnn_probs))), "R0_sev_unclear", 0.0, 0.0

        if sev == "major":
            # Rule 3: damaged, coherent, major → support major-damage
            if require_evidence_consistent:
                if ev_surr:   # change in surroundings only → not building damage
                    return int(cnn_probs.index(max(cnn_probs))), "R3_blocked_evidence", 0.0, 0.0
            logits[2] += a   # major-damage
            logits[3] -= b   # destroyed
            rule = "R3_major"

        elif sev == "minor":
            # Rule 4: damaged, coherent, minor → support minor-damage
            if require_evidence_consistent:
                if ev_surr:
                    return int(cnn_probs.index(max(cnn_probs))), "R4_blocked_evidence", 0.0, 0.0
            logits[1] += a   # minor-damage
            logits[0] -= b   # no-damage
            rule = "R4_minor"

    # Softmax argmax from adjusted logits
    max_l = max(logits)
    exp_l = [math.exp(l - max_l) for l in logits]
    sum_e = sum(exp_l)
    adj_probs = [e / sum_e for e in exp_l]
    fused_argmax = adj_probs.index(max(adj_probs))
    return fused_argmax, rule, a, b


# ---------------------------------------------------------------------------
# Single-run evaluation
# ---------------------------------------------------------------------------

def run_fusion(
    cnn_data: dict[str, dict],
    vlm_data: dict[str, dict],
    alpha: float,
    beta: float,
    conf_scale: float = 0.5,
    require_evidence_consistent: bool = False,
    out_csv: str | None = None,
    verbose: bool = True,
) -> dict:
    """Run fusion for one (alpha, beta) pair. Returns metric dict."""
    all_ids  = sorted(cnn_data.keys())
    gts      = []
    cnn_preds = []
    fused_preds = []
    records  = []
    rule_counts: dict[str, int] = {}

    for bid in all_ids:
        row = cnn_data[bid]
        gt_idx   = int(row["gt_label_idx"])
        cnn_pred = int(row["pred_argmax"])
        probs    = [
            float(row["p_nodmg"]),
            float(row["p_minor"]),
            float(row["p_major"]),
            float(row["p_dest"]),
        ]

        vlm = vlm_data.get(bid)
        if vlm is not None:
            fused, rule, a_used, b_used = apply_fusion(
                probs, vlm, alpha, beta, conf_scale, require_evidence_consistent
            )
        else:
            fused, rule, a_used, b_used = cnn_pred, "not_shortlisted", 0.0, 0.0

        rule_counts[rule] = rule_counts.get(rule, 0) + 1
        changed = (fused != cnn_pred)

        gts.append(gt_idx)
        cnn_preds.append(cnn_pred)
        fused_preds.append(fused)

        records.append({
            "building_id":  bid,
            "gt_label":     row.get("gt_label", IDX2LABEL.get(gt_idx, "")),
            "gt_label_idx": gt_idx,
            "cnn_pred":     cnn_pred,
            "fused_pred":   fused,
            "vlm_touched":  int(vlm is not None),
            "rule_fired":   rule,
            "alpha_used":   round(a_used, 4),
            "beta_used":    round(b_used, 4),
            "changed":      int(changed),
        })

    import numpy as np
    gts_arr   = np.array(gts)
    cnn_arr   = np.array(cnn_preds)
    fused_arr = np.array(fused_preds)

    f1s_cnn,   mf1_cnn,   precs_cnn,   recs_cnn   = compute_metrics(cnn_arr,   gts_arr)
    f1s_fused, mf1_fused, precs_fused, recs_fused = compute_metrics(fused_arr, gts_arr)

    n_touched = sum(1 for r in records if r["vlm_touched"])
    n_changed = sum(1 for r in records if r["changed"])
    n_correct_before = sum(1 for r in records if r["changed"] and r["cnn_pred"] == r["gt_label_idx"])
    n_correct_after  = sum(1 for r in records if r["changed"] and r["fused_pred"] == r["gt_label_idx"])
    net_fix = n_correct_after - n_correct_before

    metrics = {
        "alpha": alpha, "beta": beta,
        "macro_f1_cnn":   mf1_cnn,
        "macro_f1_fused": mf1_fused,
        "d_macro_f1":     mf1_fused - mf1_cnn,
        "f1_minor_cnn":   f1s_cnn[1],   "f1_minor_fused": f1s_fused[1],
        "f1_major_cnn":   f1s_cnn[2],   "f1_major_fused": f1s_fused[2],
        "f1_nodmg_cnn":   f1s_cnn[0],   "f1_nodmg_fused": f1s_fused[0],
        "f1_dest_cnn":    f1s_cnn[3],   "f1_dest_fused":  f1s_fused[3],
        "n_vlm_touched":  n_touched,
        "n_changed":      n_changed,
        "net_corrections": net_fix,
    }

    if verbose:
        print(f"\nalpha={alpha:.3f}  beta={beta:.3f}")
        print(f"  macro_F1:  CNN={mf1_cnn:.4f}  fused={mf1_fused:.4f}  "
              f"d={mf1_fused - mf1_cnn:+.4f}")
        cls = ["no-dmg", "minor", "major", "dest"]
        for i, c in enumerate(cls):
            print(f"  {c:<8}: CNN F1={f1s_cnn[i]:.3f}  fused={f1s_fused[i]:.3f}  "
                  f"d={f1s_fused[i]-f1s_cnn[i]:+.3f}")
        print(f"  VLM touched: {n_touched}  changed: {n_changed}  net_fix: {net_fix:+d}")
        top_rules = sorted(rule_counts.items(), key=lambda x: -x[1])
        print(f"  Rules: {top_rules}")

    if out_csv:
        out = Path(out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = ["building_id", "gt_label", "gt_label_idx", "cnn_pred", "fused_pred",
                "vlm_touched", "rule_fired", "alpha_used", "beta_used", "changed"]
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(records)

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Fuse CNN probs with V1 boundary judge VLM outputs (logit nudges)"
    )
    p.add_argument("--cnn_probs", default="reports/fusion/cnn_probs.csv",
                   help="CNN probs CSV from export_cnn_probs.py")
    p.add_argument("--vlm_preds", required=True,
                   help="VLM predictions CSV from run_vlm.py --prompt_mode boundary_v1")
    p.add_argument("--out_csv", default="reports/vlm/boundary_fused.csv",
                   help="Output fused predictions CSV")
    p.add_argument("--alpha", type=float, default=0.15,
                   help="Logit boost magnitude (default 0.15)")
    p.add_argument("--beta",  type=float, default=0.05,
                   help="Logit suppression magnitude (default 0.05)")
    p.add_argument("--conf_scale", type=float, default=0.5,
                   help="Multiplier for low-confidence predictions (Rule 5, default 0.5)")
    p.add_argument("--require_evidence_consistent", action="store_true",
                   help="Apply evidence consistency guard before each rule (Ablation 5)")
    p.add_argument("--sweep", action="store_true",
                   help="Sweep alpha/beta grid and report all results. "
                        "Best config is written to --out_csv.")
    args = p.parse_args()

    print(f"Loading CNN probs: {args.cnn_probs}")
    cnn_data = _load_cnn_probs(args.cnn_probs)
    print(f"  {len(cnn_data)} buildings")

    print(f"Loading VLM preds: {args.vlm_preds}")
    vlm_data = _load_vlm_preds(args.vlm_preds)
    print(f"  {len(vlm_data)} VLM-reviewed buildings (filter_applied rows excluded)")

    # VLM field stats
    n_abstain = sum(1 for v in vlm_data.values()
                    if _to_bool(v.get("abstain", False)))
    dvb_counts: dict[str, int] = {}
    for v in vlm_data.values():
        k = v.get("damage_visible_on_building", "unclear")
        dvb_counts[k] = dvb_counts.get(k, 0) + 1
    print(f"  abstain: {n_abstain}/{len(vlm_data)}")
    print(f"  damage_visible_on_building: {dvb_counts}")

    # Per-GT-class abstain breakdown (shows which classes the VLM skips)
    abstain_by_gt: dict[str, dict[str, int]] = {}
    for bid, v in vlm_data.items():
        gt_row = cnn_data.get(bid)
        if gt_row is None:
            continue
        gt_label = gt_row.get("gt_label", IDX2LABEL.get(int(gt_row["gt_label_idx"]), "?"))
        is_abstain = _to_bool(v.get("abstain", False))
        entry = abstain_by_gt.setdefault(gt_label, {"abstain": 0, "total": 0})
        entry["total"] += 1
        if is_abstain:
            entry["abstain"] += 1
    print("  Abstain rate per GT class:")
    for label in ["no-damage", "minor-damage", "major-damage", "destroyed"]:
        e = abstain_by_gt.get(label, {"abstain": 0, "total": 0})
        pct = 100 * e["abstain"] / e["total"] if e["total"] else 0.0
        print(f"    {label:<16}: {e['abstain']:3d}/{e['total']:3d} ({pct:.0f}%)")

    if not args.sweep:
        run_fusion(
            cnn_data, vlm_data,
            alpha=args.alpha, beta=args.beta,
            conf_scale=args.conf_scale,
            require_evidence_consistent=args.require_evidence_consistent,
            out_csv=args.out_csv,
            verbose=True,
        )
        print(f"\nFused predictions written to {args.out_csv}")
        return

    # ------------------------------------------------------------------
    # Sweep
    # ------------------------------------------------------------------
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    betas  = [0.00, 0.05, 0.10]
    sweep_results = []
    print(f"\nSweeping {len(alphas)} alphas × {len(betas)} betas = "
          f"{len(alphas)*len(betas)} configs ...")

    for alpha in alphas:
        for beta in betas:
            m = run_fusion(
                cnn_data, vlm_data,
                alpha=alpha, beta=beta,
                conf_scale=args.conf_scale,
                require_evidence_consistent=args.require_evidence_consistent,
                out_csv=None,
                verbose=False,
            )
            sweep_results.append(m)

    sweep_results.sort(key=lambda x: x["macro_f1_fused"], reverse=True)
    best = sweep_results[0]

    print(f"\n{'='*60}")
    print(f"Sweep results (top 10 by fused macro_F1):")
    print(f"{'alpha':>6} {'beta':>5} {'mf1_fused':>10} {'d_macro':>8} "
          f"{'d_minor':>8} {'d_major':>8} {'n_changed':>10} {'net_fix':>8}")
    for m in sweep_results[:10]:
        print(f"{m['alpha']:>6.3f} {m['beta']:>5.3f} "
              f"{m['macro_f1_fused']:>10.4f} {m['d_macro_f1']:>+8.4f} "
              f"{m['f1_minor_fused']-m['f1_minor_cnn']:>+8.4f} "
              f"{m['f1_major_fused']-m['f1_major_cnn']:>+8.4f} "
              f"{m['n_changed']:>10} {m['net_corrections']:>+8}")

    print(f"\nBest: alpha={best['alpha']:.3f}  beta={best['beta']:.3f}  "
          f"macro_F1={best['macro_f1_fused']:.4f}  "
          f"d={best['d_macro_f1']:+.4f}")

    # Write sweep CSV
    sweep_csv = Path(args.out_csv).with_suffix("") / "sweep_results.csv"
    sweep_csv.parent.mkdir(parents=True, exist_ok=True)
    sweep_out = Path(str(args.out_csv).replace(".csv", "_sweep.csv"))
    with open(sweep_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_results[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_results)
    print(f"Sweep results written to {sweep_out}")

    # Write best fused predictions
    print(f"\nGenerating fused predictions for best config ...")
    run_fusion(
        cnn_data, vlm_data,
        alpha=best["alpha"], beta=best["beta"],
        conf_scale=args.conf_scale,
        require_evidence_consistent=args.require_evidence_consistent,
        out_csv=args.out_csv,
        verbose=True,
    )
    print(f"Best fused predictions written to {args.out_csv}")


if __name__ == "__main__":
    main()
