#!/usr/bin/env python3
"""
Generate boundary-focused VLM candidate shortlist for V1 boundary judge experiment.

Implements candidate selection from VLM_BOUNDARY_PLAN.md:

  Rule group 1 — CNN small-margin confusion on boundary pairs:
    Top-2 predicted classes are {no-damage, minor-damage} OR {major-damage, destroyed}
    AND margin_top1_top2 < --margin_thresh (default 0.15).

  Rule group 3 — Major signal disagreement:
    major_binary_score >= --major_score_thresh
    AND CNN pred_argmax != major-damage (class 2).

  Rule group 4 — Existing confused shortlist:
    Union with building IDs from --confused_ids (e.g. reports/vlm/softmax_confused_ids.txt).

Rule group 2 (CentroidPatchCNN contradiction) is omitted — no centroid model trained.

Each rule group is tracked separately so Ablation 1 (candidate analysis only) can inspect
the composition without running the VLM.

Output:
  --out_csv   CSV with per-building metadata and which rule groups triggered
  --out_ids   Plain text: one building_id per line (for run_vlm.py --building_ids_path)

Usage:
  # Margin-only (no auxiliary signals)
  python scripts/select_boundary_candidates.py \\
    --cnn_probs reports/fusion/cnn_probs.csv \\
    --out_csv   reports/vlm/boundary_candidates.csv \\
    --out_ids   reports/vlm/boundary_candidates_ids.txt

  # Full V1 candidate set
  python scripts/select_boundary_candidates.py \\
    --cnn_probs          reports/fusion/cnn_probs.csv \\
    --major_scores       models/binary_ensemble/major_cv/val_scores.csv \\
    --confused_ids       reports/vlm/softmax_confused_ids.txt \\
    --margin_thresh      0.15 \\
    --major_score_thresh 0.50 \\
    --max_ids            200 \\
    --out_csv            reports/vlm/boundary_candidates.csv \\
    --out_ids            reports/vlm/boundary_candidates_ids.txt
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


LABEL2IDX = {
    "no-damage":    0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed":    3,
}

# Class index pairs that define the two target boundaries
BOUNDARY_A = frozenset({0, 1})   # no-damage vs minor-damage
BOUNDARY_B = frozenset({2, 3})   # major-damage vs destroyed


def _top2_classes(row: dict) -> tuple[int, int]:
    """Return (top1_idx, top2_idx) from CNN prob columns."""
    probs = [
        float(row["p_nodmg"]),
        float(row["p_minor"]),
        float(row["p_major"]),
        float(row["p_dest"]),
    ]
    sorted_idxs = sorted(range(4), key=lambda i: probs[i], reverse=True)
    return sorted_idxs[0], sorted_idxs[1]


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate boundary-focused VLM candidate shortlist (VLM_BOUNDARY_PLAN V1)"
    )
    p.add_argument("--cnn_probs", default="reports/fusion/cnn_probs.csv",
                   help="CNN probs CSV from export_cnn_probs.py "
                        "(columns: building_id, p_nodmg, p_minor, p_major, p_dest, "
                        "pred_argmax, margin_top1_top2, gt_label)")
    p.add_argument("--major_scores", default=None,
                   help="Major binary ensemble val_scores.csv "
                        "(columns: tile_id, uid, calib_score). "
                        "Used for Rule group 3.")
    p.add_argument("--confused_ids", default=None,
                   help="Plain-text file of building IDs to union in (Rule group 4). "
                        "E.g. reports/vlm/softmax_confused_ids.txt")
    p.add_argument("--margin_thresh", type=float, default=0.15,
                   help="Rule 1: include when top1−top2 margin < this AND top-2 pair is a "
                        "boundary pair (default 0.15)")
    p.add_argument("--major_score_thresh", type=float, default=0.50,
                   help="Rule 3: major binary score threshold (default 0.50)")
    p.add_argument("--max_ids", type=int, default=200,
                   help="Cap total shortlist after union of all rules (default 200). "
                        "Ties broken by margin ascending (most confused first).")
    p.add_argument("--out_csv", default="reports/vlm/boundary_candidates.csv",
                   help="Output CSV path")
    p.add_argument("--out_ids", default="reports/vlm/boundary_candidates_ids.txt",
                   help="Output IDs text file path")
    args = p.parse_args()

    # ------------------------------------------------------------------
    # Load CNN probs
    # ------------------------------------------------------------------
    print(f"Loading CNN probs from {args.cnn_probs} ...")
    cnn_rows: dict[str, dict] = {}
    with open(args.cnn_probs, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cnn_rows[row["building_id"]] = row
    print(f"  {len(cnn_rows)} buildings loaded")

    # ------------------------------------------------------------------
    # Load major binary scores (optional)
    # ------------------------------------------------------------------
    major_scores: dict[str, float] = {}
    if args.major_scores:
        print(f"Loading major binary scores from {args.major_scores} ...")
        with open(args.major_scores, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                bid = f"{row['tile_id']}:{row['uid']}"
                major_scores[bid] = float(row["calib_score"])
        print(f"  {len(major_scores)} scores loaded")

    # ------------------------------------------------------------------
    # Load existing confused IDs (optional)
    # ------------------------------------------------------------------
    confused_union: set[str] = set()
    if args.confused_ids:
        id_path = Path(args.confused_ids)
        if not id_path.exists():
            print(f"  WARN: --confused_ids file not found: {id_path}. Skipping Rule 4.")
        else:
            with open(id_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        confused_union.add(line)
            print(f"Loaded {len(confused_union)} IDs from confused list (Rule 4)")

    # ------------------------------------------------------------------
    # Apply rule groups
    # ------------------------------------------------------------------
    candidates: dict[str, dict] = {}   # building_id → record

    n_rule1 = n_rule3 = n_rule4 = 0

    for bid, row in cnn_rows.items():
        top1, top2 = _top2_classes(row)
        pair = frozenset({top1, top2})
        margin = float(row.get("margin_top1_top2", 1.0))
        argmax = int(row.get("pred_argmax", top1))
        gt_label = row.get("gt_label", "")

        rules_hit: list[str] = []

        # Rule group 1: small margin on a boundary pair
        if pair in (BOUNDARY_A, BOUNDARY_B) and margin < args.margin_thresh:
            rules_hit.append("R1_margin")
            n_rule1 += 1

        # Rule group 3: strong major signal but CNN doesn't predict major
        if major_scores:
            ms = major_scores.get(bid, 0.0)
            if ms >= args.major_score_thresh and argmax != 2:
                rules_hit.append("R3_major_signal")
                n_rule3 += 1

        # Rule group 4: in existing confused list
        if bid in confused_union:
            rules_hit.append("R4_confused")
            n_rule4 += 1

        if rules_hit:
            candidates[bid] = {
                "building_id":      bid,
                "tile_id":          row.get("tile_id", bid.rsplit(":", 1)[0]),
                "uid":              row.get("uid",     bid.rsplit(":", 1)[-1]),
                "gt_label":         gt_label,
                "pred_argmax":      argmax,
                "margin_top1_top2": round(margin, 6),
                "p_nodmg":          float(row.get("p_nodmg", 0)),
                "p_minor":          float(row.get("p_minor", 0)),
                "p_major":          float(row.get("p_major", 0)),
                "p_dest":           float(row.get("p_dest",  0)),
                "major_score":      round(major_scores.get(bid, 0.0), 6),
                "candidate_rules":  ";".join(rules_hit),
                "boundary_pair":    "A_nodmg_minor" if pair == BOUNDARY_A
                                    else "B_major_dest" if pair == BOUNDARY_B
                                    else "other",
            }

    print(f"\nRule group summary:")
    print(f"  R1 margin<{args.margin_thresh} on boundary pair:              {n_rule1}")
    print(f"  R3 major signal>={args.major_score_thresh} & argmax!=major: {n_rule3}")
    print(f"  R4 in existing confused list:                                {n_rule4}")
    print(f"  Union (before cap):                         {len(candidates)}")

    # ------------------------------------------------------------------
    # Sort by margin ascending (most confused / smallest margin first),
    # with Rule-1 candidates prioritized, then cap.
    # ------------------------------------------------------------------
    def _sort_key(rec: dict) -> tuple:
        # Primary: Rule 1 hit (lower is higher priority)
        r1 = 0 if "R1_margin" in rec["candidate_rules"] else 1
        # Secondary: margin ascending (most confused first)
        return (r1, rec["margin_top1_top2"])

    sorted_cands = sorted(candidates.values(), key=_sort_key)
    final = sorted_cands[: args.max_ids]
    print(f"\nAfter cap to {args.max_ids}: {len(final)} final candidates")

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    gt_dist = Counter(r["gt_label"] for r in final)
    pred_dist = Counter(r["pred_argmax"] for r in final)
    pair_dist = Counter(r["boundary_pair"] for r in final)
    n_rare = gt_dist.get("minor-damage", 0) + gt_dist.get("major-damage", 0)

    print(f"\nGT distribution:   {dict(gt_dist)}")
    print(f"CNN pred argmax:   {dict(pred_dist)}")
    print(f"Boundary pair:     {dict(pair_dist)}")
    print(f"True minor+major:  {n_rare} / {len(final)}")

    margins = [r["margin_top1_top2"] for r in final]
    if margins:
        print(f"Margin range:      [{min(margins):.4f}, {max(margins):.4f}]  "
              f"mean={sum(margins)/len(margins):.4f}")

    if n_rare == 0:
        print("\nWARNING: 0 true minor/major buildings in shortlist. "
              "VLM will have nothing to correct for rare classes.")
    else:
        print(f"\nAblation 1 complete: shortlist contains {n_rare} true rare-class buildings.")
        print("Next: run_vlm.py --prompt_mode boundary_v1 --building_ids_path <out_ids>")

    # ------------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------------
    out_csv = Path(args.out_csv)
    out_ids = Path(args.out_ids)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_ids.parent.mkdir(parents=True, exist_ok=True)

    cols = [
        "building_id", "tile_id", "uid", "gt_label", "pred_argmax",
        "margin_top1_top2", "p_nodmg", "p_minor", "p_major", "p_dest",
        "major_score", "boundary_pair", "candidate_rules",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(final)
    print(f"\nWrote {len(final)} rows -> {out_csv}")

    with open(out_ids, "w", encoding="utf-8") as f:
        for rec in final:
            f.write(rec["building_id"] + "\n")
    print(f"Wrote {len(final)} IDs  -> {out_ids}")


if __name__ == "__main__":
    main()
