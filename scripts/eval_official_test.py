#!/usr/bin/env python3
"""
One-time evaluation on official xBD test split.

Rule: load best.pt from each run (selected by train_val macro_F1), run
inference on official_split=="test" buildings, report results.

DO NOT change any parameter after running this script.

Usage:
  python scripts/eval_official_test.py \\
    --buildings_csv data/processed/buildings_v2_official.csv \\
    --run_dirs runs/official_s1 runs/official_s2 runs/official_s3 \\
    --out_csv reports/official_test_results.csv

Checkpoint search order for each run_dir:
  1. <run_dir>/best.pt
  2. models/<run_dir_name>/best.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from eval_utils import compute_metrics as _compute_metrics

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

DAMAGE_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]


def _load_model(ckpt_path: str, device):
    import torch
    from disaster_bench.models.damage.classifiers import build_classifier
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_type = ckpt.get("model_type", "six_channel")
    num_classes = ckpt.get("num_classes", 4)
    model = build_classifier(model_type, num_classes=num_classes).to(device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


def _infer_probs(model, loader, device) -> np.ndarray:
    import torch
    all_probs = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)



def _find_checkpoint(run_dir_str: str) -> Path | None:
    """Search for best.pt in standard locations."""
    run_dir = Path(run_dir_str)
    candidates = [
        run_dir / "best.pt",                           # runs/<run_id>/best.pt
        Path("models") / run_dir.name / "best.pt",     # models/<run_id>/best.pt
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def main() -> None:
    p = argparse.ArgumentParser(
        description="One-time official test evaluation (run exactly once after all seeds trained)"
    )
    p.add_argument(
        "--buildings_csv",
        default="data/processed/buildings_v2_official.csv",
        help="Combined buildings CSV (buildings_v2_official.csv)",
    )
    p.add_argument(
        "--run_dirs", nargs="+", required=True,
        help="Run directories or run_ids (e.g. runs/official_s1 or official_s1)",
    )
    p.add_argument("--out_csv", default="reports/official_test_results.csv")
    p.add_argument("--out_json", default="reports/official_test_results.json",
                   help="Also write full results as JSON")
    p.add_argument("--size",   type=int, default=128)
    p.add_argument("--batch",  type=int, default=64)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from disaster_bench.data.dataset import CropDataset

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # -----------------------------------------------------------------------
    # Load test records
    # -----------------------------------------------------------------------
    print(f"\nLoading test records from: {args.buildings_csv}")
    test_recs: list[dict] = []
    with open(args.buildings_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("official_split", "") != "test":
                continue
            if row.get("label", "") not in set(DAMAGE_CLASSES):
                continue
            test_recs.append({
                "tile_id":   row["tile_id"],
                "uid":       row.get("uid", ""),
                "pre_path":  row["pre_path"],
                "post_path": row["post_path"],
                "label":     row["label"],
                "label_idx": int(row["label_idx"]),
            })

    if not test_recs:
        print("ERROR: No test records found. Check official_split column in buildings_csv.",
              file=sys.stderr)
        sys.exit(1)

    print(f"Test buildings: {len(test_recs)}")
    dist = Counter(r["label"] for r in test_recs)
    for cls in DAMAGE_CLASSES:
        print(f"  {cls:20s}: {dist.get(cls, 0)}")

    labels_arr = np.array([r["label_idx"] for r in test_recs])

    # -----------------------------------------------------------------------
    # Build DataLoader (preload into RAM)
    # -----------------------------------------------------------------------
    ds = CropDataset(test_recs, size=args.size, augment=False, preload=True)
    loader = DataLoader(
        ds, batch_size=args.batch, shuffle=False, num_workers=0,
        collate_fn=lambda batch: (
            torch.from_numpy(np.stack([b[0] for b in batch])).float(),
            torch.tensor([b[1] for b in batch], dtype=torch.long),
        ),
    )

    # -----------------------------------------------------------------------
    # Per-seed inference
    # -----------------------------------------------------------------------
    all_seed_results: list[dict] = []
    all_seed_probs:   list[np.ndarray] = []
    support = {
        "support_no":    int((labels_arr == 0).sum()),
        "support_minor": int((labels_arr == 1).sum()),
        "support_major": int((labels_arr == 2).sum()),
        "support_dest":  int((labels_arr == 3).sum()),
    }

    for run_dir_str in args.run_dirs:
        # Normalize: if no path separator and no existing dir, prepend "runs/"
        run_path = Path(run_dir_str)
        if not run_path.is_dir() and "/" not in run_dir_str and "\\" not in run_dir_str:
            run_path = Path("runs") / run_dir_str

        ckpt_path = _find_checkpoint(str(run_path))
        if ckpt_path is None:
            print(f"\nWARNING: best.pt not found for '{run_dir_str}' — skipping")
            continue

        print(f"\nLoading: {ckpt_path}")
        model = _load_model(str(ckpt_path), device)
        probs = _infer_probs(model, loader, device)  # (N, 4)
        del model
        all_seed_probs.append(probs)

        preds = probs.argmax(axis=1)
        f1s, macro_f1, precs, recs, cm = _compute_metrics(preds.tolist(), labels_arr.tolist(), confusion_matrix=True)

        print(f"  macro_F1={macro_f1:.4f}  "
              f"f1_minor={f1s[1]:.4f}  "
              f"f1_major={f1s[2]:.4f}  "
              f"f1_dest={f1s[3]:.4f}")
        print(f"  Confusion matrix (rows=GT, cols=pred):")
        print(f"    {cm.tolist()}")

        result = {
            "run":         run_path.name,
            "ckpt":        str(ckpt_path),
            "macro_f1":    round(macro_f1, 4),
            "f1_no":       round(f1s[0], 4),
            "f1_minor":    round(f1s[1], 4),
            "f1_major":    round(f1s[2], 4),
            "f1_dest":     round(f1s[3], 4),
            "prec_minor":  round(precs[1], 4),
            "rec_minor":   round(recs[1], 4),
            "prec_major":  round(precs[2], 4),
            "rec_major":   round(recs[2], 4),
            "confusion_matrix": cm.tolist(),
            **support,
        }
        all_seed_results.append(result)

    if not all_seed_results:
        print("No results computed — no valid checkpoints found.", file=sys.stderr)
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Ensemble (average softmax across seeds)
    # -----------------------------------------------------------------------
    if len(all_seed_probs) > 1:
        avg_probs = np.mean(all_seed_probs, axis=0)
        ens_preds = avg_probs.argmax(axis=1)
        f1s_e, macro_f1_e, precs_e, recs_e, cm_e = _compute_metrics(
            ens_preds.tolist(), labels_arr.tolist(), confusion_matrix=True
        )
        ens_result = {
            "run":        "ensemble",
            "ckpt":       "average_softmax",
            "macro_f1":   round(macro_f1_e, 4),
            "f1_no":      round(f1s_e[0], 4),
            "f1_minor":   round(f1s_e[1], 4),
            "f1_major":   round(f1s_e[2], 4),
            "f1_dest":    round(f1s_e[3], 4),
            "prec_minor": round(precs_e[1], 4),
            "rec_minor":  round(recs_e[1], 4),
            "prec_major": round(precs_e[2], 4),
            "rec_major":  round(recs_e[2], 4),
            "confusion_matrix": cm_e.tolist(),
            **support,
        }
        all_seed_results.append(ens_result)
        print(f"\nEnsemble ({len(all_seed_probs)} seeds): "
              f"macro_F1={macro_f1_e:.4f}  "
              f"f1_minor={f1s_e[1]:.4f}  "
              f"f1_major={f1s_e[2]:.4f}")

    # -----------------------------------------------------------------------
    # Mean ± std across seeds (excluding ensemble row)
    # -----------------------------------------------------------------------
    seed_rows = [r for r in all_seed_results if r["run"] != "ensemble"]
    print("\n--- Per-seed summary ---")
    for metric in ["macro_f1", "f1_minor", "f1_major", "f1_dest"]:
        vals = [r[metric] for r in seed_rows]
        print(f"  {metric}: {np.mean(vals):.4f} ± {np.std(vals):.4f}  "
              f"(seeds: {vals})")

    # -----------------------------------------------------------------------
    # Write CSV
    # -----------------------------------------------------------------------
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_fields = ["run", "ckpt", "macro_f1", "f1_no", "f1_minor", "f1_major", "f1_dest",
                  "prec_minor", "rec_minor", "prec_major", "rec_major",
                  "support_no", "support_minor", "support_major", "support_dest"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_seed_results)
    print(f"\nWrote {out_csv}")

    # -----------------------------------------------------------------------
    # Write JSON (includes confusion matrices)
    # -----------------------------------------------------------------------
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "n_test_buildings": len(test_recs),
            "class_support":    {cls: dist.get(cls, 0) for cls in DAMAGE_CLASSES},
            "results":          all_seed_results,
            "mean_macro_f1":    round(float(np.mean([r["macro_f1"] for r in seed_rows])), 4),
            "std_macro_f1":     round(float(np.std([r["macro_f1"] for r in seed_rows])), 4),
            "mean_f1_minor":    round(float(np.mean([r["f1_minor"] for r in seed_rows])), 4),
            "mean_f1_major":    round(float(np.mean([r["f1_major"] for r in seed_rows])), 4),
        }, f, indent=2)
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
