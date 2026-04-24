#!/usr/bin/env python3
"""
Comprehensive accuracy improvement experiment runner.

Tests every untried scenario that may increase macro_F1 beyond the current best
(Mode B soft fusion = 0.523, raw CNN sampler_noweights = 0.515).

All experiments use the winner base recipe:
  --use_sampler 1 --weight_mode none
  --model_type six_channel --epochs 30 --batch 32 --lr 3e-4 --size 128

Experiments:
  focal_g2       focal loss gamma=2.0  (best for severe imbalance)
  focal_g1       focal loss gamma=1.0  (milder focal)
  cb_ce          class-balanced CE
  ldam           LDAM with deferred reweighting
  quota          class_quota_batch sampler (>=1 minor + >=1 major per batch)
  focal_quota    focal(g=2) + quota sampler combined
  size192        crop size 192 (more spatial context)
  smooth01       label smoothing 0.1
  logit_adj      logit adjustment at inference (train_prior)
  geom_tta4      geometric aug (rotate90=0.5, class_conditional) + TTA-4
  dropout02      dropout 0.2 (less regularization for minority)

Usage:
  python scripts/run_acc_experiments.py                     # run all, 3 seeds
  python scripts/run_acc_experiments.py --exps focal_g2 quota  # specific exps
  python scripts/run_acc_experiments.py --seeds 1           # single-seed quick pass
  python scripts/run_acc_experiments.py --dry_run           # print commands only
  python scripts/run_acc_experiments.py --summary_only      # print summary table
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Base recipe (matches sampler_noweights winner)
# ---------------------------------------------------------------------------
BASE_FLAGS: list[str] = [
    "--index_csv",   "data/processed/index.csv",
    "--crops_dir",   "data/processed/crops_oracle",
    "--model_type",  "six_channel",
    "--epochs",      "30",
    "--batch",       "32",
    "--lr",          "3e-4",
    "--size",        "128",
    "--use_sampler", "1",
    "--weight_mode", "none",
]

# ---------------------------------------------------------------------------
# Experiment definitions
# Each entry: (name, extra_flags_list)
# These flags are appended to BASE_FLAGS.
# ---------------------------------------------------------------------------
EXPERIMENTS: list[tuple[str, list[str]]] = [
    ("focal_g2",    ["--loss", "focal", "--gamma", "2.0"]),
    ("focal_g1",    ["--loss", "focal", "--gamma", "1.0"]),
    ("cb_ce",       ["--loss", "cb_ce"]),
    ("ldam",        ["--loss", "ldam_drw", "--drw_start_epoch", "10"]),
    ("quota",       ["--sampler_mode", "class_quota_batch"]),
    ("focal_quota", ["--loss", "focal", "--gamma", "2.0",
                     "--sampler_mode", "class_quota_batch"]),
    ("size192",     ["--size", "192"]),
    ("smooth01",    ["--label_smoothing", "0.1"]),
    ("logit_adj",   ["--logit_adjust", "train_prior", "--logit_adjust_tau", "1.0"]),
    ("geom_tta4",   ["--aug_rotate90", "0.5", "--aug_class_conditional", "1", "--tta", "4"]),
    ("dropout02",   ["--dropout", "0.2"]),
    # Combo: larger crops + geometric aug + TTA (combines the two best strategies)
    ("size192_geom_tta4", ["--size", "192",
                           "--aug_rotate90", "0.5", "--aug_class_conditional", "1",
                           "--tta", "4"]),
    # Dataset expansion: inject all official train tiles (22998 buildings, 161 minor+114 major extra)
    ("expanded_data", ["--extra_train_csv", "data/processed/buildings_v2_official.csv"]),
    # Dataset expansion + TTA-4 (combines more data with the best inference-time trick)
    ("expanded_tta4", ["--extra_train_csv", "data/processed/buildings_v2_official.csv",
                       "--tta", "4"]),

    # --- Round 13: top-team inspired experiments (naive full-LR — all failed) ---
    # Pretrained ResNet-18 backbone (ImageNet weights, 6-ch input)
    ("resnet18",         ["--model_type", "resnet18_finetune"]),
    ("resnet18_s192",    ["--model_type", "resnet18_finetune", "--size", "192"]),
    ("focal_g2_nosampler", ["--use_sampler", "0", "--loss", "focal", "--gamma", "2.0"]),
    ("focal_g1_nosampler", ["--use_sampler", "0", "--loss", "focal", "--gamma", "1.0"]),
    ("resnet18_focal",   ["--model_type", "resnet18_finetune",
                          "--use_sampler", "0", "--loss", "focal", "--gamma", "2.0"]),

    # --- Round 14: proper transfer learning (freeze backbone → unfreeze with low LR) ---
    # Root cause of Round 13 failure: lr=3e-4 applied to all layers destroys pretrained weights.
    # Fix: freeze backbone for 5 epochs (head-only warm-up), then unfreeze backbone at 0.1x LR.
    #
    # resnet18_ft: staged fine-tune, size=192, sampler
    ("resnet18_ft",      ["--model_type", "resnet18_finetune", "--size", "192",
                          "--freeze_epochs", "5", "--encoder_lr_scale", "0.1",
                          "--warmup_epochs", "3"]),

    # resnet18_ft_focal: staged fine-tune + focal loss (no sampler)
    ("resnet18_ft_focal", ["--model_type", "resnet18_finetune", "--size", "192",
                           "--freeze_epochs", "5", "--encoder_lr_scale", "0.1",
                           "--warmup_epochs", "3",
                           "--use_sampler", "0", "--loss", "focal", "--gamma", "2.0"]),
]

EXP_NAMES = [name for name, _ in EXPERIMENTS]
EXP_MAP   = dict(EXPERIMENTS)

# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def _run_id(exp_name: str, seed: int) -> str:
    return f"accexp_{exp_name}_s{seed}"


def _load_best(run_id: str) -> dict | None:
    path = Path("runs") / run_id / "val_metrics.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return None
    return max(rows, key=lambda r: r["macro_f1"])


def _print_summary(exp_names: list[str], seeds: list[int]) -> None:
    """Print a comparison table of all finished experiments."""
    import numpy as np

    # Baseline reference: sampler_noweights (existing runs)
    ref_rows = []
    for s in seeds:
        r = _load_best(f"sampler_noweights_s{s}")
        if r:
            ref_rows.append(r)

    print("\n" + "=" * 90)
    print(f"{'Experiment':<20} {'macro_F1':>10} {'±':>4} {'f1_minor':>10} {'f1_major':>10}  seeds_done")
    print("-" * 90)

    if ref_rows:
        mf1 = [r["macro_f1"] for r in ref_rows]
        fmin = [r["f1_minor"] for r in ref_rows]
        fmaj = [r["f1_major"] for r in ref_rows]
        print(f"{'baseline (ref)':<20} {np.mean(mf1):>10.4f} {np.std(mf1):>4.4f} "
              f"{np.mean(fmin):>10.4f} {np.mean(fmaj):>10.4f}  {len(ref_rows)}/{len(seeds)}")

    print("-" * 90)

    best_mf1 = max((r["macro_f1"] for r in ref_rows), default=0.0) if ref_rows else 0.0
    best_exp = "baseline"

    for exp_name in exp_names:
        rows = []
        for s in seeds:
            r = _load_best(_run_id(exp_name, s))
            if r:
                rows.append(r)
        if not rows:
            print(f"{'accexp_' + exp_name:<20} {'—':>10}  {'—':>4} {'—':>10} {'—':>10}  0/{len(seeds)}")
            continue
        mf1  = [r["macro_f1"] for r in rows]
        fmin = [r["f1_minor"] for r in rows]
        fmaj = [r["f1_major"] for r in rows]
        marker = " <<< NEW BEST" if np.mean(mf1) > best_mf1 else ""
        if np.mean(mf1) > best_mf1:
            best_mf1 = np.mean(mf1)
            best_exp = exp_name
        print(f"{'accexp_' + exp_name:<20} {np.mean(mf1):>10.4f} {np.std(mf1):>4.4f} "
              f"{np.mean(fmin):>10.4f} {np.mean(fmaj):>10.4f}  {len(rows)}/{len(seeds)}{marker}")

    print("=" * 90)
    print(f"Best: {best_exp}  macro_F1={best_mf1:.4f}")
    print()

    # Mode B reminder
    print("Next step: re-run Mode B fusion on best experiment's checkpoint.")
    print("  python scripts/export_cnn_probs.py --model_dirs <best_s1> <best_s2> <best_s3>")
    print("  python scripts/fuse_cnn_ensemble.py --sweep --cnn_probs reports/fusion/cnn_probs_new.csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Run accuracy improvement experiments")
    p.add_argument("--exps",    nargs="+", default=EXP_NAMES,
                   choices=EXP_NAMES, metavar="EXP",
                   help="Which experiments to run (default: all)")
    p.add_argument("--seeds",   nargs="+", type=int, default=[1, 2, 3],
                   help="Seeds to run for each experiment (default: 1 2 3)")
    p.add_argument("--dry_run", action="store_true",
                   help="Print commands without executing")
    p.add_argument("--summary_only", action="store_true",
                   help="Skip training, just print summary of finished runs")
    args = p.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    if args.summary_only:
        _print_summary(args.exps, args.seeds)
        return

    total = len(args.exps) * len(args.seeds)
    done  = 0

    for exp_name in args.exps:
        extra_flags = EXP_MAP[exp_name]
        for seed in args.seeds:
            done += 1
            run_id  = _run_id(exp_name, seed)
            out_dir = f"models/accexp/{exp_name}_s{seed}"

            # Skip if already finished
            log_path = project_root / "runs" / run_id / "val_metrics.jsonl"
            if log_path.exists() and log_path.stat().st_size > 0:
                print(f"\n[{done}/{total}] SKIP (already done): {run_id}")
                continue

            cmd = (
                [sys.executable, "scripts/train_damage.py"]
                + BASE_FLAGS
                + extra_flags
                + ["--seed",   str(seed),
                   "--out_dir", out_dir,
                   "--run_id",  run_id]
            )

            print(f"\n{'=' * 70}")
            print(f"[{done}/{total}]  exp={exp_name}  seed={seed}  run_id={run_id}")
            print(f"{'=' * 70}")
            print(" \\\n  ".join(cmd))

            if not args.dry_run:
                result = subprocess.run(cmd, cwd=str(project_root))
                if result.returncode != 0:
                    print(f"\nERROR: {run_id} exited with code {result.returncode}",
                          file=sys.stderr)
                    sys.exit(result.returncode)
                print(f"\n{run_id} complete.")

    if args.dry_run:
        print("\n[dry_run] No commands executed.")
        return

    print("\n\nAll experiments complete. Summary:\n")
    _print_summary(args.exps, args.seeds)


if __name__ == "__main__":
    main()
