#!/usr/bin/env python3
"""
Autonomous hyperparameter search loop for xView2 damage classification.

Randomly samples configs from a defined search space, launches train_damage.py
as a subprocess with a short epoch budget (fast proxy), reads macro_F1 from
val_metrics.jsonl, keeps only improvements over the current best, and wipes
failed/non-improving runs clean. Repeats up to --max_runs times.

Inspired by autoresearch (karpathy/autoresearch) — same core loop:
  sample → run → measure → keep/wipe → repeat

Usage:
  python scripts/run_autosearch.py                      # 200 attempts
  python scripts/run_autosearch.py --max_runs 50        # fewer attempts
  python scripts/run_autosearch.py --dry_run            # print commands only
  python scripts/run_autosearch.py --resume             # skip already-logged run_ids
  python scripts/run_autosearch.py --best_f1 0.55       # custom starting threshold

Outputs:
  reports/autosearch/search_log.jsonl   — one JSON line per attempt (all attempts)
  models/autosearch/<run_id>/best.pt    — kept only if this run improved macro_F1
  runs/<run_id>/                        — metrics dir, kept only if improved

After the search, promote the best config to full 30 epochs:
  python scripts/run_autosearch.py --promote
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root — all subprocess calls run from here
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Search space
# One value sampled per key per attempt.
# ---------------------------------------------------------------------------
SEARCH_SPACE: dict[str, list] = {
    "size":                   [128, 256],
    "use_sampler":            [0, 1],
    "weight_mode":            ["none", "normalized_invfreq", "capped_floored"],
    "aug_color_jitter_indep": [0.0, 0.1, 0.2, 0.3],
    "aug_class_conditional":  [0, 1],
    "loss":                   ["ce", "focal", "cb_ce"],
    "lr":                     ["1e-3", "3e-4", "1e-4"],
    "batch":                  [16, 32],
    "label_remap":            ["none", "fema3"],
    "crops_dir":              [
        "data/processed/crops_oracle",
        "data/processed/crops_oracle_wide",   # requires pre-generation
    ],
}

# Attempt 0 always runs this — calibrates the 10-epoch proxy against the known
# 0.523 baseline before exploring. Also the fallback "known good" config.
BASELINE_CONFIG: dict[str, object] = {
    "size":                   128,
    "use_sampler":            1,
    "weight_mode":            "none",
    "aug_color_jitter_indep": 0.0,
    "aug_class_conditional":  0,
    "loss":                   "ce",
    "lr":                     "3e-4",
    "batch":                  32,
    "label_remap":            "none",
    "crops_dir":              "data/processed/crops_oracle",
}

# Fixed across all autosearch runs
_FIXED_INDEX_CSV  = "data/processed/index.csv"
_FIXED_MODEL_TYPE = "six_channel"
_SEARCH_EPOCHS    = 10     # fast proxy; promote winner to 30 epochs after

LOG_DIR  = PROJECT_ROOT / "reports" / "autosearch"
LOG_PATH = LOG_DIR / "search_log.jsonl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _wide_crops_available() -> bool:
    """True only if crops_oracle_wide was generated and is non-empty."""
    p = PROJECT_ROOT / "data" / "processed" / "crops_oracle_wide"
    return p.is_dir() and any(p.iterdir())


def sample_config(rng: random.Random) -> dict[str, object]:
    """Uniformly sample one value per dimension from SEARCH_SPACE."""
    cfg: dict[str, object] = {}
    for key, choices in SEARCH_SPACE.items():
        if key == "crops_dir" and not _wide_crops_available():
            cfg[key] = "data/processed/crops_oracle"
        else:
            cfg[key] = rng.choice(choices)
    return cfg


def build_command(run_id: str, seed: int, cfg: dict[str, object],
                  out_dir: str) -> list[str]:
    """Assemble the train_damage.py subprocess command."""
    return [
        sys.executable, "scripts/train_damage.py",
        "--index_csv",              _FIXED_INDEX_CSV,
        "--model_type",             _FIXED_MODEL_TYPE,
        "--epochs",                 str(_SEARCH_EPOCHS),
        "--run_id",                 run_id,
        "--out_dir",                out_dir,
        "--seed",                   str(seed),
        "--crops_dir",              str(cfg["crops_dir"]),
        "--size",                   str(cfg["size"]),
        "--use_sampler",            str(cfg["use_sampler"]),
        "--weight_mode",            str(cfg["weight_mode"]),
        "--aug_color_jitter_indep", str(cfg["aug_color_jitter_indep"]),
        "--aug_class_conditional",  str(cfg["aug_class_conditional"]),
        "--loss",                   str(cfg["loss"]),
        "--lr",                     str(cfg["lr"]),
        "--batch",                  str(cfg["batch"]),
        "--label_remap",            str(cfg["label_remap"]),
    ]


def read_best_epoch_f1(run_id: str) -> float | None:
    """
    Read val_metrics.jsonl and return the highest macro_f1 across all epochs.
    Returns None if the file is missing, empty, or unparseable.
    """
    path = PROJECT_ROOT / "runs" / run_id / "val_metrics.jsonl"
    if not path.exists():
        return None
    try:
        best: float | None = None
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                val = json.loads(line).get("macro_f1")
                if val is not None:
                    best = val if best is None else max(best, float(val))
        return best
    except Exception:
        return None


def is_crashed(run_id: str, returncode: int, out_dir: str) -> tuple[bool, str]:
    """
    Returns (crashed, reason). A run is a crash if any of these are true:
      1. Non-zero subprocess returncode
      2. val_metrics.jsonl missing or empty
      3. best.pt missing
    """
    if returncode != 0:
        return True, f"returncode={returncode}"
    metrics = PROJECT_ROOT / "runs" / run_id / "val_metrics.jsonl"
    if not metrics.exists():
        return True, "val_metrics.jsonl missing"
    if metrics.stat().st_size == 0:
        return True, "val_metrics.jsonl empty"
    best_pt = PROJECT_ROOT / out_dir / "best.pt"
    if not best_pt.exists():
        return True, "best.pt missing"
    return False, ""


def wipe_run(run_id: str, out_dir: str) -> None:
    """Delete runs/<run_id>/ and <out_dir>/ entirely. Ignores errors."""
    for d in (PROJECT_ROOT / "runs" / run_id, PROJECT_ROOT / out_dir):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


def load_logged_run_ids() -> set[str]:
    """Return all run_ids already written to search_log.jsonl."""
    ids: set[str] = set()
    if not LOG_PATH.exists():
        return ids
    with LOG_PATH.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["run_id"])
            except Exception:
                pass
    return ids


def append_log(record: dict) -> None:
    """Append one JSON record to search_log.jsonl."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")


def print_top_k(k: int = 5) -> None:
    """Print top-k configs by best_epoch_f1 from the log."""
    if not LOG_PATH.exists():
        print("  (no log found)")
        return
    records = []
    with LOG_PATH.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    kept = sorted(
        [r for r in records if r.get("outcome") == "kept"],
        key=lambda r: r.get("best_epoch_f1", 0.0),
        reverse=True,
    )
    print(f"\n{'='*70}")
    print(f"TOP {min(k, len(kept))} CONFIGS (by {_SEARCH_EPOCHS}-epoch val macro_F1):")
    print(f"{'='*70}")
    for i, r in enumerate(kept[:k], 1):
        f1  = r.get("best_epoch_f1", 0.0)
        rid = r.get("run_id", "?")
        cfg = r.get("config", {})
        print(f"\n#{i}  F1={f1:.4f}  run_id={rid}")
        for key, val in sorted(cfg.items()):
            print(f"     {key:30s} = {val}")
    if not kept:
        print("  (no runs were kept — nothing beat the starting threshold)")
    print(f"{'='*70}\n")


def cmd_promote(top_seed: int) -> None:
    """Print the command to re-run the best config at 30 epochs."""
    if not LOG_PATH.exists():
        print("No search_log.jsonl found. Run autosearch first.")
        return
    records = []
    with LOG_PATH.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    kept = sorted(
        [r for r in records if r.get("outcome") == "kept"],
        key=lambda r: r.get("best_epoch_f1", 0.0),
        reverse=True,
    )
    if not kept:
        print("No kept runs found. Nothing to promote.")
        return
    best = kept[0]
    cfg  = best["config"]
    print(f"\nBest config found: run_id={best['run_id']}  "
          f"10-epoch F1={best['best_epoch_f1']:.4f}")
    print("\nPromote to 30 epochs with:")
    parts = [
        f"python scripts/train_damage.py",
        f"  --index_csv {_FIXED_INDEX_CSV}",
        f"  --model_type {_FIXED_MODEL_TYPE}",
        f"  --epochs 30",
        f"  --seed 1",
        f"  --run_id autosearch_winner_30ep",
        f"  --out_dir models/autosearch_winner",
    ]
    for key, val in sorted(cfg.items()):
        parts.append(f"  --{key} {val}")
    print(" \\\n".join(parts))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Autonomous hyperparameter search for xView2 damage classifier"
    )
    p.add_argument("--max_runs", type=int, default=200,
                   help="Maximum training attempts (default 200)")
    p.add_argument("--best_f1",  type=float, default=0.523,
                   help="Starting best macro_F1 threshold (default 0.523)")
    p.add_argument("--dry_run",  action="store_true",
                   help="Print commands without executing")
    p.add_argument("--resume",   action="store_true",
                   help="Skip run_ids already in search_log.jsonl")
    p.add_argument("--top_seed", type=int, default=9999,
                   help="Master RNG seed for reproducible sampling (default 9999)")
    p.add_argument("--promote",  action="store_true",
                   help="Print the promote-to-30-epoch command for the best found config, then exit")
    args = p.parse_args()

    if args.promote:
        cmd_promote(args.top_seed)
        return

    print(f"{'='*70}")
    print(f"AUTOSEARCH — xView2 damage classifier")
    print(f"  Project root : {PROJECT_ROOT}")
    print(f"  Max runs     : {args.max_runs}")
    print(f"  Epochs/run   : {_SEARCH_EPOCHS}  (proxy; promote winner to 30ep)")
    print(f"  Start best   : {args.best_f1:.4f}")
    print(f"  Dry run      : {args.dry_run}")
    print(f"  Resume       : {args.resume}")
    print(f"  Wide crops   : {'available' if _wide_crops_available() else 'NOT FOUND — sampling crops_oracle only'}")
    print(f"  Log          : {LOG_PATH}")
    print(f"{'='*70}\n")

    master_rng  = random.Random(args.top_seed)
    best_f1     = args.best_f1
    best_run_id : str | None = None

    skipped_ids = load_logged_run_ids() if args.resume else set()

    n_kept    = 0
    n_crashed = 0
    attempt   = 0

    while attempt < args.max_runs:
        run_seed = master_rng.randint(0, 10_000_000)
        run_id   = f"autosearch_{attempt:04d}_s{run_seed}"
        out_dir  = f"models/autosearch/{run_id}"

        if run_id in skipped_ids:
            print(f"[{attempt:04d}] SKIP (resumed): {run_id}")
            attempt += 1
            continue

        cfg = BASELINE_CONFIG if attempt == 0 else sample_config(master_rng)
        cmd = build_command(run_id, run_seed, cfg, out_dir)

        print(f"\n[{attempt:04d}/{args.max_runs}] {run_id}")
        print(f"  config : { {k: cfg[k] for k in sorted(cfg)} }")
        print(f"  command: {' '.join(cmd)}")

        if args.dry_run:
            attempt += 1
            continue

        # ---- Run ----
        t0     = time.time()
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        elapsed = time.time() - t0

        # ---- Crash check ----
        crashed, crash_reason = is_crashed(run_id, result.returncode, out_dir)
        if crashed:
            print(f"  CRASH: {crash_reason}  ({elapsed:.0f}s)")
            wipe_run(run_id, out_dir)
            append_log({
                "run_id": run_id, "attempt": attempt, "seed": run_seed,
                "outcome": "crash", "crash_reason": crash_reason,
                "elapsed_s": round(elapsed, 1), "config": cfg,
                "best_epoch_f1": None, "global_best_f1": round(best_f1, 5),
            })
            n_crashed += 1
            attempt += 1
            continue

        # ---- Read metric ----
        epoch_f1 = read_best_epoch_f1(run_id)
        if epoch_f1 is None:
            print(f"  DISCARD: could not read macro_f1  ({elapsed:.0f}s)")
            wipe_run(run_id, out_dir)
            append_log({
                "run_id": run_id, "attempt": attempt, "seed": run_seed,
                "outcome": "discard_no_metric",
                "elapsed_s": round(elapsed, 1), "config": cfg,
                "best_epoch_f1": None, "global_best_f1": round(best_f1, 5),
            })
            attempt += 1
            continue

        print(f"  macro_F1={epoch_f1:.4f}  best_so_far={best_f1:.4f}  ({elapsed:.0f}s)")

        # ---- Keep or wipe ----
        if epoch_f1 > best_f1:
            best_f1     = epoch_f1
            best_run_id = run_id
            outcome     = "kept"
            n_kept     += 1
            print(f"  *** NEW BEST: {best_f1:.4f}  ({run_id}) ***")
        else:
            outcome = "discarded"
            wipe_run(run_id, out_dir)

        append_log({
            "run_id": run_id, "attempt": attempt, "seed": run_seed,
            "outcome": outcome,
            "best_epoch_f1": round(epoch_f1, 5),
            "global_best_f1": round(best_f1, 5),
            "elapsed_s": round(elapsed, 1),
            "config": cfg,
        })
        attempt += 1

    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"AUTOSEARCH COMPLETE")
    print(f"  Attempts : {attempt}")
    print(f"  Kept     : {n_kept}")
    print(f"  Crashed  : {n_crashed}")
    print(f"  Best F1  : {best_f1:.4f}  ({best_run_id or 'none — no improvement'})")
    print(f"  Log      : {LOG_PATH}")
    print(f"{'='*70}")
    print_top_k(5)
    if best_run_id:
        print("To promote the winner to 30 epochs:")
        print(f"  python scripts/run_autosearch.py --promote")


if __name__ == "__main__":
    main()
