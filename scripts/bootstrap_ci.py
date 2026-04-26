"""
Bootstrap confidence intervals for F1-minor and macro_F1.

Reports 90% CI for one or two probs CSVs side by side.  With 47 test minor
buildings the noise floor is ~±0.05; a gain is statistically significant only
if the candidate's CI lower bound exceeds the baseline's CI upper bound.

Usage
-----
  # Single CSV (just compute CIs):
  py scripts/bootstrap_ci.py reports/fusion/cnn_probs_ppd5_tta4.csv

  # Two CSVs side by side (baseline + candidate):
  py scripts/bootstrap_ci.py \\
    reports/fusion/cnn_probs_ppd5_tta4.csv \\
    reports/fusion/cnn_probs_ppd5_tau0.700.csv

CSVs must have columns: uid, gt_label_idx, pred_argmax
(standard output from export_cnn_probs.py / optimize_thresholds.py).

When two CSVs are provided, rows are aligned by uid before any computation.
If a uid appears in one CSV but not the other it is dropped with a warning.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap as _scipy_bootstrap
from sklearn.metrics import f1_score


LABEL_NAMES = ["no-damage", "minor-damage", "major-damage", "destroyed"]


# ── metric helpers ─────────────────────────────────────────────────────────────

def _f1_minor(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=[1], average="macro", zero_division=0))


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2, 3], zero_division=0))


# ── bootstrap wrapper ──────────────────────────────────────────────────────────

def _ci(y_true: np.ndarray, y_pred: np.ndarray,
        stat_fn, n_resamples: int = 1000,
        confidence_level: float = 0.90,
        seed: int = 42) -> tuple[float, float, float]:
    """
    Returns (point_estimate, ci_low, ci_high).

    Uses paired=True so that each resample draws the same row indices from
    both y_true and y_pred — critical for F1 which is a joint function of
    both arrays.  scipy.stats.bootstrap passes (*resampled_arrays) to stat_fn.
    """
    point = stat_fn(y_true, y_pred)
    result = _scipy_bootstrap(
        (y_true, y_pred),
        stat_fn,
        n_resamples=n_resamples,
        paired=True,
        confidence_level=confidence_level,
        random_state=seed,
        method="percentile",   # BCa can fail with small n and discrete metrics
    )
    return point, result.confidence_interval.low, result.confidence_interval.high


# ── CSV loading and alignment ──────────────────────────────────────────────────

def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"uid", "gt_label_idx", "pred_argmax"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df[["uid", "gt_label_idx", "pred_argmax"]].copy()


def _align(df1: pd.DataFrame, df2: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort both DataFrames by uid, inner-join, warn about dropped rows."""
    common = set(df1["uid"]) & set(df2["uid"])
    if len(common) < len(df1) or len(common) < len(df2):
        dropped1 = len(df1) - len(common)
        dropped2 = len(df2) - len(common)
        print(f"WARNING: uid mismatch — dropped {dropped1} rows from CSV1, "
              f"{dropped2} rows from CSV2. Only {len(common)} common buildings used.",
              file=sys.stderr)
    df1 = df1[df1["uid"].isin(common)].sort_values("uid").reset_index(drop=True)
    df2 = df2[df2["uid"].isin(common)].sort_values("uid").reset_index(drop=True)
    assert (df1["uid"].values == df2["uid"].values).all(), "uid alignment failed after sort"
    assert (df1["gt_label_idx"].values == df2["gt_label_idx"].values).all(), (
        "gt_label_idx mismatch between CSVs for same uid — different test sets?"
    )
    return df1, df2


# ── reporting ──────────────────────────────────────────────────────────────────

def _print_ci_row(label: str, point: float, lo: float, hi: float) -> None:
    print(f"  {label:<30}  {point:.4f}  [{lo:.4f}, {hi:.4f}]")


def _print_block(name: str,
                 y_true: np.ndarray, y_pred: np.ndarray,
                 n_resamples: int, confidence_level: float) -> dict:
    from collections import Counter
    print(f"\n{name}")
    dist = Counter(y_true.tolist())
    print("  Test distribution: " + "  ".join(f"{LABEL_NAMES[i]}={dist.get(i,0)}" for i in range(4)))
    point_pred_dist = Counter(y_pred.tolist())
    print("  Pred distribution: " + "  ".join(f"{LABEL_NAMES[i]}={point_pred_dist.get(i,0)}" for i in range(4)))

    mf1_pt, mf1_lo, mf1_hi = _ci(y_true, y_pred, _macro_f1, n_resamples, confidence_level)
    fm_pt,  fm_lo,  fm_hi  = _ci(y_true, y_pred, _f1_minor,  n_resamples, confidence_level)

    cl_pct = int(confidence_level * 100)
    print(f"  {cl_pct}% CI (n_resamples={n_resamples}):")
    _print_ci_row("macro_F1",  mf1_pt, mf1_lo, mf1_hi)
    _print_ci_row("f1_minor",  fm_pt,  fm_lo,  fm_hi)

    return {
        "macro_f1": (mf1_pt, mf1_lo, mf1_hi),
        "f1_minor": (fm_pt,  fm_lo,  fm_hi),
    }


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Bootstrap CIs for F1-minor and macro_F1")
    ap.add_argument("csvs", nargs="+",
                    help="One or two probs CSVs (baseline [candidate])")
    ap.add_argument("--n_resamples",      type=int,   default=1000)
    ap.add_argument("--confidence_level", type=float, default=0.90)
    ap.add_argument("--seed",             type=int,   default=42)
    args = ap.parse_args()

    if len(args.csvs) > 2:
        ap.error("At most two CSVs (baseline + candidate).")

    np.random.seed(args.seed)

    # ── single CSV ─────────────────────────────────────────────────────────────
    if len(args.csvs) == 1:
        df = _load_csv(args.csvs[0])
        y_true = df["gt_label_idx"].values.astype(int)
        y_pred  = df["pred_argmax"].values.astype(int)
        _print_block(
            f"[{Path(args.csvs[0]).name}]",
            y_true, y_pred,
            args.n_resamples, args.confidence_level,
        )
        return

    # ── two CSVs — side by side comparison ────────────────────────────────────
    df1 = _load_csv(args.csvs[0])
    df2 = _load_csv(args.csvs[1])
    df1, df2 = _align(df1, df2)

    y_true  = df1["gt_label_idx"].values.astype(int)
    y_pred1 = df1["pred_argmax"].values.astype(int)
    y_pred2 = df2["pred_argmax"].values.astype(int)

    stats1 = _print_block(
        f"Baseline  [{Path(args.csvs[0]).name}]",
        y_true, y_pred1, args.n_resamples, args.confidence_level,
    )
    stats2 = _print_block(
        f"Candidate [{Path(args.csvs[1]).name}]",
        y_true, y_pred2, args.n_resamples, args.confidence_level,
    )

    # Significance summary
    print(f"\n{'='*60}")
    print("Significance summary (90% CI, percentile bootstrap)")
    print(f"{'Metric':<12}  {'Baseline':>12}  {'Candidate':>12}  {'delta':>10}  {'Significant?':>14}")
    for metric in ("macro_f1", "f1_minor"):
        pt1, lo1, hi1 = stats1[metric]
        pt2, lo2, hi2 = stats2[metric]
        delta = pt2 - pt1
        sig   = "YES" if lo2 > hi1 else ("NO" if hi2 < lo1 else "overlap")
        label = "macro_F1" if metric == "macro_f1" else "f1_minor"
        print(f"  {label:<10}  [{lo1:.4f},{hi1:.4f}]  [{lo2:.4f},{hi2:.4f}]  "
              f"{delta:>+10.4f}  {sig:>14}")

    print()
    print("Decision rule: 'YES' = candidate CI lower bound > baseline CI upper bound.")
    print(f"With {int((y_true==1).sum())} test minor buildings, expect ±0.05 CI width — "
          "gains <0.03 are likely within noise.")
    print("="*60)


if __name__ == "__main__":
    main()
