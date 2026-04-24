"""
Tune a logit-space additive bias for the minor-damage class.

Decision rule: predict minor if (logit_minor + b) > max(logit_nodmg, logit_major, logit_dest)
i.e., minor wins the argmax after its logit is shifted by b.

Bias b is tuned on val logits (from export_val_logits.py), then applied to test
softmax probabilities (cnn_probs_wildfire5_scratch_tta4.csv) via log(p) as proxy logits.

Usage:
  py scripts/tune_minor_threshold.py \
    --val_logits reports/fusion/val_logits_wildfire5_scratch.npy \
    --val_labels reports/fusion/val_labels_wildfire5_scratch.npy \
    --test_csv   reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv \
    --out_png    reports/threshold_minor_curve.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
MINOR_IDX = 1


def apply_bias(logits: np.ndarray, bias: float) -> np.ndarray:
    biased = logits.copy()
    biased[:, MINOR_IDX] += bias
    return biased.argmax(axis=1)


def compute_metrics(labels: np.ndarray, preds: np.ndarray) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        labels, preds, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return {
        "prec_minor":  float(p[MINOR_IDX]),
        "rec_minor":   float(r[MINOR_IDX]),
        "f1_minor":    float(f[MINOR_IDX]),
        "macro_f1":    float(macro_f1),
        "f1_nodmg":    float(f[0]),
        "f1_major":    float(f[2]),
        "f1_dest":     float(f[3]),
    }


def sweep_bias(logits: np.ndarray, labels: np.ndarray,
               lo: float = -5.0, hi: float = 5.0, step: float = 0.05) -> pd.DataFrame:
    rows = []
    for b in np.arange(lo, hi + step / 2, step):
        preds = apply_bias(logits, b)
        m = compute_metrics(labels, preds)
        m["bias"] = round(float(b), 3)
        rows.append(m)
    df = pd.DataFrame(rows).set_index("bias")
    return df


def load_test_logprobs(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Convert saved softmax probs → log-probs (proxy logits). Return (log_p, labels)."""
    df = pd.read_csv(csv_path)
    probs = df[["p_nodmg", "p_minor", "p_major", "p_dest"]].values.astype(np.float32)
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    labels = df["gt_label_idx"].values.astype(np.int64)
    return log_p, labels


def print_metrics_table(title: str, labels: np.ndarray, preds: np.ndarray) -> None:
    p, r, f, s = precision_recall_fscore_support(
        labels, preds, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    print(f"\n{title}")
    print(f"{'Class':<16} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Support':>8}")
    print("-" * 50)
    for i, cls in enumerate(CLASSES):
        print(f"{cls:<16} {p[i]:>7.4f} {r[i]:>7.4f} {f[i]:>7.4f} {int(s[i]):>8}")
    print("-" * 50)
    print(f"{'macro':.<16} {'':>7} {'':>7} {macro_f1:>7.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_logits", default="reports/fusion/val_logits_wildfire5_scratch.npy")
    ap.add_argument("--val_labels", default="reports/fusion/val_labels_wildfire5_scratch.npy")
    ap.add_argument("--test_csv",   default="reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv")
    ap.add_argument("--out_png",    default="reports/threshold_minor_curve.png")
    ap.add_argument("--lo",  type=float, default=-5.0, help="Bias sweep lower bound")
    ap.add_argument("--hi",  type=float, default=5.0,  help="Bias sweep upper bound")
    ap.add_argument("--step",type=float, default=0.05, help="Bias sweep step size")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent

    # --- Load val logits ---
    val_logits = np.load(root / args.val_logits)
    val_labels = np.load(root / args.val_labels)
    print(f"Val logits: {val_logits.shape}  labels: {val_labels.shape}")
    from collections import Counter
    print("Val label dist:", dict(sorted(Counter(val_labels.tolist()).items())))

    # --- Baseline (b=0) on val ---
    baseline_preds = val_logits.argmax(axis=1)
    print_metrics_table("VAL — Baseline (b=0)", val_labels, baseline_preds)

    # --- Sweep ---
    print(f"\nSweeping bias [{args.lo}, {args.hi}] step={args.step} ...")
    df = sweep_bias(val_logits, val_labels, args.lo, args.hi, args.step)

    # Best bias for f1_minor
    b_star = float(df["f1_minor"].idxmax())
    best_row = df.loc[b_star]

    print(f"\nTop-10 biases by f1_minor on val:")
    top10 = df.nlargest(10, "f1_minor")[["prec_minor", "rec_minor", "f1_minor", "macro_f1"]]
    print(top10.to_string(float_format="{:.4f}".format))

    print(f"\n*** Best bias b* = {b_star:.3f} ***")
    print(f"  val f1_minor = {best_row['f1_minor']:.4f}  "
          f"(prec={best_row['prec_minor']:.4f}, rec={best_row['rec_minor']:.4f})")
    print(f"  val macro_f1 = {best_row['macro_f1']:.4f}")

    # Val at b*
    val_preds_tuned = apply_bias(val_logits, b_star)
    print_metrics_table(f"VAL — Tuned (b*={b_star:.3f})", val_labels, val_preds_tuned)

    # --- Apply b* to test ---
    test_logp, test_labels = load_test_logprobs(root / args.test_csv)
    print(f"\nTest probs loaded: {test_logp.shape}  labels: {test_labels.shape}")

    test_preds_baseline = test_logp.argmax(axis=1)
    print_metrics_table("TEST — Baseline (b=0)", test_labels, test_preds_baseline)

    test_preds_tuned = apply_bias(test_logp, b_star)
    print_metrics_table(f"TEST — Tuned (b*={b_star:.3f})", test_labels, test_preds_tuned)

    # Delta summary
    base_m = compute_metrics(test_labels, test_preds_baseline)
    tune_m = compute_metrics(test_labels, test_preds_tuned)
    print(f"\nDelta (test tuned - baseline):")
    for k in ["f1_minor", "prec_minor", "rec_minor", "macro_f1", "f1_major", "f1_dest"]:
        delta = tune_m[k] - base_m[k]
        sign = "+" if delta >= 0 else ""
        print(f"  {k:<14}: {base_m[k]:.4f} -> {tune_m[k]:.4f}  ({sign}{delta:.4f})")

    # --- Plot ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        ax = axes[0]
        ax.plot(df.index, df["f1_minor"],  label="f1_minor",  color="tab:orange", linewidth=2)
        ax.plot(df.index, df["macro_f1"],  label="macro_f1",  color="tab:blue",   linewidth=2)
        ax.axvline(b_star, color="red", linestyle="--", linewidth=1.5, label=f"b*={b_star:.2f}")
        ax.axvline(0,       color="gray", linestyle=":",  linewidth=1.0, label="b=0 (baseline)")
        ax.set_xlabel("Logit bias (b)")
        ax.set_ylabel("Score")
        ax.set_title("Val: F1 vs Minor Logit Bias")
        ax.legend()
        ax.grid(alpha=0.3)

        ax2 = axes[1]
        ax2.plot(df["rec_minor"], df["prec_minor"], color="tab:orange", linewidth=2)
        b0_prec = df.loc[0.0, "prec_minor"] if 0.0 in df.index else float(
            df.iloc[(df.index - 0.0).abs().argmin()]["prec_minor"])
        b0_rec  = df.loc[0.0, "rec_minor"]  if 0.0 in df.index else float(
            df.iloc[(df.index - 0.0).abs().argmin()]["rec_minor"])
        ax2.scatter([b0_rec],              [b0_prec],
                    color="gray",   s=80, zorder=5, label="b=0")
        ax2.scatter([best_row["rec_minor"]], [best_row["prec_minor"]],
                    color="red",    s=80, zorder=5, label=f"b*={b_star:.2f}")
        ax2.set_xlabel("Recall (minor)")
        ax2.set_ylabel("Precision (minor)")
        ax2.set_title("Val: Precision-Recall Curve (minor)")
        ax2.legend()
        ax2.grid(alpha=0.3)

        out_png = root / args.out_png
        fig.tight_layout()
        fig.savefig(str(out_png), dpi=150, bbox_inches="tight")
        print(f"\nSaved chart: {out_png}")
        plt.close(fig)
    except Exception as e:
        print(f"\nChart skipped: {e}")


if __name__ == "__main__":
    main()
