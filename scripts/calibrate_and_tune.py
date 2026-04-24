"""
Probability calibration (isotonic regression per class) + logit-bias threshold tuning.

Pipeline:
  1. Softmax val logits -> val probs
  2. Fit isotonic regression per class on val (binary one-vs-rest)
  3. Apply calibrators to test softmax probs
  4. Grid search additive bias on log(calibrated test probs)
  5. Compare: baseline argmax | calibrated b=0 | calibrated b*

Usage:
  py scripts/calibrate_and_tune.py \
    --val_logits reports/fusion/val_logits_wildfire5_scratch.npy \
    --val_labels reports/fusion/val_labels_wildfire5_scratch.npy \
    --test_csv   reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv \
    --out_png    reports/calibration_curve.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
MINOR_IDX = 1
ROOT = Path(__file__).resolve().parent.parent


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_calibrators(probs: np.ndarray, labels: np.ndarray) -> dict:
    calibrators = {}
    for k in range(4):
        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(probs[:, k], (labels == k).astype(float))
        calibrators[k] = ir
    return calibrators


def apply_calibrators(calibrators: dict, probs: np.ndarray) -> np.ndarray:
    cal = np.stack([calibrators[k].transform(probs[:, k]) for k in range(4)], axis=1)
    # Renormalize so rows sum to 1
    row_sum = cal.sum(axis=1, keepdims=True)
    row_sum = np.where(row_sum == 0, 1.0, row_sum)
    return cal / row_sum


def apply_bias(log_p: np.ndarray, bias: float, class_idx: int = MINOR_IDX) -> np.ndarray:
    lp = log_p.copy()
    lp[:, class_idx] += bias
    return lp.argmax(axis=1)


def compute_metrics(labels: np.ndarray, preds: np.ndarray) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        labels, preds, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return {
        "prec_minor": float(p[MINOR_IDX]),
        "rec_minor":  float(r[MINOR_IDX]),
        "f1_minor":   float(f[MINOR_IDX]),
        "macro_f1":   float(macro_f1),
        "f1_nodmg":   float(f[0]),
        "f1_major":   float(f[2]),
        "f1_dest":    float(f[3]),
    }


def print_table(title: str, labels: np.ndarray, preds: np.ndarray) -> dict:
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
    return compute_metrics(labels, preds)


def sweep_bias(log_p: np.ndarray, labels: np.ndarray,
               lo: float = -5.0, hi: float = 5.0, step: float = 0.05) -> pd.DataFrame:
    rows = []
    for b in np.arange(lo, hi + step / 2, step):
        preds = apply_bias(log_p, b)
        m = compute_metrics(labels, preds)
        m["bias"] = round(float(b), 3)
        rows.append(m)
    return pd.DataFrame(rows).set_index("bias")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_logits", default="reports/fusion/val_logits_wildfire5_scratch.npy")
    ap.add_argument("--val_labels", default="reports/fusion/val_labels_wildfire5_scratch.npy")
    ap.add_argument("--test_csv",   default="reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv")
    ap.add_argument("--out_png",    default="reports/calibration_curve.png")
    ap.add_argument("--lo",  type=float, default=-5.0)
    ap.add_argument("--hi",  type=float, default=5.0)
    ap.add_argument("--step",type=float, default=0.05)
    args = ap.parse_args()

    # --- Load val ---
    val_logits = np.load(ROOT / args.val_logits)
    val_labels = np.load(ROOT / args.val_labels)
    val_probs  = softmax(val_logits)
    print(f"Val: {val_logits.shape}  minor={( val_labels==1).sum()}  major={(val_labels==2).sum()}")

    # --- Load test ---
    df_test = pd.read_csv(ROOT / args.test_csv)
    test_probs  = df_test[["p_nodmg","p_minor","p_major","p_dest"]].values.astype(np.float32)
    test_labels = df_test["gt_label_idx"].values.astype(np.int64)
    print(f"Test: {test_probs.shape}  minor={(test_labels==1).sum()}  major={(test_labels==2).sum()}")

    # --- Baseline (raw probs, b=0) ---
    m_base = print_table("TEST -- Baseline (raw argmax)", test_labels, test_probs.argmax(axis=1))

    # --- Fit calibrators on val ---
    print("\nFitting isotonic calibrators on val...")
    calibrators = fit_calibrators(val_probs, val_labels)

    # Sanity: calibrated val
    val_probs_cal  = apply_calibrators(calibrators, val_probs)
    val_log_cal    = np.log(np.clip(val_probs_cal, 1e-12, 1.0))
    val_preds_cal  = val_probs_cal.argmax(axis=1)
    print_table("VAL -- Calibrated b=0", val_labels, val_preds_cal)

    # --- Apply calibrators to test ---
    test_probs_cal = apply_calibrators(calibrators, test_probs)
    test_log_cal   = np.log(np.clip(test_probs_cal, 1e-12, 1.0))

    m_cal_b0 = print_table("TEST -- Calibrated b=0", test_labels, test_probs_cal.argmax(axis=1))

    # --- Sweep bias on calibrated val ---
    print(f"\nSweeping bias on calibrated val [{args.lo}, {args.hi}] step={args.step} ...")
    df_val = sweep_bias(val_log_cal, val_labels, args.lo, args.hi, args.step)
    b_star = float(df_val["f1_minor"].idxmax())
    best = df_val.loc[b_star]

    print(f"\nTop-10 biases by f1_minor (calibrated val):")
    top10 = df_val.nlargest(10, "f1_minor")[["prec_minor","rec_minor","f1_minor","macro_f1"]]
    print(top10.to_string(float_format="{:.4f}".format))

    print(f"\n*** Best bias b* = {b_star:.3f} ***")
    print(f"  val f1_minor={best['f1_minor']:.4f}  macro={best['macro_f1']:.4f}")

    # --- Apply b* to calibrated test ---
    test_preds_tuned = apply_bias(test_log_cal, b_star)
    m_cal_bt = print_table(f"TEST -- Calibrated b*={b_star:.3f}", test_labels, test_preds_tuned)

    # --- Summary ---
    print("\n" + "=" * 60)
    print("SUMMARY (test set)")
    print("=" * 60)
    print(f"{'Method':<30} {'macro_F1':>9} {'f1_minor':>9} {'prec_min':>9} {'rec_min':>9}")
    print("-" * 60)
    for label, m in [
        ("Raw argmax (baseline)",      m_base),
        ("Calibrated b=0",             m_cal_b0),
        (f"Calibrated b*={b_star:.2f}", m_cal_bt),
    ]:
        print(f"{label:<30} {m['macro_f1']:>9.4f} {m['f1_minor']:>9.4f} "
              f"{m['prec_minor']:>9.4f} {m['rec_minor']:>9.4f}")

    # Delta vs baseline
    print("\nDelta (calibrated b* vs raw baseline):")
    for k in ["f1_minor", "prec_minor", "rec_minor", "macro_f1", "f1_major"]:
        d = m_cal_bt[k] - m_base[k]
        print(f"  {k:<14}: {m_base[k]:.4f} -> {m_cal_bt[k]:.4f}  "
              f"({'+'if d>=0 else ''}{d:.4f})")

    # --- Plot ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Panel 1: calibration curve for minor class (val)
        ax = axes[0]
        from sklearn.calibration import calibration_curve
        frac_pos_raw, mean_pred_raw = calibration_curve(
            (val_labels == MINOR_IDX).astype(int), val_probs[:, MINOR_IDX], n_bins=10)
        frac_pos_cal, mean_pred_cal = calibration_curve(
            (val_labels == MINOR_IDX).astype(int), val_probs_cal[:, MINOR_IDX], n_bins=10)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect")
        ax.plot(mean_pred_raw, frac_pos_raw, "o-", color="tab:blue",  label="Raw")
        ax.plot(mean_pred_cal, frac_pos_cal, "o-", color="tab:orange", label="Calibrated")
        ax.set_xlabel("Mean predicted prob (minor)")
        ax.set_ylabel("Fraction positives")
        ax.set_title("Calibration: minor-damage (val)")
        ax.legend()
        ax.grid(alpha=0.3)

        # Panel 2: bias sweep on calibrated val
        ax2 = axes[1]
        ax2.plot(df_val.index, df_val["f1_minor"],  label="f1_minor",  color="tab:orange", lw=2)
        ax2.plot(df_val.index, df_val["macro_f1"],  label="macro_f1",  color="tab:blue",   lw=2)
        ax2.axvline(b_star, color="red",  ls="--", lw=1.5, label=f"b*={b_star:.2f}")
        ax2.axvline(0,      color="gray", ls=":",  lw=1.0, label="b=0")
        ax2.set_xlabel("Logit bias (b)")
        ax2.set_ylabel("Score")
        ax2.set_title("Calibrated val: F1 vs bias")
        ax2.legend()
        ax2.grid(alpha=0.3)

        # Panel 3: PR curve for minor on calibrated val
        ax3 = axes[2]
        ax3.plot(df_val["rec_minor"], df_val["prec_minor"], color="tab:orange", lw=2)
        b0_idx = df_val.index.get_indexer([0.0], method="nearest")[0]
        ax3.scatter([df_val.iloc[b0_idx]["rec_minor"]], [df_val.iloc[b0_idx]["prec_minor"]],
                    color="gray", s=80, zorder=5, label="b=0")
        ax3.scatter([best["rec_minor"]], [best["prec_minor"]],
                    color="red", s=80, zorder=5, label=f"b*={b_star:.2f}")
        ax3.set_xlabel("Recall (minor)")
        ax3.set_ylabel("Precision (minor)")
        ax3.set_title("Calibrated val: PR curve (minor)")
        ax3.legend()
        ax3.grid(alpha=0.3)

        out_png = ROOT / args.out_png
        fig.tight_layout()
        fig.savefig(str(out_png), dpi=150, bbox_inches="tight")
        print(f"\nSaved: {out_png}")
        plt.close(fig)
    except Exception as e:
        print(f"\nChart skipped: {e}")


if __name__ == "__main__":
    main()
