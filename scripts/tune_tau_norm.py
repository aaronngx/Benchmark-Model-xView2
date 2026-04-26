"""
tau-normalization sweep for PrePostDiffCNN (Kang et al. 2020, §3.2).

AUC 0.915 with F1-minor 0.47 means the model ranks minor buildings correctly
but the decision boundary is biased. tau-norm rescales each class row of the
final FC weight matrix: W_row /= ||W_row||^tau. Minority classes (minor, major)
tend to have smaller weight norms due to fewer training examples; tau-norm
partially corrects this without retraining.

Strategy
--------
1. Load each PPD5 checkpoint and extract 128-dim penultimate features on the
   val set (no TTA — fast; optimal tau direction is consistent with TTA).
2. For each tau ∈ [0.0, 1.5], compute per-seed logits with tau-normed head[4]
   weights, average across seeds, evaluate val macro_F1 and f1_minor.
3. Report a sweep table, diagnose boundary vs interior optimum, print the
   export_cnn_probs.py command for test-set evaluation at the best tau.

Usage
-----
  py scripts/tune_tau_norm.py \\
    --ckpts models/ppd5_s1/best.pt models/ppd5_s2/best.pt models/ppd5_s3/best.pt \\
    --val_logits  reports/fusion/val_logits_ppd5_tta4.npy \\
    --val_labels  reports/fusion/val_labels_ppd5_tta4.npy \\
    --buildings_csv data/processed/buildings_5wildfires.csv \\
    --train_split_json data/processed/5wildfire_train_split_seed0.json

Note: --val_logits/--val_labels are used only for the argmax baseline printout.
      Feature extraction runs the actual model on the val set (no TTA).
"""
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

# Windows console (cp1252) can't print Unicode arrows/dashes; force UTF-8 output.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


LABEL_NAMES = ["no-damage", "minor-damage", "major-damage", "destroyed"]


# ── metrics ────────────────────────────────────────────────────────────────────

def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2, 3], zero_division=0))


def _per_class_f1(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0)


# ── val record loading (mirrors export_val_logits.py) ──────────────────────────

def _load_val_records(buildings_csv: str, train_split_json: str) -> list[dict]:
    import csv
    with open(train_split_json) as f:
        manifest = json.load(f)
    val_tile_ids = set(manifest["val_tile_ids"])

    records = []
    with open(buildings_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["official_split"] != "train":
                continue
            if row["tile_id"] not in val_tile_ids:
                continue
            records.append({
                "uid":       row["uid"],
                "tile_id":   row["tile_id"],
                "pre_path":  str(ROOT / row["pre_path"].replace("\\", "/")),
                "post_path": str(ROOT / row["post_path"].replace("\\", "/")),
                "label":     row["label"],
                "label_idx": int(row["label_idx"]),
            })
    return records


# ── feature extraction ─────────────────────────────────────────────────────────

def _extract_features(
    ckpt_path: str,
    records: list[dict],
    size: int,
    tta: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (features, W, bias) for one checkpoint.
      features: (N, 128) float32 — penultimate layer activations (TTA-averaged if tta>0)
      W:        (4, 128) float32 — final FC weight (model.head[4].weight)
      bias:     (4,)    float32 — final FC bias

    For PrePostDiffCNN:
      encoder(x) → (B, 256)          [AdaptiveAvgPool + Flatten are inside encoder]
      head[:3](feats256) → (B, 128)  [Dropout → Linear(256→128) → ReLU]
      head[4] is Linear(128 → 4)     [tau-norm target]

    tta=4: features are averaged over 4 rotations (matches export_cnn_probs.py TTA-4).
    This ensures the tau sweep is calibrated in the same feature space as test inference.
    """
    from disaster_bench.models.damage.classifiers import load_classifier, PrePostDiffCNN
    from disaster_bench.data.dataset import CropDataset, collate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, model_type = load_classifier(ckpt_path, device=device)
    model.eval()

    assert isinstance(model, PrePostDiffCNN), (
        f"Expected PrePostDiffCNN, got {type(model).__name__}. "
        "tune_tau_norm.py targets head[4] from _make_head(); "
        "run with PPD5 checkpoints only."
    )
    assert isinstance(model.head[4], nn.Linear), (
        f"model.head[4] is {type(model.head[4]).__name__}, not Linear — "
        "_make_head() changed? Update this script."
    )

    W    = model.head[4].weight.data.cpu().clone().numpy()   # (4, 128)
    bias = model.head[4].bias.data.cpu().clone().numpy()     # (4,)

    ds = CropDataset(records, size=size, augment=False, preload=True)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=collate,
    )

    all_feats = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            if tta == 0:
                x9 = PrePostDiffCNN.from_six_channel(x)  # (B, 9, H, W)
                enc = model.encoder(x9)                   # (B, 256)
                feats = model.head[:3](enc)               # (B, 128)
                all_feats.append(feats.cpu().numpy())
            else:
                # Average features over TTA rotations (same as TTA-4 in export_cnn_probs.py).
                # For 90-degree rotations: rot(from_six_channel(x)) = from_six_channel(rot(x))
                # so we rotate the 6-ch tensor, then convert to 9-ch.
                view_feats = []
                for k in range(4):
                    x_rot = torch.rot90(x, k, dims=[2, 3])
                    x9 = PrePostDiffCNN.from_six_channel(x_rot)
                    enc = model.encoder(x9)
                    view_feats.append(model.head[:3](enc).cpu().numpy())
                    if tta == 8:
                        x_flip = torch.flip(x_rot, dims=[3])
                        x9f = PrePostDiffCNN.from_six_channel(x_flip)
                        enc_f = model.encoder(x9f)
                        view_feats.append(model.head[:3](enc_f).cpu().numpy())
                all_feats.append(np.mean(view_feats, axis=0))  # (B, 128)

    features = np.concatenate(all_feats, axis=0).astype(np.float32)  # (N, 128)
    return features, W, bias


# ── tau-norm sweep ───────────────────────────────────────────────────────────────

def _tau_norm_W(W: np.ndarray, tau: float) -> np.ndarray:
    """Rescale rows of W by ||row||^tau.  tau=0 → identity."""
    if tau == 0.0:
        return W
    norms = np.linalg.norm(W, axis=1, keepdims=True).clip(min=1e-8)
    return W / (norms ** tau)


def _eval_tau(
    tau: float,
    seed_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    labels: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Average logits across seeds (tau-normed per seed), return (macro_f1, per_class_f1)."""
    logits_sum = None
    for feats, W, bias in seed_data:
        W_tau  = _tau_norm_W(W, tau)
        logits = feats @ W_tau.T + bias   # (N, 4)
        logits_sum = logits if logits_sum is None else logits_sum + logits
    avg_logits = logits_sum / len(seed_data)
    preds      = avg_logits.argmax(axis=1)
    return _macro_f1(labels, preds), _per_class_f1(labels, preds)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="tau-norm sweep on PPD5 val set")
    ap.add_argument("--ckpts", nargs="+", required=True, help="PPD5 checkpoint paths")
    ap.add_argument("--size",  type=int, default=192)
    ap.add_argument("--tta",   type=int, default=4, choices=[0, 4, 8],
                    help="TTA views for feature extraction (must match export_cnn_probs.py --tta). "
                         "Default 4 to calibrate tau in the same feature space as TTA-4 test inference.")
    ap.add_argument("--tau_min",   type=float, default=0.0)
    ap.add_argument("--tau_max",   type=float, default=1.5)
    ap.add_argument("--tau_steps", type=int,   default=16,
                    help="Number of tau values to sweep (linspace from tau_min to tau_max)")
    ap.add_argument("--buildings_csv",    default="data/processed/buildings_5wildfires.csv")
    ap.add_argument("--train_split_json", default="data/processed/5wildfire_train_split_seed0.json")
    ap.add_argument("--val_logits", default=None,
                    help="Optional: reports/fusion/val_logits_ppd5_tta4.npy — "
                         "used only to print TTA-4 argmax baseline for reference")
    ap.add_argument("--val_labels", default=None,
                    help="Optional: reports/fusion/val_labels_ppd5_tta4.npy")
    args = ap.parse_args()

    buildings_csv    = ROOT / args.buildings_csv
    train_split_json = ROOT / args.train_split_json

    # ── optional TTA-4 argmax baseline (reference only) ───────────────────────
    if args.val_logits and args.val_labels:
        from scipy.special import softmax as _softmax
        _logits = np.load(args.val_logits)
        _labels = np.load(args.val_labels).astype(int)
        _probs  = _softmax(_logits, axis=1)
        _preds  = _probs.argmax(axis=1)
        _pcf1   = _per_class_f1(_labels, _preds)
        print(f"TTA-4 argmax baseline (from saved logits):")
        print(f"  macro_F1={_macro_f1(_labels, _preds):.4f} | "
              f"f1_minor={_pcf1[1]:.4f} | f1_major={_pcf1[2]:.4f}")
        print()

    # ── load val records and extract features ─────────────────────────────────
    print(f"Loading val records from {buildings_csv.name}...")
    records = _load_val_records(str(buildings_csv), str(train_split_json))
    labels  = np.array([r["label_idx"] for r in records], dtype=np.int64)
    print(f"  {len(records)} val buildings  "
          + "  ".join(f"{LABEL_NAMES[i]}={int((labels==i).sum())}" for i in range(4)))
    print()

    seed_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i, ckpt in enumerate(args.ckpts):
        ckpt_path = ROOT / ckpt
        print(f"Seed {i+1}/{len(args.ckpts)}: {ckpt_path.name}  (TTA-{args.tta})")
        feats, W, bias = _extract_features(str(ckpt_path), records, args.size, tta=args.tta)
        seed_data.append((feats, W, bias))
        print(f"  features: {feats.shape}  W norms per class: "
              + "  ".join(f"{c}={np.linalg.norm(W[c]):.3f}" for c in range(4)))

    print()

    # ── print weight norm diagnostic ──────────────────────────────────────────
    avg_W = np.mean([sd[1] for sd in seed_data], axis=0)
    norms = np.linalg.norm(avg_W, axis=1)
    print("Avg final-FC weight norms (class 0–3):", "  ".join(f"{LABEL_NAMES[c]}: {norms[c]:.4f}" for c in range(4)))
    norm_ratio = norms.max() / norms.min()
    print(f"Max/min norm ratio: {norm_ratio:.2f}x  "
          + ("(minimal bias — tau-norm unlikely to help)" if norm_ratio < 1.5 else
             "(notable bias — tau-norm may shift boundary)"))
    print()

    # ── tau sweep ───────────────────────────────────────────────────────────────
    tau_vals = np.linspace(args.tau_min, args.tau_max, args.tau_steps)
    rows = []
    for tau in tau_vals:
        mf1, pcf1 = _eval_tau(tau, seed_data, labels)
        rows.append({"tau": round(float(tau), 4), "macro_f1": round(mf1, 6),
                     "f1_minor": round(float(pcf1[1]), 6), "f1_major": round(float(pcf1[2]), 6),
                     "f1_dest":  round(float(pcf1[3]), 6)})

    print(f"{'tau':>6}  {'macro_F1':>10}  {'f1_minor':>10}  {'f1_major':>10}  {'f1_dest':>10}")
    for r in rows:
        print(f"{r['tau']:6.3f}  {r['macro_f1']:10.4f}  {r['f1_minor']:10.4f}  "
              f"{r['f1_major']:10.4f}  {r['f1_dest']:10.4f}")

    # ── find best tau and diagnose ───────────────────────────────────────────────
    best = max(rows, key=lambda r: r["macro_f1"])
    tau0_f1 = rows[0]["macro_f1"]   # tau=0 baseline (no-op)
    gain    = best["macro_f1"] - tau0_f1

    print(f"\n{'='*60}")
    print(f"tau=0 (no-op):  macro_F1={tau0_f1:.4f}")
    print(f"Best tau={best['tau']:.3f}: macro_F1={best['macro_f1']:.4f} "
          f"(delta={gain:+.4f}  f1_minor={best['f1_minor']:.4f}  f1_major={best['f1_major']:.4f})")

    # Boundary diagnosis — inform whether the sweep range is appropriate
    EPS = 1e-4
    at_lower = best["tau"] <= args.tau_min + EPS
    at_upper = best["tau"] >= args.tau_max - EPS

    if gain < 0.005:
        print("\nConclusion: tau gain < 0.005 — FC weight norms are already balanced.")
        print("  → tau-norm is not the bottleneck. Skip test-set evaluation, proceed to Phase 2.")
    elif at_lower:
        print(f"\nConclusion: optimum at tau={args.tau_min} (lower boundary) — tau-norm hurts.")
        print("  → FC is already well-calibrated or tau-norm is counterproductive here.")
        print("  → Skip test-set evaluation, proceed to Phase 2.")
    elif at_upper:
        print(f"\nConclusion: optimum at tau={args.tau_max} (upper boundary) — consider expanding sweep.")
        print(f"  → Re-run with --tau_max 2.5 to check if gains continue past {args.tau_max}.")
    else:
        print(f"\nConclusion: interior optimum at tau={best['tau']:.3f} — proceed to test-set evaluation.")
        print(f"\nNext step — re-export test probs with tau={best['tau']:.3f}:")
        ckpts_str = " \\\n    ".join(str(ROOT / c) for c in args.ckpts)
        print(f"""
  py scripts/export_cnn_probs.py \\
    --ckpts {ckpts_str} \\
    --split test \\
    --buildings_csv data/processed/buildings_5wildfires.csv \\
    --size 192 --tta 4 --tau {best['tau']:.3f} \\
    --out_csv reports/fusion/cnn_probs_ppd5_tau{best['tau']:.3f}.csv

  py scripts/eval_comprehensive.py \\
    reports/fusion/cnn_probs_ppd5_tau{best['tau']:.3f}.csv
""")
    print("="*60)


if __name__ == "__main__":
    main()
