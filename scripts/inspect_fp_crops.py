"""
Visualize false-positive minor-damage predictions: buildings the model called minor
but are actually no-damage. Also renders true-positive minor buildings as reference.

Both panels show: pre-disaster (left) + post-disaster (right) per building.
Each pair is labeled with p_minor, p_nodmg, and disaster name.
FPs are sorted by descending p_minor (most confidently wrong first).

Outputs:
  <out_dir>/fp_minor_inspection.png   — FP no-damage → minor (45 buildings)
  <out_dir>/tp_minor_reference.png    — TP minor correctly predicted (up to 20)

Usage:
  py scripts/inspect_fp_crops.py \
    --probs_csv reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv \
    --buildings_csv data/processed/buildings_5wildfires.csv \
    --out_dir reports/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
DISPLAY_SIZE = 128


def load_image(path: str | Path, size: int = DISPLAY_SIZE) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
    return np.array(im)


def make_grid(
    rows: list[dict],
    title: str,
    out_path: Path,
    n_cols: int = 9,
    size: int = DISPLAY_SIZE,
) -> None:
    """
    Each 'row' entry is one building shown as a [pre | post] pair.
    Grid has n_cols pairs per row (2*n_cols images wide).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_buildings = len(rows)
    n_rows = (n_buildings + n_cols - 1) // n_cols

    # Each pair: pre image + post image side-by-side → 2 subplots wide per building
    fig_w = n_cols * 2 * (size / 96) + 0.5
    fig_h = n_rows * (size / 96 + 0.55)
    fig, axes = plt.subplots(n_rows, n_cols * 2, figsize=(fig_w, fig_h))
    if n_rows == 1:
        axes = axes[np.newaxis, :]  # ensure 2D

    fig.suptitle(title, fontsize=11, fontweight="bold", y=1.01)

    for i, rec in enumerate(rows):
        row_i  = i // n_cols
        col_i  = (i % n_cols) * 2      # pre column
        col_i2 = col_i + 1             # post column

        ax_pre  = axes[row_i, col_i]
        ax_post = axes[row_i, col_i2]

        try:
            pre_img  = load_image(ROOT / rec["pre_path"],  size)
            post_img = load_image(ROOT / rec["post_path"], size)
        except Exception:
            pre_img  = np.zeros((size, size, 3), dtype=np.uint8)
            post_img = np.zeros((size, size, 3), dtype=np.uint8)

        ax_pre.imshow(pre_img)
        ax_post.imshow(post_img)

        # Label under the pair (centered between pre and post)
        label = f"p_min={rec['p_minor']:.2f} p_no={rec['p_nodmg']:.2f}\n{rec['disaster']}"
        ax_pre.set_xlabel(label, fontsize=5.5, labelpad=1)
        ax_post.set_xlabel("", fontsize=1)

        ax_pre.set_title("pre",  fontsize=5, pad=1)
        ax_post.set_title("post", fontsize=5, pad=1)

        for ax in (ax_pre, ax_post):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)

    # Hide unused axes
    for i in range(n_buildings, n_rows * n_cols):
        row_i  = i // n_cols
        col_i  = (i % n_cols) * 2
        for dc in (0, 1):
            ax = axes[row_i, col_i + dc]
            ax.set_visible(False)

    fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.1)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}  ({n_buildings} buildings, {n_rows}×{n_cols} grid)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs_csv",     default="reports/fusion/cnn_probs_wildfire5_scratch_tta4.csv")
    ap.add_argument("--buildings_csv", default="data/processed/buildings_5wildfires.csv")
    ap.add_argument("--out_dir",       default="reports/")
    ap.add_argument("--n_cols",  type=int, default=9)
    ap.add_argument("--max_tp",  type=int, default=20, help="Max TP minor buildings to show")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load probs ---
    probs = pd.read_csv(ROOT / args.probs_csv)
    print(f"Probs loaded: {len(probs)} rows")
    print(f"  pred distribution: {dict(probs['pred_argmax'].value_counts().sort_index())}")

    # --- Load buildings for path + disaster lookup ---
    bldgs = pd.read_csv(ROOT / args.buildings_csv)
    # Normalize backslashes
    bldgs["pre_path"]  = bldgs["pre_path"].str.replace("\\", "/", regex=False)
    bldgs["post_path"] = bldgs["post_path"].str.replace("\\", "/", regex=False)
    bldgs_lookup = bldgs.set_index("uid")[["pre_path", "post_path", "disaster"]]

    # --- Join probs with paths ---
    merged = probs.join(bldgs_lookup, on="uid", how="left")
    missing = merged["pre_path"].isna().sum()
    if missing:
        print(f"  WARNING: {missing} buildings not found in buildings_csv")

    # --- FP: gt=no-damage (0), pred=minor (1) ---
    fp_mask = (merged["gt_label_idx"] == 0) & (merged["pred_argmax"] == 1)
    fp_df   = merged[fp_mask].sort_values("p_minor", ascending=False)
    print(f"\nFalse Positives (no-damage -> minor): {len(fp_df)}")
    print(f"  p_minor range: {fp_df['p_minor'].min():.3f} – {fp_df['p_minor'].max():.3f}")
    print(f"  disasters: {dict(fp_df['disaster'].value_counts())}")

    fp_records = fp_df[["pre_path", "post_path", "disaster", "p_minor", "p_nodmg"]].to_dict("records")
    make_grid(
        fp_records,
        title=f"False Positives: no-damage predicted as minor-damage  (n={len(fp_records)}, sorted by p_minor↓)",
        out_path=out_dir / "fp_minor_inspection.png",
        n_cols=args.n_cols,
    )

    # --- TP: gt=minor (1), pred=minor (1) ---
    tp_mask = (merged["gt_label_idx"] == 1) & (merged["pred_argmax"] == 1)
    tp_df   = merged[tp_mask].sort_values("p_minor", ascending=False).head(args.max_tp)
    print(f"\nTrue Positives (minor correctly predicted): {tp_mask.sum()} total, showing {len(tp_df)}")
    print(f"  p_minor range: {tp_df['p_minor'].min():.3f} – {tp_df['p_minor'].max():.3f}")

    tp_records = tp_df[["pre_path", "post_path", "disaster", "p_minor", "p_nodmg"]].to_dict("records")
    make_grid(
        tp_records,
        title=f"True Positives: minor-damage correctly predicted  (n={len(tp_records)}, sorted by p_minor↓)",
        out_path=out_dir / "tp_minor_reference.png",
        n_cols=min(args.n_cols, len(tp_records)),
    )

    # --- Also show FN: gt=minor, pred != minor ---
    fn_mask = (merged["gt_label_idx"] == 1) & (merged["pred_argmax"] != 1)
    fn_df   = merged[fn_mask].sort_values("p_minor", ascending=False)
    print(f"\nFalse Negatives (minor missed): {len(fn_df)}")
    print(f"  Predicted as: {dict(fn_df['pred_argmax'].value_counts())}")

    if len(fn_df) > 0:
        fn_records = fn_df[["pre_path", "post_path", "disaster", "p_minor", "p_nodmg"]].to_dict("records")
        make_grid(
            fn_records,
            title=f"False Negatives: minor-damage missed  (n={len(fn_records)}, sorted by p_minor↓)",
            out_path=out_dir / "fn_minor_inspection.png",
            n_cols=min(args.n_cols, len(fn_records)),
        )


if __name__ == "__main__":
    main()
