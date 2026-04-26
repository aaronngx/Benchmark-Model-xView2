"""
Export raw averaged logits (pre-softmax) for the 5-wildfire val split.

Lighter than export_cnn_probs.py — saves .npy files for fast CPU threshold tuning.
Averages logits across N checkpoint seeds (more principled than averaging softmax probs).

Outputs:
  <out_dir>/val_logits_{name}.npy   shape (N, 4) float32
  <out_dir>/val_labels_{name}.npy   shape (N,)   int64
  <out_dir>/val_uids_{name}.json    list of uid strings (alignment key)

Usage:
  py scripts/export_val_logits.py \
    --ckpts models/wildfire5_s1/best.pt models/wildfire5_s2/best.pt models/wildfire5_s3/best.pt \
    --size 192 \
    --buildings_csv data/processed/buildings_5wildfires.csv \
    --train_split_json data/processed/5wildfire_train_split_seed0.json \
    --out_dir reports/fusion/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _load_records(buildings_csv: str, train_split_json: str) -> list[dict]:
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
                "disaster":  row["disaster"],
                "pre_path":  str(ROOT / row["pre_path"].replace("\\", "/")),
                "post_path": str(ROOT / row["post_path"].replace("\\", "/")),
                "label":     row["label"],
                "label_idx": int(row["label_idx"]),
            })
    return records


def _run_inference(ckpt_path: str, records: list[dict], size: int, tta: int) -> np.ndarray:
    """Return logits array (N, 4) for one checkpoint.

    Supports SixChannelCNN (6-ch) and PrePostDiffCNN (9-ch): the dataset always
    yields 6-channel tensors; if the loaded model is PrePostDiffCNN,
    from_six_channel() is applied after any rotation/flip augmentation so the
    diff channels are computed on the already-transformed input — matching the
    pattern in export_cnn_probs.py:56-59.
    """
    import torch
    from disaster_bench.data.dataset import CropDataset, tta_transforms, collate
    from disaster_bench.models.damage.classifiers import load_classifier, PrePostDiffCNN

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _model_type = load_classifier(ckpt_path, device=device)
    model.eval()

    _is_ppd = isinstance(model, PrePostDiffCNN)

    def _maybe_ppd(t: torch.Tensor) -> torch.Tensor:
        return PrePostDiffCNN.from_six_channel(t) if _is_ppd else t

    ds = CropDataset(records, size=size, augment=False, preload=True)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=64, shuffle=False,
        num_workers=0, collate_fn=collate,
    )

    all_logits = []

    if tta == 0:
        with torch.no_grad():
            for x, _ in loader:
                logits = model(_maybe_ppd(x.to(device)))
                all_logits.append(logits.cpu().numpy())
    else:
        # TTA: average logits over n_views per building.
        # Rotation/flip happens first (inside tta_transforms), then _maybe_ppd
        # converts 6-ch → 9-ch so the diff is computed on the rotated input.
        for i in range(len(ds)):
            x, _ = ds[i]
            views = tta_transforms(x, n_views=tta)
            view_logits = []
            with torch.no_grad():
                for v in views:
                    t = torch.from_numpy(v).unsqueeze(0).float().to(device)
                    view_logits.append(model(_maybe_ppd(t)).cpu().numpy()[0])
            all_logits.append(np.mean(view_logits, axis=0))
        all_logits = [np.stack(all_logits)]

    return np.concatenate(all_logits, axis=0)  # (N, 4)


def main():
    p = argparse.ArgumentParser(description="Export val-split logits as .npy for threshold tuning")
    p.add_argument("--ckpts", nargs="+", required=True, help="Checkpoint paths (1–N seeds)")
    p.add_argument("--size", type=int, default=192)
    p.add_argument("--tta", type=int, default=4, choices=[0, 4, 8],
                   help="TTA views (0=off, 4=rotations, 8=rotations+flip)")
    p.add_argument("--buildings_csv", default="data/processed/buildings_5wildfires.csv")
    p.add_argument("--train_split_json", default="data/processed/5wildfire_train_split_seed0.json")
    p.add_argument("--out_dir", default="reports/fusion/")
    p.add_argument("--name", default="wildfire5_scratch",
                   help="Stem for output filenames")
    args = p.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    buildings_csv    = ROOT / args.buildings_csv
    train_split_json = ROOT / args.train_split_json

    print(f"Loading val records from {buildings_csv.name}...")
    records = _load_records(str(buildings_csv), str(train_split_json))
    print(f"  Val buildings: {len(records)}")

    from collections import Counter
    dist = Counter(r["label"] for r in records)
    for cls in ["no-damage", "minor-damage", "major-damage", "destroyed"]:
        print(f"    {cls}: {dist.get(cls, 0)}")

    seed_logits = []
    for i, ckpt in enumerate(args.ckpts):
        ckpt_path = ROOT / ckpt
        print(f"\nSeed {i+1}/{len(args.ckpts)}: {ckpt_path.name}  (TTA-{args.tta})")
        logits = _run_inference(str(ckpt_path), records, args.size, args.tta)
        print(f"  logits shape: {logits.shape}")
        seed_logits.append(logits)

    avg_logits = np.mean(seed_logits, axis=0).astype(np.float32)
    labels = np.array([r["label_idx"] for r in records], dtype=np.int64)
    uids   = [r["uid"] for r in records]

    logits_path = out_dir / f"val_logits_{args.name}.npy"
    labels_path = out_dir / f"val_labels_{args.name}.npy"
    uids_path   = out_dir / f"val_uids_{args.name}.json"

    np.save(str(logits_path), avg_logits)
    np.save(str(labels_path), labels)
    with open(uids_path, "w") as f:
        json.dump(uids, f)

    print(f"\nSaved:")
    print(f"  {logits_path}  {avg_logits.shape}")
    print(f"  {labels_path}  {labels.shape}")
    print(f"  {uids_path}  ({len(uids)} uids)")

    # Quick sanity check
    preds = avg_logits.argmax(axis=1)
    correct = (preds == labels).sum()
    print(f"\nSanity check (argmax): accuracy = {correct}/{len(labels)} = {correct/len(labels):.4f}")

    from collections import Counter
    pred_dist = Counter(preds.tolist())
    print("Pred distribution:", dict(sorted(pred_dist.items())))


if __name__ == "__main__":
    main()
