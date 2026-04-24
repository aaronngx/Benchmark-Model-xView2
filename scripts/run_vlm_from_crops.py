#!/usr/bin/env python3
"""
VLM damage classification using pre-extracted oracle crops.

Reads directly from data/processed/crops_oracle/<tile_id>/<uid>/{pre,post}_outlined.png
instead of extracting from full tile images (which may not be present).

Supports all the same flags as run_vlm.py: --diff_overlay, --post_clahe,
--prompt_mode, --model, --vlm_size, --call_delay_s, --resume, --max_crops.

Usage:
  python scripts/run_vlm_from_crops.py \\
      --model gpt-4o \\
      --sample_csv data/processed/vlm_eval_sample.csv \\
      --diff_overlay \\
      --out_csv reports/vlm/predictions_diff_overlay_gpt4o.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def resize_crop(arr: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image as PILImage
    img = PILImage.fromarray(arr)
    return np.array(img.resize((size, size), PILImage.LANCZOS))


def apply_clahe(arr: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 4) -> np.ndarray:
    import cv2
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def load_png(path: Path) -> np.ndarray:
    from PIL import Image as PILImage
    return np.array(PILImage.open(path).convert("RGB"))


_CSV_COLS = [
    "tile_id", "uid", "gt_label", "pred_label",
    "reasoning", "key_evidence", "considered_classes",
    "destroyed_gate_passed", "why_not_destroyed", "why_destroyed",
    "major_gate_passed", "why_major", "why_not_major",
    "confidence",
    "roof_over_half_missing", "wall_collapse_visible",
    "footprint_still_standing", "interior_exposed", "severity_assessment",
    "damage_visible_on_building", "structure_still_coherent", "severity_if_damaged",
    "abstain", "confidence_band",
    "ev_roof_damage_visible", "ev_building_outline_discernible",
    "ev_change_localized_to_building", "ev_surroundings_only_change",
    "latency_ms", "tokens_used", "model",
    "parse_error", "filter_applied",
]


def main() -> None:
    p = argparse.ArgumentParser(description="VLM classification from pre-extracted oracle crops")
    p.add_argument("--model",      default="gpt-4o")
    p.add_argument("--sample_csv", default="data/processed/vlm_eval_sample.csv")
    p.add_argument("--crops_root", default="data/processed/crops_oracle")
    p.add_argument("--vlm_size",   type=int, default=256)
    p.add_argument("--out_csv",    default=None)
    p.add_argument("--max_crops",  type=int, default=None)
    p.add_argument("--call_delay_s", type=float, default=2.0)
    p.add_argument("--resume",     action="store_true")
    p.add_argument("--prompt_mode", default="4class",
                   choices=["4class", "minor_major", "indicators", "boundary_v1"])
    p.add_argument("--diff_overlay",  action="store_true")
    p.add_argument("--diff_amplify",  type=int, default=4)
    p.add_argument("--post_clahe",    action="store_true")
    p.add_argument("--cnn_probs_csv", default=None,
                   help="CSV with per-building CNN softmax probs (uid, p_nodmg, p_minor, "
                        "p_major, p_dest). Injects CNN reference probs into the VLM prompt.")
    p.add_argument("--cnn_filter_csv", default=None,
                   help="CNN probs CSV (export_cnn_probs.py output) used to filter buildings "
                        "by confidence. Only buildings with confidence_max < --max_confidence "
                        "are processed; others are written with filter_applied='cnn_confident'.")
    p.add_argument("--max_confidence", type=float, default=0.7,
                   help="Skip buildings where CNN confidence_max >= this value (default 0.7).")
    args = p.parse_args()

    if args.out_csv is None:
        model_slug = args.model.replace("/", "_").replace("-", "_")
        suffix = ""
        if args.diff_overlay:
            suffix += "_diff"
        if args.post_clahe:
            suffix += "_clahe"
        args.out_csv = f"reports/vlm/predictions_{model_slug}{suffix}.csv"

    from disaster_bench.models.damage.vlm_wrapper import get_vlm, make_diff_overlay
    vlm = get_vlm(model=args.model)

    print(f"Model:        {args.model}")
    print(f"Prompt mode:  {args.prompt_mode}")
    print(f"Diff overlay: {args.diff_overlay}" + (f"  (amplify={args.diff_amplify}x)" if args.diff_overlay else ""))
    print(f"Post CLAHE:   {args.post_clahe}")
    print(f"CNN probs:    {args.cnn_probs_csv or 'none'}")
    print(f"CNN filter:   {args.cnn_filter_csv or 'none'}" + (f"  max_conf={args.max_confidence}" if args.cnn_filter_csv else ""))
    print(f"VLM size:     {args.vlm_size}px")
    print(f"Out CSV:      {args.out_csv}")

    # Load CNN confidence filter (skip high-confidence buildings)
    _cnn_conf_lookup: dict[str, float] = {}
    if args.cnn_filter_csv:
        with open(args.cnn_filter_csv, encoding="utf-8") as _f:
            for _row in csv.DictReader(_f):
                _cnn_conf_lookup[_row["uid"]] = float(_row["confidence_max"])
        _n_uncertain = sum(1 for v in _cnn_conf_lookup.values() if v < args.max_confidence)
        print(f"CNN filter:   {args.cnn_filter_csv}  |  "
              f"uncertain (conf<{args.max_confidence}): {_n_uncertain}/{len(_cnn_conf_lookup)}")

    # Load CNN probs lookup (Exp 3)
    _cnn_probs_lookup: dict[str, dict] = {}
    if args.cnn_probs_csv:
        import csv as _csv_cnn
        with open(args.cnn_probs_csv, encoding="utf-8") as _f:
            for _row in _csv_cnn.DictReader(_f):
                _cnn_probs_lookup[_row["uid"]] = {
                    "p_nodmg": float(_row["p_nodmg"]),
                    "p_minor": float(_row["p_minor"]),
                    "p_major": float(_row["p_major"]),
                    "p_dest":  float(_row["p_dest"]),
                }
        print(f"CNN probs loaded: {len(_cnn_probs_lookup)} buildings")

    crops_root = Path(args.crops_root)
    sample = list(csv.DictReader(open(args.sample_csv, encoding="utf-8")))
    print(f"Sample:       {len(sample)} buildings from {args.sample_csv}")

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _done_ids: set[str] = set()
    if args.resume and out_path.exists():
        with open(out_path, encoding="utf-8") as _f:
            for _row in csv.DictReader(_f):
                if not _row.get("filter_applied"):
                    _done_ids.add(f"{_row['tile_id']}:{_row['uid']}")
        print(f"Resume mode: {len(_done_ids)} already done, will skip")
        csv_file = open(out_path, "a", newline="", encoding="utf-8")
        writer = csv.DictWriter(csv_file, fieldnames=_CSV_COLS, extrasaction="ignore")
    else:
        csv_file = open(out_path, "w", newline="", encoding="utf-8")
        writer = csv.DictWriter(csv_file, fieldnames=_CSV_COLS, extrasaction="ignore")
        writer.writeheader()
        csv_file.flush()

    n_done = 0
    n_errors = 0
    total_tokens = 0
    t_start = time.perf_counter()

    for row in sample:
        if args.max_crops is not None and n_done >= args.max_crops:
            break

        tile_id = row["tile_id"]
        uid     = row["uid"]
        gt      = row["gt_label"]
        bid     = f"{tile_id}:{uid}"

        if bid in _done_ids:
            continue

        # CNN confidence filter: skip buildings the CNN is already confident about
        if _cnn_conf_lookup:
            conf = _cnn_conf_lookup.get(uid)
            if conf is not None and conf >= args.max_confidence:
                writer.writerow({
                    "tile_id": tile_id, "uid": uid, "gt_label": gt,
                    "filter_applied": "cnn_confident",
                })
                csv_file.flush()
                continue

        crop_dir = crops_root / tile_id / uid
        pre_path  = crop_dir / "pre_outlined.png"
        post_path = crop_dir / "post_outlined.png"

        if not pre_path.exists() or not post_path.exists():
            print(f"  WARN: crops missing for {bid}")
            n_errors += 1
            continue

        pre_crop  = load_png(pre_path)
        post_crop = load_png(post_path)

        if args.vlm_size > 0:
            pre_crop  = resize_crop(pre_crop,  args.vlm_size)
            post_crop = resize_crop(post_crop, args.vlm_size)

        if args.post_clahe:
            post_crop = apply_clahe(post_crop)

        diff_img = None
        if args.diff_overlay:
            diff_img = make_diff_overlay(pre_crop, post_crop, amplify=args.diff_amplify)

        if args.call_delay_s > 0:
            time.sleep(args.call_delay_s)

        _use_mm  = (args.prompt_mode == "minor_major")
        _use_ind = (args.prompt_mode == "indicators")
        _use_bv1 = (args.prompt_mode == "boundary_v1")
        _cnn_probs = _cnn_probs_lookup.get(uid) if _cnn_probs_lookup else None

        try:
            result = vlm.classify(
                pre_crop, post_crop,
                diff_img=diff_img,
                grounded=False,
                geometry=None,
                minor_major=_use_mm,
                indicators=_use_ind,
                boundary_v1=_use_bv1,
                cnn_probs=_cnn_probs,
            )
        except Exception as e:
            print(f"  WARN: VLM call failed for {uid}: {e}")
            n_errors += 1
            continue

        total_tokens += result.get("tokens_used", 0)
        n_done += 1

        out_row = {
            "tile_id":   tile_id, "uid": uid, "gt_label": gt,
            "pred_label": result.get("damage_level", "") if not _use_bv1 else "",
            "reasoning":  result.get("reasoning", "")[:200],
            "key_evidence":          result.get("key_evidence", ""),
            "considered_classes":    result.get("considered_classes", ""),
            "destroyed_gate_passed": result.get("destroyed_gate_passed", ""),
            "why_not_destroyed":     result.get("why_not_destroyed", ""),
            "why_destroyed":         result.get("why_destroyed", ""),
            "major_gate_passed":     result.get("major_gate_passed", ""),
            "why_major":             result.get("why_major", ""),
            "why_not_major":         result.get("why_not_major", ""),
            "confidence":            result.get("confidence", ""),
            "roof_over_half_missing":   result.get("roof_over_half_missing", ""),
            "wall_collapse_visible":    result.get("wall_collapse_visible", ""),
            "footprint_still_standing": result.get("footprint_still_standing", ""),
            "interior_exposed":         result.get("interior_exposed", ""),
            "severity_assessment":      result.get("severity_assessment", ""),
            "damage_visible_on_building":      result.get("damage_visible_on_building", ""),
            "structure_still_coherent":        result.get("structure_still_coherent", ""),
            "severity_if_damaged":             result.get("severity_if_damaged", ""),
            "abstain":                         result.get("abstain", ""),
            "confidence_band":                 result.get("confidence_band", ""),
            "ev_roof_damage_visible":          result.get("ev_roof_damage_visible", ""),
            "ev_building_outline_discernible": result.get("ev_building_outline_discernible", ""),
            "ev_change_localized_to_building": result.get("ev_change_localized_to_building", ""),
            "ev_surroundings_only_change":     result.get("ev_surroundings_only_change", ""),
            "latency_ms":   round(result.get("latency_ms", 0), 1),
            "tokens_used":  result.get("tokens_used", 0),
            "model":        args.model,
            "parse_error":  result.get("parse_error", ""),
            "filter_applied": "",
        }
        writer.writerow(out_row)
        csv_file.flush()

        if n_done % 10 == 0 or n_done == 1:
            if _use_bv1:
                pred_disp = (f"dmg={result.get('damage_visible_on_building','?')[:3]} "
                             f"coh={result.get('structure_still_coherent','?')[:3]} "
                             f"sev={result.get('severity_if_damaged','?')[:5]}")
            else:
                pred_disp = f"pred={result.get('damage_level','?'):<14}"
            print(f"  [{n_done}] {tile_id[-24:]}/{uid[:8]}  "
                  f"{pred_disp}  gt={gt:<14}  "
                  f"lat={result.get('latency_ms',0):.0f}ms  tokens={total_tokens}")

    csv_file.close()
    elapsed = time.perf_counter() - t_start
    print(f"\nDone: {n_done} VLM calls in {elapsed:.1f}s "
          f"({elapsed/max(n_done,1)*1000:.0f} ms/building) | errors={n_errors} | tokens={total_tokens}")
    print(f"Saved -> {out_path}")

    vlm_rows = []
    with open(out_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("filter_applied"):
                vlm_rows.append(r)
    if vlm_rows:
        correct = sum(1 for r in vlm_rows if r["pred_label"] == r["gt_label"])
        print(f"VLM exact match accuracy: {correct}/{len(vlm_rows)} = {correct/len(vlm_rows):.1%}")


if __name__ == "__main__":
    main()
