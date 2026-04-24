#!/usr/bin/env python3
"""
Synthetic training data generation for rare damage classes.

Two modes:
  variations  -- DALL-E 2: generate N variations of each existing minor/major crop.
                 Each variation is saved as a new synthetic post image paired with
                 the original pre image. Labels are preserved.
                 Cost: ~$0.018 per 512x512 image (DALL-E 2).

  cutmix      -- No API. Cut a random patch from an existing damage post crop and
                 paste it onto a no-damage post crop. Pre image unchanged. Fast, free.

  edit        -- DALL-E 2 inpainting: feed a no-damage post crop, ask DALL-E to
                 paint fire damage onto it. Labels set by --edit_label.

Output:
  data/processed/crops_synthetic/<mode>/  -- generated PNG files
  data/processed/synthetic_<mode>.csv    -- CSV compatible with --extra_train_csv

Usage:
  # Generate 5 DALL-E variations per damage crop (costs ~$8)
  py scripts/generate_synthetic_crops.py --mode variations --n_variations 5

  # CutMix (free, no API)
  py scripts/generate_synthetic_crops.py --mode cutmix --n_per_source 10

  # Estimate cost without generating
  py scripts/generate_synthetic_crops.py --mode variations --dry_run

  # Inject into training (use existing --extra_train_csv flag):
  py scripts/train_damage.py ... --extra_train_csv data/processed/synthetic_variations.csv
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_env_key() -> str:
    """Load OPENAI_API_KEY from environment or .env file."""
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        env_path = Path(__file__).resolve().parent.parent / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("OPENAI_API_KEY="):
                    key = line.split("=", 1)[1].strip()
                    break
    if not key:
        raise RuntimeError("OPENAI_API_KEY not found. Set in environment or .env file.")
    return key


def _load_img(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def _pad_to_square(img: Image.Image) -> Image.Image:
    """Pad image to square with black border."""
    w, h = img.size
    side = max(w, h)
    out = Image.new("RGB", (side, side), (0, 0, 0))
    out.paste(img, ((side - w) // 2, (side - h) // 2))
    return out


def _img_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _load_damage_records(buildings_csv: str, labels: list[str]) -> list[dict]:
    records = []
    with open(buildings_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["label"] in labels and Path(row["post_path"]).exists():
                records.append(row)
    return records


def _load_nodamage_records(buildings_csv: str, n: int, seed: int = 42) -> list[dict]:
    records = []
    with open(buildings_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["label"] == "no-damage" and Path(row["post_path"]).exists():
                records.append(row)
    rng = random.Random(seed)
    return rng.sample(records, min(n, len(records)))


def _write_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["tile_id", "uid", "pre_path", "post_path", "label", "label_idx"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path}")


LABEL2IDX = {"no-damage": 0, "minor-damage": 1, "major-damage": 2, "destroyed": 3}


# ---------------------------------------------------------------------------
# Satellite-style post-processing
# ---------------------------------------------------------------------------

# Prompt templates for gpt-image-1
_MINOR_PROMPTS = [
    "Orthographic top-down satellite imagery at 0.3 meters per pixel of a residential building with minor wildfire damage: slight burn marks on roof tiles, small ash deposits, mostly intact roof structure, surrounding vegetation partially scorched.",
    "Overhead satellite view of a house with minor fire damage: edges of roof showing dark burn marks, small debris near building, intact walls, muted earth tones, low-altitude remote sensing image.",
    "Top-down satellite photo of a single-family home after wildfire: light smoke staining on roof, minimal structural damage, intact chimney, small burned patches in yard, aerial perspective.",
]
_MAJOR_PROMPTS = [
    "Orthographic top-down satellite imagery at 0.3 meters per pixel of a residential building with major wildfire damage: large sections of roof collapsed, heavy charring across structure, exposed interior beams visible from above, significant debris field around building.",
    "Overhead satellite view of a house severely damaged by fire: roof partially destroyed, dark charred areas covering most of structure, walls partially standing, large debris scattered, aerial remote sensing perspective.",
    "Top-down satellite photo after wildfire: building structure mostly destroyed, roof collapsed inward, blackened foundation visible, rubble field, only partial walls remain, overhead aerial view.",
]

def _satellite_postprocess(img: Image.Image, size: int = 192) -> Image.Image:
    """
    Make gpt-image-1 output look more like real satellite imagery:
    1. Resize to training size (heavy compression removes crisp edges)
    2. Desaturate partially (satellite has muted colors)
    3. Add gaussian noise (sensor noise)
    4. Slight blur (atmospheric scattering)
    """
    import numpy as np

    # Resize down aggressively
    img = img.resize((size, size), Image.LANCZOS)

    arr = np.array(img, dtype=np.float32) / 255.0

    # Desaturate 40%: blend toward grayscale
    gray = arr.mean(axis=2, keepdims=True)
    arr  = 0.6 * arr + 0.4 * gray

    # Add sensor noise (std=0.03)
    rng  = np.random.default_rng(42)
    arr += rng.normal(0, 0.03, arr.shape)
    arr  = arr.clip(0, 1)

    # Slight blur
    from PIL import ImageFilter
    result = Image.fromarray((arr * 255).astype(np.uint8))
    result = result.filter(ImageFilter.GaussianBlur(radius=0.4))
    return result


# ---------------------------------------------------------------------------
# Mode: gpt-image-1 paired generation
# ---------------------------------------------------------------------------

def run_variations(args) -> None:
    """
    Use gpt-image-1 to generate PAIRED pre+post synthetic building crops.
    Both pre (intact) and post (damaged) are generated so there is no
    domain mismatch between real satellite pre and crisp-render post.
    Each pair is saved at 192x192 after satellite-style post-processing.
    """
    from openai import OpenAI
    import base64

    key = _load_env_key()
    client = OpenAI(api_key=key)

    minor_count = sum(1 for _ in _load_damage_records(args.buildings_csv, ["minor-damage"]))
    major_count = sum(1 for _ in _load_damage_records(args.buildings_csv, ["major-damage"]))
    n_minor = minor_count * args.n_variations
    n_major = major_count * args.n_variations
    total   = n_minor + n_major
    print(f"Will generate {n_minor} minor + {n_major} major = {total} pairs (2 images each)")
    print(f"Note: gpt-image-1 pricing applies (~$0.04-0.08 per image at 1024x1024)")

    if args.dry_run:
        print("[dry_run] Stopping here.")
        return

    out_dir = Path(args.out_dir) / "variations"
    out_dir.mkdir(parents=True, exist_ok=True)

    synthetic_rows = []
    gen_id = 0

    _PRE_PROMPT = (
        "Orthographic top-down satellite imagery at 0.3 meters per pixel of an intact "
        "undamaged residential building, intact roof, healthy surrounding vegetation, "
        "no fire damage, clear overhead aerial view."
    )

    all_pairs = (
        [("minor-damage", p) for p in _MINOR_PROMPTS for _ in range(max(1, args.n_variations // len(_MINOR_PROMPTS)))]
      + [("major-damage", p) for p in _MAJOR_PROMPTS for _ in range(max(1, args.n_variations // len(_MAJOR_PROMPTS)))]
    )
    # Pad to requested count
    while len([x for x in all_pairs if x[0]=="minor-damage"]) < minor_count * args.n_variations:
        all_pairs.append(("minor-damage", random.choice(_MINOR_PROMPTS)))
    while len([x for x in all_pairs if x[0]=="major-damage"]) < major_count * args.n_variations:
        all_pairs.append(("major-damage", random.choice(_MAJOR_PROMPTS)))

    total_pairs = len(all_pairs)

    for i, (label, post_prompt) in enumerate(all_pairs):
        gen_id += 1
        save_pre  = out_dir / f"synth_{gen_id:04d}_pre.png"
        save_post = out_dir / f"synth_{gen_id:04d}_post.png"

        print(f"[{i+1}/{total_pairs}] {label}")

        for save_path, prompt in [(save_pre, _PRE_PROMPT), (save_post, post_prompt)]:
            if save_path.exists():
                print(f"  skip {save_path.name}")
                continue
            try:
                resp = client.images.generate(
                    model="gpt-image-1",
                    prompt=prompt,
                    n=1,
                    size="1024x1024",
                )
                b64 = resp.data[0].b64_json
                if b64:
                    raw = base64.b64decode(b64)
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                else:
                    import urllib.request, tempfile
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                        urllib.request.urlretrieve(resp.data[0].url, tmp.name)
                        img = Image.open(tmp.name).convert("RGB")

                img = _satellite_postprocess(img, size=192)
                img.save(save_path)
                print(f"  saved {save_path.name}")
            except Exception as e:
                print(f"  ERROR: {e}")
                break
            time.sleep(0.3)

        if save_pre.exists() and save_post.exists():
            synthetic_rows.append({
                "tile_id":    f"synth_{label[:3]}",
                "uid":        f"gen_{gen_id:04d}",
                "pre_path":   str(save_pre),
                "post_path":  str(save_post),
                "label":      label,
                "label_idx":  LABEL2IDX[label],
            })

    _write_csv(synthetic_rows, Path(args.out_csv))
    print(f"\nDone. {len(synthetic_rows)} synthetic pairs created.")


# ---------------------------------------------------------------------------
# Mode: CutMix (no API)
# ---------------------------------------------------------------------------

def run_cutmix(args) -> None:
    damage_recs  = _load_damage_records(
        args.buildings_csv, ["minor-damage", "major-damage"]
    )
    nodmg_recs   = _load_nodamage_records(
        args.buildings_csv, n=200, seed=args.seed
    )
    print(f"Damage source crops: {len(damage_recs)}")
    print(f"No-damage base crops: {len(nodmg_recs)}")

    out_dir = Path(args.out_dir) / "cutmix"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    synthetic_rows = []
    generated = 0

    for rec in damage_recs:
        label = rec["label"]
        uid   = rec["uid"]
        tile  = rec["tile_id"]

        dmg_post = np.array(_load_img(rec["post_path"]), dtype=np.float32) / 255.0
        dH, dW = dmg_post.shape[:2]

        for k in range(args.n_per_source):
            base_rec  = rng.choice(nodmg_recs)
            base_post = np.array(_load_img(base_rec["post_path"]), dtype=np.float32) / 255.0
            bH, bW = base_post.shape[:2]

            # Cut a random patch from damage crop (40-80% of damage crop area)
            frac   = rng.uniform(0.4, 0.8)
            ph     = max(1, int(dH * frac))
            pw     = max(1, int(dW * frac))
            dy     = rng.randint(0, max(0, dH - ph))
            dx     = rng.randint(0, max(0, dW - pw))
            patch  = dmg_post[dy:dy+ph, dx:dx+pw]  # (ph, pw, 3)

            # Paste into random position on base crop (resize patch to fit)
            if bH < 4 or bW < 4:
                continue
            by = rng.randint(0, max(0, bH - 1))
            bx = rng.randint(0, max(0, bW - 1))
            ph_fit = min(ph, bH - by)
            pw_fit = min(pw, bW - bx)
            if ph_fit < 1 or pw_fit < 1:
                continue

            # Resize patch to fit
            patch_img = Image.fromarray((patch * 255).astype(np.uint8))
            patch_img = patch_img.resize((pw_fit, ph_fit), Image.BILINEAR)
            patch_fit = np.array(patch_img, dtype=np.float32) / 255.0

            result = base_post.copy()
            result[by:by+ph_fit, bx:bx+pw_fit] = patch_fit

            # Save
            save_name = f"{tile}__{uid[:16]}_cm{k}.png"
            save_path = out_dir / save_name
            Image.fromarray((result * 255).astype(np.uint8)).save(save_path)

            synthetic_rows.append({
                "tile_id":    tile + "_synth",
                "uid":        uid + f"_cm{k}",
                "pre_path":   base_rec["pre_path"],   # no-damage pre (unchanged scene)
                "post_path":  str(save_path),         # cutmix post
                "label":      label,
                "label_idx":  LABEL2IDX[label],
            })
            generated += 1

    _write_csv(synthetic_rows, Path(args.out_csv))
    print(f"\nDone. {generated} CutMix synthetic examples created.")


# ---------------------------------------------------------------------------
# Mode: DALL-E 2 edit (inpainting no-damage → damaged)
# ---------------------------------------------------------------------------

def run_edit(args) -> None:
    from openai import OpenAI

    key = _load_env_key()
    client = OpenAI(api_key=key)

    nodmg_recs = _load_nodamage_records(
        args.buildings_csv, n=args.n_edit, seed=args.seed
    )
    print(f"Will edit {len(nodmg_recs)} no-damage crops -> {args.edit_label}")

    cost_est = len(nodmg_recs) * 0.018
    print(f"Estimated cost: ${cost_est:.2f}")

    if args.dry_run:
        print("[dry_run] Stopping here.")
        return

    if args.edit_label == "minor-damage":
        prompt = (
            "Aerial satellite view at 0.3 meters per pixel of a residential building "
            "with slight fire damage: minor burn marks on roof, small debris, "
            "mostly intact structure, overhead top-down view, photorealistic."
        )
    else:
        prompt = (
            "Aerial satellite view at 0.3 meters per pixel of a residential building "
            "with severe fire damage: collapsed roof sections, heavy charring, "
            "structural debris, partially destroyed walls, overhead top-down view, "
            "photorealistic."
        )

    out_dir = Path(args.out_dir) / "edit"
    out_dir.mkdir(parents=True, exist_ok=True)
    synthetic_rows = []

    for i, rec in enumerate(nodmg_recs):
        uid  = rec["uid"]
        tile = rec["tile_id"]

        post_img = _load_img(rec["post_path"])
        post_sq  = _pad_to_square(post_img).resize((512, 512), Image.NEAREST)

        # DALL-E 2 edit requires RGBA with transparent mask = area to inpaint
        # Use full-image mask (let DALL-E change everything)
        rgba = post_sq.convert("RGBA")
        alpha = Image.new("L", rgba.size, 0)   # fully transparent = inpaint all
        rgba.putalpha(alpha)
        img_bytes = _img_to_bytes(rgba, "PNG")

        save_name = f"{tile}__{uid[:16]}_edit.png"
        save_path = out_dir / save_name

        print(f"[{i+1}/{len(nodmg_recs)}] {tile}/{uid[:8]}")

        if save_path.exists():
            print(f"  skip (exists)")
        else:
            try:
                resp = client.images.edit(
                    image=img_bytes,
                    prompt=prompt,
                    n=1,
                    size="512x512",
                )
                import urllib.request
                urllib.request.urlretrieve(resp.data[0].url, save_path)
                print(f"  saved {save_name}")
            except Exception as e:
                print(f"  ERROR: {e}")
                continue
            time.sleep(0.5)

        synthetic_rows.append({
            "tile_id":    tile + "_synth",
            "uid":        uid + "_edit",
            "pre_path":   rec["pre_path"],
            "post_path":  str(save_path),
            "label":      args.edit_label,
            "label_idx":  LABEL2IDX[args.edit_label],
        })

    _write_csv(synthetic_rows, Path(args.out_csv))
    print(f"\nDone. {len(synthetic_rows)} edit synthetic examples created.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic damage crops")
    p.add_argument("--mode", choices=["variations", "cutmix", "edit"], required=True)
    p.add_argument("--buildings_csv", default="data/processed/buildings_v2.csv")
    p.add_argument("--out_dir",  default="data/processed/crops_synthetic")
    p.add_argument("--out_csv",  default=None,
                   help="Output CSV path (default: data/processed/synthetic_<mode>.csv)")
    p.add_argument("--n_variations", type=int, default=5,
                   help="[variations] DALL-E variations per damage crop (default 5)")
    p.add_argument("--n_per_source", type=int, default=10,
                   help="[cutmix] Synthetic examples per source damage crop (default 10)")
    p.add_argument("--n_edit",  type=int, default=50,
                   help="[edit] Number of no-damage crops to edit (default 50)")
    p.add_argument("--edit_label", default="major-damage",
                   choices=["minor-damage", "major-damage"],
                   help="[edit] Target damage label for inpainted images")
    p.add_argument("--seed",    type=int, default=42)
    p.add_argument("--dry_run", action="store_true",
                   help="Print cost estimate without making API calls")
    args = p.parse_args()

    if args.out_csv is None:
        args.out_csv = f"data/processed/synthetic_{args.mode}.csv"

    if args.mode == "variations":
        run_variations(args)
    elif args.mode == "cutmix":
        run_cutmix(args)
    elif args.mode == "edit":
        run_edit(args)


if __name__ == "__main__":
    main()
