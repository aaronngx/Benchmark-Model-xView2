# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (editable, with ML deps)
py -m pip install -e ".[ml,config]"

# Run all tests
py -m pytest tests/ -v

# Run a single test file
py -m pytest tests/test_losses_and_augmentation.py -v

# Build the data pipeline (run once, in order)
py -m disaster_bench.cli build-index --dataset_root test_images_labels_targets --out_csv data/processed/index.csv
py -m disaster_bench.cli make-oracle-crops --index_csv data/processed/index.csv --out_dir data/processed/crops_oracle

# Train the primary model (winner recipe)
py scripts/train_damage.py --use_sampler 1 --weight_mode none --out_dir models/six_channel

# Run the autosearch (200 random configs, 10-epoch proxy each)
py scripts/run_autosearch.py
py scripts/run_autosearch.py --dry_run --max_runs 5
py scripts/run_autosearch.py --resume
py scripts/run_autosearch.py --promote

# Apply Mode B soft fusion (best post-processing)
py scripts/fuse_cnn_ensemble.py --sweep

# Evaluate
py -m disaster_bench.cli eval-run --run_dir runs/<run_id> --index_csv data/processed/index.csv
```

Use `py` (not `python`) on this Windows machine to invoke Python 3.

## Architecture

### Scope

Wildfire-only benchmark: `socal-fire` + `santa-rosa-wildfire` from the xView2 dataset.

Primary task: 4-class building damage classification:
- `no-damage`
- `minor-damage`
- `major-damage`
- `destroyed`

Building locations come from GT WKT polygons in xView2 label JSONs.
This repo uses oracle crops, not a building detector, for the primary benchmark path.

### Data flow

```
xView2 label JSONs
    └─ io.py: scan_dataset() → index.csv (tile_id, pre_path, post_path, label_json_path)
    └─ crops.py: make_oracle_crops_for_tile() → crops_oracle/<tile_id>/<uid>/pre_bbox.png + post_bbox.png
    └─ dataset.py: build_crop_records() → list[dict] per building
                   train_val_split() → 80/20 tile-grouped split (seed=42)
                   CropDataset → (6-ch np.ndarray, label_idx)
                   collate() → (B,6,H,W) float tensor, labels
```

The `building_id` key is `"{tile_id}:{uid}"`.

The train/val split is **tile-grouped**: all buildings from a tile go to the same split to prevent spatial leakage.

### Model registry

`src/disaster_bench/models/damage/classifiers.py` exposes `build_classifier(model_type, num_classes)` and dispatches model creation.

| `model_type` | Class | Input shape | Notes |
|---|---|---|---|
| `six_channel` | `SixChannelCNN` | (B,6,H,W) | Primary model, ~1.2M params |
| `pre_post_diff` | `PrePostDiffCNN` | (B,9,H,W) | Adds explicit \|post−pre\| channels |
| `siamese` | `SiameseCNN` | (B,6,H,W) | Dual-stream shared encoder |
| `centroid_patch` | `CentroidPatchCNN` | (B,6,H,W) | Raw pre+post, no diff |
| `vit_finetune` | `ViTDamageClassifier` | (B,6,H,W) | MAE encoder + fusion head, ~22M params |

Important: `SixChannelCNN` lives in its own file (`src/disaster_bench/models/damage/six_channel.py`) and uses its own inline encoder and head — it does **not** use the shared helpers. The shared `_make_encoder()` / `_make_head()` in `classifiers.py` apply only to `PrePostDiffCNN`, `SiameseCNN`, and `CentroidPatchCNN`.

### MAE pretraining

`src/disaster_bench/models/mae/temporal_mae.py` contains `TemporalMAE` and `TemporalMAEEncoder`.

Pretrain with `scripts/train_mae.py`, which writes `models/mae/<name>/encoder.pt`.

Fine-tune via `--model_type vit_finetune --pretrained_ckpt_path <encoder.pt>`.

### Training script

Primary entry point: `scripts/train_damage.py`

All imports from `disaster_bench` are lazy inside `main()`.

Key flags:

| Flag | Default | Effect |
|---|---|---|
| `--use_sampler 1` | off | Use `WeightedRandomSampler` to oversample rare classes |
| `--weight_mode` | `none` | CE weighting: `none` / `normalized_invfreq` / `capped_floored` |
| `--aug_color_jitter_indep` | 0.0 | Independent jitter per pre/post image |
| `--aug_class_conditional 1` | off | Always apply full augmentation to minor/major buildings |
| `--loss` | `ce` | `ce` / `focal` / `cb_ce` / `ldam` / `logit_adjust` |
| `--cv_folds_path` + `--cv_fold` | — | Fold-based split instead of 80/20 |
| `--train_disasters` / `--val_disasters` | — | LOWO protocol |
| `--run_id STR` | — | Writes `val_metrics.jsonl` to `runs/<run_id>/` |

### Current headline results

Primary single-split winner recipe:
```
--use_sampler 1 --weight_mode none
macro_F1 = 0.515 ± 0.005  (3-seed avg, 4-class, single split)
```

Best current post-processing result:
```
Mode B soft fusion
macro_F1 = 0.523
```

Treat **0.523** as the current best directly comparable 4-class headline result unless the user explicitly asks for another task or protocol.

### Post-processing: Mode B soft fusion

Best result uses logit boosting from a binary ensemble over frozen ViT embeddings + logistic regression.

Formula: `logp[major] += 0.1 * log(s / (1 - s))`

Applied by `scripts/fuse_cnn_ensemble.py`. CNN probabilities generated by `scripts/export_cnn_probs.py`. Binary ensemble trained by `scripts/train_binary_ensemble.py`. Embeddings generated by `scripts/extract_embeddings.py`.

### Pipeline tracks

`src/disaster_bench/pipelines/` contains one module per track:
- `track1.py` — CNN inference on oracle crops, primary path
- `track1_deploy.py` — CNN inference on U-Net predicted footprints
- `track2a.py` / `track2b.py` — Classical CV (SSIM, edge, pixel severity)
- `track2b_learned.py` — Siamese U-Net pixel maps
- `track3.py` — Track 1 + geometry guardrails
- `track4_vlm.py` — VLM path (OpenAI/Gemini), exploratory and currently closed / net-negative

### Eval utilities
- `scripts/eval_utils.py` — shared `compute_metrics(preds, labels, num_classes=4, confusion_matrix=False)`
- `tests/` — pytest suite for losses, augmentation, polygon matching, nested CV

### Class imbalance (critical context)

Class distribution is extremely skewed:
- no-damage: ~82%, destroyed: ~17%, minor: ~0.6%, major: ~0.5%

Important consequences:
- Gradient signal for minor/major is sparse — with batch_size=32, P(≥1 minor in batch) ≈ 12.7%
- `WeightedRandomSampler` is the primary remedy; loss weighting alone is usually insufficient
- 80/20 split results can look optimistic; 5-fold CV macro_F1 = 0.451 ± 0.025 vs single-split 0.515

### Key files not in `src/`

| File | Purpose |
|---|---|
| `scripts/eval_utils.py` | Shared `compute_metrics()` for eval scripts |
| `ref/EXPERIMENTS.md` | Full experiment log and ablations |
| `ref/PROJECT_XRAY.md` | Detailed project documentation |
| `program.md` | Autosearch spec and current best config summary |
| `reports/autosearch/search_log.jsonl` | All autosearch attempts, outcomes, configs, and proxy F1s |

### Official split note

`py -m disaster_bench.cli build-index ...` creates `data/processed/index.csv`, but does **not** create a true train/val/test official split. By default, `scan_dataset()` writes `official_split="test"` for all rows unless a split label is passed explicitly.

The actual multi-split official file is built by:
- `scripts/make_official_train_split.py` → `data/processed/buildings_v2_official.csv`

`scripts/eval_official_test.py` reads directly from `buildings_v2_official.csv`, filters on `official_split == "test"`, and uses the `pre_path` / `post_path` columns from that CSV — it does not walk `crops_oracle/`.

### Data / model paths (defaults)

```
data/processed/index.csv               # tile index
data/processed/crops_oracle/           # per-building image crops
data/processed/embeddings_mae80_s1.npz # ViT embeddings
models/mae/wildfire_all/encoder.pt     # MAE pretrained encoder
models/binary_ensemble/major_cv/       # LogisticRegression ensemble (major)
reports/fusion/cnn_probs_test.csv      # CNN softmax probs
```

## How to analyze this repository

When asked to scan, explain, map, or onboard to this repo:

- Start from the canonical benchmark path, not side experiments.
- Name exact files and functions, not just folders.
- Separate clearly: canonical 4-class benchmark path / FEMA-3 remap path / fusion path / VLM path.
- Prefer the currently active benchmark path over older or one-off scripts.
- State uncertainty explicitly if multiple scripts seem to serve similar roles.
- Distinguish core pipeline files from experimental or analysis-only scripts.

### Canonical priority order

When multiple code paths exist, prioritize in this order:

1. Primary 4-class wildfire benchmark
2. Official evaluation path
3. Mode B fusion path
4. FEMA-3 evaluation path
5. Auxiliary analysis scripts
6. VLM path

Treat VLM-related code as exploratory unless explicitly requested. Treat FEMA-3 results as a different task from 4-class results.

## Result interpretation rules

- Never compare FEMA-3 and 4-class macro_F1 as if they are the same task.
- Treat 4-class benchmark results as the primary headline metric unless the user explicitly asks for FEMA-3.
- Always state whether a result comes from: single split / 5-fold CV / official test / proxy autosearch run / post-processed fusion.
- Do not report a naked metric without task context.

### Repo scan output template

If asked to scan or understand this repository, return:
1. Project purpose
2. Canonical execution path
3. Top files to read in order
4. Exact locations of dataset loading, label remap, metrics, and official evaluation
5. Which scripts are canonical vs experimental
6. Any duplicate logic or likely dead code
7. Fragile areas / technical debt
8. Open questions / ambiguities

### Avoid these mistakes

- Do not treat FEMA-3 and 4-class results as directly comparable.
- Do not assume the newest script is the canonical one.
- Do not summarize only folder names; name exact files/functions.
- Do not prioritize VLM paths unless explicitly asked.
- Do not confuse analysis helpers with primary benchmark scripts.
