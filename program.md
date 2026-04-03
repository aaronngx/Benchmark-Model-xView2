# xView2 Damage Classifier — Autosearch Program

## Current Best

**macro_F1 = 0.523** (Mode B soft fusion: CNN + binary ensemble logit boost)

Winning CNN recipe (the baseline autosearch starts from):
```
--use_sampler 1 --weight_mode none --loss ce --lr 3e-4 --batch 32
--size 128 --crops_dir data/processed/crops_oracle --label_remap none
```

Binary ensemble boost (applied post-hoc, not part of CNN training):
- Class: major-damage only (beta = 0.1)
- Formula: `logp[major] += 0.1 * log(s / (1 - s))`

## What the Search Loop Explores

`scripts/run_autosearch.py` runs up to 200 attempts overnight.
Each attempt trains for **10 epochs** (fast proxy), reads the best `macro_f1`
from `runs/<run_id>/val_metrics.jsonl`, and keeps the run only if it beats
the running best threshold.

### Search Space

| Dimension | Options |
|-----------|---------|
| `size` | 128, 256 |
| `use_sampler` | 0 (off), 1 (on) |
| `weight_mode` | none, normalized_invfreq, capped_floored |
| `aug_color_jitter_indep` | 0.0, 0.1, 0.2, 0.3 |
| `aug_class_conditional` | 0 (off), 1 (on) |
| `loss` | ce, focal, cb_ce |
| `lr` | 1e-3, 3e-4, 1e-4 |
| `batch` | 16, 32 |
| `label_remap` | none (4-class), fema3 (3-class: intact/damaged/destroyed) |
| `crops_dir` | crops_oracle (default), crops_oracle_wide (wider context, if generated) |

Fixed for all runs: `--model_type six_channel`, `--epochs 10`,
`--index_csv data/processed/index.csv`.

**Attempt 0** always runs the known-good baseline config first to calibrate the
10-epoch proxy F1 against the known 0.523 result.

## Constraints (not changed by autosearch)

- **No VLM**: 11 rounds of experiments confirmed a hard satellite resolution
  ceiling (~0.5 m/px, buildings ~20 px footprint). All VLM strategies were
  net-negative; research branch closed.
- **Wildfire scope only**: `socal-fire` + `santa-rosa-wildfire` (8,316 buildings).
- **Oracle crops**: building locations from GT WKT polygons (no detector).
- **No dataset modification**: autosearch only tunes training hyperparameters.

## How to Run

```bash
# Optional pre-step: generate wider-context crops (pad_fraction 0.75 vs default 0.25)
python scripts/make_oracle_crops.py \
    --index_csv data/processed/index.csv \
    --out_dir data/processed/crops_oracle_wide \
    --pad_fraction 0.75

# Dry run — print 5 commands, no training
python scripts/run_autosearch.py --dry_run --max_runs 5

# Full overnight search (200 attempts)
python scripts/run_autosearch.py

# Resume a previous run that was interrupted
python scripts/run_autosearch.py --resume

# View top configs found so far (also printed at end of search)
python scripts/run_autosearch.py --promote
```

## How to Interpret `search_log.jsonl`

Location: `reports/autosearch/search_log.jsonl` — one JSON line per attempt.

Key fields:
- `outcome`: `"kept"` (beat best), `"discarded"` (didn't beat best), `"crash"`
- `best_epoch_f1`: best macro_f1 across 10 epochs for this run (null if crash)
- `global_best_f1`: running best at time of logging
- `config`: the full hyperparameter dict used

### Important: fema3 vs none comparability

`label_remap=fema3` merges minor+major into one "damaged" class → 3-class F1
is naturally higher than 4-class F1 (easier problem). The loop keeps whatever
beats the running best regardless of remap mode, so the global best may reflect
a fema3 run.

To compare apple-to-apple against the 0.523 baseline, filter by:
```python
[r for r in records if r["config"]["label_remap"] == "none"]
```

## How to Promote the Winner to 30 Epochs

After autosearch completes (or at any point), run:

```bash
python scripts/run_autosearch.py --promote
```

This prints the full `train_damage.py` command with the best config found,
ready to paste and run at 30 epochs with `--seed 1`.

Then apply Mode B soft fusion as a post-processing step (same as the current
winner) to push the final macro_F1 further.

## Outputs

| Path | Contents |
|------|----------|
| `reports/autosearch/search_log.jsonl` | All attempts (kept + discarded + crashed) |
| `models/autosearch/<run_id>/best.pt` | Checkpoint — kept only if run improved best |
| `runs/<run_id>/` | Metrics dir — kept only if run improved best |
