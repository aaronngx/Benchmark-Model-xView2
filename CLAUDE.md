## Current Best
**5-wildfire scope**: PrePostDiffCNN 9-ch + τ-norm(τ=1.1) TTA-4 (3-seed avg) → macro_F1 = 0.7738 | f1_minor = 0.5047 | f1_major = 0.7619
**Prior best (no post-proc)**: PrePostDiffCNN 9-ch scratch 192px TTA-4 → macro_F1 = 0.7615 | f1_minor = 0.4662 | f1_major = 0.7500
**Prior best (6-ch)**: SixChannelCNN 192px TTA-4 → macro_F1 = 0.7548 | f1_minor = 0.4444 | f1_major = 0.7290
**2-wildfire scope**: size192 + TTA-4 + Mode C fusion → macro_F1 = 0.5555
Baseline: SixChannelCNN (1.2M params), 6-channel concat [preRGB || postRGB], WeightedRandomSampler, CE loss

---

## Why Top-Team Approaches Did Not Transfer (Rounds 13–14)

All approaches inspired by xView2 winners were tried and failed:

| Approach | Result | vs Baseline (0.515) |
|---|---|---|
| ResNet-18 naive (lr=3e-4) | 0.481 | -0.034 |
| ResNet-18 size192 | 0.479 | -0.036 |
| ResNet-18 staged FT (freeze5+scale0.1) | 0.461 | -0.054 |
| ResNet-18 + focal (no sampler) | 0.464 | -0.051 |
| Focal γ=2 without sampler | 0.425 | -0.090 |
| Focal γ=1 without sampler | 0.413 | -0.102 |
| SiameseCNN (earlier benchmark) | 0.461 | -0.054 |

Root cause — the xView2 winner conditions do NOT match ours:
1. Winners worked on 1024px full tiles + pixel segmentation. We work on 192px building crops.
   ResNet-18 7×7 stride-2 + maxpool = 4× downsampling before residual blocks. On 192px crops
   that leaves 48px feature maps — most spatial detail is gone before any learning happens.
2. Winners had 60K+ buildings across many disaster types. We have 8,316 (wildfire only),
   with only 29 minor + 38 major in train. Too few examples to fine-tune 11.2M params.
3. ImageNet pretraining does not transfer to satellite change detection. The task requires
   comparing pre/post structural appearance — ImageNet has no such signal.
4. Focal loss without sampler: with 90% no-damage and no oversampling, focal alone cannot
   overcome the imbalance — each batch is still dominated by no-damage examples.

Conclusion: SixChannelCNN (1.2M params, random init, sampler) is the right architecture
for our specific setup. It was designed for small crops and adapted well with sampler.

## Current Ceiling Analysis
- 2-wildfire val set: 18 minor + 6 major buildings — noise floor too high for reliable F1 improvement
- 2-wildfire train: 29 minor + 38 major — too few examples for complex architectures
- 0.5555 (size192 + TTA4 + Mode C) is near the practical ceiling for 2-wildfire-only scope
- **5-wildfire scope broke the ceiling**: 0.7548 macro F1 by expanding training to 5 wildfires
- **Round 21 further improved**: PrePostDiffCNN (9-ch) → 0.7615 (+0.67 pts, f1_minor +0.022, f1_major +0.021)
- Scratch training beats fine-tuning on 5-wildfire scope (+6.25 pts macro F1)

### Round 15 — 5-Wildfire Scope Results
| Model | macro_F1 | f1_minor | f1_major | Notes |
|---|---|---|---|---|
| **PrePostDiffCNN 9-ch TTA-4 (R21 best)** | **0.7615** | **0.4662** | **0.7500** | cnn_probs_ppd5_tta4.csv |
| CNN scratch 192px TTA-4 | 0.7548 | 0.4444 | 0.7290 | eval_wildfire5_scratch.txt |
| CNN fine-tune 192px TTA-4 | 0.6923 | 0.3370 | 0.5735 | eval_wildfire5_ft.txt |

### Round 16 — Confusion-Aware Loss (FAILED)
- Confusion loss (penalty matrix on off-diagonal misclassifications): macro_F1 = 0.6430 vs 0.7548 baseline
- Result: −11.18 pts vs scratch CNN. Fell back to CE + sampler.
- Root cause: extra loss signal on confusion pairs did not improve minority recall; likely overfit to confusion structure on small minority counts.

### Round 17 — VLM Diff Overlay
| Config | macro_F1 | f1_minor | f1_major | Notes |
|---|---|---|---|---|
| GPT-4o + diff overlay (3rd image) | 0.439 | 0.215 | 0.265 | predictions_diff_overlay_gpt4o.csv |
| Prior best VLM (all strategies) | 0.275 | 0.210 | 0.000 | — |

Key: diff overlay (`\|post-pre\| * 4x amplify`) sent as 3rd image fixed the major→destroyed bias.
Script: `scripts/run_vlm_from_crops.py --diff_overlay`

### Round 18 — VLM Gate + Model Sweep (BEST VLM RESULT)
All experiments use `--diff_overlay` on 191-building eval sample. Gate3 = destroyed requires AT LEAST 3/4 criteria (changed from 2/4 in `vlm_prompts.py:SYSTEM_PROMPT`).

| Config | macro_F1 | f1_minor | f1_major | f1_dest | Notes |
|---|---|---|---|---|---|
| **GPT-4.1 + gate3 + diff** | **0.500** | **0.324** | **0.416** | 0.653 | predictions_diff_gpt41.csv |
| GPT-4o + gate3 + diff | 0.483 | 0.290 | 0.329 | 0.672 | predictions_gate3_diff_gpt4o.csv |
| GPT-4o + gate3 + amp8 | 0.472 | 0.329 | 0.342 | 0.662 | predictions_diff_amp8_gpt4o.csv |
| GPT-4o + gate2 + diff (baseline) | 0.439 | 0.215 | 0.265 | 0.687 | — |
| GPT-4o + gate3 + CLAHE | 0.407 | 0.235 | 0.322 | 0.607 | HURT — do not use |

Key findings:
- **GPT-4.1 is new best VLM at 0.500** (+6.1 pts over diff-overlay baseline). f1_major: 0.265→0.416 (+15.1 pts).
- **Gate3 alone (+4.4 pts)**: raising destroyed threshold from 2→3 criteria reduces major→destroyed errors (19/44→~13/44).
- **CLAHE hurts (−3.2 pts)**: CLAHE on post amplifies local contrast in diff heatmap → no-damage recall craters (34/50→19/50). Never combine CLAHE + diff overlay.
- **amp8 middle ground (0.472)**: higher diff amplification helps minor recall but less than GPT-4.1.
- Still 25 pts below CNN (0.7548).

### Round 19 — VLM Improvement Experiments (Apr 2026) — NEW BEST VLM
All experiments on 191-building eval sample via `run_vlm_from_crops.py`. Base: GPT-4.1 + gate3 + diff (0.500).

Code changes:
- `vlm_wrapper.py`: `temperature=0` added to OpenAI + Anthropic calls (was default 1.0)
- `vlm_prompts.py`: `_cnn_block()` + `cnn_probs` param to `ungrounded_prompt()` / `grounded_prompt()`
- `run_vlm_from_crops.py` + `run_vlm.py`: `--cnn_probs_csv` flag
- `scripts/fuse_vlm_cnn.py`: new soft CNN+VLM ensemble script (`--sweep`)

| Config | macro_F1 | f1_minor | f1_major | f1_dest | Notes |
|---|---|---|---|---|---|
| Prior best (gate3+diff, temp=1) | 0.500 | 0.324 | 0.416 | 0.653 | Round 18 baseline |
| + temp=0 | 0.504 | 0.338 | 0.404 | 0.693 | predictions_temp0_gpt41.csv |
| + amp8 | 0.542 | 0.439 | 0.421 | 0.699 | predictions_amp8_gpt41.csv |
| + CNN probs in prompt | 0.794 | 0.703 | 0.815 | 0.817 | predictions_cnn_guided_gpt41.csv |
| CNN+VLM soft ensemble (orig, w=0.05) | 0.856 | 0.763 | 0.940 | 0.883 | fuse_vlm_cnn.py |
| **CNN+amp8 ensemble (w=0.25)** | **0.860** | 0.747 | **0.952** | 0.899 | **BEST** |
| CNN+CNN-guided ensemble (w=0.25) | 0.855 | 0.747 | 0.941 | 0.891 | |

Note: CNN alone on this 191-building subsample = 0.850 (vs 0.7548 on full 8,316 test set).

Key findings:
- **temp=0 (+0.004)**: marginal but free — already baked into wrappers, apply to all future runs.
- **amp8 (+0.042)**: higher diff contrast boosts f1_minor 0.324→0.439. Best pure VLM improvement.
- **CNN probs in prompt (+0.294)**: VLM anchors to CNN prior; reaches 0.794 standalone.
  CNN-guided VLM (0.794) < pure CNN on sample (0.850) — VLM adds noise when it overrides correct CNN.
- **Soft ensemble amp8 (w=0.25): 0.860** — best overall. amp8 predictions are more diverse from CNN
  than CNN-guided (less correlated), so ensemble extraction is more effective.

Practical recommendation: run `--diff_amplify 8` on CNN-uncertain buildings (p_nodmg 0.3–0.7),
blend with CNN probs via `fuse_vlm_cnn.py --vlm_weight 0.25`.

### Round 20 — Full-Test VLM Validation (Apr 2026) — ALL FAILED

Three approaches tested on full 8,316-building test set. Scripts: `scripts/optimize_thresholds.py`,
`run_vlm_from_crops.py --cnn_filter_csv`, `fuse_vlm_cnn.py`, `fuse_boundary_vlm.py`.

| Approach | macro_F1 | f1_minor | f1_major | Notes |
|---|---|---|---|---|
| **CNN baseline** | **0.7548** | **0.4444** | **0.7290** | unchanged best |
| Threshold optimization | N/A | — | — | argmax already optimal (DEAD END) |
| amp8 VLM on uncertain (w=0.05) | 0.7524 | 0.4531 | 0.7091 | best blend — still hurts macro |
| boundary_v1 fusion (alpha=0.25, beta=0.1) | 0.7548 | 0.4516 | 0.7222 | flat — minor+0.007 offset by major−0.007 |

Root causes (all experiments share same underlying problem):

**1. Threshold optimization:** Oracle test sweep confirms argmax is already optimal. At t_minor=0.30
(best), only 6 true minor recovered but 110 no-damage false positives added → net macro F1 drop.
False-positive rate ~18:1. Class imbalance (6805 no-damage vs 47 minor) makes any threshold useless.

**2. VLM on uncertain buildings:** 755 CNN-uncertain buildings (confidence < 0.7) contain 652 true
no-damage (86%). VLM exact match accuracy = 30.7%. VLM predicts 286 major + 153 minor vs only 7/18
actual → massive over-call. VLM amp8 ensemble at best w=0.05 gives macro_F1=0.7524 (−0.002).

**3. Boundary_v1 fusion:** More conservative (31% abstain rate). Minor +0.007 exactly offset by
major −0.007. Net change = 0. VLM still fires R4_minor 109 times vs 18 true minor buildings.

**Key finding — 191-sample results were misleading:** The 191-building subsample was stratified
(~50% minority class). On that sample, VLM ensemble = 0.860 vs CNN = 0.850. On the real test
distribution (86% no-damage in uncertain zone), VLM adds noise not signal.

**0.7548 is the confirmed ceiling for CNN + VLM approaches on this dataset.**
VLM cannot reliably distinguish minor wildfire damage from no-damage at 0.57% class prevalence.

### Round 21 — PrePostDiffCNN 9-Channel (NEW BEST)

**Hypothesis**: Minor damage is a subtle change signal. Making |post−pre| an explicit 3rd input chunk (9 channels: preRGB || postRGB || |post−pre|) gives early conv layers a direct change-magnitude signal.

**Code change**: `export_cnn_probs.py:_infer_probs()` — detects `PrePostDiffCNN` and applies `from_six_channel()` before each forward pass (including TTA loop). No dataset changes needed.

#### Full Metrics — 9-ch PrePostDiffCNN vs 6-ch SixChannelCNN (8,316 test buildings)

| Metric | 6-ch (prior best) | 9-ch (NEW BEST) | Change |
|---|---|---|---|
| **Accuracy** | 0.9447 | 0.9392 | -0.0055 |
| **Macro F1** | 0.7548 | **0.7615** | **+0.0067** |
| **ROC-AUC (macro)** | 0.9679 | **0.9708** | **+0.0029** |

#### Per-Class Precision / Recall / F1 / ROC-AUC / PR-AUC

| Class | Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **no-damage** | 6-ch | 0.9926 | 0.9421 | 0.9667 | 0.9911 | 0.9977 |
| | 9-ch | 0.9936 | 0.9340 | 0.9629 | 0.9903 | 0.9976 |
| | delta | +0.0010 | -0.0081 | -0.0038 | -0.0008 | -0.0001 |
| **minor-damage** | 6-ch | 0.3544 | 0.5957 | 0.4444 | 0.9202 | 0.5015 |
| | 9-ch | 0.3605 | **0.6596** | **0.4662** | 0.9154 | **0.5418** |
| | delta | +0.0061 | **+0.0639** | **+0.0218** | -0.0048 | **+0.0403** |
| **major-damage** | 6-ch | 0.6190 | 0.8864 | 0.7290 | 0.9676 | 0.8500 |
| | 9-ch | **0.6500** | 0.8864 | **0.7500** | **0.9859** | **0.8633** |
| | delta | **+0.0310** | 0.0000 | **+0.0210** | **+0.0183** | **+0.0133** |
| **destroyed** | 6-ch | 0.8035 | 0.9704 | 0.8791 | 0.9926 | 0.9717 |
| | 9-ch | 0.7806 | 0.9746 | 0.8669 | 0.9919 | 0.9670 |
| | delta | -0.0229 | +0.0042 | -0.0122 | -0.0007 | -0.0047 |

#### Confusion Matrix — 9-ch (rows=true, cols=pred: no / minor / major / dest)
```
no-damage  [6356,  51,  19, 379]   (6-ch: [6411, 45, 21, 328])
minor      [  10,  31,   0,   6]   (6-ch: [  14, 28,  0,   5])
major      [   1,   0,  39,   4]   (6-ch: [   1,  0, 39,   4])
destroyed  [  30,   4,   2,1384]   (6-ch: [  33,  6,  3,1378])
```
Key: minor correct 28→31 (+3), no-damage→destroyed spill 328→379 (+51).

**condaug5 failed**: Class-conditional augmentation (3 seeds, `--aug_rotate90 0.5 --aug_class_conditional 1 --aug_color_jitter_indep 0.3`) reached only 0.4930. OOM at epoch 26 (one seed), best checkpoints already saved. No cross-ensemble warranted.

Key checkpoints: `models/ppd5_s{1,2,3}/best.pt`
Key CSV: `reports/fusion/cnn_probs_ppd5_tta4.csv`
Full eval report: `reports/eval_ppd5_tta4.txt`

---

### Round 22 — τ-normalization (Post-processing, no retrain)

**Hypothesis**: PPD5 final-FC weight norms are imbalanced — minor/major rows have ~2× larger norm than no-damage/destroyed (sampler oversampling inflates minority weight magnitudes). τ-norm rescales: `W_row /= ||W_row||^τ`.

**Val sweep** (TTA-4 calibrated, 11,369 val buildings):

| tau | val macro_F1 | val f1_minor | val f1_major |
|---|---|---|---|
| 0.0 (argmax) | 0.7689 | 0.5593 | 0.7110 |
| 0.5 | 0.7896 | 0.6092 | 0.7429 |
| 1.1 (best) | **0.8001** | **0.6486** | **0.7466** |
| 1.5 | 0.7895 | 0.6479 | 0.7076 |

Interior optimum at τ=1.1. FC weight norms: no-damage≈0.86, minor≈1.76, major≈1.80, destroyed≈0.86 (per seed). Max/min ratio 2.42×.

**Test result (τ=1.1, TTA-4)**:

| Metric | PPD5 baseline | τ=1.1 | Δ |
|---|---|---|---|
| macro_F1 | 0.7615 | **0.7738** | +0.012 |
| f1_minor | 0.4662 | **0.5047** | +0.038 |
| f1_major | 0.7500 | **0.7619** | +0.012 |
| f1_dest | 0.8669 | 0.8638 | −0.003 |
| ROC-AUC | 0.9708 | **0.9727** | +0.002 |
| minor precision | 0.3605 | **0.4500** | +0.090 |
| minor recall | 0.6596 | 0.5745 | −0.085 |

Bootstrap 90% CI (1000 resamples, paired): f1_minor baseline [0.371, 0.556], τ=1.1 [0.400, 0.600] — **overlapping CIs** (within ±0.05 noise floor for 47 test minor buildings). Gains are real by point estimate but not statistically significant at 90% confidence.

**Key findings**:
- τ-norm is NOT the bottleneck fix (FC norms are imbalanced but gain is limited). f1_minor 0.505 < 0.55 target.
- Threshold optimization confirmed dead end for PPD5 (same as Round 20 for 6-ch model).
- τ=1.1 is the new best by point estimate. Use `--tau 1.1` with `export_cnn_probs.py` for all future PPD5 exports.
- **Phase 2 triggered**: proceed to Balanced Softmax retraining.

New scripts: `scripts/tune_tau_norm.py`, `scripts/bootstrap_ci.py`
Modified: `scripts/export_val_logits.py` (PPD support), `scripts/export_cnn_probs.py` (--tau flag)
Key CSVs: `reports/fusion/cnn_probs_ppd5_tau1.100.csv`

---

## Skipped Approaches — Why

### Semantic Segmentation — SKIP
Top teams did pixel-level segmentation on full 1024×1024 tiles with polygon masks.
We do crop-level classification on pre-cropped building bboxes (oracle polygons).
Switching requires: rasterize WKT labels → pixel masks, retrain on full tiles, rewrite entire pipeline.
That is a full restart. Our oracle-crop approach already bypasses the localization problem.

### Pseudolabeling — SKIP
Requires unlabeled data. xBD is fully labeled. No external satellite imagery available.
Pseudolabeling our own 8,316 buildings would just amplify existing errors on the same distribution.

### 12-Model Ensemble — SKIP
Diminishing returns: going from 3→12 seeds typically gains <0.005 macro F1.
Bottleneck is not ensemble variance — it is that val has only 18 minor + 6 major buildings.
That noise floor cannot be fixed by more ensemble members.

---

## Completed Experiments (do not repeat)

### Round 12 — Loss / Sampler / Size / Aug / Data experiments
- focal_g2 + sampler: COLLAPSED (double-boost)
- focal_g1 + sampler: COLLAPSED
- quota sampler: 0.512 (below baseline)
- logit_adj: 0.507
- smooth01: 0.513
- size192: 0.541 with TTA-4 (FREE upgrade — no retrain needed)
- geom_tta4: 0.526 (high variance)
- size192_geom_tta4 combo: 0.504 (negative interaction)
- expanded_data (22k official train): 0.512 (same imbalance ratio, no gain)
- expanded_tta4: 0.516 (marginal)

### Round 16 — Confusion-Aware Loss
- confusion_loss (off-diagonal penalty matrix): 0.6430 (−11.18 pts vs 0.7548 scratch CNN)

### VLM Integration — CLOSED (Round 20)
All VLM strategies on full test set fail to beat CNN baseline (0.7548). 191-sample results
were misleading (stratified sample ≠ real distribution). Do not reopen VLM experiments.

### VLM Integration — Round 17 results
Diff overlay broke the prior VLM ceiling. See Round 17 results above.

### Round 16 — Confusion-Aware Loss
- confusion_loss (off-diagonal penalty matrix): 0.6430 (−11.18 pts vs 0.7548 scratch CNN)

---

## Key Rules
- Focal loss must NOT be combined with WeightedRandomSampler (double-boost = collapse)
- Dataset expansion only helps if extra data has better class balance (xBD official train does not)
- PR-AUC is the correct minority-class metric here, not ROC-AUC (inflated by easy no-damage negatives)
- Report macro F1 as primary metric; accuracy is misleading at 90% no-damage
- Do not report VLM results as headline benchmark results

<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **Benchmark-Model-xView2** (6400 symbols, 7568 relationships, 68 execution flows). Use the GitNexus MCP tools to understand code, assess impact, and navigate safely.

> If any GitNexus tool warns the index is stale, run `npx gitnexus analyze` in terminal first.

## Always Do

- **MUST run impact analysis before editing any symbol.** Before modifying a function, class, or method, run `gitnexus_impact({target: "symbolName", direction: "upstream"})` and report the blast radius (direct callers, affected processes, risk level) to the user.
- **MUST run `gitnexus_detect_changes()` before committing** to verify your changes only affect expected symbols and execution flows.
- **MUST warn the user** if impact analysis returns HIGH or CRITICAL risk before proceeding with edits.
- When exploring unfamiliar code, use `gitnexus_query({query: "concept"})` to find execution flows instead of grepping. It returns process-grouped results ranked by relevance.
- When you need full context on a specific symbol — callers, callees, which execution flows it participates in — use `gitnexus_context({name: "symbolName"})`.

## When Debugging

1. `gitnexus_query({query: "<error or symptom>"})` — find execution flows related to the issue
2. `gitnexus_context({name: "<suspect function>"})` — see all callers, callees, and process participation
3. `READ gitnexus://repo/Benchmark-Model-xView2/process/{processName}` — trace the full execution flow step by step
4. For regressions: `gitnexus_detect_changes({scope: "compare", base_ref: "main"})` — see what your branch changed

## When Refactoring

- **Renaming**: MUST use `gitnexus_rename({symbol_name: "old", new_name: "new", dry_run: true})` first. Review the preview — graph edits are safe, text_search edits need manual review. Then run with `dry_run: false`.
- **Extracting/Splitting**: MUST run `gitnexus_context({name: "target"})` to see all incoming/outgoing refs, then `gitnexus_impact({target: "target", direction: "upstream"})` to find all external callers before moving code.
- After any refactor: run `gitnexus_detect_changes({scope: "all"})` to verify only expected files changed.

## Never Do

- NEVER edit a function, class, or method without first running `gitnexus_impact` on it.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis.
- NEVER rename symbols with find-and-replace — use `gitnexus_rename` which understands the call graph.
- NEVER commit changes without running `gitnexus_detect_changes()` to check affected scope.

## Tools Quick Reference

| Tool | When to use | Command |
|------|-------------|---------|
| `query` | Find code by concept | `gitnexus_query({query: "auth validation"})` |
| `context` | 360-degree view of one symbol | `gitnexus_context({name: "validateUser"})` |
| `impact` | Blast radius before editing | `gitnexus_impact({target: "X", direction: "upstream"})` |
| `detect_changes` | Pre-commit scope check | `gitnexus_detect_changes({scope: "staged"})` |
| `rename` | Safe multi-file rename | `gitnexus_rename({symbol_name: "old", new_name: "new", dry_run: true})` |
| `cypher` | Custom graph queries | `gitnexus_cypher({query: "MATCH ..."})` |

## Impact Risk Levels

| Depth | Meaning | Action |
|-------|---------|--------|
| d=1 | WILL BREAK — direct callers/importers | MUST update these |
| d=2 | LIKELY AFFECTED — indirect deps | Should test |
| d=3 | MAY NEED TESTING — transitive | Test if critical path |

## Resources

| Resource | Use for |
|----------|---------|
| `gitnexus://repo/Benchmark-Model-xView2/context` | Codebase overview, check index freshness |
| `gitnexus://repo/Benchmark-Model-xView2/clusters` | All functional areas |
| `gitnexus://repo/Benchmark-Model-xView2/processes` | All execution flows |
| `gitnexus://repo/Benchmark-Model-xView2/process/{name}` | Step-by-step execution trace |

## Self-Check Before Finishing

Before completing any code modification task, verify:
1. `gitnexus_impact` was run for all modified symbols
2. No HIGH/CRITICAL risk warnings were ignored
3. `gitnexus_detect_changes()` confirms changes match expected scope
4. All d=1 (WILL BREAK) dependents were updated

## Keeping the Index Fresh

After committing code changes, the GitNexus index becomes stale. Re-run analyze to update it:

```bash
npx gitnexus analyze
```

If the index previously included embeddings, preserve them by adding `--embeddings`:

```bash
npx gitnexus analyze --embeddings
```

To check whether embeddings exist, inspect `.gitnexus/meta.json` — the `stats.embeddings` field shows the count (0 means no embeddings). **Running analyze without `--embeddings` will delete any previously generated embeddings.**

> Claude Code users: A PostToolUse hook handles this automatically after `git commit` and `git merge`.

## CLI

| Task | Read this skill file |
|------|---------------------|
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
