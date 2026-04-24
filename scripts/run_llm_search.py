#!/usr/bin/env python3
"""
LLM-guided autonomous hyperparameter search for xView2 damage classification.

Uses GPT-4o-mini (OpenAI) as primary reasoning engine, falls back to Ollama
(llava:7b local), then rule-based proposals if both unavailable.
API key loaded from .env file automatically.

Usage:
  python scripts/run_llm_search.py                  # 100 attempts, GPT-4o-mini guided
  python scripts/run_llm_search.py --max_runs 50
  python scripts/run_llm_search.py --no_llm         # rule-based only
  python scripts/run_llm_search.py --dry_run        # print commands, no training
  python scripts/run_llm_search.py --resume         # skip already-logged run_ids

Outputs:
  reports/llm_search/search_log.jsonl   — one JSON line per attempt (includes LLM rationale)
  models/llm_search/<run_id>/best.pt    — kept only if improved
  runs/<run_id>/                        — kept only if improved

Starting point: best known config (fema3 winner, macro_F1=0.6739 at 10ep proxy).
Target: improve damaged-class F1 (currently 0.211) without hurting destroyed (0.873).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

try:
    import requests as _requests
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False

try:
    from openai import OpenAI as _OpenAI
    _HAS_OPENAI = True
except ImportError:
    _HAS_OPENAI = False

# ---------------------------------------------------------------------------
PROJECT_ROOT    = Path(__file__).resolve().parent.parent
OLLAMA_URL      = "http://localhost:11434/api/generate"
OLLAMA_MODEL    = "llava:7b"
OPENAI_MODEL    = "gpt-4o-mini"
_SEARCH_EPOCHS  = 15          # increased from 10 — winner peaked at epoch 16
_FIXED_INDEX    = "data/processed/index.csv"
_FIXED_MODEL    = "six_channel"
LOG_DIR         = PROJECT_ROOT / "reports" / "llm_search"
LOG_PATH        = LOG_DIR / "search_log.jsonl"

# ---------------------------------------------------------------------------
# Search space — expanded with new dimensions vs run_autosearch.py
# ---------------------------------------------------------------------------
SEARCH_SPACE: dict[str, list] = {
    "size":              [128],                        # 256 causes 6x slowdown on GTX 1650
    "use_sampler":       [0, 1],
    "weight_mode":       ["none", "normalized_invfreq", "capped_floored"],
    "damaged_weight":    [1.0, 2.0, 3.0, 5.0],       # boost for fema3 damaged class
    "destroyed_weight":  [1.0, 1.5, 2.0, 3.0],       # boost for destroyed class
    "label_smoothing":   [0.0, 0.05, 0.1, 0.15],
    "aug_color_jitter_indep": [0.0, 0.1, 0.2, 0.3],
    "loss":              ["ce", "focal"],
    "lr":                ["1e-3", "3e-4", "1e-4", "5e-5"],
    "batch":             [16, 32],
    "label_remap":       ["fema3"],                   # focus on fema3 (known winner)
}

# Known best config from autosearch — starting threshold calibration run
BASELINE_CONFIG: dict[str, object] = {
    "size":                   128,
    "use_sampler":            0,
    "weight_mode":            "normalized_invfreq",
    "damaged_weight":         1.0,
    "destroyed_weight":       1.0,
    "label_smoothing":        0.0,
    "aug_color_jitter_indep": 0.1,
    "loss":                   "ce",
    "lr":                     "1e-4",
    "batch":                  16,
    "label_remap":            "fema3",
}

# Known best full-run metrics (autosearch_winner_30ep, epoch 16)
KNOWN_BEST_METRICS = {
    "macro_f1":   0.6739,
    "f1_intact":  0.9382,   # fema3 class 0
    "f1_damaged": 0.2105,   # fema3 class 1 (merged minor+major) ← weak
    "f1_dest":    0.8730,   # fema3 class 2 (destroyed) ← good
    "prec_damaged": 0.1538,
    "rec_damaged":  0.3333,
}


# ---------------------------------------------------------------------------
# LLM backend helpers — GPT-4o-mini primary, Ollama fallback
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict | None:
    """Extract the first JSON object from a string."""
    if not text:
        return None
    start = text.find("{")
    end   = text.rfind("}") + 1
    if start == -1 or end == 0:
        return None
    try:
        return json.loads(text[start:end])
    except Exception:
        return None


def _ask_openai(prompt: str) -> str | None:
    """Call GPT-4o-mini. Returns response text or None on failure."""
    if not _HAS_OPENAI:
        return None
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        return None
    try:
        client = _OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content":
                    "You are an ML research assistant. Respond with valid JSON only, no other text."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=600,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"  [OpenAI error] {e}")
        return None


def _ask_ollama(prompt: str, timeout: int = 120) -> str | None:
    """Call Ollama llava:7b. Returns response text or None on failure."""
    if not _HAS_REQUESTS:
        return None
    try:
        r = _requests.get("http://localhost:11434/api/tags", timeout=3)
        if r.status_code != 200:
            return None
    except Exception:
        return None
    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 512},
    }
    try:
        r = _requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        return r.json().get("response", "").strip()
    except Exception:
        return None


def _call_llm(prompt: str) -> tuple[str | None, str]:
    """Try GPT-4o-mini first, then Ollama. Returns (response_text, source_name)."""
    text = _ask_openai(prompt)
    if text:
        return text, "gpt-4o-mini"
    text = _ask_ollama(prompt)
    if text:
        return text, "ollama/llava:7b"
    return None, "none"


# ---------------------------------------------------------------------------
# LLM proposal
# ---------------------------------------------------------------------------

def _build_prompt(search_history: list[dict], attempt: int) -> str:
    recent = search_history[-5:] if len(search_history) >= 5 else search_history
    recent_str = json.dumps([
        {
            "attempt": r["attempt"],
            "outcome": r["outcome"],
            "macro_f1": r.get("best_epoch_f1"),
            "config": r.get("config", {}),
            "rationale": r.get("llm_rationale", ""),
        }
        for r in recent
    ], indent=2)

    space_str = json.dumps({k: v for k, v in SEARCH_SPACE.items()}, indent=2)

    return f"""You are an ML research assistant. Help improve a satellite image damage classification model.

TASK: Classify buildings after wildfire disasters into 3 categories (fema3 remap):
  - Class 0: intact (no-damage) — 5738 training examples, easy class
  - Class 1: damaged (minor+major merged) — 67 training examples, HARD (rare)
  - Class 2: destroyed — 1043 training examples, medium

CURRENT BEST RESULT (30-epoch full run, autosearch winner):
  macro_F1 = 0.6739
  intact F1 = 0.938  (precision=0.952, recall=0.925)  ← GOOD
  damaged F1 = 0.211  (precision=0.154, recall=0.333)  ← WEAK (main target)
  destroyed F1 = 0.873  (precision=0.871, recall=0.875)  ← GOOD, preserve this

PROBLEM: damaged class F1 is only 0.211.
  - Low precision (0.154): too many false positives (model thinks intact→damaged)
  - Low recall (0.333): misses 2/3 of actual damaged buildings
  - Root cause: only 67 training examples vs 5738 intact

RECENT ATTEMPTS (last {len(recent)}):
{recent_str}

AVAILABLE CONFIG OPTIONS:
{space_str}

YOUR JOB: Propose the next experiment to improve damaged F1 without hurting destroyed F1.
Think about: weight boosting, sampler strategy, label smoothing, augmentation, learning rate.

Respond with ONLY a JSON object (no other text):
{{
  "rationale": "one sentence explaining your reasoning",
  "config": {{
    "size": <int>,
    "use_sampler": <0 or 1>,
    "weight_mode": <str>,
    "damaged_weight": <float>,
    "destroyed_weight": <float>,
    "label_smoothing": <float>,
    "aug_color_jitter_indep": <float>,
    "loss": <str>,
    "lr": <str>,
    "batch": <int>,
    "label_remap": "fema3"
  }}
}}"""


def propose_llm(search_history: list[dict], attempt: int,
                rng: random.Random) -> tuple[dict, str, str]:
    """
    Returns (config, rationale, source) where source is 'gpt-4o-mini'/'ollama'/etc.
    """
    prompt   = _build_prompt(search_history, attempt)
    response, llm_source = _call_llm(prompt)
    if response:
        parsed   = _extract_json(response or "")
        if parsed and "config" in parsed:
            cfg = parsed["config"]
            valid = True
            for k, choices in SEARCH_SPACE.items():
                if k not in cfg:
                    valid = False; break
                val = cfg[k]
                if val in choices:
                    continue  # exact match — done
                # Try to snap to nearest valid choice by numeric distance
                try:
                    val_f = float(val)
                    # choices may be strings like "1e-4" or numbers
                    def _to_f(c):
                        try: return float(c)
                        except: return None
                    scored = [(abs(_to_f(c) - val_f), c) for c in choices if _to_f(c) is not None]
                    if scored:
                        cfg[k] = min(scored, key=lambda x: x[0])[1]
                    else:
                        valid = False; break
                except Exception:
                    valid = False; break
            if valid:
                rationale = parsed.get("rationale", "LLM proposal")
                return cfg, rationale, llm_source

    # --- Rule-based fallback ---
    return _rule_based_proposal(search_history, rng)


def _rule_based_proposal(history: list[dict], rng: random.Random
                         ) -> tuple[dict, str, str]:
    """Targeted rule-based proposals based on known failure modes."""
    kept = [r for r in history if r.get("outcome") == "kept"]
    best_cfg = kept[-1]["config"] if kept else BASELINE_CONFIG.copy()

    # Rule 1: if recent kept runs all use fema3, keep exploring damaged_weight
    tried_dmg_weights = {r["config"].get("damaged_weight", 1.0)
                         for r in history[-10:] if r.get("config")}
    untried = [w for w in SEARCH_SPACE["damaged_weight"] if w not in tried_dmg_weights]
    if untried and rng.random() < 0.4:
        cfg = best_cfg.copy()
        cfg["damaged_weight"] = rng.choice(untried)
        cfg["label_remap"] = "fema3"
        return cfg, f"rule: try untried damaged_weight={cfg['damaged_weight']}", "rule"

    # Rule 2: try sampler=1 with fema3 (winner used sampler=0)
    sampler_fema3_tried = any(
        r.get("config", {}).get("use_sampler") == 1 and
        r.get("config", {}).get("label_remap") == "fema3"
        for r in history[-15:]
    )
    if not sampler_fema3_tried and rng.random() < 0.3:
        cfg = best_cfg.copy()
        cfg["use_sampler"] = 1
        cfg["label_remap"] = "fema3"
        return cfg, "rule: try sampler=1 with fema3 (winner used sampler=0)", "rule"

    # Rule 3: try label_smoothing > 0 to reduce overconfident no-damage predictions
    tried_smoothing = {r["config"].get("label_smoothing", 0.0)
                       for r in history[-10:] if r.get("config")}
    untried_smooth = [s for s in SEARCH_SPACE["label_smoothing"]
                      if s > 0 and s not in tried_smoothing]
    if untried_smooth and rng.random() < 0.3:
        cfg = best_cfg.copy()
        cfg["label_smoothing"] = rng.choice(untried_smooth)
        cfg["label_remap"] = "fema3"
        return cfg, f"rule: label_smoothing={cfg['label_smoothing']} to reduce false positives", "rule"

    # Default: random sample
    cfg = {k: rng.choice(v) for k, v in SEARCH_SPACE.items()}
    return cfg, "random sample", "random"


# ---------------------------------------------------------------------------
# Training helpers (same pattern as run_autosearch.py)
# ---------------------------------------------------------------------------

def build_command(run_id: str, seed: int, cfg: dict,
                  out_dir: str) -> list[str]:
    return [
        sys.executable, "scripts/train_damage.py",
        "--index_csv",              _FIXED_INDEX,
        "--model_type",             _FIXED_MODEL,
        "--epochs",                 str(_SEARCH_EPOCHS),
        "--run_id",                 run_id,
        "--out_dir",                out_dir,
        "--seed",                   str(seed),
        "--size",                   str(cfg["size"]),
        "--use_sampler",            str(cfg["use_sampler"]),
        "--weight_mode",            str(cfg["weight_mode"]),
        "--damaged_weight",         str(cfg["damaged_weight"]),
        "--destroyed_weight",       str(cfg["destroyed_weight"]),
        "--label_smoothing",        str(cfg["label_smoothing"]),
        "--aug_color_jitter_indep", str(cfg["aug_color_jitter_indep"]),
        "--loss",                   str(cfg["loss"]),
        "--lr",                     str(cfg["lr"]),
        "--batch",                  str(cfg["batch"]),
        "--label_remap",            str(cfg["label_remap"]),
        "--crops_dir",              "data/processed/crops_oracle",
    ]


def read_best_f1(run_id: str) -> float | None:
    path = PROJECT_ROOT / "runs" / run_id / "val_metrics.jsonl"
    if not path.exists():
        return None
    try:
        best = None
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                val = json.loads(line).get("macro_f1")
                if val is not None:
                    best = val if best is None else max(best, float(val))
        return best
    except Exception:
        return None


def is_crashed(run_id: str, returncode: int, out_dir: str) -> tuple[bool, str]:
    if returncode != 0:
        return True, f"returncode={returncode}"
    metrics = PROJECT_ROOT / "runs" / run_id / "val_metrics.jsonl"
    if not metrics.exists():
        return True, "val_metrics.jsonl missing"
    if metrics.stat().st_size == 0:
        return True, "val_metrics.jsonl empty"
    best_pt = PROJECT_ROOT / out_dir / "best.pt"
    if not best_pt.exists():
        return True, "best.pt missing"
    return False, ""


def wipe_run(run_id: str, out_dir: str) -> None:
    for d in (PROJECT_ROOT / "runs" / run_id, PROJECT_ROOT / out_dir):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


def load_logged_ids() -> set[str]:
    ids: set[str] = set()
    if not LOG_PATH.exists():
        return ids
    with LOG_PATH.open() as f:
        for line in f:
            try:
                ids.add(json.loads(line.strip())["run_id"])
            except Exception:
                pass
    return ids


def load_history() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    records = []
    with LOG_PATH.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def append_log(record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")


def print_top_k(k: int = 5) -> None:
    records = load_history()
    kept = sorted(
        [r for r in records if r.get("outcome") == "kept"],
        key=lambda r: r.get("best_epoch_f1", 0.0),
        reverse=True,
    )
    print(f"\n{'='*70}")
    print(f"TOP {min(k, len(kept))} CONFIGS (by {_SEARCH_EPOCHS}-epoch val macro_F1):")
    print(f"{'='*70}")
    for i, r in enumerate(kept[:k], 1):
        f1  = r.get("best_epoch_f1", 0.0)
        rid = r.get("run_id", "?")
        src = r.get("proposal_source", "?")
        rat = r.get("llm_rationale", "")
        cfg = r.get("config", {})
        print(f"\n#{i}  F1={f1:.4f}  run_id={rid}  source={src}")
        if rat:
            print(f"     rationale: {rat}")
        for key, val in sorted(cfg.items()):
            print(f"     {key:30s} = {val}")
    if not kept:
        print("  (no runs kept yet)")
    print(f"{'='*70}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="LLM-guided hyperparameter search for xView2 damage classifier"
    )
    p.add_argument("--max_runs",  type=int,   default=100)
    p.add_argument("--best_f1",   type=float, default=0.6421,
                   help="Starting threshold (default: autosearch 10-epoch best)")
    p.add_argument("--dry_run",   action="store_true")
    p.add_argument("--resume",    action="store_true")
    p.add_argument("--no_llm",    action="store_true",
                   help="Skip Ollama entirely, use rule-based proposals only")
    p.add_argument("--top_seed",  type=int, default=1337)
    args = p.parse_args()

    # Check LLM availability
    use_llm = not args.no_llm
    llm_label = "rule-based"
    if use_llm:
        openai_key = os.environ.get("OPENAI_API_KEY", "")
        if _HAS_OPENAI and openai_key:
            llm_label = f"gpt-4o-mini (OpenAI)"
            print(f"[LLM] GPT-4o-mini ready via OpenAI API")
        else:
            # try Ollama fallback
            try:
                r = _requests.get("http://localhost:11434/api/tags", timeout=3)
                if r.status_code == 200:
                    llm_label = f"ollama/{OLLAMA_MODEL}"
                    print(f"[LLM] Ollama fallback: {OLLAMA_MODEL}")
                else:
                    use_llm = False
            except Exception:
                use_llm = False
            if not use_llm:
                print("[LLM] No LLM available — falling back to rule-based")

    print(f"\n{'='*70}")
    print(f"LLM SEARCH — xView2 damage classifier")
    print(f"  Max runs    : {args.max_runs}")
    print(f"  Epochs/run  : {_SEARCH_EPOCHS}")
    print(f"  Start best  : {args.best_f1:.4f}")
    print(f"  LLM mode    : {llm_label if use_llm else 'rule-based'}")
    print(f"  Dry run     : {args.dry_run}")
    print(f"  Resume      : {args.resume}")
    print(f"  Log         : {LOG_PATH}")
    print(f"{'='*70}\n")

    rng         = random.Random(args.top_seed)
    best_f1     = args.best_f1
    best_run_id : str | None = None
    skipped_ids = load_logged_ids() if args.resume else set()
    history     = load_history() if args.resume else []

    n_kept = n_crashed = n_llm = n_rule = n_random = 0
    attempt = 0

    while attempt < args.max_runs:
        run_seed = rng.randint(0, 10_000_000)
        run_id   = f"llmsearch_{attempt:04d}_s{run_seed}"
        out_dir  = f"models/llm_search/{run_id}"

        if run_id in skipped_ids:
            print(f"[{attempt:04d}] SKIP (resumed): {run_id}")
            attempt += 1
            continue

        # --- Propose config ---
        if attempt == 0:
            cfg, rationale, source = BASELINE_CONFIG.copy(), "baseline calibration", "baseline"
        elif use_llm:
            cfg, rationale, source = propose_llm(history, attempt, rng)
        else:
            cfg, rationale, source = _rule_based_proposal(history, rng)

        cmd = build_command(run_id, run_seed, cfg, out_dir)

        print(f"\n[{attempt:04d}/{args.max_runs}] {run_id}  [{source}]")
        print(f"  rationale: {rationale}")
        print(f"  config   : { {k: cfg[k] for k in sorted(cfg)} }")

        if args.dry_run:
            attempt += 1
            continue

        # --- Run ---
        t0      = time.time()
        result  = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        elapsed = time.time() - t0

        # --- Crash check ---
        crashed, crash_reason = is_crashed(run_id, result.returncode, out_dir)
        if crashed:
            print(f"  CRASH: {crash_reason}  ({elapsed:.0f}s)")
            wipe_run(run_id, out_dir)
            record = {
                "run_id": run_id, "attempt": attempt, "seed": run_seed,
                "outcome": "crash", "crash_reason": crash_reason,
                "elapsed_s": round(elapsed, 1), "config": cfg,
                "best_epoch_f1": None, "global_best_f1": round(best_f1, 5),
                "proposal_source": source, "llm_rationale": rationale,
            }
            append_log(record)
            history.append(record)
            n_crashed += 1
            attempt += 1
            continue

        # --- Read metric ---
        epoch_f1 = read_best_f1(run_id)
        if epoch_f1 is None:
            print(f"  DISCARD: could not read macro_f1  ({elapsed:.0f}s)")
            wipe_run(run_id, out_dir)
            attempt += 1
            continue

        print(f"  macro_F1={epoch_f1:.4f}  best_so_far={best_f1:.4f}  "
              f"({elapsed:.0f}s)  [{source}]")

        # --- Keep or wipe ---
        if epoch_f1 > best_f1:
            best_f1     = epoch_f1
            best_run_id = run_id
            outcome     = "kept"
            n_kept     += 1
            print(f"  *** NEW BEST: {best_f1:.4f}  ({run_id}) [{source}] ***")
        else:
            outcome = "discarded"
            wipe_run(run_id, out_dir)

        if source == "llm":    n_llm    += 1
        elif source == "rule": n_rule   += 1
        else:                  n_random += 1

        record = {
            "run_id": run_id, "attempt": attempt, "seed": run_seed,
            "outcome": outcome,
            "best_epoch_f1": round(epoch_f1, 5),
            "global_best_f1": round(best_f1, 5),
            "elapsed_s": round(elapsed, 1),
            "config": cfg,
            "proposal_source": source,
            "llm_rationale": rationale,
        }
        append_log(record)
        history.append(record)
        attempt += 1

    # --- Summary ---
    print(f"\n{'='*70}")
    print(f"LLM SEARCH COMPLETE")
    print(f"  Attempts : {attempt}")
    print(f"  Kept     : {n_kept}")
    print(f"  Crashed  : {n_crashed}")
    print(f"  LLM      : {n_llm} proposals")
    print(f"  Rule     : {n_rule} proposals")
    print(f"  Random   : {n_random} proposals")
    print(f"  Best F1  : {best_f1:.4f}  ({best_run_id or 'none'})")
    print(f"  Log      : {LOG_PATH}")
    print(f"{'='*70}")
    print_top_k(5)

    if best_run_id:
        print("To promote winner to 30 epochs, check the config above and run:")
        print("  python scripts/train_damage.py --epochs 30 --run_id llm_winner_30ep \\")
        print("    --out_dir models/llm_winner  [+ config flags from top-1 above]")


if __name__ == "__main__":
    main()
