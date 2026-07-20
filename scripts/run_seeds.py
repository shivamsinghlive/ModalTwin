"""Multi-seed runner for ModalTwin.

Runs the full train+eval pipeline with multiple random seeds and reports
mean ± std for each metric, to assess result stability.

Usage:
    python scripts/run_seeds.py --config configs/default.yaml
    python scripts/run_seeds.py --config configs/default.yaml --seeds 0 1 2 3 4

For each seed the script:
    1. Loads the base config and overrides `seed`.
    2. Runs the full inline pipeline (same steps as train.py):
           make_synthetic / make_ptbxl -> ModalTwin -> Trainer.fit()
           -> cross_modal_consistency_real -> tstr_score
    3. Collects: consistency_gap, tstr_auc, trtr_tstr_gap.

After all seeds, prints:

    === Multi-seed results (n=3) ===
      consistency_gap : 0.XXX ± 0.XXX
      tstr_auc        : 0.XXX ± 0.XXX
      trtr_tstr_gap   : 0.XXX ± 0.XXX

Saves detailed results to:
    results/multiseed_<timestamp>/summary.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from datetime import datetime

import numpy as np

# Allow running from repo root without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modaltwin.data.synthetic import make_synthetic
from modaltwin.eval.consistency import cross_modal_consistency_real
from modaltwin.eval.tstr import tstr_score
from modaltwin.models.modaltwin import ModalTwin
from modaltwin.training.trainer import Trainer
from modaltwin.utils import load_config, set_seed


def _load_ptbxl(cfg, seed):
    from modaltwin.data.ptbxl import make_ptbxl
    return make_ptbxl(cfg, seed=seed)


def _load_symile(cfg, seed):
    from modaltwin.data.symile import make_symile
    return make_symile(cfg, seed=seed)


LOADERS = {
    "synthetic": lambda cfg, seed: make_synthetic(cfg, seed=seed),
    "ptbxl":     _load_ptbxl,
    "symile":    _load_symile,
}

METRICS = ["consistency_gap", "tstr_auc", "trtr_tstr_gap"]


# ──────────────────────────────────────────────── inline training helper

def _run_one_seed(cfg: dict) -> dict:
    """Run the full ModalTwin pipeline for the given (already-overridden) config.

    Parameters
    ----------
    cfg:
        A deep-copied config dict with `seed` already set to the desired value.

    Returns
    -------
    dict with keys: consistency_gap, tstr_auc, trtr_tstr_gap
    """
    seed = cfg["seed"]
    set_seed(seed)
    device = cfg["device"]

    source = cfg["data"]["source"]
    if source not in LOADERS:
        raise NotImplementedError(
            f"data.source='{source}' not implemented. Available: {list(LOADERS.keys())}"
        )

    train_ds, val_ds = LOADERS[source](cfg["data"], seed)

    model = ModalTwin(cfg["data"], cfg["model"])
    Trainer(model, train_ds, val_ds, cfg["train"], device=device).fit()

    cons = cross_modal_consistency_real(model, val_ds, n=cfg["eval"]["n_generate"], device=device)
    tstr = tstr_score(model, train_ds, val_ds, feature="ehr", device=device)

    return {
        "consistency_gap": cons["gap"],
        "tstr_auc":        tstr.get("tstr", float("nan")),
        "trtr_tstr_gap":   tstr.get("gap",  float("nan")),
    }


# ──────────────────────────────────────────────── aggregation helpers

def _mean_std(values: list[float]) -> tuple[float, float]:
    """Return (mean, std) ignoring NaN entries."""
    valid = [v for v in values if v == v]   # NaN != NaN
    if not valid:
        return float("nan"), float("nan")
    arr = np.array(valid, dtype=float)
    return float(arr.mean()), float(arr.std())


def _print_summary(per_seed: list[dict], seeds: list[int]) -> None:
    n = len(per_seed)
    print(f"\n=== Multi-seed results (n={n}) ===")
    for metric in METRICS:
        vals = [r[metric] for r in per_seed]
        mean, std = _mean_std(vals)
        if mean != mean:   # NaN
            print(f"  {metric:<20}: N/A")
        else:
            print(f"  {metric:<20}: {mean:.3f} ± {std:.3f}")
    print()


# ──────────────────────────────────────────────── main

def main():
    ap = argparse.ArgumentParser(description="ModalTwin multi-seed runner")
    ap.add_argument("--config", default="configs/default.yaml",
                    help="Path to base config YAML")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="List of random seeds to run (default: 0 1 2)")
    args = ap.parse_args()

    base_cfg = load_config(args.config)
    seeds = args.seeds

    print(f"Running ModalTwin with seeds: {seeds}")
    print(f"Config: {args.config}")

    per_seed_results: list[dict] = []

    for seed in seeds:
        print(f"\n{'='*60}")
        print(f" Seed {seed}")
        print(f"{'='*60}")

        try:
            cfg = copy.deepcopy(base_cfg)
            cfg["seed"] = seed

            metrics = _run_one_seed(cfg)

            print(
                f"  -> consistency_gap={metrics['consistency_gap']:.4f}  "
                f"tstr_auc={metrics['tstr_auc']:.4f}  "
                f"trtr_tstr_gap={metrics['trtr_tstr_gap']:.4f}"
            )

        except Exception as exc:
            print(f"  [ERROR] seed={seed} failed: {exc}")
            metrics = {m: float("nan") for m in METRICS}

        per_seed_results.append({"seed": seed, **metrics})

    # ── Summary output ───────────────────────────────────────────────────────
    _print_summary(per_seed_results, seeds)

    # ── Aggregates ───────────────────────────────────────────────────────────
    aggregates = {}
    for metric in METRICS:
        vals = [r[metric] for r in per_seed_results]
        mean, std = _mean_std(vals)
        aggregates[metric] = {"mean": mean, "std": std}

    # ── Save JSON ────────────────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("results", f"multiseed_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    payload = {
        "config":      args.config,
        "timestamp":   ts,
        "seeds":       seeds,
        "per_seed":    per_seed_results,
        "aggregates":  aggregates,
    }
    out_path = os.path.join(out_dir, "summary.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Results saved -> {out_path}")


if __name__ == "__main__":
    main()
