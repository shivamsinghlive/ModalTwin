"""Ablation study runner for ModalTwin.

Runs 4 configurations in sequence and prints a formatted comparison table:

    1. Full ModalTwin         -- config as-is
    2. No L_consistency       -- consistency_weight=0.0
    3. No modality dropout    -- modality_dropout=0.0
    4. No shared z (baseline) -- runs train_baseline.py as a subprocess

Each ModalTwin ablation (1-3) runs the full inline pipeline:
    make_synthetic / make_ptbxl -> ModalTwin -> Trainer.fit()
    -> cross_modal_consistency -> tstr_score

Results are printed as a table and saved to:
    results/ablations_<timestamp>/comparison.json

Usage:
    python scripts/run_ablations.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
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

# ──────────────────────────────────────────────── inline training helper

def _run_modaltwin(cfg: dict) -> dict:
    """Run the full ModalTwin pipeline inline and return collected metrics.

    Parameters
    ----------
    cfg:
        A deep-copied, possibly overridden config dict.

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

    # Use real-data single-modal consistency — not confounded by decoder quality
    cons = cross_modal_consistency_real(model, val_ds, n=500, device=device)
    tstr = tstr_score(model, train_ds, val_ds, feature="ehr", device=device)

    return {
        "consistency_gap": cons["gap"],
        "tstr_auc":        tstr.get("tstr", float("nan")),
        "trtr_tstr_gap":   tstr.get("gap",  float("nan")),
    }


def _run_baseline(config_path: str) -> dict:
    """Run train_baseline.py as a subprocess and parse its metrics.json output."""
    baseline_script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "train_baseline.py"
    )

    proc = subprocess.run(
        [sys.executable, baseline_script, "--config", config_path],
        capture_output=True,
        text=True,
    )

    if proc.returncode != 0:
        raise RuntimeError(
            f"train_baseline.py exited with code {proc.returncode}.\n"
            f"stderr: {proc.stderr[-2000:]}"
        )

    # Locate the metrics.json written by train_baseline.py.
    # The script prints: "  metrics saved -> results/baseline_<ts>/metrics.json"
    metrics_path = None
    for line in proc.stdout.splitlines():
        if "metrics saved ->" in line:
            metrics_path = line.split("->")[-1].strip()
            break

    if metrics_path is None or not os.path.exists(metrics_path):
        # Fall back: scan results/ for the newest baseline_* directory.
        results_root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
        )
        candidates = sorted(
            [d for d in os.listdir(results_root) if d.startswith("baseline_")],
            reverse=True,
        )
        if candidates:
            metrics_path = os.path.join(results_root, candidates[0], "metrics.json")

    if metrics_path and os.path.exists(metrics_path):
        with open(metrics_path) as f:
            data = json.load(f)
        # Prefer real-data metric; fall back to old generate-reencode key
        cons = data.get("consistency_real", data.get("consistency", {}))
        tstr_ehr = data.get("tstr_ehr", {})
        return {
            "consistency_gap": cons.get("gap", float("nan")),
            "tstr_auc":        tstr_ehr.get("tstr", float("nan")),
            "trtr_tstr_gap":   tstr_ehr.get("gap",  float("nan")),
        }

    # Could not read metrics — return NaN rather than crashing the table.
    return {
        "consistency_gap": float("nan"),
        "tstr_auc":        float("nan"),
        "trtr_tstr_gap":   float("nan"),
    }


# ──────────────────────────────────────────────── table rendering

def _fmt(v) -> str:
    if v != v or v is None:  # NaN check
        return "    N/A   "
    return f"  {v:7.4f} "


def _print_table(rows: list[dict]) -> None:
    col_w = {"Ablation": 28, "Consistency Gap": 17, "TSTR AUC": 12, "TRTR-TSTR Gap": 15}
    header = (
        f"| {'Ablation':<{col_w['Ablation']}} "
        f"| {'Consistency Gap':>{col_w['Consistency Gap']}} "
        f"| {'TSTR AUC':>{col_w['TSTR AUC']}} "
        f"| {'TRTR-TSTR Gap':>{col_w['TRTR-TSTR Gap']}} |"
    )
    sep = (
        f"| {'-'*col_w['Ablation']} "
        f"| {'-'*col_w['Consistency Gap']} "
        f"| {'-'*col_w['TSTR AUC']} "
        f"| {'-'*col_w['TRTR-TSTR Gap']} |"
    )
    print()
    print(header)
    print(sep)
    for r in rows:
        name = r["name"]
        cg   = r["metrics"]["consistency_gap"]
        auc  = r["metrics"]["tstr_auc"]
        gap  = r["metrics"]["trtr_tstr_gap"]

        def _cell(v, w):
            if v != v:  # NaN
                return f"{'N/A':>{w}}"
            return f"{v:{w}.4f}"

        print(
            f"| {name:<{col_w['Ablation']}} "
            f"| {_cell(cg,  col_w['Consistency Gap'])} "
            f"| {_cell(auc, col_w['TSTR AUC'])} "
            f"| {_cell(gap, col_w['TRTR-TSTR Gap'])} |"
        )
    print()


# ──────────────────────────────────────────────── main

def main():
    ap = argparse.ArgumentParser(description="ModalTwin ablation study runner")
    ap.add_argument("--config", default="configs/default.yaml",
                    help="Path to base config YAML")
    ap.add_argument("--epochs", type=int, default=None,
                    help="Override train.epochs (e.g. 15 for faster ablations)")
    ap.add_argument("--skip-full", action="store_true",
                    help="Skip the Full ModalTwin config (use existing checkpoint results)")
    args = ap.parse_args()

    config_path = args.config
    base_cfg = load_config(config_path)
    if args.epochs is not None:
        base_cfg["train"]["epochs"] = args.epochs
        print(f"Overriding epochs -> {args.epochs}")

    # ── Define ablations ────────────────────────────────────────────────────
    ablations = [
        {
            "name":     "Full ModalTwin",
            "overrides": {},          # no changes
            "baseline": False,
            "skip":     args.skip_full,
        },
        {
            "name":     "No L_consistency",
            "overrides": {"train.consistency_weight": 0.0},
            "baseline": False,
        },
        {
            "name":     "No modality dropout",
            "overrides": {"train.modality_dropout": 0.0},
            "baseline": False,
        },
        {
            "name":     "No shared z (independent)",
            "overrides": {},
            "baseline": True,
            "skip":     False,
        },
    ]

    rows = []

    for abl in ablations:
        name = abl["name"]
        print(f"\n{'='*60}")
        print(f" Running: {name}")
        print(f"{'='*60}")

        if abl.get("skip"):
            print("  [SKIPPED] using existing results")
            rows.append({"name": name, "metrics": {
                "consistency_gap": float("nan"),
                "tstr_auc":        float("nan"),
                "trtr_tstr_gap":   float("nan"),
            }})
            continue

        try:
            if abl["baseline"]:
                metrics = _run_baseline(config_path)
            else:
                # Deep-copy so overrides don't bleed into subsequent runs.
                cfg = copy.deepcopy(base_cfg)

                for dotted_key, value in abl["overrides"].items():
                    section, field = dotted_key.split(".", 1)
                    cfg[section][field] = value
                    print(f"  override: {dotted_key} = {value}")

                metrics = _run_modaltwin(cfg)

            print(
                f"  -> consistency_gap={metrics['consistency_gap']:.4f}  "
                f"tstr_auc={metrics['tstr_auc']:.4f}  "
                f"trtr_tstr_gap={metrics['trtr_tstr_gap']:.4f}"
            )

        except Exception as exc:
            print(f"  [ERROR] {name} failed: {exc}")
            metrics = {
                "consistency_gap": float("nan"),
                "tstr_auc":        float("nan"),
                "trtr_tstr_gap":   float("nan"),
            }

        rows.append({"name": name, "metrics": metrics})

    # ── Print comparison table ───────────────────────────────────────────────
    print("\n=== Ablation Comparison ===")
    _print_table(rows)

    # ── Save JSON ────────────────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("results", f"ablations_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    payload = {
        "config":    config_path,
        "timestamp": ts,
        "ablations": [
            {"name": r["name"], **r["metrics"]} for r in rows
        ],
    }
    out_path = os.path.join(out_dir, "comparison.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Results saved -> {out_path}")


if __name__ == "__main__":
    main()
