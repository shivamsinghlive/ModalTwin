"""Run reporter -- saves everything from a training run to a timestamped folder.

Structure created per run:
    results/<source>_<timestamp>/
        config.yaml          copy of the config used
        training_log.csv     epoch-by-epoch losses
        metrics.json         final consistency + TSTR scores
        report.md            human-readable summary
    data/generated/<source>_<timestamp>/
        twins.npz            the generated digital twins
        synthetic_data.npz   only for synthetic runs (the training data itself)
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from datetime import datetime


class RunReporter:
    def __init__(self, cfg: dict, config_path: str):
        source = cfg["data"]["source"]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_name = f"{source}_{ts}"

        self.results_dir = os.path.join("results", self.run_name)
        self.data_dir = os.path.join("data", "generated", self.run_name)
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)

        self.cfg = cfg
        self._log_rows = []

        shutil.copy(config_path, os.path.join(self.results_dir, "config.yaml"))
        print(f"Run folder  : results/{self.run_name}/")
        print(f"Twins folder: data/generated/{self.run_name}/")

    def log_epoch(self, epoch: int, train: dict, val: dict):
        row = {"epoch": epoch}
        row.update({f"train_{k}": round(v, 6) for k, v in train.items()})
        row.update({f"val_{k}": round(v, 6) for k, v in val.items()})
        self._log_rows.append(row)

    def save_training_log(self):
        if not self._log_rows:
            return
        path = os.path.join(self.results_dir, "training_log.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._log_rows[0].keys())
            w.writeheader()
            w.writerows(self._log_rows)
        print(f"Training log: {path}")

    def save_metrics(self, consistency: dict, tstr: dict):
        metrics = {"consistency": consistency, "tstr": tstr}
        path = os.path.join(self.results_dir, "metrics.json")
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics     : {path}")

    def save_report(self, consistency: dict, tstr: dict, n_twins: int):
        cfg = self.cfg
        lines = [
            "# ModalTwin Run Report",
            "",
            f"**Run:** `{self.run_name}`",
            f"**Data source:** {cfg['data']['source']}",
            f"**Epochs:** {cfg['train']['epochs']}  |  **Batch:** {cfg['train']['batch_size']}  |  **LR:** {cfg['train']['lr']}",
            f"**z_dim:** {cfg['model']['z_dim']}  |  **free_bits:** {cfg['train'].get('free_bits', 0)}  |  **kl_weight:** {cfg['train']['kl_weight']}",
            "",
            "## Training (final epoch)",
        ]
        if self._log_rows:
            last = self._log_rows[-1]
            lines += [
                "| Metric | Train | Val |",
                "|--------|-------|-----|",
            ]
            for k in ["total", "ehr", "ts", "img", "kl"]:
                tr = last.get(f"train_{k}", "-")
                va = last.get(f"val_{k}", "-")
                lines.append(f"| {k} | {tr} | {va} |")

        lines += [
            "",
            "## Cross-Modal Consistency",
            "| | Score |",
            "|--|-------|",
            f"| Coherent (twins) | {consistency['coherent']:.4f} |",
            f"| Shuffled (baseline) | {consistency['shuffled']:.4f} |",
            f"| **Gap** | **{consistency['gap']:.4f}** |",
            "",
            "> Positive gap = twins are internally coherent across modalities.",
            "",
            "## TSTR Downstream Utility",
            "| Regime | AUC |",
            "|--------|-----|",
        ]
        labels = {
            "trtr": "Train Real / Test Real (gold standard)",
            "tstr": "Train Synthetic / Test Real",
            "tstr_impute": "Train Imputed / Test Real",
            "gap": "TRTR - TSTR gap (lower = better)",
        }
        for k, v in tstr.items():
            lines.append(f"| {labels.get(k, k)} | {v:.4f} |")

        lines += [
            "",
            "## Generated Twins",
            f"- **{n_twins} twins** saved to `data/generated/{self.run_name}/twins.npz`",
            f"- Arrays: `ehr` [{cfg['data']['ehr_dim']}], "
            f"`ts` [{cfg['data']['ts_channels']}x{cfg['data']['ts_len']}], "
            f"`img` [{cfg['data']['img_channels']}x{cfg['data']['img_size']}x{cfg['data']['img_size']}], "
            f"`label`, `z`",
        ]

        path = os.path.join(self.results_dir, "report.md")
        with open(path, "w") as f:
            f.write("\n".join(lines))
        print(f"Report      : {path}")

    def twins_path(self) -> str:
        return os.path.join(self.data_dir, "twins.npz")

    def synthetic_data_path(self) -> str:
        return os.path.join(self.data_dir, "synthetic_data.npz")