"""Run reporter — saves everything from a training run to a timestamped folder.

Structure created per run:
    results/<source>_<timestamp>/
        config.yaml          copy of the config used
        training_log.csv     epoch-by-epoch losses (incl. consistency + beta)
        metrics.json         all evaluation scores
        report.md            human-readable summary
    data/generated/<source>_<timestamp>/
        twins.npz            generated digital twins
        synthetic_data.npz   only for synthetic runs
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
        self.data_dir    = os.path.join("data", "generated", self.run_name)
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.data_dir,    exist_ok=True)

        self.cfg = cfg
        self._log_rows: list[dict] = []

        shutil.copy(config_path, os.path.join(self.results_dir, "config.yaml"))
        print(f"Run folder  : results/{self.run_name}/")
        print(f"Twins folder: data/generated/{self.run_name}/")

    # ----------------------------------------------------------------- logging

    def log_epoch(self, epoch: int, train: dict, val: dict):
        row = {"epoch": epoch}
        row.update({f"train_{k}": round(v, 6) for k, v in train.items()})
        row.update({f"val_{k}":   round(v, 6) for k, v in val.items()})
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

    # ----------------------------------------------------------------- metrics

    def save_metrics(self, metrics: dict):
        """Save all evaluation metrics to metrics.json.

        Expected keys (all optional except consistency + tstr_ehr):
            consistency   : {coherent, shuffled, gap}
            tstr_ehr      : {trtr, tstr, tstr_impute, gap}
            tstr_ts       : {trtr, tstr, tstr_impute, gap}  (optional)
            dtw           : float   (lower = better)
            mmd           : float   (lower = better)
            imputation    : {ehr, ts, img}  MSE per held-out modality
            latent_align  : {mean_r2, max_r2}  (synthetic only)
            privacy       : {auroc, interpretation}
        """
        path = os.path.join(self.results_dir, "metrics.json")
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        print(f"Metrics     : {path}")

    # ------------------------------------------------------------------ report

    def save_report(self, metrics: dict, n_twins: int):
        cfg = self.cfg
        lines = [
            "# ModalTwin Run Report",
            "",
            f"**Run:** `{self.run_name}`",
            f"**Data source:** {cfg['data']['source']}",
            f"**Epochs:** {cfg['train']['epochs']}  "
            f"|  **Batch:** {cfg['train']['batch_size']}  "
            f"|  **LR:** {cfg['train']['lr']}",
            f"**z_dim:** {cfg['model']['z_dim']}  "
            f"|  **free_bits:** {cfg['train'].get('free_bits', 0)}  "
            f"|  **kl_weight:** {cfg['train']['kl_weight']}  "
            f"|  **consistency_weight:** {cfg['train'].get('consistency_weight', 0)}",
            "",
            "## Training (final epoch)",
        ]

        if self._log_rows:
            last = self._log_rows[-1]
            lines += [
                "| Metric | Train | Val |",
                "|--------|-------|-----|",
            ]
            for k in ["total", "ehr", "ts", "img", "kl", "consistency", "label"]:
                tr = last.get(f"train_{k}")
                va = last.get(f"val_{k}")
                if tr is not None or va is not None:
                    lines.append(f"| {k} | {tr if tr is not None else '-'} | {va if va is not None else '-'} |")
            # beta (train-only)
            beta = last.get("train_beta")
            if beta is not None:
                lines.append(f"| β (KL weight) | {beta} | — |")

        # Cross-modal consistency
        cons = metrics.get("consistency", {})
        if cons:
            lines += [
                "",
                "## Cross-Modal Consistency",
                "| | Score |",
                "|--|-------|",
                f"| Coherent (twins) | {cons.get('coherent', '-'):.4f} |",
                f"| Shuffled (baseline) | {cons.get('shuffled', '-'):.4f} |",
                f"| **Gap** | **{cons.get('gap', '-'):.4f}** |",
                "",
                "> Positive gap = twins are internally coherent across modalities.",
            ]

        # TSTR — EHR feature
        tstr_ehr = metrics.get("tstr_ehr", {})
        if tstr_ehr:
            labels = {
                "trtr": "Train Real / Test Real (gold standard)",
                "tstr": "Train Synthetic / Test Real",
                "tstr_impute": "Train Imputed / Test Real",
                "gap": "TRTR − TSTR gap (lower = better)",
            }
            lines += [
                "",
                "## TSTR Downstream Utility — EHR feature",
                "| Regime | AUC |",
                "|--------|-----|",
            ]
            for k, v in tstr_ehr.items():
                lines.append(f"| {labels.get(k, k)} | {v:.4f} |")

        # TSTR — TS feature
        tstr_ts = metrics.get("tstr_ts", {})
        if tstr_ts:
            lines += [
                "",
                "## TSTR Downstream Utility — TS feature",
                "| Regime | AUC |",
                "|--------|-----|",
            ]
            for k, v in tstr_ts.items():
                lines.append(f"| {labels.get(k, k)} | {v:.4f} |")

        # Per-modality fidelity (DTW + MMD)
        dtw = metrics.get("dtw")
        mmd = metrics.get("mmd")
        if dtw is not None or mmd is not None:
            lines += ["", "## Per-Modality Fidelity", "| Metric | Value |", "|--------|-------|"]
            if dtw is not None:
                lines.append(f"| DTW (time series, lower=better) | {dtw:.6f} |")
            if mmd is not None:
                lines.append(f"| MMD² (EHR features, lower=better) | {mmd:.6f} |")

        # Missing modality imputation (E4)
        imputation = metrics.get("imputation", {})
        if imputation:
            lines += [
                "",
                "## Missing Modality Imputation Quality (E4)",
                "| Held-out modality | Imputation MSE |",
                "|-------------------|---------------|",
            ]
            for m, v in imputation.items():
                lines.append(f"| {m} | {v:.6f} |")

        # Latent alignment (synthetic only)
        la = metrics.get("latent_align", {})
        if la:
            lines += [
                "",
                "## Latent Alignment (z vs z_true, synthetic only)",
                f"- Mean R²: **{la.get('mean_r2', '-'):.4f}**",
                f"- Max R²: **{la.get('max_r2', '-'):.4f}**",
                "",
                "> Higher R² = learned latent recovers the true shared factor.",
            ]

        # Privacy audit (E5)
        privacy = metrics.get("privacy", {})
        if privacy:
            lines += [
                "",
                "## Privacy Audit — Membership Inference (E5)",
                f"- Attack AUROC: **{privacy.get('auroc', '-'):.4f}**",
                f"- {privacy.get('interpretation', '')}",
                "",
                "> AUROC ≈ 0.5 = private. AUROC > 0.65 = privacy risk.",
            ]

        # Generated twins summary
        lines += [
            "",
            "## Generated Twins",
            f"- **{n_twins} twins** saved to `data/generated/{self.run_name}/twins.npz`",
            f"- Arrays: `ehr` [{cfg['data']['ehr_dim']}], "
            f"`ts` [{cfg['data']['ts_channels']}×{cfg['data']['ts_len']}], "
            f"`img` [{cfg['data']['img_channels']}×{cfg['data']['img_size']}×{cfg['data']['img_size']}], "
            f"`label`, `z`",
        ]

        path = os.path.join(self.results_dir, "report.md")
        with open(path, "w") as f:
            f.write("\n".join(lines))
        print(f"Report      : {path}")

    # ------------------------------------------------------------------ paths

    def twins_path(self) -> str:
        return os.path.join(self.data_dir, "twins.npz")

    def synthetic_data_path(self) -> str:
        return os.path.join(self.data_dir, "synthetic_data.npz")
