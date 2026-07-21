# ModalTwin — Project Summary

**Last updated:** July 21, 2026
**Repo:** github.com/shivamsinghlive/ModalTwin (private)
**Lead:** Shivam Singh (singh.shivam3@northeastern.edu)

---

## 1. Research Vision

**Paper 1 — ModalTwin** (active, described below): jointly consistent multimodal patient digital twin generation via PoE-VAE with InfoNCE consistency loss.

**Paper 2** — Causal intervention simulation on top of the shared latent (not yet started).

---

## 2. What is ModalTwin?

A PoE-VAE that generates EHR, 12-lead ECG, and chest X-ray jointly from a single shared patient latent `z`. All three decoders read the same `z` → cross-modal coherence is an architectural guarantee, not a post-hoc constraint.

### Three novelty claims

| Gap | Claim |
|-----|-------|
| G1 | No jointly consistent tri-modal DT generation exists |
| G2 | Missing modality is the norm — prior DT generators assume complete input |
| G3 | TSTR-impute (impute missing modalities, then train classifier) as evaluation framing |

### Target venues

**Primary:** MLHC 2026 or CHIL 2026 (health ML community, lower novelty bar)
**Stretch:** AAAI 2026 (needs clearer technical novelty — novel PoE variant or causal augmentation)

---

## 3. Architecture

| Component | Implementation |
|-----------|---------------|
| EHR encoder | 3-layer MLP + LayerNorm → (μ, logσ²) |
| ECG encoder | 4-block dilated TCN (dilation 1/2/4/8) + global avg pool → (μ, logσ²) |
| CXR encoder | ResNet-18 backbone (adapted for any image size) → (μ, logσ²) |
| Fusion | Product-of-Experts: precision-weighted Gaussian with prior N(0,I) always included |
| EHR decoder | 3-layer MLP |
| ECG decoder | FC seed → interpolate → 3 TCN blocks → pointwise Conv1d |
| CXR decoder | FC seed [B,hidden,4,4] → n_up bilinear stages → Sigmoid |
| Label head | 2-layer MLP → class logits |

### Training objective

```
L = Σ_m w_m · L_recon(m)  +  β(t) · L_KL  +  λ · L_InfoNCE  +  L_label
```

β(t) ramps linearly from 0 → kl_weight over beta_anneal_epochs; free-bits floor prevents posterior collapse.

---

## 4. Dataset

**Primary: Symile-MIMIC** — 10,000 train / 750 val / 4,640 test patients
- EHR: 100-dim (50 lab percentiles + 50 missingness flags)
- ECG: 12-lead, 5000 timesteps at 500 Hz → subsampled to 500 at 50 Hz
- CXR: 3-channel, 320×320 → resized to 64×64 for CPU runs
- Labels: CheXpert binary (pathology vs. no finding), 86% pathology

Local path: `/Users/shivam/Documents/Research Papers Masters/Modal Twin/data/symile-mimic-*/`

---

## 5. Repository Layout

```
ModalTwin/
├── modaltwin/
│   ├── data/
│   │   ├── base.py, synthetic.py, ptbxl.py
│   │   └── symile.py              ← Symile-MIMIC loader (primary)
│   ├── models/  poe.py, encoders.py, decoders.py, modaltwin.py
│   ├── training/  loss.py, trainer.py
│   └── eval/  consistency.py, tstr.py, dtw.py, mmd.py, imputation.py, privacy.py
├── scripts/
│   ├── train.py, train_baseline.py, run_ablations.py, run_seeds.py
│   ├── eval_checkpoint.py         ← evaluate checkpoint without retraining
│   ├── make_figure.py             ← architecture diagram for paper
│   └── make_paper_figures.py      ← consistency bar chart + t-SNE + training curves
├── configs/
│   ├── default.yaml, ptbxl.yaml
│   └── symile.yaml                ← primary config
├── paper/
│   ├── main.tex, methodology.tex, references.bib
│   └── figures/
├── tests/  test_smoke.py
└── checkpoints/  modaltwin_symile.pt  ← best checkpoint (DO NOT DELETE)
```

---

## 6. Evaluation Metrics

| ID | Name | Implementation | Primary? |
|----|------|----------------|----------|
| E1-real | Cross-modal consistency (real patients) | `consistency.py::cross_modal_consistency_real` | **Primary** |
| E1-gen | Cross-modal consistency (generate-reencode) | `consistency.py::cross_modal_consistency` | Secondary only |
| TSTR-impute | Downstream AUC after PoE imputation | `tstr.py::tstr_score` | Primary |
| MMD² | EHR distribution distance | `mmd.py` | Primary |
| E4 | Imputation MSE (hold-out each modality) | `imputation.py` | Secondary |
| E5 | Membership inference AUROC | `privacy.py` | Primary |

**E1-real** is the correct consistency metric: encodes real patients with single-modal PoE, measures cosine agreement. Decoder-quality independent. E1-gen is confounded by 64×64 CXR decoder quality (always ≈0).

---

## 7. Best Results (symile_20260717_120837, 20 epochs)

| Metric | Value |
|--------|-------|
| E1-real gap | **0.119** (coherent=0.126, shuffled=0.007) |
| TSTR-impute AUC (EHR) | **0.652** (TRTR gold = 0.633) |
| TSTR-impute AUC (ECG) | **0.578** (TRTR = 0.525) |
| EHR MMD² | **0.149** |
| CXR imputation MSE | **0.035** |
| Privacy AUROC | **0.492** (< 0.55 = private) |

Checkpoint: `checkpoints/modaltwin_symile.pt`

---

## 8. Key Hyperparameters — `configs/symile.yaml`

```yaml
epochs: 25            kl_weight: 0.5        beta_anneal_epochs: 10
free_bits: 0.1        modality_dropout: 0.4  consistency_weight: 0.1
temperature: 0.1      z_dim: 32             hidden: 256
```

Note: the best run (20260717_120837) used consistency_weight=0.3, temperature=0.07, epochs=20. The current config uses softer consistency (0.1) to avoid val InfoNCE overfitting.

---

## 8.1 Ablation Results (15 epochs, MPS)

| Config | Consistency Gap | TSTR AUC |
|--------|----------------|----------|
| **Full ModalTwin** | **0.078** | --- |
| No L_consistency | 0.006 (-92%) | --- |
| No modality dropout | 0.005 (-94%) | 0.634 |
| 3×IndepVAE (no shared z) | 0.005 (-94%) | --- |

Full ModalTwin achieves 13.6× higher consistency gap than any ablation.

---

## 9. What Remains To Do

### LaTeX compilation (requires user action)

- [ ] Install LaTeX: `brew install --cask mactex`
- [ ] Download AAAI 2026 author kit from aaai.org → replace stub `paper/aaai25.sty` + add `aaai25.bst`
- [ ] Compile: `pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex`

### Optional improvements

- [ ] Re-run ablations with more epochs (25+) to get valid TSTR AUC for all configs
- [ ] Add training curves figure (needs training_log.csv with correct column names)
- [ ] Multi-seed runs for mean ± std error bars

### Done

- [x] Symile-MIMIC data loader and config
- [x] E1-real consistency metric (decoder-quality independent)
- [x] Val/train beta mismatch fix (val now uses same annealed beta)
- [x] Modality dropout EHR-bias fix (random.shuffle before fix-up loop)
- [x] KL collapse fix (free_bits 0.5→0.1, kl_weight 1.0→0.5)
- [x] Best training run completed: E1-real gap=0.119, TSTR-imp=0.652
- [x] 46-entry bibliography, all citation keys verified
- [x] Full paper draft (7 sections, abstract with real numbers)
- [x] Architecture figure script (`scripts/make_figure.py`)
- [x] Ablation study completed (4 configs, 15 epochs, MPS)
- [x] MPS device fixes in eval (batched generate/impute/encode to avoid OOM)
- [x] Paper figures: consistency bar chart + t-SNE latent visualization
- [x] Paper tables filled with ablation numbers (Tables 1 & 2)
- [x] Paper narrative updated with real percentages (no more `--` placeholders)

---

## 10. How to Run

```bash
# Full training + evaluation
python scripts/train.py --config configs/symile.yaml

# Evaluate existing checkpoint
python scripts/eval_checkpoint.py --config configs/symile.yaml \
    --ckpt checkpoints/modaltwin_symile.pt

# Ablation study (trains all 4 conditions, ~6-8h)
python scripts/run_ablations.py --config configs/symile.yaml

# Independent baseline only
python scripts/train_baseline.py --config configs/symile.yaml

# Multi-seed (mean ± std)
python scripts/run_seeds.py --config configs/symile.yaml --seeds 0 1 2
```

---

*Update this file after each experiment or milestone.*
