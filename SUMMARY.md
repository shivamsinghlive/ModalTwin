# ModalTwin — Project Summary

**Last updated:** June 23, 2026  
**Repo:** github.com/shivamsinghlive/ModalTwin (private)  
**Lead:** Shivam Singh (singh.shivam3@northeastern.edu)  
**Collaborator:** jinkaradhakrishna.s@northeastern.edu

---

## 1. Research Vision

Two-paper programme: **"Towards Next-Generation Healthcare Digital Twins: From Multimodal Consistency to Causal Intervention Simulation."**

**Paper 1 — ModalTwin** (active, described in full below)  
**Paper 2** — Causal intervention simulation (not yet started)

---

## 2. What is ModalTwin?

A generative framework that produces **jointly consistent multimodal patient digital twins** from incomplete healthcare data.

### The problem it solves

Existing digital twin generators (TWIN, TWIN-GPT, HealthGen) synthesise one modality at a time — EHR separately, ECG separately, chest X-ray separately. When these are combined for downstream ML, they have no shared patient representation, introducing **spurious inter-modal correlations** that hurt model generalisation.

### The solution

ModalTwin learns a **single shared patient latent `z`** across three modalities:

```
EHR ──► Enc_ehr ─┐
                  ├─► Product-of-Experts ─► q(z | present subset) ─► z ──┬─► Dec_ehr ─► EHR'
TS  ──► Enc_ts  ─┤                                                         ├─► Dec_ts  ─► TS'
                  │                                                         ├─► Dec_img ─► IMG'
IMG ──► Enc_img ─┘                                                         └─► Dec_y   ─► label
```

Because every decoder reads the **same z**, generated modalities are coherent by construction.

### Three novelty claims (paper gaps)

| Gap | Claim |
|-----|-------|
| G1 | No jointly consistent multimodal DT generation exists |
| G2 | Missing modality is the norm but every prior DT generator assumes complete input |
| G3 | Downstream ML utility has never been the primary DT evaluation target |

### Target venues

NeurIPS 2026 / KDD 2026 / npj Digital Medicine

---

## 3. Architecture (designed and finalised)

### Encoders
| Modality | Architecture | Notes |
|----------|-------------|-------|
| EHR | 3-layer MLP + LayerNorm | Tabular features (labs, demographics, diagnosis codes) |
| Time Series | TCN — 4 dilated causal conv blocks (dilation 1, 2, 4, 8) + global avg pool | Handles variable-length ECG / vitals |
| Image | ResNet-18 backbone (adapted first conv for 1-channel grayscale) | Falls back to deeper CNN without torchvision |

### Latent space
**Product-of-Experts (PoE)** fusion — aggregates whichever modality posteriors are present into a single shared Gaussian posterior q(z | observed subset). Missing modalities contribute zero precision (masked out). Prior N(0,I) always included.

### Decoders
| Modality | Architecture |
|----------|-------------|
| EHR | 3-layer MLP |
| Time Series | FC seed [B, hidden, 8] → interpolate to ts_len → 3 dilated TCN blocks → pointwise Conv1d |
| Image | FC seed [B, hidden, 4, 4] → n_up bilinear upsample stages (auto-computed from img_size) → Conv2d + Sigmoid. Handles 32×32 (3 stages) and 224×224 (6 stages) |
| Label | 2-layer MLP → class logits (auxiliary head) |

### Training objective

```
L = L_recon + β·L_KL + λ·L_consistency + γ·L_missing
```

| Term | Description | Status |
|------|-------------|--------|
| L_recon | MSE (EHR, TS) + BCE (IMG) over present modalities only | ✅ Implemented |
| β·L_KL | KL divergence with free-bits; β annealed 0 → kl_weight | ✅ Implemented |
| λ·L_consistency | InfoNCE contrastive loss between per-modality encoder means | ✅ Implemented |
| γ·L_missing | Modality dropout: drop present modalities from encoder, reconstruct anyway | ✅ Implemented (as modality dropout ELBO) |

---

## 4. Dataset Strategy

### Primary target (paper claims)
**MIMIC-IV + MIMIC-IV-ECG + MIMIC-CXR** — the only public dataset linking EHR + ECG + chest X-rays to the same patients.
- Expected tri-modal cohort: ~8K–15K patients
- Natural missingness: ~37% of admissions have all three modalities — no artificial masking needed
- **Access status: in process** — CITI training + PhysioNet credentialing required (~2–4 weeks)

### Immediate alternatives (no access barriers)
| Dataset | Modalities | Size | Status |
|---------|-----------|------|--------|
| Synthetic (built-in) | EHR + TS + IMG (fake) | Configurable | ✅ Working |
| PTB-XL | EHR metadata + 12-lead ECG | 21,837 patients | ✅ Loader built |
| NIH ChestX-ray14 | Chest X-rays + labels | 112K images | ❌ No loader yet |
| MIMIC-IV | EHR + ECG + CXR | ~18K tri-modal | 🔄 Access in process |

### How to get MIMIC-IV access
1. Complete CITI "Data or Specimens Only Research" course at citiprogram.org (~2–3 hours) — affiliate with "Massachusetts Institute of Technology Affiliates"
2. Create PhysioNet account, apply for credentialing (include supervisor name + research statement)
3. Sign separate DUAs for MIMIC-IV, MIMIC-IV-ECG, MIMIC-CXR
4. Access via BigQuery (`mimiciv_v3_1_hosp`, `mimiciv_v3_1_icu` schemas) — no local download needed
5. Total wait: 2–4 weeks

---

## 5. Repository Layout

```
ModalTwin/
├── modaltwin/                    ← library
│   ├── data/
│   │   ├── base.py               dict interface + MODALITIES constant + collate()
│   │   ├── synthetic.py          synthetic data generator (shared factor s → all modalities)
│   │   └── ptbxl.py              PTB-XL loader (EHR metadata + 12-lead ECG)
│   ├── models/
│   │   ├── poe.py                Product-of-Experts posterior aggregation
│   │   ├── encoders.py           EHREncoder (MLP) | TSEncoder (TCN) | ImageEncoder (ResNet-18)
│   │   ├── decoders.py           EHRDecoder (MLP) | TSDecoder (TCN) | ImageDecoder (multi-stage) | LabelDecoder
│   │   └── modaltwin.py          full model: encode / _modal_posteriors / forward / generate / impute
│   ├── training/
│   │   ├── loss.py               ELBO: recon + KL (free-bits) + InfoNCE consistency
│   │   └── trainer.py            training loop: beta annealing + cosine LR scheduler
│   ├── eval/
│   │   ├── consistency.py        cross-modal consistency gap (cosine similarity, re-encode twins)
│   │   ├── tstr.py               TSTR: logistic regression, TRTR / TSTR / TSTR-impute regimes
│   │   ├── dtw.py                DTW distance (Sakoe-Chiba band, subsampled for long sequences)
│   │   ├── mmd.py                MMD² (RBF kernel, median bandwidth heuristic)
│   │   ├── imputation.py         E4: hold-out each modality, impute from others, MSE
│   │   ├── latent_alignment.py   z vs z_true R² (synthetic experiments only)
│   │   └── privacy.py            E5: ELBO-based membership inference attack, AUROC
│   └── utils/
│       ├── __init__.py           load_config, set_seed
│       └── reporter.py           timestamped run folder: config + training log + metrics + report
├── scripts/
│   ├── train.py                  full pipeline: train → all 6 eval metrics → save report
│   ├── train_baseline.py         independent per-modality VAE baseline (no shared z)
│   ├── run_ablations.py          4-way ablation study (full / no consistency / no dropout / no shared z)
│   ├── run_seeds.py              multi-seed runner → mean ± std across seeds
│   ├── generate.py               generate twins from checkpoint + preview plot
│   └── save_twins.py             generate + save twins.npz from checkpoint
├── configs/
│   ├── default.yaml              CPU-friendly config (synthetic data, small models)
│   └── ptbxl.yaml                PTB-XL config (larger models, real EHR + ECG)
├── tests/
│   └── test_smoke.py             end-to-end integration test covering all metrics
├── requirements.txt
├── README.md
└── SUMMARY.md                    ← this file
```

---

## 6. Evaluation Protocol (6 metrics)

| ID | Metric | Implementation | Status |
|----|--------|---------------|--------|
| E1 | Per-modality fidelity: DTW (TS), MMD (EHR) | `eval/dtw.py`, `eval/mmd.py` | ✅ Done |
| E1b | FID (imaging) | Not yet — needs GPU + pretrained extractor | ❌ Todo |
| E2 | Cross-modal consistency gap | `eval/consistency.py` | ✅ Done |
| E3 | Downstream ML utility (TSTR) — EHR + TS | `eval/tstr.py` | ✅ Done |
| E4 | Missing modality imputation quality | `eval/imputation.py` | ✅ Done |
| E5 | Privacy audit: membership inference AUROC | `eval/privacy.py` | ✅ Done |
| E6 | Ablation study runner | `scripts/run_ablations.py` | ✅ Done |

---

## 7. Baselines to Beat

| Baseline | Source | Implementation status |
|----------|--------|-----------------------|
| Independent per-modality VAE | Built here | ✅ `scripts/train_baseline.py` |
| TWIN (KDD 2023) | External paper | Use published numbers |
| TWIN-GPT | External paper | Use published numbers |
| HealthGen | External paper | Use published numbers |
| TimeGAN | External paper | Use published numbers |
| MMVAE (ICLR 2019) | External paper | Use published numbers |
| ShaLa (arXiv Aug 2025) | Closest competitor | Use published numbers |

The **independent VAE baseline** is the most important — it proves that the shared-z, not the architecture, causes cross-modal coherence. Run it with:
```bash
python scripts/train_baseline.py --config configs/default.yaml
```
Expected: consistency gap ≈ 0 (vs ModalTwin's gap > 0).

---

## 8. What Has Been Built (full changelog)

### Original codebase (June 16, jinkaradhakrishna.s)
- Complete PoE-VAE with simple MLP/CNN encoders and decoders
- Synthetic data generator with ground-truth shared factor
- PTB-XL loader (EHR + 12-lead ECG)
- Cross-modal consistency metric and TSTR evaluation
- RunReporter with timestamped output folders
- Verified on synthetic data: consistency gap +0.190, TSTR AUC 0.952

### Session changes (June 23 — all uncommitted, 719 lines added)

#### Architecture upgrades
- **TSEncoder** → Temporal Convolutional Network (4 dilated causal conv blocks, dilation 1/2/4/8). Works on 12-lead 1000-step ECG.
- **ImageEncoder** → ResNet-18 backbone. Auto-adapts for 1-channel input and any image size (32×32 to 224×224). Graceful fallback without torchvision.
- **TSDecoder** → TCN-based decoder mirroring encoder. FC → interpolate → 3 TCN blocks → pointwise Conv1d.
- **ImageDecoder** → Multi-stage bilinear upsampling. n_up stages computed from image size. Handles 32×32 (3 stages) and 224×224 (6 stages + interpolate).
- **EHREncoder** → Added LayerNorm layers, 3-layer depth.

#### New loss terms
- **L_consistency** — InfoNCE contrastive loss between per-modality encoder means. Same-patient = positive pair, cross-patient = negative. Computed for all modality pairs where both are present.
- **Beta annealing** — KL weight ramps from 0 → kl_weight over `beta_anneal_epochs` epochs.
- **Cosine LR scheduling** — LR decays from `lr` to `lr×0.01` over training.

#### New evaluation metrics (all wired into train.py)
- `eval/dtw.py` — Sakoe-Chiba banded DTW with subsampling for long sequences.
- `eval/mmd.py` — Unbiased RBF-kernel MMD² with median bandwidth heuristic.
- `eval/imputation.py` — E4: hold out each modality, impute from others, report MSE.
- `eval/latent_alignment.py` — Compare learned z to z_true via R² (synthetic only).
- `eval/privacy.py` — E5: ELBO-based membership inference, reports AUROC.

#### New scripts
- `scripts/train_baseline.py` — Trains 3 independent VAEs (no shared z), evaluates consistency + TSTR + DTW + MMD. Expected consistency gap ≈ 0.
- `scripts/run_ablations.py` — 4-way ablation: full / no L_consistency / no modality dropout / no shared z. Prints comparison table, saves comparison.json.
- `scripts/run_seeds.py` — Runs training with multiple seeds, reports mean ± std for all metrics.

#### Infrastructure
- `train.py` now runs all 6 evaluation protocols and saves everything to report.md + metrics.json.
- `reporter.py` fully rewritten to handle all metric types with new report sections.
- `data/__init__.py` — ptbxl import made optional (graceful fail if wfdb not installed).
- `test_smoke.py` fully covers all new metrics including consistency loss firing assertion.
- `modaltwin.py` — `encode()` and `forward()` now share `_modal_posteriors()` helper (no duplicate encoder calls).

---

## 9. Key Config Parameters

### `configs/default.yaml` (synthetic, CPU)
```yaml
model:   z_dim: 16, hidden: 128
train:   epochs: 20, lr: 1e-3, kl_weight: 1.0
         beta_anneal_epochs: 5, lr_schedule: cosine
         modality_dropout: 0.5, consistency_weight: 0.1, temperature: 0.07
eval:    n_generate: 1000
```

### `configs/ptbxl.yaml` (real ECG, CPU)
```yaml
data:    ts_channels: 12, ts_len: 1000, ehr_dim: 16
model:   z_dim: 32, hidden: 256
train:   epochs: 30, lr: 1e-4, kl_weight: 0.5
         beta_anneal_epochs: 8, consistency_weight: 0.05
         img recon_weight: 0.0  (no imaging in PTB-XL)
```

---

## 10. How to Run

```bash
# Install
pip install -r requirements.txt

# Quick sanity check (~30 seconds, covers all metrics)
python tests/test_smoke.py

# Full training + evaluation (synthetic, CPU, ~5 min)
python scripts/train.py --config configs/default.yaml

# Full training (PTB-XL — download dataset first, see README)
python scripts/train.py --config configs/ptbxl.yaml

# Independent baseline (proves shared-z causes coherence)
python scripts/train_baseline.py --config configs/default.yaml

# Ablation study (4 configurations, prints comparison table)
python scripts/run_ablations.py --config configs/default.yaml

# Multi-seed run (mean ± std)
python scripts/run_seeds.py --config configs/default.yaml --seeds 0 1 2

# Generate twins from a checkpoint
python scripts/generate.py --ckpt checkpoints/modaltwin.pt --n 500
```

### Output of each training run
```
results/<source>_<timestamp>/
    config.yaml          exact config used
    training_log.csv     epoch losses (total, ehr, ts, img, kl, consistency, beta)
    metrics.json         all 6 evaluation scores
    report.md            human-readable summary with tables

data/generated/<source>_<timestamp>/
    twins.npz            {ehr, ts, img, label, z} arrays
    synthetic_data.npz   training data (synthetic runs only)
```

---

## 11. Verified Results (synthetic, current codebase)

| Metric | Value | Meaning |
|--------|-------|---------|
| Smoke test | ALL PASSED | End-to-end pipeline works |
| Consistency loss fires | comps["consistency"] > 0 | InfoNCE term active |
| TCN encoder (12-lead, 1000-step) | Output shape [4, 32] | Works for real ECG size |
| ResNet-18 (32×32) | Output shape [4, 16] | Works for synthetic images |
| ResNet-18 (224×224) | Output shape [4, 16] | Works for real CXR size |
| DTW close < DTW random | 0.6787 vs 0.6840 | Metric is directionally correct |
| MMD same-dist | 0.0077 | Near zero as expected |
| MMD shifted dist | 0.606 | High for different distributions |

Full training results (20 epochs, synthetic) will be recorded here after first full run.

---

## 12. What Remains To Do

### Immediate (this week, no data needed)
- [ ] Run `python scripts/train.py --config configs/default.yaml` → record full metrics in this file
- [ ] Run `python scripts/train_baseline.py` → record baseline gap (expected ≈ 0)
- [ ] Run `python scripts/run_ablations.py` → record ablation table for paper
- [ ] Run `python scripts/run_seeds.py --seeds 0 1 2` → record mean ± std

### Before MIMIC-IV arrives
- [ ] Download PTB-XL and run `python scripts/train.py --config configs/ptbxl.yaml`
- [ ] Build NIH ChestX-ray14 loader (`modaltwin/data/chestxray.py`)
- [ ] FID score for imaging (needs GPU + pretrained DenseNet or InceptionV3)
- [ ] Fix abstract: remove MIMIC-IV claim, add PTB-XL results with real numbers

### When MIMIC-IV arrives
- [ ] Build MIMIC-IV loader (`modaltwin/data/mimic.py`) — link by subject_id across EHR/ECG/CXR
- [ ] Run full 6-metric evaluation on real tri-modal cohort
- [ ] TSTR with proper clinical downstream tasks (ICU mortality, readmission, diagnosis)
- [ ] Final ablation study on real data

### Paper writing
- [ ] Fix abstract (see abstract_fixes.md / session notes)
- [ ] Narrow "first generative framework" claim to healthcare-specific
- [ ] Verify DT-GPT is a real published paper before citing
- [ ] Add citation for "spurious inter-modal correlations" claim

---

## 13. Abstract (current version — DO NOT USE as-is)

> Existing digital twin generators — including TWIN, TWIN-GPT, and DT-GPT — synthesise patient trajectories from one modality at a time (EHR, time series, or imaging separately) with no shared patient representation across modalities. When these independently generated modalities are combined for downstream ML training, their lack of cross-modal consistency introduces spurious inter-modal correlations that degrade model generalisation. We present ModalTwin, the first generative framework that produces complete, jointly consistent multimodal patient digital twins from partially observed healthcare data. ModalTwin learns a shared patient-level latent representation z ~ q(z | X_obs) from any observed subset of modalities, and decodes jointly consistent twins (X̂_EHR, X̂_TS, X̂_IMG) through modality-specific decoders with a cross-modal consistency objective that enforces coherence across all outputs simultaneously. Unlike prior work, ModalTwin conditions generation on whichever modalities are available per patient — requiring no imputation preprocessing and no retraining per missingness pattern. Evaluated on MIMIC-IV (EHR, ECG waveforms, chest X-rays), ModalTwin twins preserve cross-modal correlations present in real paired data while baselines do not, and downstream classifiers trained on ModalTwin-augmented datasets match performance of models trained on complete real data.

### Known issues with this abstract (must fix before sharing)
1. **"Evaluated on MIMIC-IV"** — MIMIC-IV access not yet obtained. Remove entirely.
2. **Result claims** ("twins preserve cross-modal correlations", "classifiers match performance") — not yet measured. Remove.
3. **"first generative framework"** — overclaims. MMVAE/MoPoE-VAE exist. Narrow to "first healthcare-specific framework".
4. **"DT-GPT"** — verify this is a real paper before citing.
5. **"trajectories"** — implies longitudinal generation. Change to "records".
6. **"spurious inter-modal correlations... degrade generalisation"** — needs citation or hedge.
7. **Missing**: name Product-of-Experts explicitly. Missing: describe contrastive consistency loss.

---

## 14. Key Design Decisions (rationale)

| Decision | Rationale |
|----------|-----------|
| Product-of-Experts fusion | Naturally handles any subset of present modalities without retraining; prior N(0,I) always included for zero-modality generation |
| Modality dropout during training | Forces model to reconstruct dropped modalities from others → trains cross-modal imputation |
| Free-bits KL regularisation | Prevents posterior collapse where latent dims carry no information |
| Beta annealing (0 → β) | Prevents KL from dominating early training before reconstruction is learned |
| InfoNCE between encoder means | Enforces latent agreement before PoE fusion; same-patient positives vs cross-patient negatives |
| TCN over LSTM for TS | Parallelisable, fixed receptive field, no vanishing gradients over long ECG sequences |
| ResNet-18 for imaging | Standard backbone; adapts to grayscale; pretrained weights available when needed |
| TSTR as primary evaluation | Directly measures downstream utility — what matters clinically, not per-modality FID |

---

*This document is a living reference — update after each experiment run.*
