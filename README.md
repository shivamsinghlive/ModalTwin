# ModalTwin

**Jointly Consistent Multimodal Patient Digital Twins Under Partial Observability.**

ModalTwin learns a **single patient-level latent `z`** shared across EHR (lab tests), 12-lead ECG, and chest X-ray (CXR). Because every modality decoder reads the same `z`, the generated modalities for a patient are **coherent by construction** — addressing the core failure of pipelines that generate each modality with a separate model.

---

## Core idea

```
        EHR ──► Enc_ehr ─┐
                         ├─► Product-of-Experts ─► q(z | present subset) ─► z ──┬─► Dec_ehr ─► EHR'
 time series ──► Enc_ts ─┤   (any subset of                                     ├─► Dec_ts  ─► TS'
                         │    modalities works)                                  ├─► Dec_img ─► CXR'
     imaging ──► Enc_img ┘                                                       └─► Dec_y   ─► label
```

- **Product-of-Experts (PoE):** aggregates whichever modalities are present into one shared posterior. Missing modalities are handled natively.
- **Modality-dropout ELBO:** present modalities are randomly dropped from the encoder but still reconstructed — forces cross-modal imputation learning.
- **InfoNCE consistency loss:** enforces pre-fusion latent alignment across modalities for the same patient.
- **Free-bits:** prevents posterior collapse so the shared latent stays informative.

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/shivamsinghlive/ModalTwin.git
cd ModalTwin
pip install -r requirements.txt
```

### 2. Smoke test (~30 seconds)

```bash
python tests/test_smoke.py
```

Expected output ends with: `ALL SMOKE CHECKS PASSED`

### 3. Train on Symile-MIMIC (primary dataset)

```bash
python scripts/train.py --config configs/symile.yaml
```

Every run saves to a timestamped folder:
```
results/symile_<timestamp>/
    config.yaml          exact config used
    training_log.csv     epoch-by-epoch losses
    metrics.json         all evaluation scores (E1-real, TSTR, MMD², privacy)
```

### 4. Evaluate a saved checkpoint

```bash
python scripts/eval_checkpoint.py --config configs/symile.yaml \
    --ckpt checkpoints/modaltwin_symile.pt
```

### 5. Run ablation study (4 configurations)

```bash
python scripts/run_ablations.py --config configs/symile.yaml --epochs 15
```

### 6. Generate paper figures

```bash
OMP_NUM_THREADS=1 python scripts/make_paper_figures.py \
    --config configs/symile.yaml --ckpt checkpoints/modaltwin_symile.pt
```

---

## Verified results — Symile-MIMIC (20 epochs, MPS)

| Metric | ModalTwin | Meaning |
|--------|-----------|---------|
| E1-real gap (↑) | **0.119** | Cross-modal latent alignment on real patients ✅ |
| TSTR-impute AUC (↑) | **0.652** | Imputed-modality classifier beats TRTR (0.633) ✅ |
| EHR MMD² (↓) | **0.149** | Feature distribution close to real data ✅ |
| Privacy AUROC (↓) | **0.492** | < 0.55 = no memorisation ✅ |

**E1-real** encodes each modality independently via single-modal PoE on real patients and measures mean pairwise cosine similarity (coherent vs. shuffled). This metric is decoder-quality independent.

### Ablation results (15 epochs, MPS)

| Config | E1 Gap | TSTR AUC |
|--------|--------|----------|
| **Full ModalTwin** | **0.078** | --- |
| No L_consistency | 0.006 (-92%) | --- |
| No modality dropout | 0.005 (-94%) | 0.634 |
| 3x IndepVAE | 0.005 (-94%) | --- |

Full ModalTwin achieves **13.6x** higher consistency gap than any ablated variant.

---

## Data

**Datasets are NOT included in this repo and must never be committed.**

### Symile-MIMIC (primary — tri-modal)

10,000 patients with EHR (50 lab percentiles + 50 missingness flags), 12-lead ECG (5000 timesteps at 500 Hz), and chest X-ray (3-channel, 320×320). Labels from CheXpert (binary: pathology vs. no finding).

Download from PhysioNet (requires credentialed access):
```
https://physionet.org/content/symile-mimic/
```

Config already points to the correct path in `configs/symile.yaml`. Update `data.data_dir` to your local path.

### Synthetic (no download needed)

Built-in generator. A hidden shared factor drives all 3 modalities mathematically — consistency has ground truth. Good for architecture iteration.

```bash
python scripts/train.py --config configs/default.yaml
```

### PTB-XL (open access, EHR + ECG only)

21,000 patients. No chest X-ray — set `recon_weights.img: 0.0` in the config.

```bash
pip install kaggle
kaggle datasets download khyeh0719/ptb-xl-dataset -p data/raw/ptbxl --unzip
python scripts/train.py --config configs/ptbxl.yaml
```

---

## Repository layout

```
modaltwin/
  data/
    base.py          shared dict interface (MODALITIES, collate)
    synthetic.py     synthetic multimodal generator
    ptbxl.py         PTB-XL loader (EHR + ECG, no image)
    symile.py        Symile-MIMIC loader (EHR + ECG + CXR)  ← primary
    README.md        dataset guide
  models/
    poe.py           Product-of-Experts latent aggregation
    encoders.py      EHREncoder (MLP), TSEncoder (TCN), ImageEncoder (ResNet-18)
    decoders.py      EHRDecoder, TSDecoder, ImageDecoder, LabelDecoder
    modaltwin.py     full model: encode / decode / generate / impute
  training/
    loss.py          ELBO + modality dropout + free-bits + InfoNCE
    trainer.py       beta annealing, cosine LR, checkpoint save
  eval/
    consistency.py   E1-real (real patients, single-modal PoE) + E1-gen (generate-reencode)
    tstr.py          TSTR / TRTR / TSTR-impute
    dtw.py           DTW for time series fidelity
    mmd.py           MMD² for EHR distribution fidelity
    imputation.py    E4: hold-out imputation MSE
    privacy.py       E5: membership inference AUROC
  utils/
    __init__.py      load_config, set_seed
    reporter.py      timestamped run folder with all outputs

configs/
  default.yaml       synthetic, CPU-friendly
  ptbxl.yaml         PTB-XL (EHR + ECG)
  symile.yaml        Symile-MIMIC (EHR + ECG + CXR) ← primary

scripts/
  train.py           train + all eval metrics + checkpoint save
  train_baseline.py  3×IndepVAE baseline (no shared z)
  run_ablations.py   4-way ablation (full / no consistency / no dropout / no shared z)
  run_seeds.py       multi-seed runner → mean ± std
  eval_checkpoint.py evaluate a saved checkpoint without retraining
  make_figure.py     generate architecture diagram for paper
  make_paper_figures.py  consistency bar chart + t-SNE + training curves

paper/
  main.tex           AAAI-format paper draft
  methodology.tex    methods section (included by main.tex)
  references.bib     46-entry bibliography
  figures/           generated figures

tests/
  test_smoke.py      end-to-end sanity check (2 epochs, all metrics)
```

---

## Key hyperparameters — `configs/symile.yaml`

| Parameter | Value | Effect |
|-----------|-------|--------|
| `model.z_dim` | 32 | Shared latent dimensionality |
| `train.kl_weight` | 0.5 | Max β in beta-VAE annealing |
| `train.beta_anneal_epochs` | 10 | Epochs to ramp β from 0 → kl_weight |
| `train.free_bits` | 0.1 | Nats reserved per z dim (floor = 3.2 nats total) |
| `train.modality_dropout` | 0.4 | Fraction of present modalities dropped from encoder |
| `train.consistency_weight` | 0.1 | λ for InfoNCE loss |
| `train.temperature` | 0.1 | InfoNCE softmax temperature |
