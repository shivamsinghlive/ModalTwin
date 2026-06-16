# ModalTwin

**Jointly Consistent Multimodal Patient Digital Twin Generation from Incomplete Healthcare Data for Downstream Machine Learning.**

ModalTwin learns a **single patient-level latent `z`** shared across structured EHR, physiological time series, and medical imaging. Because every modality decoder reads from the same `z`, the generated modalities for a patient are **coherent by construction** — addressing the core failure of pipelines that generate each modality with a separate model.

---

## Core idea

```
        EHR ──► Enc_ehr ─┐
                         ├─► Product-of-Experts ─► q(z | present subset) ─► z ──┬─► Dec_ehr ─► EHR'
 time series ──► Enc_ts ─┤   (any subset of                                     ├─► Dec_ts  ─► TS'
                         │    modalities works)                                  ├─► Dec_img ─► IMG'
     imaging ──► Enc_img ┘                                                       └─► Dec_y   ─► label
```

- **Product-of-Experts (PoE):** aggregates whichever modalities are present into one shared posterior. Missing modalities are handled natively — no imputation pre-step needed.
- **Modality-dropout ELBO:** during training, present modalities are randomly dropped from the encoder but still reconstructed — this forces cross-modal imputation learning.
- **Free-bits:** prevents posterior collapse so the shared latent stays informative.
- **Label head `p(y|z)`:** lets prior-sampled twins carry a class label, enabling unconditional TSTR evaluation.

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/shivamsinghlive/ModalTwin.git
cd ModalTwin
pip install -r requirements.txt
```

### 2. Smoke test (confirms everything works, ~30 seconds)

```bash
python tests/test_smoke.py
```

Expected output ends with: `ALL SMOKE CHECKS PASSED`

### 3. Train on synthetic data (~1 min on CPU)

```bash
python scripts/train.py --config configs/default.yaml
```

Every run automatically saves to a timestamped folder:
```
results/synthetic_<timestamp>/
    config.yaml          exact config used
    training_log.csv     epoch-by-epoch losses (open in Excel)
    metrics.json         consistency + TSTR scores
    report.md            human-readable summary

data/generated/synthetic_<timestamp>/
    twins.npz            2000 generated digital twins
    synthetic_data.npz   the synthetic training data
```

### 4. Train on PTB-XL real data (see Data section first)

```bash
python scripts/train.py --config configs/ptbxl.yaml
```

### 5. Generate twins from an existing checkpoint

```bash
python scripts/save_twins.py --config configs/default.yaml --n 2000
```

---

## Verified results (synthetic, 20 epochs, CPU)

| Metric | Value | Meaning |
|--------|-------|---------|
| Cross-modal consistency gap | **+0.190** | Twins are internally coherent ✅ |
| TSTR AUC | **0.952** | Twins nearly as useful as real data ✅ |
| TRTR AUC (gold standard) | **0.997** | |
| TRTR − TSTR gap | **0.045** | Small gap = high twin utility ✅ |

---

## Data

**Datasets are NOT included in this repo and must never be committed.**
See below for where to get each one.

### Synthetic (default — no download needed)

The built-in synthetic generator creates fake patients where a hidden shared factor drives all 3 modalities mathematically. This is the primary development harness — cross-modal consistency has ground truth here. No download required.

### PTB-XL — real ECG data (open access)

21,000 patients with 12-lead ECG (time series) + structured metadata (EHR). No imaging.

**Download from Kaggle:**
1. Go to [kaggle.com](https://www.kaggle.com) → Settings → API → Create New Token
2. Place your credentials at `C:\Users\<you>\.kaggle\kaggle.json`:
   ```json
   {"username":"your_username","key":"your_api_key"}
   ```
3. Download:
   ```bash
   pip install kaggle
   mkdir -p data/raw/ptbxl
   kaggle datasets download khyeh0719/ptb-xl-dataset -p data/raw/ptbxl --unzip
   ```
4. The config already points to the right path. Run:
   ```bash
   python scripts/train.py --config configs/ptbxl.yaml
   ```

### MIMIC-IV + MIMIC-CXR (true tri-modal — future work)

The only public dataset linking EHR + ECG/vitals + chest X-rays to the same patients.
Requires **credentialed access** via PhysioNet:
1. Complete the CITI "Data or Specimens Only Research" course
2. Sign the Data Use Agreement at [physionet.org](https://physionet.org/content/mimiciv/)
3. Approval takes days–weeks — **apply now if you need it**

Loader stub: add a `make_mimic()` function in `modaltwin/data/` following the same interface as `ptbxl.py`, then add `"mimic"` to the `LOADERS` dict in `scripts/train.py`.

---

## Repository layout

```
modaltwin/
  data/
    base.py          shared dict interface all datasets must follow
    synthetic.py     synthetic multimodal generator (known shared factor)
    ptbxl.py         PTB-XL real data loader (EHR + ECG)
    README.md        dataset guide + how to add new loaders
  models/
    poe.py           Product-of-Experts latent aggregation
    encoders.py      per-modality encoders (EHR: MLP, TS: CNN, IMG: CNN)
    decoders.py      per-modality decoders + label head
    modaltwin.py     full model: encode / decode / generate / impute
  training/
    loss.py          partial-observability ELBO + modality dropout + free-bits
    trainer.py       training loop
  eval/
    consistency.py   cross-modal consistency metric (paper contribution)
    tstr.py          TSTR downstream utility (TRTR / TSTR / TSTR-impute)
  utils/
    __init__.py      load_config, set_seed
    reporter.py      automatic run reporting (saves all outputs per run)

configs/
  default.yaml       synthetic data, CPU-friendly (start here)
  ptbxl.yaml         PTB-XL real data

scripts/
  train.py           main training + eval + reporting script
  generate.py        generate twins + save preview image
  save_twins.py      generate twins from checkpoint and save to .npz

tests/
  test_smoke.py      fast end-to-end sanity check (2 epochs)
```

---

## What the next teammate needs to do

These are the remaining experiments needed to complete the paper:

1. **Independent baseline** — generate EHR, TS, image with separate models, combine, measure consistency gap (should be ≈ 0). This is the key comparison that proves shared-z causes coherence.
2. **Missingness ablation** — sweep `present_prob` from 100% → 20%, plot TSTR vs missingness level.
3. **PTB-XL training** — `python scripts/train.py --config configs/ptbxl.yaml`
4. **Apply for MIMIC access** on PhysioNet — start now, takes weeks.
5. **Latent-diffusion imaging decoder** — replace the VAE decoder for sharp X-rays (needs GPU).
6. **MoPoE ablation** — mixture-of-PoE-subsets vs plain PoE.

---

## Key hyperparameters

All in `configs/default.yaml` or `configs/ptbxl.yaml`:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `model.z_dim` | 16 | Shared latent size — increase for more expressive twins |
| `train.kl_weight` | 0.5 | Beta in beta-VAE — higher = more regularised latent |
| `train.free_bits` | 0.3 | Nats reserved per dim — prevents posterior collapse |
| `train.modality_dropout` | 0.5 | Prob of dropping a modality from encoder — trains imputation |
| `data.present_prob` | ehr:0.8 ts:0.7 img:0.6 | Controls missingness in training data |