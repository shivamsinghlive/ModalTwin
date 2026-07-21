# ModalTwin — Architecture Reference

---

## 1. System Overview

ModalTwin is a **Product-of-Experts Variational Autoencoder (PoE-VAE)** that learns a single shared patient latent `z` from any available subset of three clinical modalities: EHR (tabular), time-series (ECG/vitals), and imaging (chest X-ray). Because every decoder reads the same `z`, all generated modalities are coherent by construction.

```
                    ┌─────────────────────────────────────────────────────┐
                    │                   TRAINING FORWARD                  │
                    │                                                     │
  EHR  ──► Enc_ehr ─┤                                                     │
                    ├──► Product-of-Experts ──► q(z|X_obs) ──► z ──┬──► Dec_ehr ──► X̂_ehr
  TS   ──► Enc_ts  ─┤         (PoE fusion)                          ├──► Dec_ts  ──► X̂_ts
                    │         masked by                              ├──► Dec_img ──► X̂_img
  IMG  ──► Enc_img ─┘         encode_mask                           └──► Dec_y   ──► ŷ
                    │                                                     │
                    │  modal_mu ──► InfoNCE consistency loss              │
                    └─────────────────────────────────────────────────────┘
```

**Key invariant:** The three encoders always run (even for dropped/absent modalities), but only the unmasked ones contribute precision to the PoE aggregation. This means `modal_mu` is always available for the consistency loss, regardless of what the PoE posterior actually saw.

---

## 2. Data Format

Every dataset (synthetic, PTB-XL, MIMIC-IV) yields samples in the same dict:

```python
{
    "ehr":   FloatTensor  [ehr_dim]                     # tabular features
    "ts":    FloatTensor  [ts_channels, ts_len]         # time series
    "img":   FloatTensor  [img_channels, H, W]          # image (values in [0,1])
    "label": LongTensor   []                            # class label (scalar)
    "mask":  {
        "ehr": bool,   # True = modality present for this patient
        "ts":  bool,
        "img": bool,
    }
    "z_true": FloatTensor [latent_factors]              # synthetic only: ground truth
}
```

Missing modalities are **zero-padded** to the correct shape — the mask, not the data, determines presence. This allows standard batching with no ragged tensors.

---

## 3. Encoders (`modaltwin/models/encoders.py`)

### 3.1 EHREncoder — Tabular MLP

```
Input: [B, ehr_dim]
  → Linear(ehr_dim, hidden) + LayerNorm + ReLU
  → Linear(hidden, hidden) + LayerNorm + ReLU
  → Linear(hidden, hidden//2) + ReLU
  → Linear(hidden//2, 2*z_dim)        # split → (mu, logvar)
Output: mu [B, z_dim], logvar [B, z_dim]
```

LayerNorm before ReLU prevents scale drift across heterogeneous lab features.

---

### 3.2 TSEncoder — Temporal Convolutional Network

```
Input: [B, ts_channels, ts_len]
  → Conv1d(ts_channels, hidden, kernel=1)    # input projection
  → ReLU
  → _TCNBlock(hidden, dilation=1)
  → _TCNBlock(hidden, dilation=2)
  → _TCNBlock(hidden, dilation=4)
  → _TCNBlock(hidden, dilation=8)
  → AdaptiveAvgPool1d(1) → squeeze(-1)       # [B, hidden]
  → Linear(hidden, 2*z_dim)                  # split → (mu, logvar)
Output: mu [B, z_dim], logvar [B, z_dim]
```

**`_TCNBlock` internals:**
```
x: [B, C, L]
  → Conv1d(C, C, kernel=3, padding=(kernel-1)*dilation, dilation=d)
  → trim right: output[..., :L]              # causal — remove acausal tail
  → BatchNorm1d + ReLU
  → + x                                       # residual
```

Effective receptive field per block-group: `(3-1) * (1+2+4+8) * 2 = 60` time steps. Global average pool collapses the temporal axis → fixed-size representation regardless of `ts_len`.

**Why TCN over LSTM:** parallelisable (no sequential dependency), no vanishing gradients over long sequences (12-lead ECG at 1000 steps), fixed receptive field per dilation stack.

---

### 3.3 ImageEncoder — ResNet-18 Backbone

```
Input: [B, img_channels, H, W]

If torchvision available:
  → ResNet-18 backbone
    - conv1 replaced: Conv2d(img_channels, 64, 7×7)      # handles non-RGB
    - if img_size < 64: conv1 → 3×3 stride-1, maxpool → Identity()  # preserves spatial info
    - fc → Identity()                                      # strip classifier
  → AdaptiveAvgPool2d (built-in) → flatten               # [B, 512]
  → Linear(512, 2*z_dim)

Else (no torchvision fallback):
  → Conv2d(img_channels, 32, 3, stride=2) + BN + ReLU
  → Conv2d(32, 64, 3, stride=2) + BN + ReLU
  → Conv2d(64, 128, 3, stride=2) + BN + ReLU
  → AdaptiveAvgPool2d(2) → flatten                        # [B, 512]
  → Linear(512, hidden) + ReLU
  → Linear(hidden, 2*z_dim)

Output: mu [B, z_dim], logvar [B, z_dim]
```

---

## 4. Product-of-Experts Fusion (`modaltwin/models/poe.py`)

Each present encoder contributes a Gaussian "expert" `q(z | x_m) = N(mu_m, exp(logvar_m))`. The joint posterior over any subset is their product — which for Gaussians is Gaussian with precision-weighted mean:

```
precision_m = exp(-logvar_m) * present_m      # zero out absent experts
sum_prec    = Σ precision_m  +  1             # +1 from prior N(0,I)
mu_joint    = (Σ precision_m * mu_m) / sum_prec
var_joint   = 1 / sum_prec
```

The prior `N(0, I)` is **always** included, which keeps the posterior well-defined even when zero modalities are present — it collapses to the prior, enabling unconditional generation.

**Input shapes:**
- `mus`: `[M, B, z_dim]` — stacked encoder means
- `logvars`: `[M, B, z_dim]`
- `present`: `[M, B]` — float mask (1.0 = active, 0.0 = masked)

**Output:** `mu_joint [B, z_dim]`, `logvar_joint [B, z_dim]`

---

## 5. Decoders (`modaltwin/models/decoders.py`)

All decoders take `z [B, z_dim]` as input.

### 5.1 EHRDecoder — MLP

```
z [B, z_dim]
  → Linear(z_dim, hidden) + ReLU
  → Linear(hidden, hidden) + ReLU
  → Linear(hidden, ehr_dim)
Output: [B, ehr_dim]    (unbounded, MSE loss)
```

---

### 5.2 TSDecoder — TCN-based

```
z [B, z_dim]
  → Linear(z_dim, hidden * 8) → reshape [B, hidden, 8]   # seed sequence
  → F.interpolate(linear, size=ts_len)                    # [B, hidden, ts_len]
  → _TCNDecBlock(hidden, dilation=1)
  → _TCNDecBlock(hidden, dilation=2)
  → _TCNDecBlock(hidden, dilation=4)
  → Conv1d(hidden, ts_channels, kernel=1)
Output: [B, ts_channels, ts_len]    (unbounded, MSE loss)
```

`_TCNDecBlock` is identical to `_TCNBlock` — causal dilated conv + BN + residual. It is a **separate copy** in `decoders.py` so that file can be imported standalone.

The seed length of 8 was chosen so that `F.interpolate` stretches ~8–128× across the configs tested, providing a smooth initialisation for the TCN refinement layers.

---

### 5.3 ImageDecoder — Multi-Stage Bilinear Upsampling

```
Number of upsample stages:  n_up = max(2, ceil(log2(max(img_size, 4) / 4)))

Examples:
  img_size=32  → n_up=3 → stages: 4→8→16→32   (exact, no resize needed)
  img_size=64  → n_up=4 → stages: 4→8→16→32→64
  img_size=224 → n_up=6 → stages: 4→8→16→32→64→128→256, then resize to 224

z [B, z_dim]
  → Linear(z_dim, hidden * 4 * 4) → reshape [B, hidden, 4, 4]  # seed feature map
  → Stage_0: Upsample(×2, bilinear) + Conv2d(in_ch, out_ch, 3×3) + BN + ReLU
  → Stage_1: ... (out_ch halves per stage, floor 16)
  → ...
  → Stage_{n_up-1}
  → F.interpolate to (img_size, img_size) if residual mismatch
  → Conv2d(final_ch, img_channels, 1×1) + Sigmoid
Output: [B, img_channels, img_size, img_size]   (values in [0,1], BCE loss)
```

Channel schedule: `hidden → hidden//2 → hidden//4 → ... → 16` (floored at 16).

---

### 5.4 LabelDecoder — Auxiliary Head

```
z [B, z_dim]
  → Linear(z_dim, hidden) + ReLU
  → Linear(hidden, n_classes)
Output: logits [B, n_classes]   (cross-entropy loss)
```

Used to assign labels to prior-sampled twins, enabling TSTR without external annotation.

---

## 6. Training Objective (`modaltwin/training/loss.py`)

```
L = Σ_m w_m · L_recon(m)   +   β · L_KL   +   λ · L_consistency   [+  L_label]
```

### 6.1 Reconstruction

For each modality `m` where `mask[m] = True`:
```
L_recon_ehr = MSE(Dec_ehr(z), x_ehr)       averaged over present samples
L_recon_ts  = MSE(Dec_ts(z),  x_ts)
L_recon_img = BCE(Dec_img(z), x_img)        images are in [0,1]
```

The **modality dropout** mechanism (controlled by `modality_dropout` ∈ [0,1]) randomly removes present modalities from the **encoder** but keeps them as **reconstruction targets**. A modality dropped from encoding becomes a pure cross-modal imputation loss — the model must reconstruct it from the other present modalities' representations.

Drop mask guarantees at least one present modality survives per sample (to prevent posterior collapse to the prior with no signal).

### 6.2 KL Divergence with Free-Bits

```
L_KL = Σ_dim max(kl_per_dim, free_bits)    summed over z_dim, averaged over B

kl_per_dim = -0.5 * (1 + logvar - mu² - exp(logvar))   # per latent dim, per sample
```

**Free-bits** reserves `free_bits` nats per dimension "for free" — the model is not penalised for using that much KL. This prevents posterior collapse where dims carry zero information (all `mu≈0, logvar≈0`). Typical value: 0.1–0.5 nats.

**Beta annealing** linearly ramps `β` from 0 → `kl_weight` over `beta_anneal_epochs`:
```
β(epoch) = min(epoch / beta_anneal_epochs, 1.0) * kl_weight
```
This lets the decoder learn rough reconstructions before KL pressure kicks in.

### 6.3 InfoNCE Consistency Loss

Operates on **per-modality encoder means** (`modal_mu`) — these are always computed regardless of the PoE mask.

For each modality pair `(m1, m2)` where both are present for at least 2 samples:
```
z1 = L2-normalise(modal_mu[m1][both])   # [N, z_dim]
z2 = L2-normalise(modal_mu[m2][both])

sim = z1 @ z2.T / temperature           # [N, N] similarity matrix
labels = [0, 1, 2, ..., N-1]           # diagonal = positive pairs (same patient)

L_pair = (CE(sim, labels) + CE(sim.T, labels)) / 2     # symmetric InfoNCE

L_consistency = mean over all 3 pairs
```

Pairs: `(ehr↔ts)`, `(ehr↔img)`, `(ts↔img)`.

This enforces that the per-modality representations of the **same patient** agree in latent space **before** PoE fusion. Different patients are negatives within the same batch.

---

## 7. Training Loop (`modaltwin/training/trainer.py`)

```
Trainer.__init__:
  - DataLoader with collate()
  - Adam optimizer
  - CosineAnnealingLR (T_max=epochs, eta_min=lr*0.01)  if lr_schedule=cosine

Trainer.fit():
  for epoch in 1..epochs:
    β = _get_beta(epoch)                    # linear anneal
    train_epoch: batch → drop_mask → forward → elbo_loss(β) → backward → clip(1.0) → step
    val_epoch:   batch → forward (no dropout) → elbo_loss(β)   # same β as train
    scheduler.step()
    reporter.log_epoch(epoch, train_comps, val_comps)

  save checkpoint: {"model": state_dict, "cfg": train_cfg}
```

Gradient clipping at `max_norm=1.0` prevents exploding gradients, particularly important early in training when KL is near zero and the decoder gradients dominate.

---

## 8. Inference Modes

### 8.1 `model.generate(n)` — Unconditional Generation

```
z ~ N(0, I)   [n, z_dim]
→ Dec_ehr(z) → X̂_ehr
→ Dec_ts(z)  → X̂_ts
→ Dec_img(z) → X̂_img
→ Dec_y(z).argmax() → label
```

All modalities decoded from the **same** `z` → guaranteed cross-modal coherence.

### 8.2 `model.impute(batch)` — Conditional Imputation

```
batch with partial mask
→ encode(batch, mask)    # PoE over present modalities
→ mu (posterior mean, no sampling)
→ decode(mu)             # reconstruct all modalities including missing ones
```

Uses the posterior mean (not a sample) for deterministic imputation.

### 8.3 `model.encode(batch, encode_mask)` — Custom Posterior

Allows passing any `encode_mask` (can differ from `batch["mask"]`). Used by the imputation evaluator to force-hide specific modalities.

---

## 9. Evaluation Pipeline (`modaltwin/eval/`)

| File | Metric | Method |
|------|--------|--------|
| `consistency.py` | Cross-modal coherence gap | Generate N twins, re-encode each modality separately, compare cosine similarity vs. shuffled baseline |
| `tstr.py` | TSTR downstream utility | Logistic regression under TRTR / TSTR / TSTR-impute regimes; reports AUC and TRTR−TSTR gap |
| `dtw.py` | Time-series fidelity | Mean DTW between random real/fake pairs, Sakoe-Chiba banded (10% window), normalised by length |
| `mmd.py` | EHR distribution fidelity | Unbiased MMD² with RBF kernel, bandwidth via median heuristic |
| `imputation.py` | Missing modality recovery (E4) | Hold out each modality, impute from others, MSE vs. ground truth |
| `latent_alignment.py` | Learned z vs. z_true (synthetic) | OLS R² for each z_true factor against best-fitting z dimension |
| `privacy.py` | Membership inference (E5) | ELBO score as membership oracle, trapezoidal AUROC (sklearn-free) |

### 9.1 Cross-Modal Consistency Detail

**Primary metric: `cross_modal_consistency_real` (E1-real)**

```
1. Sample N=500 real validation patients
2. For each modality m:
     single_mask = {m: True, others: False}
     (mu_m, _) = model.encode(batch, single_mask)   # single-modal PoE
     mu_m = L2_normalise(mu_m)
3. coherent = mean cosine_sim over all pairs (mu_ehr, mu_ts), (mu_ehr, mu_img), (mu_ts, mu_img)
               for the SAME patient
4. shuffled = same but patients randomly re-paired across modalities
5. gap = coherent - shuffled             # positive gap = coherent shared latent
```

This is **decoder-quality independent** — it measures encoder-space alignment on real data.

**Secondary metric: `cross_modal_consistency` (E1-gen)** — generates twins from prior, re-encodes each modality separately. Confounded by decoder quality (64×64 CXR decoder gives near-zero gap always). Use only as a sanity check that generation is working.

The shuffled control removes absolute magnitude effects — cosine similarity can be negative in high-dimensional space, so the gap (not the absolute value) is what matters.

**MPS/device handling:** Both `consistency.py` and `tstr.py` process eval data in batches of 128-256 to avoid MPS OOM on Apple Silicon. All tensors are moved to CPU before `.numpy()` conversion. The `train_baseline.py` `impute()` method explicitly moves input tensors to the model device before encoding.

### 9.2 TSTR Detail

```
TRTR (gold standard):
  clf.fit(real_train_X, real_train_y)
  AUC(clf, real_test_X, real_test_y)

TSTR (our generator):
  twins = model.generate(n_synth)
  clf.fit(twins[feature].flatten(), twins["label"])
  AUC(clf, real_test_X, real_test_y)

TSTR-impute (missingness utility):
  imputed = model.impute(real_train_batch)   # complete all train patients
  clf.fit(imputed[feature].flatten(), real_train_y)
  AUC(clf, real_test_X, real_test_y)

gap = TRTR_AUC - TSTR_AUC    (lower = better, 0 = perfect)
```

---

## 10. Component Interaction Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│  modaltwin/                                                          │
│                                                                     │
│  data/                                                              │
│    base.py ─────────────── MODALITIES tuple, MultimodalDataset,     │
│                             collate()                               │
│    synthetic.py ──────────  SyntheticMultimodal, make_synthetic()   │
│    ptbxl.py ──────────────  PTBXLDataset, make_ptbxl()             │
│                                                                     │
│  models/                                                            │
│    poe.py ────────────────  product_of_experts()                    │
│    encoders.py ───────────  EHREncoder, TSEncoder, ImageEncoder     │
│    decoders.py ───────────  EHRDecoder, TSDecoder, ImageDecoder,    │
│                             LabelDecoder                            │
│    modaltwin.py ──────────  ModalTwin (assembles all above)         │
│                              .forward(), .encode(), .generate(),    │
│                              .impute(), ._modal_posteriors()        │
│                                                                     │
│  training/                                                          │
│    loss.py ───────────────  elbo_loss(), consistency_loss(),        │
│                             sample_drop_mask()                      │
│    trainer.py ────────────  Trainer: beta annealing, cosine LR,    │
│                             gradient clipping, checkpoint save      │
│                                                                     │
│  eval/                                                              │
│    consistency.py ────────  cross_modal_consistency()               │
│    tstr.py ───────────────  tstr_score()                            │
│    dtw.py ────────────────  dtw_score()                             │
│    mmd.py ────────────────  mmd_score()                             │
│    imputation.py ─────────  imputation_score()                      │
│    latent_alignment.py ───  latent_alignment_score()                │
│    privacy.py ────────────  membership_inference_score()            │
│                                                                     │
│  utils/                                                             │
│    __init__.py ───────────  load_config(), set_seed()               │
│    reporter.py ───────────  RunReporter: log_epoch(), save_metrics, │
│                             save_report(), save_training_log()      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 11. Configuration Parameters and Architectural Effect

| Parameter | Location | Architectural Effect |
|-----------|----------|---------------------|
| `z_dim` | `model` | Shared latent dimensionality — controls information bottleneck across all modalities |
| `hidden` | `model` | Width of all MLP layers, TCN channels, ImageDecoder seed channels |
| `free_bits` | `train` | Nats reserved per z dim; prevents any dim from dying (posterior collapse) |
| `kl_weight` | `train` | Final β — controls regularisation strength; higher = more compressed z |
| `beta_anneal_epochs` | `train` | Epochs to ramp β from 0 → kl_weight; 0 = no annealing |
| `modality_dropout` | `train` | Fraction of present modalities dropped from encoder; forces cross-modal imputation |
| `consistency_weight` | `train` | λ for InfoNCE; 0 = no consistency loss |
| `temperature` | `train` | InfoNCE softmax temperature; lower = sharper positive/negative separation |
| `lr_schedule` | `train` | `cosine` decays LR from `lr` → `lr*0.01`; `none` = constant |
| `ts_channels` / `ts_len` | `data` | Determines TSEncoder input_proj dimensions and TSDecoder seed interpolation target |
| `img_size` | `data` | Controls `n_up` in ImageDecoder (auto-computed from `ceil(log2(img_size/4))`) |

---

## 12. Tensor Shape Reference

For `B=batch_size`, `z=z_dim`, `h=hidden`, `D=ehr_dim`, `C_t=ts_channels`, `L=ts_len`, `C_i=img_channels`, `S=img_size`:

| Tensor | Shape | Where |
|--------|-------|-------|
| `batch["ehr"]` | `[B, D]` | All encoders/decoders |
| `batch["ts"]` | `[B, C_t, L]` | TSEncoder input |
| `batch["img"]` | `[B, C_i, S, S]` | ImageEncoder input |
| `modal_mu[m]` | `[B, z]` | Per-modality means before PoE |
| `mu`, `logvar` (PoE out) | `[B, z]` | Shared posterior |
| `z` (sampled) | `[B, z]` | Input to all decoders |
| `recon["ehr"]` | `[B, D]` | EHRDecoder output |
| `recon["ts"]` | `[B, C_t, L]` | TSDecoder output |
| `recon["img"]` | `[B, C_i, S, S]` | ImageDecoder output (0–1) |
| `recon["label"]` | `[B, n_classes]` | LabelDecoder logits |
| TCN feature map | `[B, h, L]` | Inside TSEncoder/TSDecoder |
| ImageDecoder seed | `[B, h, 4, 4]` | Before upsample stages |

---

## 13. Known Limitations and Design Notes

**Consistency gap near zero on short runs.** With 2 epochs on synthetic data, the consistency gap is ~0.0002. This is expected — the encoders have not yet learned to agree on `z`. Gap grows with training epochs; full 20-epoch runs needed to verify the metric is working.

**TSTR gap starts high.** On synthetic data with 2 epochs, TRTR=0.998 vs TSTR=0.204. The label decoder has not yet learned to assign meaningful labels to prior-sampled `z`. This should close substantially after full training.

**BCELoss on image.** Requires image values strictly in (0,1). The ImageDecoder applies Sigmoid, and synthetic images are clipped to [0,1]. For real CXR, ensure preprocessing normalises to [0,1] before training.

**PoE precision explosion.** If a modality encoder outputs very small logvar (very confident experts), its precision `exp(-logvar)` can be large. Free-bits mitigates this by preventing logvar from going too negative. Gradient clipping (norm=1.0) provides a second safety net.

**All encoders always run.** Even absent/masked modalities run through their encoder — this is intentional so `modal_mu` is always available for the consistency loss. The forward pass cost is constant regardless of missingness pattern. For very large encoders (e.g. ViT for imaging) this could be expensive; a future optimisation would be to only run encoders for present modalities in the consistency loss.
