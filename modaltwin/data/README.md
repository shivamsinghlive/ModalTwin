# Datasets

All datasets must yield samples in the dict format defined in
[base.py](base.py) (`ehr`, `ts`, `img`, `label`, `mask`). Write a loader that
fills `MultimodalDataset.samples` with that format and the model/trainer/eval
code works unchanged.

## 1. Synthetic (default, available now)

[synthetic.py](synthetic.py). A known shared factor `s` drives all modalities,
so cross-modal consistency has **ground truth**. Use this to develop and
validate the architecture, the partial-observability handling, and every metric
while real-data access is pending. `data.source: synthetic` in the config.

## 2. Real data — the linkage problem

The paper needs modalities **linked to the same patient**. Important reality:

| Source | EHR | Time series | Imaging | Patient-linked across all 3? |
|---|---|---|---|---|
| **MIMIC-IV + MIMIC-IV-ECG + MIMIC-CXR** | ✅ | ✅ ECG/vitals | ✅ CXR | **Yes** (by `subject_id`) |
| **PTB-XL** (open / Kaggle) | ✅ metadata | ✅ 12-lead ECG | ❌ | EHR+TS only |
| Kaggle **Chest X-Ray Pneumonia** / **NIH ChestX-ray14** | ❌ | ❌ | ✅ | image only |
| **eICU** (credentialed) | ✅ | ✅ vitals | ❌ | EHR+TS only |

**Takeaway:** only the MIMIC family gives a true tri-modal patient. Kaggle/open
sets are best for (a) per-modality realism / encoder pretraining, and (b) the
real EHR+TS pair via PTB-XL. Mixing PTB-XL (EHR+TS, no image) with a CXR set
(image only, different patients) gives genuine partial observability — but with
**zero TS↔IMG overlap** there is no paired signal to anchor that alignment, so
keep some fully/partially paired patients (i.e. ultimately MIMIC) for the
headline result.

### Where to get them

- **PTB-XL** — open access, no credentialing.
  PhysioNet: https://physionet.org/content/ptb-xl/ ·
  Kaggle mirror: search "PTB-XL ECG". Read signals with `wfdb`; metadata
  (`age`, `sex`, `scp_codes`) is the structured EHR. → loader stub: `ptbxl.py`.
- **Chest X-Ray** — Kaggle "Chest X-Ray Images (Pneumonia)" (Paul Mooney) or
  NIH "ChestX-ray14". Downscale to `img_size` grayscale. → loader stub: `chestxray.py`.
- **MIMIC-IV / MIMIC-IV-ECG / MIMIC-CXR** — PhysioNet **credentialed access**:
  complete the CITI "Data or Specimens Only Research" course and sign the DUA
  (approval takes days–weeks). Join by `subject_id` / `hadm_id`.
  https://physionet.org/content/mimiciv/ ,
  https://physionet.org/content/mimic-iv-ecg/ ,
  https://physionet.org/content/mimic-cxr/

### How to add a loader

```python
from modaltwin.data.base import MultimodalDataset
import torch

class PTBXLDataset(MultimodalDataset):
    def __init__(self, root, img_size, ...):
        super().__init__()
        for patient in ...:
            self.samples.append({
                "ehr":  torch.tensor(structured_features),   # [ehr_dim]
                "ts":   torch.tensor(ecg_signal),            # [C, L]
                "img":  torch.zeros(1, img_size, img_size),  # absent -> zeros
                "label":torch.tensor(task_label),
                "mask": {"ehr": True, "ts": True, "img": False},  # no image for PTB-XL
            })
```

Then add a branch in `make_*`/`scripts/train.py` for the new `data.source`.
Normalise each modality to roughly the synthetic ranges (EHR ~ standardised,
TS ~ unit-scale, IMG in [0,1]) so the default loss weights transfer.
