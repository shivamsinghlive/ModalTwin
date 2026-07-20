"""Cross-modal consistency metrics for ModalTwin.

Two complementary evaluations:

cross_modal_consistency (E1-gen)
    Generate N twins from z ~ prior, re-encode each generated modality
    separately, measure pairwise cosine agreement.  Sensitive to decoder
    quality — poor decoders produce OOD outputs that confound the metric.

cross_modal_consistency_real (E1-real)  ← PRIMARY metric for the paper
    Take N real patients, encode each modality via single-modal PoE
    (only that modality feeds the fusion), measure pairwise cosine agreement.
    Decoder-quality-independent; mirrors CLIP-style zero-shot retrieval.
    This is the correct evaluation for whether shared-z achieves cross-modal
    alignment in encoder space.
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from ..data.base import MODALITIES, collate


def _mean_pairwise_cosine(mus: dict) -> float:
    keys = list(mus.keys())
    sims = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            sims.append(F.cosine_similarity(mus[keys[i]], mus[keys[j]], dim=-1))
    return float(torch.stack(sims, 0).mean())


def _per_modality_mu(model, decoded: dict) -> dict:
    """Re-encode each generated modality independently, normalized."""
    mus = {}
    for m in MODALITIES:
        mu, _ = model.encoders[m](decoded[m])
        mus[m] = F.normalize(mu, dim=-1)   # normalise — matches training InfoNCE
    return mus


@torch.no_grad()
def cross_modal_consistency(model, n: int = 1000, device="cpu") -> dict:
    """Generate-and-reencode consistency (E1-gen).  Affected by decoder quality."""
    model.eval()
    decoded = model.generate(n, device=device)
    mus = _per_modality_mu(model, decoded)

    coherent = _mean_pairwise_cosine(mus)
    perm = {m: mus[m][torch.randperm(n, device=mus[m].device)] for m in MODALITIES}
    shuffled = _mean_pairwise_cosine(perm)

    return {"coherent": coherent, "shuffled": shuffled, "gap": coherent - shuffled}


@torch.no_grad()
def cross_modal_consistency_real(model, dataset, n: int = 500, device: str = "cpu") -> dict:
    """Single-modal real-data consistency (E1-real).  Primary paper metric.

    For each real patient, encode each modality independently via single-modal
    PoE (all other modalities masked out), then measure pairwise cosine
    agreement between the resulting z's.  A model with a shared patient latent
    should produce similar z's for the three modalities of the same patient,
    and dissimilar z's for randomly shuffled cross-patient pairings.

    Does NOT depend on decoder quality.
    """
    model.eval()

    indices = list(range(len(dataset)))
    if len(indices) > n:
        indices = random.sample(indices, n)

    batch = collate([dataset[i] for i in indices])
    B = len(indices)

    def _to_dev(v):
        return v.to(device) if isinstance(v, torch.Tensor) else v

    batch_dev = {
        k: ({mm: _to_dev(vv) for mm, vv in v.items()} if k == "mask" else _to_dev(v))
        for k, v in batch.items()
    }

    mus = {}
    for m in MODALITIES:
        # Single-modal PoE: only modality m feeds into the product-of-experts.
        single_mask = {
            mm: (batch_dev["mask"][mm] if mm == m
                 else torch.zeros(B, dtype=torch.bool, device=device))
            for mm in MODALITIES
        }
        mu, _ = model.encode(batch_dev, single_mask)
        mus[m] = F.normalize(mu, dim=-1)

    coherent = _mean_pairwise_cosine(mus)
    perm = {m: v[torch.randperm(B, device=device)] for m, v in mus.items()}
    shuffled = _mean_pairwise_cosine(perm)

    return {
        "coherent": float(coherent),
        "shuffled": float(shuffled),
        "gap":      float(coherent - shuffled),
    }
