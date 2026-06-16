"""Cross-modal consistency metric -- a core contribution of ModalTwin.

Intuition: for a TRULY coherent twin, every modality should point back to the
same underlying patient state. We measure this by re-encoding each generated
modality on its own and checking whether the single-modality posteriors agree.

Procedure
---------
1. Generate N twins (decode all modalities from a shared z ~ prior).
2. Re-encode each generated modality SEPARATELY -> mu_ehr, mu_ts, mu_img.
3. Agreement = mean pairwise cosine similarity between these per-modality means.

We compare against a SHUFFLED baseline where modalities are randomly re-paired
across twins (so they are NOT coherent). A good model scores well above the
shuffled control; independently-trained per-modality baselines do not.

Returns a dict with `coherent`, `shuffled`, and `gap` (coherent - shuffled).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data.base import MODALITIES


def _per_modality_mu(model, decoded: dict) -> dict:
    """Re-encode each generated modality independently -> posterior means."""
    mus = {}
    for m in MODALITIES:
        mu, _ = model.encoders[m](decoded[m])
        mus[m] = mu
    return mus


def _mean_pairwise_cosine(mus: dict) -> float:
    keys = list(mus.keys())
    sims = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            sims.append(F.cosine_similarity(mus[keys[i]], mus[keys[j]], dim=-1))
    return float(torch.stack(sims, 0).mean())


@torch.no_grad()
def cross_modal_consistency(model, n: int = 1000, device="cpu") -> dict:
    model.eval()
    decoded = model.generate(n, device=device)
    mus = _per_modality_mu(model, decoded)

    coherent = _mean_pairwise_cosine(mus)

    # shuffled control: permute each modality's twins independently
    perm = {m: mus[m][torch.randperm(n)] for m in MODALITIES}
    shuffled = _mean_pairwise_cosine(perm)

    return {"coherent": coherent, "shuffled": shuffled, "gap": coherent - shuffled}
