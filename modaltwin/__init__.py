"""ModalTwin: jointly-consistent multimodal patient digital twin generation.

A partial-observability Multimodal VAE (Product-of-Experts) that learns a single
patient-level latent `z`. All modality decoders read from the same `z`, which is
the structural mechanism enforcing cross-modal coherence.
"""

__version__ = "0.1.0"
