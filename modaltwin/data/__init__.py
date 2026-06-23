from .base import MODALITIES, collate, MultimodalDataset
from .synthetic import SyntheticMultimodal, make_synthetic

try:
    from .ptbxl import PTBXLDataset, make_ptbxl
    __all__ = [
        "MODALITIES", "collate", "MultimodalDataset",
        "SyntheticMultimodal", "make_synthetic",
        "PTBXLDataset", "make_ptbxl",
    ]
except ImportError:
    # wfdb / pandas not installed — PTB-XL loader unavailable
    __all__ = [
        "MODALITIES", "collate", "MultimodalDataset",
        "SyntheticMultimodal", "make_synthetic",
    ]
