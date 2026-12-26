"""FalsifyLab: The Incremental Falsification & Experiment Compounding Engine."""

from .core import (
    FalsificationVault,
    FalsificationCertificate,
    BlindspotAudit,
    RecommendationBatch,
)
from .presets import load_preset, list_presets

__version__ = "0.2.0"
__all__ = [
    "FalsificationVault",
    "FalsificationCertificate",
    "BlindspotAudit",
    "RecommendationBatch",
    "load_preset",
    "list_presets",
    "__version__",
]
