"""FalsifyLab: The Incremental Falsification & Experiment Compounding Engine."""

from .core import (
    FalsificationVault,
    FalsificationCertificate,
    BlindspotAudit,
    RecommendationBatch,
    safe_eval_formula,
)
from .presets import load_preset, list_presets

__version__ = "0.3.0"
__all__ = [
    "FalsificationVault",
    "FalsificationCertificate",
    "BlindspotAudit",
    "RecommendationBatch",
    "safe_eval_formula",
    "load_preset",
    "list_presets",
    "__version__",
]
