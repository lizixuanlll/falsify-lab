"""Built-in realistic industrial R&D presets for instant demos and benchmarking."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from .core import FalsificationVault


def list_presets() -> List[Dict[str, str]]:
    return [
        {
            "id": "chip_thermal",
            "title": "Chip Thermal / CFD Micro-Channel Cooling",
            "cost_per_exp_usd": "4500",
            "description": "High-power GPU cold-plate design (4 parameters) with CFD mesh-divergence crashes.",
        },
        {
            "id": "battery_electrolyte",
            "title": "Solid-State Battery Electrolyte Formulation",
            "cost_per_exp_usd": "6000",
            "description": "5-component solid electrolyte ionic conductivity screening with sintering crack failures.",
        },
        {
            "id": "wetlab_assay",
            "title": "Automated Wet-Lab Protein Yield Assay",
            "cost_per_exp_usd": "1800",
            "description": "4-factor bioreactor assay with cell-lysis crash zone and competing kinetic hypotheses.",
        },
    ]


def load_preset(preset_id: str = "chip_thermal", seed: int = 42) -> Dict[str, Any]:
    """Generate a reproducible industrial dataset, compiled Vault, candidate pool, and test hypotheses."""
    rng = np.random.default_rng(seed)

    if preset_id == "chip_thermal":
        feature_names = ["fin_pitch_mm", "flow_rate_lpm", "coolant_temp_c", "inlet_pressure_bar"]
        target_name = "thermal_resistance_c_per_w"
        cost = 4500.0
        noise = 0.018
        true_w = np.array([0.42, -0.35, 0.18, -0.22])
        true_b = 1.85

        # Historical 26 valid runs + 5 CFD mesh-divergence crashes (extreme pressure/pitch)
        X_ok = rng.uniform([0.3, 1.0, 20.0, 0.5], [1.5, 6.0, 45.0, 3.0], size=(26, 4))
        # Slight skew to simulate partial blindspot
        X_ok[:, 3] = rng.uniform(0.6, 1.8, size=26)
        y_ok = X_ok @ true_w + true_b + rng.normal(0.0, noise, size=26)

        X_fail = np.array([
            [0.25, 5.8, 42.0, 3.4],
            [0.28, 5.5, 44.0, 3.2],
            [0.22, 6.0, 40.0, 3.5],
            [0.30, 5.9, 45.0, 3.3],
            [0.26, 5.7, 43.0, 3.1],
        ])

        pool = rng.uniform([0.25, 1.0, 20.0, 0.5], [1.5, 6.0, 45.0, 3.5], size=(60, 4))

        hypotheses = [
            {"name": "AI_Surrogate_v1 (Near-True Physics)", "theta_raw": (true_w + np.array([0.001, -0.0005, 0.0001, -0.0005])).tolist(), "intercept_raw": true_b},
            {"name": "LLM_Guess_A (Ignores Flow Rate)", "theta_raw": [0.42, -0.02, 0.18, -0.22], "intercept_raw": 1.15},
            {"name": "LLM_Guess_B (Wrong Pressure Sign)", "theta_raw": [0.42, -0.35, 0.18, 0.30], "intercept_raw": 1.25},
            {"name": "Legacy_Rule_of_Thumb (Overfits Pitch)", "theta_raw": [0.85, -0.20, 0.05, -0.10], "intercept_raw": 1.40},
        ]

    elif preset_id == "battery_electrolyte":
        feature_names = ["li_ratio", "la_doping", "zr_doping", "sinter_temp_c", "pressure_mpa"]
        target_name = "ionic_conductivity_ms_cm"
        cost = 6000.0
        noise = 0.04
        true_w = np.array([1.20, 0.65, -0.45, 0.008, 0.015])
        true_b = -4.2

        X_ok = rng.uniform([0.8, 0.1, 0.1, 850.0, 50.0], [1.4, 0.6, 0.6, 1100.0, 250.0], size=(30, 5))
        y_ok = X_ok @ true_w + true_b + rng.normal(0.0, noise, size=30)

        X_fail = np.array([
            [1.38, 0.55, 0.58, 1180.0, 290.0],
            [1.35, 0.52, 0.55, 1190.0, 280.0],
            [1.40, 0.58, 0.59, 1170.0, 300.0],
            [1.36, 0.50, 0.54, 1185.0, 285.0],
        ])

        pool = rng.uniform([0.8, 0.1, 0.1, 850.0, 50.0], [1.4, 0.6, 0.6, 1200.0, 300.0], size=(70, 5))

        hypotheses = [
            {"name": "DFT_Calibrated_Model (Valid)", "theta_raw": (true_w + np.array([0.01, -0.01, 0.01, 0.0, 0.0])).tolist(), "intercept_raw": true_b},
            {"name": "Hallucinated_High_Zr_Boost", "theta_raw": [1.20, 0.65, 0.60, 0.008, 0.015], "intercept_raw": -4.6},
            {"name": "Temp_Independent_Claim", "theta_raw": [1.20, 0.65, -0.45, 0.0, 0.015], "intercept_raw": 3.5},
        ]

    elif preset_id == "wetlab_assay":
        feature_names = ["ph_level", "temp_c", "inducer_mm", "agitation_rpm"]
        target_name = "protein_yield_mg_l"
        cost = 1800.0
        noise = 1.2
        true_w = np.array([12.5, -1.8, 22.0, 0.06])
        true_b = -15.0

        X_ok = rng.uniform([6.2, 22.0, 0.2, 120.0], [7.8, 34.0, 1.5, 320.0], size=(24, 4))
        y_ok = X_ok @ true_w + true_b + rng.normal(0.0, noise, size=24)

        X_fail = np.array([
            [5.4, 39.5, 2.2, 420.0],
            [5.5, 40.0, 2.1, 410.0],
            [8.6, 39.0, 2.3, 430.0],
            [5.3, 38.5, 2.0, 400.0],
        ])

        pool = rng.uniform([5.3, 22.0, 0.2, 120.0], [8.6, 40.0, 2.3, 430.0], size=(60, 4))

        hypotheses = [
            {"name": "Kinetic_Mechanism_H1 (Valid)", "theta_raw": [12.3, -1.78, 21.8, 0.061], "intercept_raw": -14.8},
            {"name": "AI_High_Temp_Acceleration (False)", "theta_raw": [12.5, 2.5, 22.0, 0.06], "intercept_raw": -130.0},
            {"name": "pH_Insensitive_Claim (False)", "theta_raw": [0.5, -1.8, 22.0, 0.06], "intercept_raw": 68.0},
        ]
    else:
        raise ValueError(f"Unknown preset_id: {preset_id}")

    vault = FalsificationVault(
        feature_names=feature_names,
        target_name=target_name,
        noise_std=noise,
        cost_per_experiment_usd=cost,
        name=preset_id,
    )
    vault.ingest(X_ok, y_ok, status=["ok"] * len(y_ok))
    vault.ingest(X_fail, [None] * len(X_fail), status=["crash"] * len(X_fail))

    return {
        "preset_id": preset_id,
        "vault": vault,
        "candidate_pool": pool,
        "hypotheses": hypotheses,
        "true_w": true_w.tolist(),
        "true_b": true_b,
    }
