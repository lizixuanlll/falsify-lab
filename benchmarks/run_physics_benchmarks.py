"""Rigorous Multi-Seed Nonlinear Physics & Ablation Benchmark Suite for FalsifyLab v0.2.0.

Runs 30 independent random seeds across 3 nonlinear physical simulators with
genuine physical crash/failure zones:
  1. MicroChannelCFD: Nonlinear Nusselt convection thermal resistance + cavitation/mesh-divergence crash
  2. SolidStateBatteryArrhenius: Nonlinear Arrhenius ionic conductivity + thermal-runaway sintering crack
  3. BioreactorHillKinetics: Nonlinear Hill/Michaelis-Menten protein yield + pH/thermal cell lysis crash

Experiments:
  - Exp 1: Calibration (False Rejection Rate <= alpha) & Zero-Cost Falsification Power on Unseen Hypotheses
  - Exp 2: 5-Generation Compounding Head-to-Head (Naive Lab vs Greedy BO vs LHS/Random vs FalsifyLab)
  - Exp 4: 4-Way Component Ablation (Full vs No Failure-as-Signal vs Greedy No-Joint vs Naive Uncalibrated)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from scipy.stats import chi2

from falsify_lab import FalsificationVault


# ---------------------------------------------------------------------------
# 1. Three Nonlinear Physical Simulators with Genuine Crash/Failure Zones
# ---------------------------------------------------------------------------
@dataclass
class PhysicsSimulator:
    name: str
    feature_names: List[str]
    target_name: str
    bounds: Tuple[np.ndarray, np.ndarray]
    noise_std: float
    cost_per_exp_usd: float
    eval_true: Callable[[np.ndarray], np.ndarray]
    is_crash: Callable[[np.ndarray], np.ndarray]


def make_simulators() -> Dict[str, PhysicsSimulator]:
    # 1. Micro-channel liquid cooling CFD (Nusselt convection + pressure-drop cavitation crash)
    def cfd_true(X: np.ndarray) -> np.ndarray:
        pitch, flow, temp, press = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        # Nonlinear thermal resistance R_th (C/W): decreases as flow^0.65, rises with pitch^1.2 & temp coupling
        return (
            0.35 * (pitch ** 1.25)
            + 1.65 / (flow ** 0.65 + 0.35)
            + 0.012 * (temp - 25.0)
            - 0.08 * press * np.sqrt(flow)
            + 0.06 * ((pitch - 0.85) ** 2)
            + 0.45
        )

    def cfd_crash(X: np.ndarray) -> np.ndarray:
        # Cavitation / CFD mesh divergence when narrow pitch + high flow + extreme inlet pressure
        pitch, flow, _, press = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        return (flow / np.maximum(pitch, 0.1) > 13.5) | ((press > 2.95) & (pitch < 0.45))

    # 2. Solid-state battery electrolyte (Arrhenius conductivity + high-temp sintering crack)
    def bat_true(X: np.ndarray) -> np.ndarray:
        li, la, zr, temp_c, press = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]
        temp_k = temp_c + 273.15
        # Arrhenius factor exp(-Ea / kT) + doping optimum
        arrhenius = 8.5 * np.exp(-2600.0 / temp_k)
        doping = 1.4 - 2.2 * ((li - 1.12) ** 2) - 1.8 * ((la - 0.35) ** 2) - 1.2 * ((zr - 0.28) ** 2)
        densification = 0.25 * np.log1p(press / 80.0)
        return arrhenius * np.maximum(doping, 0.2) + densification

    def bat_crash(X: np.ndarray) -> np.ndarray:
        # Thermal runaway / pellet fracture at excessive sintering temperature + pressure + Li excess
        li, _, _, temp_c, press = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]
        return ((temp_c > 1135.0) & (press > 225.0)) | ((li > 1.33) & (temp_c > 1110.0))

    # 3. Automated wet-lab bioreactor (Hill kinetics + pH/temperature cell lysis crash)
    def bio_true(X: np.ndarray) -> np.ndarray:
        ph, temp, inducer, rpm = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        # Gaussian pH & thermal optimum * Hill induction curve * oxygen transfer
        ph_fac = np.exp(-0.5 * ((ph - 7.1) / 0.65) ** 2)
        t_fac = np.exp(-0.5 * ((temp - 29.5) / 4.2) ** 2)
        hill = (inducer ** 1.8) / (0.45 ** 1.8 + inducer ** 1.8)
        o2 = 1.0 - np.exp(-rpm / 160.0)
        return 120.0 * ph_fac * t_fac * hill * o2 + 5.0

    def bio_crash(X: np.ndarray) -> np.ndarray:
        # Cell lysis / foaming crash at extreme pH, thermal shock, or shear stress
        ph, temp, _, rpm = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        return (temp > 37.5) | (ph < 5.7) | (ph > 8.35) | ((rpm > 395.0) & (temp > 34.5))

    return {
        "chip_thermal_cfd": PhysicsSimulator(
            name="chip_thermal_cfd",
            feature_names=["fin_pitch_mm", "flow_rate_lpm", "coolant_temp_c", "inlet_pressure_bar"],
            target_name="thermal_resistance_c_per_w",
            bounds=(np.array([0.22, 1.0, 20.0, 0.5]), np.array([1.5, 6.0, 45.0, 3.4])),
            noise_std=0.025,
            cost_per_exp_usd=4500.0,
            eval_true=cfd_true,
            is_crash=cfd_crash,
        ),
        "battery_arrhenius": PhysicsSimulator(
            name="battery_arrhenius",
            feature_names=["li_ratio", "la_doping", "zr_doping", "sinter_temp_c", "pressure_mpa"],
            target_name="ionic_conductivity_ms_cm",
            bounds=(np.array([0.8, 0.1, 0.1, 850.0, 50.0]), np.array([1.4, 0.6, 0.6, 1200.0, 300.0])),
            noise_std=0.035,
            cost_per_exp_usd=6000.0,
            eval_true=bat_true,
            is_crash=bat_crash,
        ),
        "bioreactor_hill": PhysicsSimulator(
            name="bioreactor_hill",
            feature_names=["ph_level", "temp_c", "inducer_mm", "agitation_rpm"],
            target_name="protein_yield_mg_l",
            bounds=(np.array([5.3, 22.0, 0.15, 100.0]), np.array([8.6, 40.0, 2.2, 430.0])),
            noise_std=1.5,
            cost_per_exp_usd=1800.0,
            eval_true=bio_true,
            is_crash=bio_crash,
        ),
    }


def sample_uniform(rng: np.random.Generator, bounds: Tuple[np.ndarray, np.ndarray], n: int) -> np.ndarray:
    lo, hi = bounds
    return rng.uniform(lo, hi, size=(n, len(lo)))


def sample_lhs(rng: np.random.Generator, bounds: Tuple[np.ndarray, np.ndarray], n: int) -> np.ndarray:
    lo, hi = bounds
    d = len(lo)
    pts = np.zeros((n, d))
    for j in range(d):
        perm = rng.permutation(n)
        pts[:, j] = lo[j] + (perm + rng.uniform(0, 1, size=n)) / n * (hi[j] - lo[j])
    return pts


def query_simulator(
    sim: PhysicsSimulator, X: np.ndarray, rng: np.random.Generator
) -> Tuple[List[Any], List[str], int]:
    crashes = sim.is_crash(X)
    y_clean = sim.eval_true(X)
    y_out: List[Any] = []
    st_out: List[str] = []
    n_crash = 0
    for i in range(len(X)):
        if crashes[i]:
            y_out.append(None)
            st_out.append("crash")
            n_crash += 1
        else:
            y_out.append(float(y_clean[i] + rng.normal(0.0, sim.noise_std)))
            st_out.append("ok")
    return y_out, st_out, n_crash


def make_unseen_hypotheses(sim: PhysicsSimulator, rng: np.random.Generator, n_bad: int = 8) -> List[Tuple[str, bool, Callable[[np.ndarray], np.ndarray]]]:
    """Generate 1 true physical hypothesis + n_bad diverse false physical hypotheses."""
    hyps: List[Tuple[str, bool, Callable[[np.ndarray], np.ndarray]]] = [
        ("true_physics", True, sim.eval_true)
    ]
    lo, hi = sim.bounds
    mid = 0.5 * (lo + hi)
    span = hi - lo

    for k in range(n_bad):
        mode = k % 4
        if mode == 0:
            # Missing / dropped feature dependence
            drop_j = int(rng.integers(0, len(lo)))
            def fn_drop(X: np.ndarray, dj: int = drop_j) -> np.ndarray:
                Xc = X.copy()
                Xc[:, dj] = mid[dj]
                return sim.eval_true(Xc)
            hyps.append((f"false_drop_feat_{k}", False, fn_drop))
        elif mode == 1:
            # Wrong physical scaling / bias shift (moderate 3-5 sigma)
            scale_err = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.35))
            def fn_scale(X: np.ndarray, se: float = scale_err) -> np.ndarray:
                base = sim.eval_true(X)
                return base * (1.0 + se)
            hyps.append((f"false_scale_bias_{k}", False, fn_scale))
        elif mode == 2:
            # Flipped interaction direction along one axis
            flip_j = int(rng.integers(0, len(lo)))
            def fn_flip(X: np.ndarray, fj: int = flip_j) -> np.ndarray:
                Xc = X.copy()
                Xc[:, fj] = lo[fj] + hi[fj] - Xc[:, fj]
                return sim.eval_true(Xc)
            hyps.append((f"false_flipped_axis_{k}", False, fn_flip))
        else:
            # Localized nonlinear misspecification bump (adversarial blindspot hypothesis!)
            center = rng.uniform(lo + 0.15 * span, hi - 0.15 * span)
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 10.0) * sim.noise_std)
            bw = 0.45 * span
            def fn_bump(X: np.ndarray, c: np.ndarray = center, a: float = amp, b: np.ndarray = bw) -> np.ndarray:
                d2 = np.sum(((X - c) / b) ** 2, axis=1)
                return sim.eval_true(X) + a * np.exp(-0.5 * d2)
            hyps.append((f"false_blindspot_bump_{k}", False, fn_bump))
    return hyps


def mean_ci95(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(max(len(arr), 1))) if len(arr) > 1 else 0.0
    return {"mean": round(m, 4), "ci95": round(1.96 * se, 4), "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4)}


# ---------------------------------------------------------------------------
# Experiment 1: Multi-Seed Calibration & Zero-Cost Falsification Power
# ---------------------------------------------------------------------------
def run_exp1_calibration(sims: Dict[str, PhysicsSimulator], n_seeds: int = 30) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sname, sim in sims.items():
        false_rej_rates = []
        true_fal_rates = []
        linear_misspec_detected = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(1000 + seed)
            # Collect 45 initial Latin-Hypercube experiments (some will crash!)
            X0 = sample_lhs(rng, sim.bounds, 45)
            y0, st0, _ = query_simulator(sim, X0, rng)

            # Check linear misspecification red light on nonlinear physics
            v_lin = FalsificationVault(
                feature_names=sim.feature_names,
                target_name=sim.target_name,
                noise_std=sim.noise_std,
                cost_per_experiment_usd=sim.cost_per_exp_usd,
                basis="linear",
            )
            v_lin.ingest(X0, y0, status=st0)
            linear_misspec_detected.append(1.0 if v_lin.audit().misspecification_alert else 0.0)

            # Compile poly2 vault for nonlinear physics
            v_poly = FalsificationVault(
                feature_names=sim.feature_names,
                target_name=sim.target_name,
                noise_std=sim.noise_std,
                cost_per_experiment_usd=sim.cost_per_exp_usd,
                basis="poly2",
                alpha=0.01,
            )
            v_poly.ingest(X0, y0, status=st0)

            hyps = make_unseen_hypotheses(sim, rng, n_bad=10)
            # True physics hypothesis
            c_true = v_poly.falsify("true_physics", predict_fn=hyps[0][2], check_failure_zone=False)
            false_rej_rates.append(1.0 if c_true.falsified else 0.0)

            # 10 unseen bad hypotheses (zero extra queries!)
            bad_caught = 0
            for hname, _, hfn in hyps[1:]:
                c_bad = v_poly.falsify(hname, predict_fn=hfn, check_failure_zone=False)
                if c_bad.falsified:
                    bad_caught += 1
            true_fal_rates.append(bad_caught / (len(hyps) - 1))

        out[sname] = {
            "n_seeds": n_seeds,
            "false_rejection_rate": mean_ci95(false_rej_rates),
            "zero_cost_falsification_power": mean_ci95(true_fal_rates),
            "linear_misspec_redlight_rate": mean_ci95(linear_misspec_detected),
        }
    return out


# ---------------------------------------------------------------------------
# Experiment 2: 5-Generation Compounding Head-to-Head (4 Methods, 30 Seeds)
# ---------------------------------------------------------------------------
def run_exp2_compounding(sims: Dict[str, PhysicsSimulator], n_seeds: int = 30) -> Dict[str, Any]:
    """Compare 4 strategies over 5 sequential generations of 6 new hypotheses each (30 unseen hypotheses).

    For each generation g=1..5:
      - 6 new hypotheses arrive (1 near-true/valid + 5 false).
      - Naive Lab: has no compounding vault; must run 6 validation experiments per hypothesis (36/gen).
      - Greedy / Myopic BO: builds vault from initial 20 runs + 5 greedy max-y runs/gen (drops crashes),
        uses vault to gate hypotheses; any surviving false hypothesis triggers 6 wasted confirmatory runs.
      - LHS / Random: builds vault from initial 20 runs + 5 random runs/gen, gates hypotheses.
      - FalsifyLab (Joint Frontier + Failure-as-Signal): builds vault from initial 20 runs + 5 Joint Frontier
        safety-weighted runs/gen, gates hypotheses at 0 cost.
    """
    out: Dict[str, Any] = {}
    n_gens = 5
    batch_B = 5
    hyps_per_gen = 6
    validation_cost_runs = 6  # runs needed to manually test a hypothesis that survives the gate

    for sname, sim in sims.items():
        methods = ["naive_lab", "greedy_bo", "random_doe", "falsify_lab"]
        metrics: Dict[str, Dict[str, List[float]]] = {
            m: {"total_cost_usd": [], "total_crashes": [], "zero_cost_reject_rate": [], "final_lambda_min": [], "false_reject_rate": []}
            for m in methods
        }

        for seed in range(n_seeds):
            rng_init = np.random.default_rng(2000 + seed)
            # Identical initial 22-run history for all adaptive methods (skewed/partial initial coverage!)
            lo, hi = sim.bounds
            X_init = rng_init.uniform(lo, lo + 0.72 * (hi - lo), size=(22, len(lo)))
            y_init, st_init, crashes_init = query_simulator(sim, X_init, rng_init)

            # Pre-generate 5 generations of candidate pools & unseen hypotheses (100% shared across methods)
            gen_pools = [sample_uniform(rng_init, sim.bounds, 120) for _ in range(n_gens)]
            gen_hyps = [make_unseen_hypotheses(sim, rng_init, n_bad=hyps_per_gen - 1) for _ in range(n_gens)]

            # 1. Naive Lab (disposable experiments: tests every incoming hypothesis from scratch)
            naive_runs = 0
            naive_crashes = 0
            for g in range(n_gens):
                for _ in range(hyps_per_gen):
                    Xg = sample_uniform(rng_init, sim.bounds, validation_cost_runs)
                    _, _, cr = query_simulator(sim, Xg, rng_init)
                    naive_runs += validation_cost_runs
                    naive_crashes += cr
            metrics["naive_lab"]["total_cost_usd"].append(naive_runs * sim.cost_per_exp_usd)
            metrics["naive_lab"]["total_crashes"].append(float(naive_crashes))
            metrics["naive_lab"]["zero_cost_reject_rate"].append(0.0)
            metrics["naive_lab"]["final_lambda_min"].append(0.0)
            metrics["naive_lab"]["false_reject_rate"].append(0.0)

            # 2, 3, 4. Vault-based methods
            for m in ("greedy_bo", "random_doe", "falsify_lab"):
                rng_m = np.random.default_rng(3000 + seed)
                vault = FalsificationVault(
                    feature_names=sim.feature_names,
                    target_name=sim.target_name,
                    noise_std=sim.noise_std,
                    cost_per_experiment_usd=sim.cost_per_exp_usd,
                    basis="poly2",
                    alpha=0.01,
                )
                vault.ingest(X_init, y_init, status=st_init)
                total_runs = len(X_init)
                total_crashes = crashes_init
                bad_total = 0
                bad_rejected_zero = 0
                true_total = 0
                true_falsely_rejected = 0

                for g in range(n_gens):
                    pool = gen_pools[g]
                    if m == "greedy_bo":
                        # Standard myopic optimization: pick top predicted y (or lowest thermal resistance for CFD)
                        preds = vault.predict(pool)
                        order = np.argsort(preds) if sname == "chip_thermal_cfd" else np.argsort(-preds)
                        sel_idx = order[:batch_B]
                    elif m == "random_doe":
                        sel_idx = rng_m.choice(len(pool), size=batch_B, replace=False)
                    else:
                        batch = vault.recommend(pool, batch_size=batch_B, use_failure_avoidance=True)
                        sel_idx = np.array(batch.selected_indices, dtype=int)

                    X_new = pool[sel_idx]
                    y_new, st_new, cr = query_simulator(sim, X_new, rng_m)
                    total_runs += batch_B
                    total_crashes += cr
                    # Greedy drops crash points (standard BO behavior); FalsifyLab keeps them!
                    if m == "greedy_bo":
                        ok_mask = [s == "ok" for s in st_new]
                        if any(ok_mask):
                            vault.ingest(X_new[ok_mask], [y for y, ok in zip(y_new, ok_mask) if ok], status=["ok"] * sum(ok_mask))
                    else:
                        vault.ingest(X_new, y_new, status=st_new)

                    # Now gate the generation's 6 new unseen hypotheses at 0 cost!
                    for hname, is_true, hfn in gen_hyps[g]:
                        cert = vault.falsify(hname, predict_fn=hfn, check_failure_zone=False)
                        if is_true:
                            true_total += 1
                            if cert.falsified:
                                true_falsely_rejected += 1
                        else:
                            bad_total += 1
                            if cert.falsified:
                                bad_rejected_zero += 1
                            else:
                                # Missed false hypothesis -> must spend validation runs in the lab to catch it!
                                Xv = sample_uniform(rng_m, sim.bounds, validation_cost_runs)
                                _, _, cr_v = query_simulator(sim, Xv, rng_m)
                                total_runs += validation_cost_runs
                                total_crashes += cr_v

                audit = vault.audit()
                metrics[m]["total_cost_usd"].append(total_runs * sim.cost_per_exp_usd)
                metrics[m]["total_crashes"].append(float(total_crashes))
                metrics[m]["zero_cost_reject_rate"].append(bad_rejected_zero / max(bad_total, 1))
                metrics[m]["final_lambda_min"].append(audit.lambda_min_normalized)
                metrics[m]["false_reject_rate"].append(true_falsely_rejected / max(true_total, 1))

        out[sname] = {
            m: {k: mean_ci95(v) for k, v in md.items()}
            for m, md in metrics.items()
        }
    return out


# ---------------------------------------------------------------------------
# Experiment 4: 4-Way Component Ablation (30 Seeds on chip_thermal_cfd)
# ---------------------------------------------------------------------------
def run_exp4_ablation(sim: PhysicsSimulator, n_seeds: int = 30) -> Dict[str, Any]:
    """Ablate each core component:
      1. full_falsify_lab: Joint Frontier + Failure-as-Signal + Anytime-Valid threshold
      2. no_failure_as_signal: Joint Frontier without crash avoidance
      3. no_joint_frontier: Myopic greedy selection (with Failure-as-Signal)
      4. no_anytime_valid: Uncalibrated fixed-sample chi2 (alpha=0.05) under 10 sequential peeks
    """
    variants = ["full_falsify_lab", "no_failure_as_signal", "no_joint_frontier", "no_anytime_valid"]
    res: Dict[str, Dict[str, List[float]]] = {
        v: {"crashes": [], "final_lambda_min": [], "zero_cost_reject_rate": [], "sequential_false_reject_rate": []}
        for v in variants
    }

    for seed in range(n_seeds):
        rng_base = np.random.default_rng(5000 + seed)
        lo, hi = sim.bounds
        X_init = rng_base.uniform(lo, lo + 0.72 * (hi - lo), size=(20, len(lo)))
        y_init, st_init, cr_init = query_simulator(sim, X_init, rng_base)
        pools = [sample_uniform(rng_base, sim.bounds, 100) for _ in range(6)]
        hyps = make_unseen_hypotheses(sim, rng_base, n_bad=12)

        for v in variants:
            rng_v = np.random.default_rng(6000 + seed)
            vault = FalsificationVault(
                feature_names=sim.feature_names,
                target_name=sim.target_name,
                noise_std=sim.noise_std,
                basis="poly2",
                alpha=0.01,
            )
            vault.ingest(X_init, y_init, status=st_init)
            crashes = cr_init
            ever_falsely_rejected = False

            for step in range(6):
                pool = pools[step]
                if v == "full_falsify_lab" or v == "no_anytime_valid":
                    batch = vault.recommend(pool, batch_size=5, use_failure_avoidance=True)
                    sel = batch.selected_indices
                elif v == "no_failure_as_signal":
                    batch = vault.recommend(pool, batch_size=5, use_failure_avoidance=False)
                    sel = batch.selected_indices
                else:  # no_joint_frontier (myopic greedy)
                    preds = vault.predict(pool)
                    sel = np.argsort(preds)[:5].tolist()

                Xn = pool[sel]
                yn, stn, cr = query_simulator(sim, Xn, rng_v)
                crashes += cr
                vault.ingest(Xn, yn, status=stn)

                # Sequential peeking on TRUE physics at every step
                if v == "no_anytime_valid":
                    # Naive fixed-horizon chi2 at alpha=0.05 without anytime-valid correction
                    X_ok = np.vstack(vault._X_ok)
                    y_ok = np.asarray(vault._y_ok)
                    diff = y_ok - sim.eval_true(X_ok)
                    stat = float(np.sum(diff ** 2) / (sim.noise_std ** 2))
                    if stat > float(chi2.ppf(0.95, df=len(y_ok))):
                        ever_falsely_rejected = True
                else:
                    c_true = vault.falsify("true_physics", predict_fn=sim.eval_true, check_failure_zone=False)
                    if c_true.falsified:
                        ever_falsely_rejected = True

            caught = sum(1 for hname, _, hfn in hyps[1:] if vault.falsify(hname, predict_fn=hfn, check_failure_zone=False).falsified)
            res[v]["crashes"].append(float(crashes))
            res[v]["final_lambda_min"].append(vault.audit().lambda_min_normalized)
            res[v]["zero_cost_reject_rate"].append(caught / (len(hyps) - 1))
            res[v]["sequential_false_reject_rate"].append(1.0 if ever_falsely_rejected else 0.0)

    return {v: {k: mean_ci95(vals) for k, vals in d.items()} for v, d in res.items()}


def main() -> None:
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    sims = make_simulators()

    print("[1/3] Running Exp 1: 30-seed Calibration & Zero-Cost Falsification Power...")
    exp1 = run_exp1_calibration(sims, n_seeds=30)

    print("[2/3] Running Exp 2: 30-seed 5-Generation Compounding Head-to-Head (4 Methods)...")
    exp2 = run_exp2_compounding(sims, n_seeds=30)

    print("[3/3] Running Exp 4: 30-seed 4-Way Component Ablation...")
    exp4 = run_exp4_ablation(sims["chip_thermal_cfd"], n_seeds=30)

    bundle = {
        "version": "0.2.0",
        "n_seeds": 30,
        "exp1_calibration_and_power": exp1,
        "exp2_compounding_head_to_head": exp2,
        "exp4_ablation_chip_cfd": exp4,
    }
    out_path = out_dir / "physics_benchmark_results.json"
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full benchmark results -> {out_path}")

    # Compact console summary
    print("\n=== EXP 1 SUMMARY (30 seeds, 99% confidence) ===")
    for s, d in exp1.items():
        print(
            f"  {s:20s} | FalseRej={d['false_rejection_rate']['mean']*100:4.2f}% "
            f"| ZeroCostPower={d['zero_cost_falsification_power']['mean']*100:5.1f}% "
            f"| LinearRedLight={d['linear_misspec_redlight_rate']['mean']*100:5.1f}%"
        )

    print("\n=== EXP 2 SUMMARY (5 Generations, 30 Unseen Hypotheses, 30 Seeds) ===")
    for s, md in exp2.items():
        print(f"  [{s}]")
        for m, d in md.items():
            print(
                f"    {m:13s} | Cost=${d['total_cost_usd']['mean']:9,.0f} ± {d['total_cost_usd']['ci95']:6,.0f} "
                f"| Crashes={d['total_crashes']['mean']:4.1f} "
                f"| 0-CostReject={d['zero_cost_reject_rate']['mean']*100:5.1f}% "
                f"| FalseRej={d['false_reject_rate']['mean']*100:4.2f}% "
                f"| lam_min={d['final_lambda_min']['mean']:.4f}"
            )

    print("\n=== EXP 4 ABLATION (chip_thermal_cfd, 30 Seeds) ===")
    for v, d in exp4.items():
        print(
            f"  {v:22s} | Crashes={d['crashes']['mean']:4.1f} "
            f"| lam_min={d['final_lambda_min']['mean']:.4f} "
            f"| 0-CostReject={d['zero_cost_reject_rate']['mean']*100:5.1f}% "
            f"| SeqFalseRej={d['sequential_false_reject_rate']['mean']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
