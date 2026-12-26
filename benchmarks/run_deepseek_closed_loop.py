"""Experiment 3: Live 5-Generation DeepSeek Closed-Loop Autonomous Discovery Benchmark.

Tests FalsifyLab in a real LLM-in-the-loop scientific discovery workflow on TWO
nonlinear physical simulators (MicroChannelCFD & SolidStateBatteryArrhenius):
  - Generation 1 starts with a linear-basis vault -> FalsifyLab's Unknown-Unknown Red Light
    fires (p < 0.01), informing DeepSeek that linear physics is misspecified!
  - Across 5 sequential generations, DeepSeek proposes 6 candidate physical equations
    per generation (30 real LLM hypotheses per domain = 60 total real LLM hypotheses!)
    written as safe vectorized numpy expressions.
  - FalsifyLab compiles every run (including crashes), gates every AI hypothesis at
    ZERO experimental cost, and compares total R&D spend vs. Naive LLM-to-Lab!

Usage:
    $env:DEEPSEEK_API_KEY="sk-..."
    python benchmarks/run_deepseek_closed_loop.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import requests

from falsify_lab import FalsificationVault
from run_physics_benchmarks import make_simulators, query_simulator, sample_lhs, sample_uniform


SAFE_NS = {
    "np": np,
    "exp": np.exp,
    "log": np.log,
    "log1p": np.log1p,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "sin": np.sin,
    "cos": np.cos,
    "__builtins__": {},
}


def compile_formula_fn(expr: str, feature_names: List[str]) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """Safely compile a DeepSeek-proposed physical formula into a vectorized predictor."""
    if not expr or any(bad in expr for bad in ("import", "__", "exec", "eval", "open", "os", "sys", "lambda")):
        return None
    try:
        code = compile(expr, "<llm_formula>", "eval")
    except SyntaxError:
        return None

    def fn(X: np.ndarray) -> np.ndarray:
        env = dict(SAFE_NS)
        for j, name in enumerate(feature_names):
            env[name] = X[:, j]
        val = eval(code, env, {})
        arr = np.broadcast_to(np.asarray(val, dtype=float), (X.shape[0],)).copy()
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite prediction")
        return arr

    return fn


def ask_deepseek_hypotheses(
    api_key: str,
    domain_desc: str,
    feature_names: List[str],
    target_name: str,
    sample_rows: List[Dict[str, Any]],
    audit_summary: Dict[str, Any],
    generation: int,
    prior_feedback: List[str],
    n_hyps: int = 6,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    feedback_txt = "\n".join(prior_feedback[-8:]) if prior_feedback else "None yet."
    prompt = (
        f"You are an AI physicist in Generation {generation}/5 of autonomous closed-loop discovery.\n"
        f"Domain: {domain_desc}\n"
        f"Exact variable names you MUST use in formulas: {feature_names}\n"
        f"Target: {target_name}\n"
        f"Vault Audit: n_ok={audit_summary['n_ok']}, n_failed={audit_summary['n_failed']}, "
        f"r2={audit_summary['r2_in_sample']}, misspecification_alert={audit_summary['misspecification_alert']}.\n"
        f"Recent Lab Observations (sample of 10 valid rows):\n{json.dumps(sample_rows[:10])}\n"
        f"Prior Falsification Feedback:\n{feedback_txt}\n\n"
        f"Propose {n_hyps} candidate closed-form physical equations for {target_name} using ONLY the exact variable names "
        f"above and numpy functions (exp, log, log1p, sqrt, maximum, **, +, -, *, /). "
        f"Make at least 2 refined models that fit the observed data closely and 4 distinct alternative physical mechanisms.\n"
        f"Return STRICT JSON ONLY:\n"
        f'{{"hypotheses": [{{"name": "short_id", "formula": "python_expression", "rationale": "1 short sentence"}}]}}'
    )

    resp = requests.post(
        "https://api.deepseek.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": "Output strict valid JSON only. No markdown fences."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.65,
            "max_tokens": 1400,
        },
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    usage = data.get("usage", {})
    content = data["choices"][0]["message"]["content"].strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.DOTALL).strip()
    parsed = json.loads(cleaned)
    return parsed.get("hypotheses", []), usage


def run_domain_closed_loop(sim_key: str, domain_desc: str, api_key: str, n_gens: int = 5, n_hyps_per_gen: int = 6) -> Dict[str, Any]:
    sims = make_simulators()
    sim = sims[sim_key]
    rng = np.random.default_rng(777 if sim_key == "chip_thermal_cfd" else 888)

    # Initial 22 runs
    X_init = sample_lhs(rng, sim.bounds, 22)
    y_init, st_init, cr_init = query_simulator(sim, X_init, rng)

    # Step 0: Start with LINEAR vault -> check if Red Light catches nonlinear physics!
    v_lin = FalsificationVault(
        feature_names=sim.feature_names,
        target_name=sim.target_name,
        noise_std=sim.noise_std,
        cost_per_experiment_usd=sim.cost_per_exp_usd,
        basis="linear",
        name=f"{sim_key}_linear_check",
    )
    v_lin.ingest(X_init, y_init, status=st_init)
    lin_audit = v_lin.audit()

    # Upgrade to poly2 vault after Red Light triggers
    vault = FalsificationVault(
        feature_names=sim.feature_names,
        target_name=sim.target_name,
        noise_std=sim.noise_std,
        cost_per_experiment_usd=sim.cost_per_exp_usd,
        basis="poly2",
        name=sim_key,
    )
    vault.ingest(X_init, y_init, status=st_init)

    total_runs_falsify = len(X_init)
    total_crashes_falsify = cr_init
    validation_runs_per_hyp = 6

    total_proposed = 0
    total_valid_syntax = 0
    total_falsified_zero_cost = 0
    total_survived = 0
    total_tokens = 0
    prior_feedback: List[str] = []
    if lin_audit.misspecification_alert:
        prior_feedback.append(
            f"RED-LIGHT ALERT: Linear model was rejected (p={lin_audit.misspecification_p_value:.2e}). "
            f"True physics is strongly nonlinear; include power laws, exponentials, or quadratic couplings."
        )

    gen_logs: List[Dict[str, Any]] = []

    for g in range(1, n_gens + 1):
        # Format 10 recent valid observations for DeepSeek
        X_ok = np.vstack(vault._X_ok)
        y_ok = np.asarray(vault._y_ok)
        idx_sample = np.linspace(0, len(y_ok) - 1, min(10, len(y_ok)), dtype=int)
        sample_rows = [
            {**{sim.feature_names[j]: round(float(X_ok[i, j]), 3) for j in range(len(sim.feature_names))}, sim.target_name: round(float(y_ok[i]), 4)}
            for i in idx_sample
        ]
        audit = vault.audit()

        hyps, usage = ask_deepseek_hypotheses(
            api_key=api_key,
            domain_desc=domain_desc,
            feature_names=sim.feature_names,
            target_name=sim.target_name,
            sample_rows=sample_rows,
            audit_summary=audit.to_dict(),
            generation=g,
            prior_feedback=prior_feedback,
            n_hyps=n_hyps_per_gen,
        )
        total_tokens += int(usage.get("total_tokens", 0))

        gen_certs = []
        best_rmse = 1e9
        best_formula = ""
        for h in hyps:
            total_proposed += 1
            hname = str(h.get("name", f"g{g}_h{total_proposed}"))
            formula = str(h.get("formula", ""))
            fn = compile_formula_fn(formula, sim.feature_names)
            if fn is None:
                continue
            try:
                _ = fn(X_ok[:2])
                cert = vault.falsify(hname, predict_fn=fn, check_failure_zone=False)
            except Exception:
                continue

            total_valid_syntax += 1
            if cert.rmse_on_vault < best_rmse:
                best_rmse = cert.rmse_on_vault
                best_formula = formula
            if cert.falsified:
                total_falsified_zero_cost += 1
                prior_feedback.append(f"Gen{g} {hname} FALSIFIED (RMSE={cert.rmse_on_vault:.4f}, stat={cert.subspace_statistic:.1f}>{cert.subspace_threshold:.1f})")
            else:
                total_survived += 1
                prior_feedback.append(f"Gen{g} {hname} SURVIVED (RMSE={cert.rmse_on_vault:.4f}) formula={formula}")

            gen_certs.append({
                "name": hname,
                "formula": formula,
                "verdict": cert.verdict,
                "falsified": cert.falsified,
                "rmse": cert.rmse_on_vault,
                "subspace_stat": cert.subspace_statistic,
                "subspace_crit": cert.subspace_threshold,
            })

        # Plan & run next compounding batch of 5 runs on the Joint Frontier
        pool = sample_uniform(rng, sim.bounds, 100)
        batch = vault.recommend(pool, batch_size=5, use_failure_avoidance=True)
        X_new = pool[batch.selected_indices]
        y_new, st_new, cr = query_simulator(sim, X_new, rng)
        vault.ingest(X_new, y_new, status=st_new)
        total_runs_falsify += 5
        total_crashes_falsify += cr

        print(
            f"  [{sim_key} Gen {g}/{n_gens}] valid_hyps={len(gen_certs)} | "
            f"falsified_0cost={sum(1 for c in gen_certs if c['falsified'])} | "
            f"best_RMSE={best_rmse:.4f} | crashes_added={cr}"
        )
        gen_logs.append({
            "generation": g,
            "best_rmse": round(best_rmse, 5) if best_rmse < 1e8 else None,
            "best_formula": best_formula,
            "certificates": gen_certs,
            "batch_crashes": cr,
        })

    # Compare total R&D spend: Naive LLM-to-Lab tests every valid AI hypothesis with 6 runs
    naive_runs = total_valid_syntax * validation_runs_per_hyp
    naive_cost_usd = naive_runs * sim.cost_per_exp_usd
    falsify_cost_usd = (total_runs_falsify + total_survived * validation_runs_per_hyp) * sim.cost_per_exp_usd
    net_savings_usd = naive_cost_usd - falsify_cost_usd
    savings_pct = 100.0 * net_savings_usd / max(naive_cost_usd, 1.0)

    return {
        "domain": sim_key,
        "linear_red_light_triggered": lin_audit.misspecification_alert,
        "linear_red_light_pvalue": lin_audit.misspecification_p_value,
        "n_generations": n_gens,
        "total_llm_proposed": total_proposed,
        "total_valid_executable_hypotheses": total_valid_syntax,
        "total_falsified_at_zero_cost": total_falsified_zero_cost,
        "zero_cost_rejection_rate_pct": round(100.0 * total_falsified_zero_cost / max(total_valid_syntax, 1), 1),
        "total_survived": total_survived,
        "naive_llm_to_lab_cost_usd": round(naive_cost_usd, 2),
        "falsify_lab_total_cost_usd": round(falsify_cost_usd, 2),
        "net_savings_usd": round(net_savings_usd, 2),
        "cost_reduction_pct": round(savings_pct, 1),
        "total_crashes_falsify_lab": total_crashes_falsify,
        "deepseek_total_tokens": total_tokens,
        "generations": gen_logs,
    }


def main() -> None:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("Set DEEPSEEK_API_KEY environment variable first.")

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Running Exp 3: Live 5-Generation DeepSeek Closed-Loop Benchmark ===")
    r_cfd = run_domain_closed_loop(
        "chip_thermal_cfd",
        "GPU micro-channel liquid cooling: thermal_resistance_c_per_w (C/W) vs fin_pitch_mm, flow_rate_lpm, coolant_temp_c, inlet_pressure_bar",
        api_key=api_key,
    )
    r_bat = run_domain_closed_loop(
        "battery_arrhenius",
        "Solid-state battery electrolyte: ionic_conductivity_ms_cm (mS/cm) vs li_ratio, la_doping, zr_doping, sinter_temp_c, pressure_mpa",
        api_key=api_key,
    )

    summary = {
        "model": "deepseek-chat",
        "domains": {
            "chip_thermal_cfd": r_cfd,
            "battery_arrhenius": r_bat,
        },
        "aggregate": {
            "total_executable_llm_hypotheses": r_cfd["total_valid_executable_hypotheses"] + r_bat["total_valid_executable_hypotheses"],
            "total_falsified_at_zero_cost": r_cfd["total_falsified_at_zero_cost"] + r_bat["total_falsified_at_zero_cost"],
            "total_naive_cost_usd": r_cfd["naive_llm_to_lab_cost_usd"] + r_bat["naive_llm_to_lab_cost_usd"],
            "total_falsify_lab_cost_usd": r_cfd["falsify_lab_total_cost_usd"] + r_bat["falsify_lab_total_cost_usd"],
            "total_net_savings_usd": r_cfd["net_savings_usd"] + r_bat["net_savings_usd"],
            "total_deepseek_tokens": r_cfd["deepseek_total_tokens"] + r_bat["deepseek_total_tokens"],
        },
    }
    out_path = out_dir / "deepseek_closed_loop_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved DeepSeek closed-loop benchmark -> {out_path}")
    print(json.dumps(summary["aggregate"], indent=2))


if __name__ == "__main__":
    main()
