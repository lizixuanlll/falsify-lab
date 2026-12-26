"""End-to-end autonomous R&D loop: DeepSeek proposes new physical hypotheses ->
FalsifyLab gates them at ZERO experimental cost -> plans next compounding batch.

Usage (PowerShell):
    $env:DEEPSEEK_API_KEY="sk-..."
    python examples/deepseek_autonomous_loop.py
"""

from __future__ import annotations

import json
from falsify_lab import load_preset
from falsify_lab.llm_agent import propose_and_gate_hypotheses


def main() -> None:
    bundle = load_preset("chip_thermal", seed=42)
    vault = bundle["vault"]
    audit = vault.audit()
    print(
        f"[Vault Compiled] {audit.n_ok} valid + {audit.n_failed} crashed CFD runs | "
        f"Grade={audit.compounding_grade} | Blindspot Coverage={audit.blindspot_coverage_score}/100"
    )

    print("\n[AI Agent] Asking DeepSeek to propose 4 new micro-channel cooling physical models...")
    report = propose_and_gate_hypotheses(
        vault=vault,
        domain_context="GPU micro-channel liquid cooling thermal resistance (C/W) vs fin_pitch_mm, flow_rate_lpm, coolant_temp_c, inlet_pressure_bar",
        n_hypotheses=4,
    )

    print(
        f"\n[Zero-Cost Gate Summary] Proposed={report['n_proposed']} | "
        f"Falsified at 0 cost={report['n_falsified_at_zero_cost']} | "
        f"Survived={report['n_survived']} | "
        f"Estimated Budget Saved=${report['total_estimated_budget_saved_usd']:,.0f}"
    )
    for item in report["results"]:
        c = item["certificate"]
        print(
            f"  - {c['hypothesis_name']}: {c['verdict']} "
            f"(subspace stat={c['subspace_statistic']} vs crit={c['subspace_threshold']}, "
            f"extra_queries={c['extra_queries_needed']})"
        )

    batch = vault.recommend(bundle["candidate_pool"], batch_size=5)
    print(
        f"\n[Next Compounding Batch B=5] lambda_min: {batch.lambda_min_before} -> {batch.lambda_min_after} "
        f"(+{batch.coverage_gain_pct}%, {batch.joint_vs_greedy_coverage_ratio}x vs Greedy)"
    )


if __name__ == "__main__":
    main()
