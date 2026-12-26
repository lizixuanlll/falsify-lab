"""Generate publication-grade benchmark figures for FalsifyLab v0.2.0."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    res_dir = Path(__file__).parent / "results"
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    phys = json.loads((res_dir / "physics_benchmark_results.json").read_text(encoding="utf-8"))
    llm_path = res_dir / "deepseek_closed_loop_results.json"
    llm = json.loads(llm_path.read_text(encoding="utf-8")) if llm_path.exists() else None

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # ------------------------------------------------------------------
    # Figure 1: 3-Panel Hero Benchmark (Cost, Blindspot Coverage, Ablation)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)

    # Panel A: 5-Gen R&D Cost on Solid-State Battery Arrhenius (30 seeds, 95% CI)
    bat = phys["exp2_compounding_head_to_head"]["battery_arrhenius"]
    labels_a = ["Naive Lab\n(No Cache)", "Greedy BO\n(Myopic)", "Random DoE\n(LHS)", "FalsifyLab\n(Ours)"]
    keys_a = ["naive_lab", "greedy_bo", "random_doe", "falsify_lab"]
    costs = [bat[k]["total_cost_usd"]["mean"] / 1000.0 for k in keys_a]
    cis = [bat[k]["total_cost_usd"]["ci95"] / 1000.0 for k in keys_a]
    colors_a = ["#8e8e93", "#ff9500", "#5856d6", "#0071e3"]

    bars = axes[0].bar(labels_a, costs, yerr=cis, capsize=4, color=colors_a, width=0.58, edgecolor="none")
    axes[0].set_ylabel("Total 5-Gen R&D Spend ($k USD)", fontweight="bold")
    axes[0].set_title("A. Solid-State Battery (30 Seeds, 95% CI)", fontweight="bold", pad=10)
    for b, c in zip(bars, costs):
        axes[0].text(b.get_x() + b.get_width() / 2, c + 28, f"${c:,.0f}k", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, max(costs) * 1.18)

    # Panel B: Blindspot Coverage (lambda_min) across all 3 Nonlinear Simulators
    sims = ["chip_thermal_cfd", "battery_arrhenius", "bioreactor_hill"]
    sim_labels = ["Chip CFD", "Battery\nArrhenius", "Wet-Lab\nHill"]
    x = np.arange(len(sims))
    w = 0.25
    g_lam = [phys["exp2_compounding_head_to_head"][s]["greedy_bo"]["final_lambda_min"]["mean"] for s in sims]
    r_lam = [phys["exp2_compounding_head_to_head"][s]["random_doe"]["final_lambda_min"]["mean"] for s in sims]
    f_lam = [phys["exp2_compounding_head_to_head"][s]["falsify_lab"]["final_lambda_min"]["mean"] for s in sims]

    axes[1].bar(x - w, g_lam, width=w, label="Greedy BO", color="#ff9500")
    axes[1].bar(x, r_lam, width=w, label="Random DoE", color="#5856d6")
    axes[1].bar(x + w, f_lam, width=w, label="FalsifyLab (Ours)", color="#0071e3")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sim_labels, fontweight="bold")
    axes[1].set_ylabel("Final Spectral Coverage (λ_min ↑)", fontweight="bold")
    axes[1].set_title("B. Future Blindspot Coverage (2.5–3.5× vs BO)", fontweight="bold", pad=10)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel C: Component Ablation on Chip CFD (Crashes vs Sequential False Rejection)
    abl = phys["exp4_ablation_chip_cfd"]
    abl_keys = ["full_falsify_lab", "no_failure_as_signal", "no_joint_frontier", "no_anytime_valid"]
    abl_labels = ["Full\nFalsifyLab", "No Failure\n-as-Signal", "No Joint\nFrontier", "No Anytime\n-Valid"]
    crashes = [abl[k]["crashes"]["mean"] for k in abl_keys]
    sfr = [abl[k]["sequential_false_reject_rate"]["mean"] * 100.0 for k in abl_keys]

    x2 = np.arange(len(abl_keys))
    b1 = axes[2].bar(x2 - 0.18, crashes, width=0.35, label="Mean Crashes ↓", color="#ff3b30")
    b2 = axes[2].bar(x2 + 0.18, sfr, width=0.35, label="Seq. False Reject % ↓", color="#1d1d1f")
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels(abl_labels, fontsize=8.5, fontweight="bold")
    axes[2].set_ylabel("Crashes / False Rejection Rate (%)", fontweight="bold")
    axes[2].set_title("C. 4-Way Component Ablation (30 Seeds)", fontweight="bold", pad=10)
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper left")
    for bar, val in zip(b1, crashes):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(b2, sfr):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.0f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    out1 = fig_dir / "fig1_compounding_benchmarks.png"
    fig.savefig(out1, dpi=220)
    plt.close(fig)
    print(f"Saved {out1}")

    # ------------------------------------------------------------------
    # Figure 2: Live DeepSeek 5-Generation Autonomous Closed-Loop Savings
    # ------------------------------------------------------------------
    if llm is not None:
        fig2, ax = plt.subplots(figsize=(8.2, 4.4), dpi=220)
        doms = ["chip_thermal_cfd", "battery_arrhenius"]
        dlabels = ["Chip Thermal CFD\n(Nonlinear Nusselt)", "Solid-State Battery\n(Nonlinear Arrhenius)"]
        naive_c = [llm["domains"][d]["naive_llm_to_lab_cost_usd"] / 1000.0 for d in doms]
        fal_c = [llm["domains"][d]["falsify_lab_total_cost_usd"] / 1000.0 for d in doms]
        x3 = np.arange(len(doms))
        b_n = ax.bar(x3 - 0.18, naive_c, width=0.34, label="Naive LLM-to-Lab (No Gate)", color="#8e8e93")
        b_f = ax.bar(x3 + 0.18, fal_c, width=0.34, label="DeepSeek + FalsifyLab Gate", color="#0071e3")
        ax.set_xticks(x3)
        ax.set_xticklabels(dlabels, fontweight="bold")
        ax.set_ylabel("Total R&D Spend ($k USD)", fontweight="bold")
        ax.set_title("Live 5-Generation DeepSeek Autonomous Discovery Benchmark", fontweight="bold", pad=10)
        ax.legend(frameon=False)
        for bar, val in zip(b_n, naive_c):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 18, f"${val:,.0f}k", ha="center", va="bottom", fontsize=9, fontweight="bold")
        for bar, val, d in zip(b_f, fal_c, doms):
            pct = llm["domains"][d]["cost_reduction_pct"]
            ax.text(bar.get_x() + bar.get_width() / 2, val + 18, f"${val:,.0f}k\n(-{pct:.0f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0071e3")
        ax.set_ylim(0, max(naive_c) * 1.22)
        plt.tight_layout()
        out2 = fig_dir / "fig2_deepseek_closed_loop.png"
        fig2.savefig(out2, dpi=220)
        plt.close(fig2)
        print(f"Saved {out2}")


if __name__ == "__main__":
    main()
