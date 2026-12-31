# FalsifyLab (`v0.3.0` — Enterprise Shadow Pilot Edition)

**The Incremental Falsification & Experiment Compounding Engine.**

[![Live Web Demo](https://img.shields.io/badge/Live_Demo-Enterprise_Shadow_Pilot_Studio-0071e3?style=for-the-badge)](https://lizixuanlll.github.io/falsify-lab/)
[![Zenodo v5.0](https://img.shields.io/badge/Zenodo_v5.0-10.5281%2Fzenodo.25806336-1682d4?style=for-the-badge)](https://zenodo.org/records/25806336)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge)](LICENSE)

> Turn disposable R&D experiments into permanent, auditable falsification assets — reject bad future hypotheses at **zero experimental cost** and plan cost-optimal next-batch compounding experiments on the Joint Information Frontier.

- **Try Live in Browser (100% Private Local Shadow Pilot Studio)**: https://lizixuanlll.github.io/falsify-lab/
- **Underlying Theory Preprint (Zenodo v5.0, Concept DOI `10.5281/zenodo.25504026`)**: https://zenodo.org/records/25806336

---

## Verified Benchmark Results (30 Seeds, Nonlinear Physics + Live DeepSeek Loop)

Full methodology, raw JSON data, and figures in [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md):

- **30-Seed Calibration (3 Nonlinear Simulators: Chip CFD, Solid-State Battery Arrhenius, Wet-Lab Hill Kinetics)**: **0.00%** false rejection on true physics ($\alpha=0.01$), **94.0%–100.0%** zero-cost falsification power on unseen false hypotheses, **100.0%** Unknown-Unknown Red-Light misspecification detection.
- **5-Generation Compounding Head-to-Head (`battery_arrhenius`, 5D, 30 seeds)**:
  - **\$369,600 $\pm$ \$14,623** (FalsifyLab) vs **\$433,200** (Greedy BO) vs **\$404,400** (Random DoE) vs **\$1,080,000** (Naive Lab, **-65.8% cost**).
  - **3.55$\times$ higher spectral blindspot coverage** ($\lambda_{\min}=0.1082$ vs `0.0305`) and **72.3% fewer physical crashes** (`3.9` vs `14.1`) than Greedy BO.
- **Live 5-Generation DeepSeek Autonomous Loop (60 real LLM-proposed physical equations)**: **60/60** imprecise formulas falsified at **0 extra experiments**, cutting total R&D spend from **\$1,890,000 $\to$ \$493,500 (-73.9%, \$1.39M saved)** using only 17,716 tokens.
- **4-Way Ablation (30 seeds)**: Removing Failure-as-Signal increases crashes by **+83%**; removing Joint Frontier cuts blindspot coverage by **3.0$\times$**; removing Anytime-Valid calibration causes **10.0%** sequential false rejections vs **0.0%**.

---

## Why FalsifyLab?

Software engineering scales because of **incremental compilation and test caching**. Physical R&D (chips, materials, batteries, wet labs, CFD/FEA simulations) is still stuck in the stone age: every time a new hypothesis, failure mode, or AI-generated idea arrives, teams throw away past runs and start from scratch.

With **FalsifyLab**:
1. **Compile History into a Vault (`.fvault.json`)**: Ingest any lab or simulation CSV—including **crashed/failed runs** (Failure-as-Signal)—into a reusable mathematical evidence boundary.
2. **Zero-Cost Compile-Time Hypothesis Gate**: Screen any new human or LLM-generated hypothesis against compiled evidence in milliseconds. Bad hypotheses receive a signed **Falsification Certificate** (`extra_queries_needed = 0`).
3. **Unknown-Unknown Red-Light Detector**: Automatically flags model misspecification when real residuals breach the noise floor so you stop burning budget on missing physics.
4. **Joint Frontier Batch Planner**: Recommends the next batch of $B$ parallel experiments that simultaneously separate current rivals and close future spectral blindspots.
5. **Human + AI Agent Ready**: Ships as a `pip` Python SDK, CLI (`falsify`), one-command `Docker` FastAPI + **MCP** server, and a zero-backend **Web Studio** (drag-and-drop CSV locally in your browser).

---

## 1. Quickstart (`pip install`)

```bash
pip install -e .
# Optional FastAPI + Uvicorn server + LLM agent support:
pip install -e ".[all]"
```

### 3-Line Python API

```python
from falsify_lab import FalsificationVault, load_preset

# 1. Load or compile your own CSV (supports failed/crashed rows!)
bundle = load_preset("chip_thermal")
vault = bundle["vault"]
# Or: vault = FalsificationVault.from_csv("lab_runs.csv", cost_per_experiment_usd=4500)

# 2. Gate a new hypothesis at ZERO experimental cost
cert = vault.falsify(
    hypothesis_name="LLM_Guess_Wrong_Pressure_Sign",
    theta_raw=[0.42, -0.35, 0.18, 0.30],
    intercept_raw=1.25,
)
print(cert.verdict, cert.extra_queries_needed, f"Saved: ${cert.estimated_budget_saved_usd:,.0f}")

# 3. Plan next compounding batch of B=5 parallel experiments
batch = vault.recommend(bundle["candidate_pool"], batch_size=5)
print(f"Blindspot lambda_min: {batch.lambda_min_before} -> {batch.lambda_min_after} ({batch.joint_vs_greedy_coverage_ratio}x vs Greedy)")
```

---

## 2. CLI (`falsify`)

```bash
# Run built-in industrial demo (chip_thermal | battery_electrolyte | wetlab_assay)
falsify demo chip_thermal

# Compile your own CSV into a portable compounding vault
falsify compile lab_runs.csv --cost-per-exp 5000 --out lab.fvault.json

# Gate a new hypothesis at 0 cost
falsify falsify lab.fvault.json --name "New_Surrogate_v2" --predictions pred.csv --pred-col y_pred

# Recommend next batch of 5 compounding experiments
falsify recommend lab.fvault.json --pool candidates.csv --batch 5 --out next_batch.csv

# Launch local Web Studio + REST + MCP server
falsify serve --port 8000
```

---

## 3. One-Command Docker Deployment (REST + MCP + Web Studio)

```bash
docker compose up --build
```

- **Web Studio**: `http://localhost:8000/`
- **Swagger API Docs**: `http://localhost:8000/docs`
- **MCP Tool Discovery (for AI Agents / NVIDIA Agent Toolkit / Claude / GPT)**: `GET http://localhost:8000/api/mcp/tools`

---

## 4. Scientific Foundation & Attribution

Built on the exact Joint Information Frontier framework (*Designing Experiments for Hypotheses Not Yet Proposed*, Zenodo Concept DOI: `10.5281/zenodo.25504026`).

- **Author**: Zixuan Li (`Independent Researcher`, ORCID: `0009-0008-9330-0972`)
- **Contact**: `lizixuanweiruan@outlook.com`
- **License**: MIT
