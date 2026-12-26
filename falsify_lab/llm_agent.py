"""BYOK LLM Hypothesis Proposer + Zero-Cost Falsification Gate.

Connects any OpenAI-compatible LLM (DeepSeek, OpenAI, NVIDIA NIM, local vLLM)
to propose candidate linear/physical hypotheses from a FalsificationVault's summary,
then immediately gates every AI-generated hypothesis at ZERO experimental cost.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from .core import FalsificationVault


def propose_and_gate_hypotheses(
    vault: FalsificationVault,
    domain_context: str = "industrial engineering experiment",
    n_hypotheses: int = 4,
    api_key: Optional[str] = None,
    base_url: str = "https://api.deepseek.com/v1/chat/completions",
    model: str = "deepseek-chat",
    timeout: int = 45,
) -> Dict[str, Any]:
    """Ask an LLM to propose candidate physical hypotheses, then falsify them at 0 cost."""
    import requests  # Optional dependency

    key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("No API key found. Set DEEPSEEK_API_KEY or pass api_key=...")

    audit = vault.audit()
    prompt = (
        f"You are an autonomous R&D scientist working on: {domain_context}.\n"
        f"Features (in order): {vault.feature_names}\n"
        f"Target: {vault.target_name}\n"
        f"Current vault stats: n_ok={audit.n_ok}, n_failed={audit.n_failed}, "
        f"r2={audit.r2_in_sample}, misspecification_alert={audit.misspecification_alert}.\n"
        f"Propose {n_hypotheses} diverse candidate linear physical models y = w . x + b to test "
        f"(include both plausible physical mechanisms and bold alternative hypotheses).\n"
        f"Return STRICT JSON ONLY with schema:\n"
        f'{{"hypotheses": [{{"name": "short_name", "theta_raw": [float, ...], "intercept_raw": float, "rationale": "1 sentence"}}]}}'
    )

    resp = requests.post(
        base_url,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": "Output strict valid JSON only. No markdown fences."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
            "max_tokens": 900,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()

    # Strip accidental markdown code fences
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.DOTALL).strip()
    parsed = json.loads(cleaned)
    raw_hyps = parsed.get("hypotheses", [])

    gated_results: List[Dict[str, Any]] = []
    total_saved = 0.0
    n_falsified = 0

    for h in raw_hyps:
        theta = h.get("theta_raw", [])
        if len(theta) != len(vault.feature_names):
            continue
        cert = vault.falsify(
            hypothesis_name=str(h.get("name", "llm_hypothesis")),
            theta_raw=theta,
            intercept_raw=float(h.get("intercept_raw", 0.0)),
        )
        if cert.falsified:
            n_falsified += 1
            total_saved += cert.estimated_budget_saved_usd
        gated_results.append({
            "name": cert.hypothesis_name,
            "rationale": h.get("rationale", ""),
            "theta_raw": theta,
            "intercept_raw": float(h.get("intercept_raw", 0.0)),
            "certificate": cert.to_dict(),
        })

    return {
        "model": model,
        "n_proposed": len(gated_results),
        "n_falsified_at_zero_cost": n_falsified,
        "n_survived": len(gated_results) - n_falsified,
        "total_estimated_budget_saved_usd": round(total_saved, 2),
        "results": gated_results,
    }
