"""Drop-in MCP Guardrail Demo: Prevent AI Agents from burning R&D budget on already-falsified ideas.

Starts the FalsifyLab MCP server locally in a background thread, discovers tools via
GET /api/mcp/tools, compiles a historical CFD vault, and gates 3 AI agent proposals
at ZERO experimental cost before recommending the next compounding batch.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from falsify_lab.server import _FallbackHandler


def _post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FallbackHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    try:
        with urllib.request.urlopen(f"{base}/api/mcp/tools", timeout=5) as r:
            tools = json.loads(r.read().decode("utf-8"))["tools"]
        print(f"[MCP Discovery] Found {len(tools)} tools: {[t['name'] for t in tools]}")

        # Initialize chip_thermal preset vault
        _post(f"{base}/api/demo/chip_thermal", {})

        # AI Agent attempts to schedule 3 expensive CFD hypotheses ($4,500/run)
        proposals = [
            ("Agent_Valid_Physics", [0.421, -0.3505, 0.1801, -0.2205], 1.85),
            ("Agent_Hallucination_1", [0.42, 0.50, 0.18, -0.22], 1.85),
            ("Agent_Hallucination_2", [0.95, -0.35, -0.10, 0.40], 1.10),
        ]
        print("\n[MCP Guardrail Gate]")
        for name, theta, b in proposals:
            res = _post(
                f"{base}/api/mcp/call",
                {
                    "name": "falsify_gate_hypothesis",
                    "arguments": {
                        "vault_id": "chip_thermal",
                        "hypothesis_name": name,
                        "theta_raw": theta,
                        "intercept_raw": b,
                    },
                },
            )["result"]
            print(
                f"  -> {name:24s} | {res['verdict']:10s} | extra_runs={res['extra_queries_needed']} "
                f"| saved=${res['estimated_budget_saved_usd']:,.0f}"
            )
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
