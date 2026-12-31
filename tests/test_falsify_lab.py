"""Comprehensive verification tests for FalsifyLab v0.1.0."""

from __future__ import annotations

import csv
import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from falsify_lab import FalsificationVault, list_presets, load_preset
from falsify_lab.cli import main as cli_main
from falsify_lab.server import _FallbackHandler


class TestFalsifyLab(unittest.TestCase):
    def test_presets_and_zero_cost_gate(self) -> None:
        presets = list_presets()
        self.assertEqual(len(presets), 3)
        for p in presets:
            bundle = load_preset(p["id"], seed=42)
            vault: FalsificationVault = bundle["vault"]
            audit = vault.audit()
            self.assertGreater(audit.n_ok, 15)
            self.assertGreater(audit.n_failed, 0)
            self.assertFalse(audit.misspecification_alert)

            # First hypothesis in every preset is valid; others are false
            certs = [
                vault.falsify(
                    hypothesis_name=h["name"],
                    theta_raw=h["theta_raw"],
                    intercept_raw=h["intercept_raw"],
                )
                for h in bundle["hypotheses"]
            ]
            self.assertFalse(certs[0].falsified, f"Valid hypothesis falsely rejected in {p['id']}")
            for bad in certs[1:]:
                self.assertTrue(bad.falsified, f"Bad hypothesis missed in {p['id']}: {bad.hypothesis_name}")
                self.assertEqual(bad.extra_queries_needed, 0)
                self.assertGreater(bad.estimated_budget_saved_usd, 0.0)

            batch = vault.recommend(bundle["candidate_pool"], batch_size=5)
            self.assertEqual(len(batch.selected_indices), 5)
            self.assertGreaterEqual(batch.lambda_min_after, batch.lambda_min_before * 0.95)
            self.assertGreater(batch.joint_vs_greedy_coverage_ratio, 1.0)

    def test_misspecification_red_light(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.uniform(-2, 2, size=(40, 2))
        # Strong unmodeled quadratic interaction -> should trip red light when noise_std is small
        y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + 2.5 * (X[:, 0] ** 2) + rng.normal(0, 0.05, size=40)
        vault = FalsificationVault(feature_names=["x1", "x2"], noise_std=0.05)
        vault.ingest(X, y)
        audit = vault.audit()
        self.assertTrue(audit.misspecification_alert)
        self.assertIsNotNone(audit.misspecification_p_value)
        self.assertLess(audit.misspecification_p_value, 0.01)

    def test_csv_roundtrip_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = td_path / "lab.csv"
            pool_path = td_path / "pool.csv"
            vault_path = td_path / "lab.fvault.json"
            batch_path = td_path / "next_batch.csv"

            rng = np.random.default_rng(123)
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["temp", "pressure", "status", "yield"])
                for _ in range(20):
                    t, pr = float(rng.uniform(100, 200)), float(rng.uniform(1, 5))
                    y = 0.5 * t - 2.0 * pr + 10.0 + float(rng.normal(0, 0.2))
                    w.writerow([round(t, 3), round(pr, 3), "ok", round(y, 4)])
                w.writerow([250.0, 8.0, "crash", ""])
                w.writerow([255.0, 8.5, "failed", "NaN"])

            with pool_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["temp", "pressure"])
                for _ in range(25):
                    w.writerow([round(float(rng.uniform(100, 250)), 3), round(float(rng.uniform(1, 8.5)), 3)])

            self.assertEqual(cli_main(["compile", str(csv_path), "--out", str(vault_path)]), 0)
            self.assertTrue(vault_path.exists())
            self.assertEqual(cli_main(["audit", str(vault_path)]), 0)
            self.assertEqual(cli_main(["falsify", str(vault_path), "--name", "wrong_model", "--theta=-0.5,2.0", "--intercept", "10.0"]), 0)
            self.assertEqual(cli_main(["recommend", str(vault_path), "--pool", str(pool_path), "--batch", "4", "--out", str(batch_path)]), 0)
            self.assertTrue(batch_path.exists())

    def test_http_rest_and_mcp_server(self) -> None:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _FallbackHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                health = json.loads(r.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            with urllib.request.urlopen(f"{base}/api/mcp/tools", timeout=5) as r:
                tools = json.loads(r.read().decode("utf-8"))
                self.assertEqual(len(tools["tools"]), 3)

            req = urllib.request.Request(f"{base}/api/demo/chip_thermal", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=5) as r:
                demo = json.loads(r.read().decode("utf-8"))
                self.assertEqual(demo["preset_id"], "chip_thermal")
                self.assertEqual(len(demo["next_batch"]["selected_indices"]), 5)

            mcp_payload = json.dumps({
                "name": "falsify_gate_hypothesis",
                "arguments": {
                    "vault_id": "chip_thermal",
                    "hypothesis_name": "MCP_Bad_Guess",
                    "theta_raw": [0.42, 0.99, 0.18, -0.22],
                    "intercept_raw": 1.85,
                },
            }).encode("utf-8")
            req_mcp = urllib.request.Request(f"{base}/api/mcp/call", data=mcp_payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_mcp, timeout=5) as r:
                res = json.loads(r.read().decode("utf-8"))
                self.assertTrue(res["result"]["falsified"])
                self.assertEqual(res["result"]["extra_queries_needed"], 0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_v030_shadow_pilot_formula_and_variable_cost(self) -> None:
        bundle = load_preset("chip_thermal", seed=42)
        vault: FalsificationVault = bundle["vault"]
        # AST-safe nonlinear formula gate (zero eval)
        cert_bad = vault.falsify_formula("Nonlinear_Wrong", "2.5 + 0.8*exp(-0.5*fin_pitch_mm) - 0.1*flow_rate_lpm")
        self.assertTrue(cert_bad.falsified)
        self.assertEqual(cert_bad.extra_queries_needed, 0)
        # Disallowed construct must raise ValueError
        with self.assertRaises(ValueError):
            vault.falsify_formula("Inject", "__import__('os').system('echo hi')")
        # Shadow pilot audit + variable cost vector
        X_ok = np.vstack(vault._X_ok)
        y_ok = np.asarray(vault._y_ok)
        rivals = {
            "Near_True": y_ok.tolist(),
            "Wrong_Constant": [0.0] * len(y_ok),
        }
        pool = bundle["candidate_pool"]
        costs = np.linspace(1000.0, 20000.0, len(pool))
        rep = vault.shadow_pilot_audit(rivals, candidate_pool=pool, cost_vector=costs, batch_size=4)
        self.assertEqual(rep["n_rivals_tested"], 2)
        self.assertGreaterEqual(rep["n_falsified_zero_cost"], 1)
        self.assertEqual(len(rep["next_batch"]["selected_indices"]), 4)


if __name__ == "__main__":
    unittest.main()
