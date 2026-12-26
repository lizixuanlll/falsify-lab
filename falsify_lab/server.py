"""FalsifyLab HTTP + REST + MCP Server.

Uses FastAPI + Uvicorn when installed (e.g., inside Docker or `pip install falsify-lab[server]`),
and falls back cleanly to Python's stdlib ThreadingHTTPServer so `falsify serve` works anywhere.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import numpy as np

from . import __version__
from .core import FalsificationVault
from .presets import list_presets, load_preset

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"

# In-memory vault session registry (vault_id -> FalsificationVault)
_VAULTS: Dict[str, FalsificationVault] = {}


def _get_or_init_vault(vault_id: str) -> FalsificationVault:
    if vault_id not in _VAULTS:
        if vault_id in ("chip_thermal", "battery_electrolyte", "wetlab_assay"):
            _VAULTS[vault_id] = load_preset(vault_id)["vault"]
        else:
            raise KeyError(f"Vault '{vault_id}' not found. Compile a vault first via POST /api/compile.")
    return _VAULTS[vault_id]


def handle_compile(payload: Dict[str, Any]) -> Dict[str, Any]:
    vault_id = str(payload.get("vault_id", "default"))
    vault = FalsificationVault(
        feature_names=payload.get("feature_names"),
        target_name=str(payload.get("target_name", "y")),
        noise_std=payload.get("noise_std"),
        alpha=float(payload.get("alpha", 0.01)),
        cost_per_experiment_usd=float(payload.get("cost_per_experiment_usd", 2500.0)),
        name=vault_id,
    )
    vault.ingest(
        payload["X"],
        payload["y"],
        status=payload.get("status"),
    )
    _VAULTS[vault_id] = vault
    return {
        "vault_id": vault_id,
        "audit": vault.audit().to_dict(),
    }


def handle_falsify(payload: Dict[str, Any]) -> Dict[str, Any]:
    vault_id = str(payload.get("vault_id", "default"))
    vault = _get_or_init_vault(vault_id)
    cert = vault.falsify(
        hypothesis_name=str(payload.get("hypothesis_name", "candidate_hypothesis")),
        y_pred=payload.get("y_pred"),
        theta_raw=payload.get("theta_raw"),
        intercept_raw=float(payload.get("intercept_raw", 0.0)),
        alpha=payload.get("alpha"),
    )
    return cert.to_dict()


def handle_recommend(payload: Dict[str, Any]) -> Dict[str, Any]:
    vault_id = str(payload.get("vault_id", "default"))
    vault = _get_or_init_vault(vault_id)
    pool = np.asarray(payload["candidate_pool"], dtype=float)
    competing = payload.get("competing_predictions")
    batch = vault.recommend(
        candidate_pool=pool,
        batch_size=int(payload.get("batch_size", 5)),
        competing_predictions=np.asarray(competing, dtype=float) if competing is not None else None,
        blindspot_weight=float(payload.get("blindspot_weight", 0.65)),
    )
    return batch.to_dict()


def handle_demo(preset_id: str) -> Dict[str, Any]:
    bundle = load_preset(preset_id)
    vault: FalsificationVault = bundle["vault"]
    _VAULTS[preset_id] = vault
    audit = vault.audit().to_dict()
    certs = [
        vault.falsify(
            hypothesis_name=h["name"],
            theta_raw=h["theta_raw"],
            intercept_raw=h["intercept_raw"],
        ).to_dict()
        for h in bundle["hypotheses"]
    ]
    batch = vault.recommend(bundle["candidate_pool"], batch_size=5).to_dict()
    return {
        "preset_id": preset_id,
        "feature_names": vault.feature_names,
        "target_name": vault.target_name,
        "audit": audit,
        "certificates": certs,
        "next_batch": batch,
    }


MCP_TOOLS_MANIFEST: List[Dict[str, Any]] = [
    {
        "name": "falsify_compile_vault",
        "description": "Compile historical experiments (including crashed/failed rows) into a reusable FalsificationVault and audit blindspots.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault_id": {"type": "string"},
                "feature_names": {"type": "array", "items": {"type": "string"}},
                "target_name": {"type": "string"},
                "X": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "y": {"type": "array"},
                "status": {"type": "array", "items": {"type": "string"}},
                "cost_per_experiment_usd": {"type": "number"},
            },
            "required": ["X", "y"],
        },
    },
    {
        "name": "falsify_gate_hypothesis",
        "description": "Test a new AI- or human-proposed hypothesis against compiled historical evidence at ZERO experimental cost and return a signed FalsificationCertificate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault_id": {"type": "string"},
                "hypothesis_name": {"type": "string"},
                "theta_raw": {"type": "array", "items": {"type": "number"}},
                "intercept_raw": {"type": "number"},
                "y_pred": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["vault_id"],
        },
    },
    {
        "name": "falsify_recommend_batch",
        "description": "Recommend the next batch of B highest-compounding experiments on the Joint Information Frontier.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault_id": {"type": "string"},
                "candidate_pool": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "batch_size": {"type": "integer"},
            },
            "required": ["vault_id", "candidate_pool"],
        },
    },
]


def handle_mcp_call(payload: Dict[str, Any]) -> Dict[str, Any]:
    tool = payload.get("name")
    args = payload.get("arguments", {})
    if tool == "falsify_compile_vault":
        return {"tool": tool, "result": handle_compile(args)}
    if tool == "falsify_gate_hypothesis":
        return {"tool": tool, "result": handle_falsify(args)}
    if tool == "falsify_recommend_batch":
        return {"tool": tool, "result": handle_recommend(args)}
    raise ValueError(f"Unknown MCP tool: {tool}")


def create_fastapi_app() -> Any:
    """Build FastAPI application (used by Uvicorn / Docker)."""
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse

    app = FastAPI(
        title="FalsifyLab API",
        version=__version__,
        description="The Incremental Falsification & Experiment Compounding Engine (REST + MCP).",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    def root() -> str:
        return STATIC_INDEX.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "version": __version__, "engine": "fastapi", "active_vaults": list(_VAULTS.keys())}

    @app.get("/api/presets")
    def api_presets() -> Dict[str, Any]:
        return {"presets": list_presets()}

    @app.post("/api/demo/{preset_id}")
    def api_demo(preset_id: str) -> Dict[str, Any]:
        try:
            return handle_demo(preset_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/compile")
    def api_compile(payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return handle_compile(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/falsify")
    def api_falsify(payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return handle_falsify(payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/recommend")
    def api_recommend(payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return handle_recommend(payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/mcp/tools")
    def api_mcp_tools() -> Dict[str, Any]:
        return {"tools": MCP_TOOLS_MANIFEST}

    @app.post("/api/mcp/call")
    def api_mcp_call(payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return handle_mcp_call(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return app


class _FallbackHandler(BaseHTTPRequestHandler):
    """Zero-dependency HTTP handler mirroring all FastAPI routes."""

    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/" or path == "/index.html":
            self._send_html(STATIC_INDEX.read_text(encoding="utf-8"))
        elif path == "/health":
            self._send_json(200, {"status": "ok", "version": __version__, "engine": "stdlib", "active_vaults": list(_VAULTS.keys())})
        elif path == "/api/presets":
            self._send_json(200, {"presets": list_presets()})
        elif path == "/api/mcp/tools":
            self._send_json(200, {"tools": MCP_TOOLS_MANIFEST})
        else:
            self._send_json(404, {"error": f"Not found: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            if path.startswith("/api/demo/"):
                preset_id = path.split("/api/demo/", 1)[1]
                self._send_json(200, handle_demo(preset_id))
            elif path == "/api/compile":
                self._send_json(200, handle_compile(payload))
            elif path == "/api/falsify":
                self._send_json(200, handle_falsify(payload))
            elif path == "/api/recommend":
                self._send_json(200, handle_recommend(payload))
            elif path == "/api/mcp/call":
                self._send_json(200, handle_mcp_call(payload))
            else:
                self._send_json(404, {"error": f"Not found: {path}"})
        except KeyError as exc:
            self._send_json(404, {"error": str(exc)})
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:
        pass


def run_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    try:
        import uvicorn

        app = create_fastapi_app()
        print(f"FalsifyLab v{__version__} (FastAPI) running at http://{host}:{port}  (Swagger: /docs)")
        uvicorn.run(app, host=host, port=port)
    except ImportError:
        srv = ThreadingHTTPServer((host, port), _FallbackHandler)
        print(f"FalsifyLab v{__version__} (stdlib server) running at http://{host}:{port}")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.server_close()


if __name__ == "__main__":
    run_server()
