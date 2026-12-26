"""Command-line interface for FalsifyLab (`falsify`)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from .core import FalsificationVault
from .presets import list_presets, load_preset


def _parse_csv_list(s: Optional[str]) -> Optional[List[str]]:
    if not s:
        return None
    return [item.strip() for item in s.split(",") if item.strip()]


def cmd_compile(args: argparse.Namespace) -> int:
    vault = FalsificationVault.from_csv(
        args.csv,
        feature_cols=_parse_csv_list(args.features),
        target_col=args.target,
        status_col=args.status_col,
        noise_std=args.noise_std,
        alpha=args.alpha,
        cost_per_experiment_usd=args.cost_per_exp,
        name=args.name,
    )
    out = vault.save(args.out)
    audit = vault.audit()
    print(f"[OK] Compiled FalsificationVault -> {out}")
    print(json.dumps(audit.to_dict(), indent=2))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    vault = FalsificationVault.load(args.vault)
    audit = vault.audit()
    text = json.dumps(audit.to_dict(), indent=2)
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")
        print(f"[OK] Audit report saved -> {args.report}")
    print(text)
    return 0


def cmd_falsify(args: argparse.Namespace) -> int:
    vault = FalsificationVault.load(args.vault)
    if args.theta:
        theta = [float(x) for x in args.theta.split(",")]
        cert = vault.falsify(
            hypothesis_name=args.name,
            theta_raw=theta,
            intercept_raw=args.intercept,
        )
    elif args.predictions:
        with Path(args.predictions).open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            col = args.pred_col or reader.fieldnames[-1]
            preds = [float(r[col]) for r in reader if str(r.get(col, "")).strip() != ""]
        cert = vault.falsify(hypothesis_name=args.name, y_pred=preds)
    else:
        print("Error: provide either --theta or --predictions", file=sys.stderr)
        return 2

    text = json.dumps(cert.to_dict(), indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_recommend(args: argparse.Namespace) -> int:
    vault = FalsificationVault.load(args.vault)
    with Path(args.pool).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [[float(r[c]) for c in vault.feature_names] for r in reader]
    pool = np.asarray(rows, dtype=float)
    batch = vault.recommend(pool, batch_size=args.batch)
    if args.out:
        FalsificationVault.export_batch_csv(batch, args.out)
        print(f"[OK] Exported next compounding batch -> {args.out}")
    print(json.dumps({k: v for k, v in batch.to_dict().items() if k != "frontier_weights"}, indent=2))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    if args.preset == "list":
        print(json.dumps(list_presets(), indent=2))
        return 0
    bundle = load_preset(args.preset)
    vault: FalsificationVault = bundle["vault"]
    audit = vault.audit()
    certs = [
        vault.falsify(
            hypothesis_name=h["name"],
            theta_raw=h["theta_raw"],
            intercept_raw=h["intercept_raw"],
        ).to_dict()
        for h in bundle["hypotheses"]
    ]
    batch = vault.recommend(bundle["candidate_pool"], batch_size=args.batch)
    print(f"=== FalsifyLab Demo: {args.preset} ===")
    print(f"Compiled Vault: {audit.n_ok} valid + {audit.n_failed} failed runs | Grade: {audit.compounding_grade} | Blindspot Coverage: {audit.blindspot_coverage_score}/100")
    print("\n--- Zero-Cost Hypothesis Gate ---")
    for c in certs:
        print(f"  [{c['verdict']}] {c['hypothesis_name']} | extra_queries=0 | saved=${c['estimated_budget_saved_usd']:,.0f}")
    print(f"\n--- Next Compounding Batch (B={batch.batch_size}) ---")
    print(f"  lambda_min: {batch.lambda_min_before} -> {batch.lambda_min_after} (+{batch.coverage_gain_pct}%) | {batch.joint_vs_greedy_coverage_ratio}x vs Greedy")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import run_server

    run_server(host=args.host, port=args.port)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="falsify",
        description="FalsifyLab: The Incremental Falsification & Experiment Compounding Engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compile", help="Compile a historical experiment CSV into a .fvault.json asset.")
    p_comp.add_argument("csv", help="Path to historical experiment CSV.")
    p_comp.add_argument("--features", help="Comma-separated feature column names (auto-detected if omitted).")
    p_comp.add_argument("--target", help="Target column name (last non-status column if omitted).")
    p_comp.add_argument("--status-col", help="Optional status column name (detects failed/crash rows).")
    p_comp.add_argument("--noise-std", type=float, default=None, help="Known measurement noise std (optional).")
    p_comp.add_argument("--alpha", type=float, default=0.01, help="Significance level (default 0.01 = 99% confidence).")
    p_comp.add_argument("--cost-per-exp", type=float, default=2500.0, help="Cost per experiment in USD.")
    p_comp.add_argument("--name", default=None, help="Vault name.")
    p_comp.add_argument("--out", default="lab.fvault.json", help="Output .fvault.json path.")
    p_comp.set_defaults(func=cmd_compile)

    p_aud = sub.add_parser("audit", help="Audit blindspot coverage and misspecification red-light status.")
    p_aud.add_argument("vault", help="Path to .fvault.json file.")
    p_aud.add_argument("--report", help="Optional JSON output path.")
    p_aud.set_defaults(func=cmd_audit)

    p_fal = sub.add_parser("falsify", help="Zero-cost compile-time falsification of a new hypothesis.")
    p_fal.add_argument("vault", help="Path to .fvault.json file.")
    p_fal.add_argument("--name", default="new_hypothesis", help="Hypothesis name.")
    p_fal.add_argument("--theta", help="Comma-separated linear weights in raw feature space.")
    p_fal.add_argument("--intercept", type=float, default=0.0, help="Intercept for --theta.")
    p_fal.add_argument("--predictions", help="CSV file with predicted target values on historical runs.")
    p_fal.add_argument("--pred-col", help="Prediction column name in --predictions CSV.")
    p_fal.add_argument("--out", help="Optional path to save signed certificate JSON.")
    p_fal.set_defaults(func=cmd_falsify)

    p_rec = sub.add_parser("recommend", help="Plan next compounding batch on the Joint Frontier.")
    p_rec.add_argument("vault", help="Path to .fvault.json file.")
    p_rec.add_argument("--pool", required=True, help="CSV of candidate experiments.")
    p_rec.add_argument("--batch", type=int, default=5, help="Batch size B.")
    p_rec.add_argument("--out", help="Optional CSV path for recommended batch.")
    p_rec.set_defaults(func=cmd_recommend)

    p_demo = sub.add_parser("demo", help="Run a built-in industrial demo (chip_thermal | battery_electrolyte | wetlab_assay | list).")
    p_demo.add_argument("preset", nargs="?", default="chip_thermal")
    p_demo.add_argument("--batch", type=int, default=5)
    p_demo.set_defaults(func=cmd_demo)

    p_srv = sub.add_parser("serve", help="Launch the FalsifyLab Web Studio + REST + MCP server.")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
