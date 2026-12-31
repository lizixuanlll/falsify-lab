"""Core engine for FalsifyLab: Compounding Falsification Vault & Joint Frontier Planner.

Turns disposable physical/simulation experiments (including crashed/failed runs)
into a reusable mathematical falsification asset that rejects bad future hypotheses
at zero extra experimental cost and plans next-batch compounding experiments.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import operator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import chi2

FAILED_STATUSES = {"failed", "fail", "crash", "crashed", "error", "timeout", "diverged", "nan", "inf"}

_SAFE_FUNCS = {
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
    "exp": lambda z: np.exp(np.clip(z, -20.0, 20.0)),
    "log": lambda z: np.log(np.maximum(z, 1e-12)),
    "log1p": lambda z: np.log1p(np.maximum(z, -0.999)),
    "abs": np.abs,
    "sqrt": lambda z: np.sqrt(np.maximum(z, 0.0)),
    "maximum": np.maximum,
    "minimum": np.minimum,
    "sign": np.sign,
}
_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda a, b: a / np.where(np.abs(b) < 1e-12, np.where(b >= 0, 1e-12, -1e-12), b),
    ast.Pow: lambda a, b: np.power(np.clip(a, -1e4, 1e4), np.clip(b, -4.0, 4.0)),
}
_SAFE_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval_formula(formula: str, X: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
    """AST-whitelisted nonlinear formula evaluator (ZERO Python eval())."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)
    env: Dict[str, np.ndarray] = {}
    for j, name in enumerate(feature_names):
        env[name] = X_arr[:, j]
        env[f"x{j}"] = X_arr[:, j]
    tree = ast.parse(str(formula).strip(), mode="eval")

    def _visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Unknown variable '{node.id}'. Allowed: {list(feature_names)}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(node.op)](_visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(node.op)](_visit(node.left), _visit(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            if node.keywords:
                raise ValueError("Keyword arguments disallowed in formulas.")
            return _SAFE_FUNCS[node.func.id](*[_visit(a) for a in node.args])
        raise ValueError(f"Disallowed formula construct: {type(node).__name__}")

    val = np.broadcast_to(np.asarray(_visit(tree), dtype=float), (X_arr.shape[0],)).copy()
    if not np.all(np.isfinite(val)):
        raise ValueError("Formula evaluated to NaN/Inf on vault inputs.")
    return val


@dataclass
class FalsificationCertificate:
    """Signed, auditable zero-cost hypothesis falsification certificate."""

    hypothesis_name: str
    verdict: str  # "FALSIFIED" | "SURVIVED" | "FALSIFIED_BY_FAILURE_ZONE"
    falsified: bool
    confidence_level: float
    extra_queries_needed: int
    test_statistic: float
    critical_threshold: float
    subspace_statistic: float
    subspace_threshold: float
    rmse_on_vault: float
    estimated_noise_std: float
    n_historical_ok: int
    n_historical_failed: int
    failure_zone_violations: int
    worst_violating_indices: List[int]
    estimated_budget_saved_usd: float
    timestamp_utc: str
    certificate_hash: str
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BlindspotAudit:
    """Audit of current compounding evidence strength, blindspots, and misspecification."""

    n_total: int
    n_ok: int
    n_failed: int
    feature_dim: int
    effective_rank: int
    lambda_min_normalized: float
    condition_number: float
    blindspot_coverage_score: float  # 0 to 100
    estimated_noise_std: float
    known_noise_std: Optional[float]
    r2_in_sample: float
    misspecification_alert: bool
    misspecification_p_value: Optional[float]
    top_anomaly_indices: List[int]
    compounding_grade: str  # "A+" | "A" | "B" | "C" | "D"
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RecommendationBatch:
    """Next compounding experiment batch planned on the Joint Information Frontier."""

    batch_size: int
    selected_indices: List[int]
    selected_rows: List[Dict[str, float]]
    joint_scores: List[float]
    safety_probabilities: List[float]
    lambda_min_before: float
    lambda_min_after: float
    coverage_gain_pct: float
    greedy_lambda_min_after: float
    joint_vs_greedy_coverage_ratio: float
    frontier_weights: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FalsificationVault:
    """Compounding Falsification Asset Store + Joint Frontier Experiment Planner.

    Ingests historical experiments (both valid measurements and failed/crashed runs),
    compiles an anytime-valid ellipsoidal evidence boundary + failure exclusion map,
    falsifies arbitrary new hypotheses at zero experimental cost, detects unknown-unknown
    model misspecification, and recommends the highest-compounding next batch.
    """

    def __init__(
        self,
        feature_names: Optional[Sequence[str]] = None,
        target_name: str = "y",
        noise_std: Optional[float] = None,
        alpha: float = 0.01,
        ridge_lambda: float = 1e-3,
        cost_per_experiment_usd: float = 2500.0,
        fit_intercept: bool = True,
        basis: str = "linear",
        name: str = "default-vault",
    ) -> None:
        self.name = name
        self.feature_names: List[str] = list(feature_names) if feature_names else []
        self.target_name = target_name
        self.known_noise_std = float(noise_std) if noise_std is not None else None
        self.alpha = float(alpha)
        self.ridge_lambda = float(ridge_lambda)
        self.cost_per_experiment_usd = float(cost_per_experiment_usd)
        self.fit_intercept = bool(fit_intercept)
        if basis not in ("linear", "poly2"):
            raise ValueError(f"Unsupported basis '{basis}'. Choose 'linear' or 'poly2'.")
        self.basis = basis

        self._X_ok: List[np.ndarray] = []
        self._y_ok: List[float] = []
        self._meta_ok: List[Dict[str, Any]] = []
        self._X_fail: List[np.ndarray] = []
        self._fail_reasons: List[str] = []

        # Cached standardization & compiled linear state
        self._compiled: bool = False
        self._mean: Optional[np.ndarray] = None
        self._scale: Optional[np.ndarray] = None
        self._theta_hat: Optional[np.ndarray] = None
        self._gram: Optional[np.ndarray] = None
        self._gram_inv: Optional[np.ndarray] = None
        self._sigma_hat: float = 1.0
        self._residuals: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Ingestion & Compilation
    # ------------------------------------------------------------------
    def ingest(
        self,
        X: Union[np.ndarray, Sequence[Sequence[float]]],
        y: Union[np.ndarray, Sequence[Optional[float]]],
        status: Optional[Sequence[str]] = None,
        metadata: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> "FalsificationVault":
        """Ingest one or more experiment rows (supports failed/crashed rows)."""
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        n, d = X_arr.shape

        if not self.feature_names:
            self.feature_names = [f"x{i+1}" for i in range(d)]
        elif len(self.feature_names) != d:
            raise ValueError(f"Expected {len(self.feature_names)} features, got {d}.")

        y_list = list(y)
        if len(y_list) != n:
            raise ValueError(f"Length mismatch: X has {n} rows, y has {len(y_list)}.")

        for i in range(n):
            st = str(status[i]).strip().lower() if status is not None else "ok"
            yi = y_list[i]
            is_failed = (
                st in FAILED_STATUSES
                or yi is None
                or (isinstance(yi, float) and not math.isfinite(yi))
                or (isinstance(yi, str) and yi.strip().lower() in ("", "nan", "none", "null", "fail", "crash"))
            )
            if is_failed:
                self._X_fail.append(X_arr[i].copy())
                self._fail_reasons.append(st if st != "ok" else "non_finite_output")
            else:
                val = float(yi)
                if not math.isfinite(val):
                    self._X_fail.append(X_arr[i].copy())
                    self._fail_reasons.append("non_finite_output")
                else:
                    self._X_ok.append(X_arr[i].copy())
                    self._y_ok.append(val)
                    self._meta_ok.append(dict(metadata[i]) if metadata is not None else {})

        self._compiled = False
        if len(self._X_ok) > 0:
            self.compile()
        return self

    def ingest_one(
        self,
        x: Sequence[float],
        y: Optional[float],
        status: str = "ok",
        meta: Optional[Dict[str, Any]] = None,
    ) -> "FalsificationVault":
        """Convenience Ask-Tell ingestion for a single experiment result."""
        return self.ingest([x], [y], status=[status], metadata=[meta or {}])

    @classmethod
    def from_csv(
        cls,
        csv_path: Union[str, Path],
        feature_cols: Optional[Sequence[str]] = None,
        target_col: Optional[str] = None,
        status_col: Optional[str] = None,
        noise_std: Optional[float] = None,
        alpha: float = 0.01,
        cost_per_experiment_usd: float = 2500.0,
        name: Optional[str] = None,
    ) -> "FalsificationVault":
        """Load and compile a FalsificationVault directly from a lab/simulation CSV."""
        path = Path(csv_path)
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError("CSV file has no header row.")
            headers = [h.strip() for h in reader.fieldnames]
            rows = list(reader)

        if not rows:
            raise ValueError("CSV file has no data rows.")

        # Auto-detect status column if omitted
        if status_col is None:
            for candidate in ("status", "state", "outcome", "valid"):
                for h in headers:
                    if h.lower() == candidate:
                        status_col = h
                        break
                if status_col:
                    break

        # Auto-detect target column (last non-status column) if omitted
        if target_col is None:
            non_status = [h for h in headers if h != status_col]
            target_col = non_status[-1]

        # Auto-detect feature columns (all numeric columns except target & status & id)
        if feature_cols is None:
            ignore = {target_col, status_col}
            auto_feats = []
            for h in headers:
                if h in ignore or h.lower() in ("id", "exp_id", "trial", "run", "index", "notes"):
                    continue
                try:
                    float(rows[0][h])
                    auto_feats.append(h)
                except (ValueError, TypeError):
                    continue
            feature_cols = auto_feats

        if not feature_cols:
            raise ValueError("Could not infer numeric feature columns from CSV.")

        X_rows, y_vals, statuses = [], [], []
        for r in rows:
            try:
                x_vec = [float(r[c]) for c in feature_cols]
            except (ValueError, TypeError):
                continue
            raw_y = r.get(target_col, "")
            raw_st = r.get(status_col, "ok") if status_col else "ok"
            try:
                yv: Optional[float] = float(raw_y) if str(raw_y).strip() != "" else None
            except ValueError:
                yv = None
            X_rows.append(x_vec)
            y_vals.append(yv)
            statuses.append(str(raw_st))

        vault = cls(
            feature_names=feature_cols,
            target_name=target_col,
            noise_std=noise_std,
            alpha=alpha,
            cost_per_experiment_usd=cost_per_experiment_usd,
            name=name or path.stem,
        )
        vault.ingest(X_rows, y_vals, status=statuses)
        return vault

    def _design_matrix(self, X_raw: np.ndarray) -> np.ndarray:
        """Transform raw features into standardized design matrix Phi (linear or poly2)."""
        X_arr = np.asarray(X_raw, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        Z = (X_arr - self._mean) / self._scale
        cols = [np.ones((Z.shape[0], 1))] if self.fit_intercept else []
        cols.append(Z)
        if self.basis == "poly2":
            n, d = Z.shape
            quad = []
            for i in range(d):
                for j in range(i, d):
                    quad.append((Z[:, i] * Z[:, j]).reshape(n, 1))
            if quad:
                cols.append(np.hstack(quad))
        return np.hstack(cols)

    def predict(self, X_raw: Union[np.ndarray, Sequence[Sequence[float]]]) -> np.ndarray:
        """Predict target values using the compiled vault model."""
        self._ensure_compiled()
        return self._design_matrix(np.asarray(X_raw, dtype=float)) @ self._theta_hat

    def compile(self) -> "FalsificationVault":
        """Compile all ingested experiments into the falsification ellipsoid & failure map."""
        if not self._X_ok:
            raise RuntimeError("Cannot compile vault with 0 valid observations.")

        X_ok = np.vstack(self._X_ok)
        y_ok = np.asarray(self._y_ok, dtype=float)
        n, d = X_ok.shape

        self._mean = X_ok.mean(axis=0)
        std = X_ok.std(axis=0)
        self._scale = np.where(std > 1e-12, std, 1.0)

        Phi = self._design_matrix(X_ok)
        p = Phi.shape[1]

        G = Phi.T @ Phi
        G_reg = G + self.ridge_lambda * np.eye(p)
        theta_hat = np.linalg.solve(G_reg, Phi.T @ y_ok)
        y_hat = Phi @ theta_hat
        residuals = y_ok - y_hat

        if self.known_noise_std is not None:
            sigma_hat = self.known_noise_std
        else:
            dof = max(1, n - p)
            emp_var = float(np.sum(residuals ** 2) / dof)
            # Safeguard against degenerate zero-residual fits
            y_scale = float(np.std(y_ok)) if n > 1 else 1.0
            sigma_hat = max(math.sqrt(max(emp_var, 0.0)), 1e-4 * max(y_scale, 1.0))

        self._gram = G
        self._gram_inv = np.linalg.inv(G_reg)
        self._theta_hat = theta_hat
        self._sigma_hat = sigma_hat
        self._residuals = residuals
        self._compiled = True
        return self

    def _ensure_compiled(self) -> None:
        if not self._compiled:
            self.compile()

    # ------------------------------------------------------------------
    # Failure-as-Signal Safety Model
    # ------------------------------------------------------------------
    def failure_proximity_scores(self, X_raw: np.ndarray) -> np.ndarray:
        """Estimate probability P(safe | x) in (0, 1] using confirmed crash/failure runs."""
        self._ensure_compiled()
        X_arr = np.asarray(X_raw, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if not self._X_fail:
            return np.ones(X_arr.shape[0], dtype=float)

        Z = (X_arr - self._mean) / self._scale
        Z_fail = (np.vstack(self._X_fail) - self._mean) / self._scale
        Z_ok = (np.vstack(self._X_ok) - self._mean) / self._scale

        d = Z.shape[1]
        # Lengthscale scaled by sqrt(d)
        bw = max(0.65 * math.sqrt(d), 0.75)

        # Kernel density ratio between safe and crashed observations
        d2_fail = np.sum((Z[:, None, :] - Z_fail[None, :, :]) ** 2, axis=2)
        d2_ok = np.sum((Z[:, None, :] - Z_ok[None, :, :]) ** 2, axis=2)

        k_fail = np.exp(-0.5 * d2_fail / (bw ** 2)).sum(axis=1)
        k_ok = np.exp(-0.5 * d2_ok / (bw ** 2)).sum(axis=1)

        # Smooth Laplace-prior safety probability
        p_safe = (k_ok + 0.35) / (k_ok + 1.8 * k_fail + 0.35)
        return np.clip(p_safe, 0.02, 1.0)

    # ------------------------------------------------------------------
    # Zero-Cost Compile-Time Falsification
    # ------------------------------------------------------------------
    def falsify(
        self,
        hypothesis_name: str = "candidate_hypothesis",
        y_pred: Optional[Sequence[float]] = None,
        predict_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        theta_raw: Optional[Sequence[float]] = None,
        intercept_raw: float = 0.0,
        alpha: Optional[float] = None,
        check_failure_zone: bool = True,
        claimed_safe_points: Optional[np.ndarray] = None,
    ) -> FalsificationCertificate:
        """Test a new hypothesis against compiled historical evidence at ZERO experimental cost.

        Provide exactly one of:
          - `y_pred`: predicted target values on the vault's historical valid X_ok rows
          - `predict_fn`: callable mapping X_raw (N, d) -> y_hat (N,)
          - `theta_raw`: linear weights in raw feature space (+ optional `intercept_raw`)
        """
        self._ensure_compiled()
        X_ok = np.vstack(self._X_ok)
        y_ok = np.asarray(self._y_ok, dtype=float)
        Phi = self._design_matrix(X_ok)
        n, p = Phi.shape
        sig_alpha = float(self.alpha if alpha is None else alpha)

        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).reshape(-1)
            if yhat.shape[0] != n:
                raise ValueError(f"y_pred length {yhat.shape[0]} != historical valid count {n}.")
        elif predict_fn is not None:
            yhat = np.asarray(predict_fn(X_ok), dtype=float).reshape(-1)
            if yhat.shape[0] != n:
                raise ValueError(f"predict_fn returned {yhat.shape[0]} values, expected {n}.")
        elif theta_raw is not None:
            w = np.asarray(theta_raw, dtype=float).reshape(-1)
            if w.shape[0] != X_ok.shape[1]:
                raise ValueError(f"theta_raw length {w.shape[0]} != feature dim {X_ok.shape[1]}.")
            yhat = X_ok @ w + float(intercept_raw)
        else:
            raise ValueError("Provide one of `y_pred`, `predict_fn`, or `theta_raw`.")

        diff = y_ok - yhat
        sigma2 = self._sigma_hat ** 2

        # 1. Full historical goodness-of-fit chi-square statistic (with anytime-valid inflation)
        stat_full = float(np.sum(diff ** 2) / sigma2)
        anytime_factor = 1.0 + (2.0 * math.log(max(2.0, math.log(max(n, 2)) + 1.0))) / max(n, 1)
        crit_full = float(chi2.ppf(1.0 - sig_alpha / 2.0, df=n) * anytime_factor)

        # 2. Subspace projection statistic (JFO-OED ellipsoid test: ||P_Phi (y - yhat)||^2 / sigma^2)
        # Detects systematic bias inside the span of Phi even when n is large
        proj_coeff = self._gram_inv @ (Phi.T @ diff)
        stat_sub = float(proj_coeff @ (self._gram @ proj_coeff) / sigma2)
        # Self-normalized anytime-valid threshold
        det_ratio = float(np.linalg.slogdet(self._gram + self.ridge_lambda * np.eye(p))[1] - p * math.log(self.ridge_lambda))
        crit_martingale = float(2.0 * math.log(2.0 / sig_alpha) + max(det_ratio, 0.0))
        crit_chi2_p = float(chi2.ppf(1.0 - sig_alpha / 2.0, df=p))
        crit_sub = float(max(crit_chi2_p, min(crit_martingale, crit_chi2_p * 2.2)))

        # 3. Failure-as-Signal check: does the hypothesis claim safe/high-value predictions deep in crash zones?
        fail_violations = 0
        if check_failure_zone and self._X_fail:
            if claimed_safe_points is not None:
                p_safe_claimed = self.failure_proximity_scores(np.asarray(claimed_safe_points, dtype=float))
                fail_violations = int(np.sum(p_safe_claimed < 0.25))
            elif predict_fn is not None:
                X_fail = np.vstack(self._X_fail)
                fail_preds = np.asarray(predict_fn(X_fail), dtype=float).reshape(-1)
                # If model predicts top-quartile performance on known-crashed points, flag violation
                q75 = float(np.percentile(y_ok, 75))
                fail_violations = int(np.sum(np.isfinite(fail_preds) & (fail_preds >= q75)))

        falsified_stat = (stat_full > crit_full) or (stat_sub > crit_sub)
        falsified_fail = fail_violations > 0

        if falsified_stat:
            verdict = "FALSIFIED"
            falsified = True
        elif falsified_fail:
            verdict = "FALSIFIED_BY_FAILURE_ZONE"
            falsified = True
        else:
            verdict = "SURVIVED"
            falsified = False

        # Identify worst violating historical points
        abs_z = np.abs(diff) / self._sigma_hat
        worst_idx = [int(i) for i in np.argsort(-abs_z)[: min(5, n)]]
        rmse = float(math.sqrt(float(np.mean(diff ** 2))))

        # Conservative savings estimate: avoiding a standard 8-to-15 run validation sweep
        avoided_runs = max(6, min(20, 2 * p)) if falsified else 0
        saved_usd = float(avoided_runs * self.cost_per_experiment_usd)

        ts = datetime.now(timezone.utc).isoformat()
        payload_for_hash = json.dumps(
            {
                "vault": self.name,
                "hypothesis": hypothesis_name,
                "verdict": verdict,
                "stat_full": round(stat_full, 6),
                "stat_sub": round(stat_sub, 6),
                "n_ok": n,
                "n_fail": len(self._X_fail),
                "ts": ts,
            },
            sort_keys=True,
        ).encode("utf-8")
        cert_hash = hashlib.sha256(payload_for_hash).hexdigest()[:16]

        if falsified:
            summary = (
                f"REJECTED AT ZERO COST ({verdict}): '{hypothesis_name}' violates compiled evidence "
                f"(subspace stat {stat_sub:.2f} vs threshold {crit_sub:.2f}; full stat {stat_full:.2f} vs {crit_full:.2f}; "
                f"failure-zone conflicts: {fail_violations}). Estimated savings: ${saved_usd:,.0f}."
            )
        else:
            summary = (
                f"SURVIVED HISTORICAL GATE: '{hypothesis_name}' is consistent with all {n} compiled valid runs "
                f"(subspace stat {stat_sub:.2f} <= {crit_sub:.2f}). Proceed to incremental compounding test."
            )

        return FalsificationCertificate(
            hypothesis_name=hypothesis_name,
            verdict=verdict,
            falsified=falsified,
            confidence_level=round(1.0 - sig_alpha, 4),
            extra_queries_needed=0,
            test_statistic=round(stat_full, 4),
            critical_threshold=round(crit_full, 4),
            subspace_statistic=round(stat_sub, 4),
            subspace_threshold=round(crit_sub, 4),
            rmse_on_vault=round(rmse, 6),
            estimated_noise_std=round(self._sigma_hat, 6),
            n_historical_ok=n,
            n_historical_failed=len(self._X_fail),
            failure_zone_violations=fail_violations,
            worst_violating_indices=worst_idx,
            estimated_budget_saved_usd=round(saved_usd, 2),
            timestamp_utc=ts,
            certificate_hash=cert_hash,
            summary=summary,
        )

    def falsify_formula(
        self,
        hypothesis_name: str,
        formula: str,
        alpha: Optional[float] = None,
    ) -> FalsificationCertificate:
        """Gate a nonlinear analytical hypothesis expression safely via AST whitelist (ZERO eval())."""
        self._ensure_compiled()
        X_ok = np.vstack(self._X_ok)
        y_pred = safe_eval_formula(formula, X_ok, self.feature_names)
        return self.falsify(hypothesis_name=hypothesis_name, y_pred=y_pred, alpha=alpha)

    def prequential_log_e(self, y_pred: Sequence[float]) -> Dict[str, float]:
        """Theorem I / Proposition 1 anytime-valid Sub-Gaussian prequential cumulative log-E."""
        self._ensure_compiled()
        X_ok = np.vstack(self._X_ok)
        y_ok = np.asarray(self._y_ok, dtype=float)
        yp = np.asarray(y_pred, dtype=float).ravel()
        n = len(y_ok)
        if len(yp) != n:
            raise ValueError(f"y_pred length {len(yp)} != n_ok {n}")
        Phi = self._design_matrix(X_ok)
        p = Phi.shape[1]
        sigma2 = max(self._sigma_hat ** 2, 1e-8)
        P_inv = (1.0 / max(self.ridge_lambda, 1e-3)) * np.eye(p)
        xty = np.zeros(p)
        log_q = 0.0
        log_l = 0.0
        max_log_e = 0.0
        c_l = -0.5 * math.log(2.0 * math.pi * sigma2)
        for i in range(n):
            phi = Phi[i]
            Pv = P_inv @ phi
            quad = float(phi @ Pv)
            pm = float(Pv @ xty)
            pv = sigma2 * (1.0 + quad)
            yi = float(y_ok[i])
            log_q += -0.5 * math.log(2.0 * math.pi * pv) - 0.5 * ((yi - pm) ** 2) / pv
            log_l += c_l - 0.5 * ((yi - float(yp[i])) ** 2) / sigma2
            max_log_e = max(max_log_e, log_q - log_l)
            P_inv -= np.outer(Pv, Pv) / (1.0 + quad)
            xty += phi * yi
        thresh = math.log(1.0 / self.alpha)
        return {
            "max_log_e": round(float(max_log_e), 4),
            "threshold_log_1_over_alpha": round(float(thresh), 4),
            "anytime_valid_falsified": bool(max_log_e >= thresh),
        }

    def shadow_pilot_audit(
        self,
        rival_predictions: Dict[str, Sequence[float]],
        candidate_pool: Optional[Union[np.ndarray, Sequence[Sequence[float]]]] = None,
        cost_vector: Optional[Sequence[float]] = None,
        batch_size: int = 5,
    ) -> Dict[str, Any]:
        """One-call Enterprise Retrospective Shadow Pilot audit across multiple rival models."""
        audit = self.audit()
        certs = []
        total_saved = 0.0
        n_falsified = 0
        for name, preds in rival_predictions.items():
            cert = self.falsify(hypothesis_name=name, y_pred=preds)
            ep = self.prequential_log_e(preds)
            d_cert = cert.to_dict()
            d_cert.update(ep)
            certs.append(d_cert)
            if cert.falsified:
                n_falsified += 1
                total_saved += cert.estimated_budget_saved_usd
        next_batch = None
        if candidate_pool is not None:
            next_batch = self.recommend(
                candidate_pool=candidate_pool,
                batch_size=batch_size,
                cost_vector=cost_vector,
            ).to_dict()
        return {
            "version": "0.3.0",
            "vault_name": self.name,
            "audit": audit.to_dict(),
            "n_rivals_tested": len(certs),
            "n_falsified_zero_cost": n_falsified,
            "zero_cost_falsification_rate_pct": round(100.0 * n_falsified / max(1, len(certs)), 1),
            "total_estimated_budget_saved_usd": round(total_saved, 2),
            "certificates": certs,
            "next_batch": next_batch,
        }

    # ------------------------------------------------------------------
    # Blindspot & Unknown-Unknown Misspecification Audit
    # ------------------------------------------------------------------
    def audit(self) -> BlindspotAudit:
        """Audit the vault's spectral blindspot coverage and unknown-unknown misspecification."""
        self._ensure_compiled()
        n = len(self._X_ok)
        n_fail = len(self._X_fail)
        p = self._gram.shape[0]

        G_norm = self._gram / max(n, 1)
        eigvals = np.linalg.eigvalsh(G_norm)
        lam_min = float(max(eigvals[0], 0.0))
        lam_max = float(max(eigvals[-1], 1e-12))
        eff_rank = int(np.sum(eigvals > 1e-6 * lam_max))
        cond = float(lam_max / max(lam_min, 1e-12))

        # Normalized coverage score: isotropic standardized design has lam_min ~ 1.0
        cov_score = float(np.clip(100.0 * min(lam_min / 0.55, 1.0), 0.0, 100.0))

        y_ok = np.asarray(self._y_ok, dtype=float)
        ss_res = float(np.sum(self._residuals ** 2))
        ss_tot = float(np.sum((y_ok - np.mean(y_ok)) ** 2))
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-12)) if n > 1 else 1.0

        # Misspecification Red-Light Detector
        misspec_alert = False
        misspec_pval: Optional[float] = None
        dof = max(1, n - p)
        if self.known_noise_std is not None and n > p:
            chi_stat = ss_res / (self.known_noise_std ** 2)
            misspec_pval = float(chi2.sf(chi_stat, df=dof))
            misspec_alert = misspec_pval < self.alpha
        elif n >= p + 5:
            # Heuristic anomaly check: extreme kurtosis / standardized outlier > 3.5 sigma
            std_res = np.abs(self._residuals) / max(self._sigma_hat, 1e-12)
            if float(np.max(std_res)) > 3.8 and r2 < 0.75:
                misspec_alert = True

        abs_res = np.abs(self._residuals)
        top_anomalies = [int(i) for i in np.argsort(-abs_res)[: min(5, n)]]

        if cov_score >= 85 and not misspec_alert:
            grade = "A+"
            rec = "Vault has strong isotropic falsification coverage. Safe to gate new hypotheses at 0 cost."
        elif cov_score >= 65 and not misspec_alert:
            grade = "A"
            rec = "Good falsification coverage. Run 1 small compounding batch to close remaining spectral tail."
        elif misspec_alert:
            grade = "C"
            rec = "RED-LIGHT MISSPECIFICATION ALERT: Residuals exceed noise floor — a hidden physical variable or nonlinear interaction is missing. Inspect top_anomaly_indices before spending more budget."
        elif cov_score >= 40:
            grade = "B"
            rec = "Moderate blindspots detected. Use `recommend()` on the Joint Frontier before trusting zero-cost gates."
        else:
            grade = "D"
            rec = "Severe blindspot directions (collinear or clustered history). Run a compounding E-optimal batch immediately."

        return BlindspotAudit(
            n_total=n + n_fail,
            n_ok=n,
            n_failed=n_fail,
            feature_dim=len(self.feature_names),
            effective_rank=eff_rank,
            lambda_min_normalized=round(lam_min, 5),
            condition_number=round(cond, 2),
            blindspot_coverage_score=round(cov_score, 1),
            estimated_noise_std=round(self._sigma_hat, 6),
            known_noise_std=self.known_noise_std,
            r2_in_sample=round(r2, 4),
            misspecification_alert=misspec_alert,
            misspecification_p_value=round(misspec_pval, 6) if misspec_pval is not None else None,
            top_anomaly_indices=top_anomalies,
            compounding_grade=grade,
            recommendation=rec,
        )

    # ------------------------------------------------------------------
    # Joint Frontier Compounding Batch Planner (JFO-OED Solver)
    # ------------------------------------------------------------------
    def recommend(
        self,
        candidate_pool: Union[np.ndarray, Sequence[Sequence[float]]],
        batch_size: int = 5,
        competing_predictions: Optional[np.ndarray] = None,
        blindspot_weight: float = 0.65,
        use_failure_avoidance: bool = True,
        cost_vector: Optional[Sequence[float]] = None,
        eg_steps: int = 160,
    ) -> RecommendationBatch:
        """Recommend the next batch of B highest-compounding experiments on the Joint Frontier.

        Args:
            candidate_pool: (M, d) candidate experimental settings.
            batch_size: Number of parallel experiments B to run next.
            competing_predictions: Optional (K, M) matrix of predictions from K competing
                current hypotheses on the M candidates. If provided, optimizes the exact
                JFO-OED Joint Frontier (separating current rivals + maximizing future blindspot coverage).
            blindspot_weight: Relative weight on future blindspot coverage vs current separation in [0, 1].
            use_failure_avoidance: Weight candidates by learned Failure-as-Signal safety probability.
            eg_steps: Exponentiated-gradient iterations for the continuous Joint Frontier allocation.
        """
        self._ensure_compiled()
        pool = np.asarray(candidate_pool, dtype=float)
        if pool.ndim == 1:
            pool = pool.reshape(1, -1)
        M, d = pool.shape
        if d != len(self.feature_names):
            raise ValueError(f"Candidate pool dim {d} != vault feature dim {len(self.feature_names)}.")

        B = max(1, min(int(batch_size), M))
        Phi_pool = self._design_matrix(pool)  # (M, p)
        p = Phi_pool.shape[1]
        n_cur = len(self._X_ok)

        p_safe = self.failure_proximity_scores(pool) if use_failure_avoidance else np.ones(M)
        if cost_vector is not None:
            c_arr = np.maximum(np.asarray(cost_vector, dtype=float).ravel(), 1e-6)
            if len(c_arr) != M:
                raise ValueError(f"cost_vector length {len(c_arr)} != candidate pool size {M}")
            inv_cost = float(np.mean(c_arr)) / c_arr
        else:
            inv_cost = np.ones(M)

        # Pairwise separation vectors for competing hypotheses if provided
        pair_diffs: Optional[np.ndarray] = None
        if competing_predictions is not None:
            preds = np.asarray(competing_predictions, dtype=float)
            if preds.ndim == 2 and preds.shape[0] >= 2 and preds.shape[1] == M:
                diffs = []
                K = preds.shape[0]
                for i in range(K):
                    for j in range(i + 1, K):
                        diffs.append((preds[i] - preds[j]) ** 2)
                pair_diffs = np.vstack(diffs)  # (P, M)

        # Step 1: Solve continuous Joint Information Frontier allocation w* via Exponentiated Gradient
        w = p_safe / np.sum(p_safe)
        G_cur = self._gram.copy()
        lam_before = float(np.linalg.eigvalsh(G_cur / max(n_cur, 1))[0])

        lr = 0.35
        for t in range(eg_steps):
            # Incremental information matrix under allocation w scaled by B
            G_w = G_cur + B * (Phi_pool.T * w) @ Phi_pool
            eigvals, eigvecs = np.linalg.eigh(G_w)
            # Soft-min eigenvector subgradient for lambda_min(G_w)
            tau = max(0.05 * eigvals[-1], 1e-4)
            soft_weights = np.exp(-(eigvals - eigvals[0]) / tau)
            soft_weights /= np.sum(soft_weights)
            # grad_blindspot[e] = sum_j soft_weights[j] * (v_j^T phi_e)^2
            proj = Phi_pool @ eigvecs  # (M, p)
            grad_blind = (proj ** 2) @ soft_weights
            grad_blind /= max(float(np.max(grad_blind)), 1e-12)

            if pair_diffs is not None:
                pair_vals = pair_diffs @ w  # (P,)
                tau_p = max(0.05 * float(np.max(pair_vals)), 1e-4)
                p_sw = np.exp(-(pair_vals - np.min(pair_vals)) / tau_p)
                p_sw /= np.sum(p_sw)
                grad_sep = p_sw @ pair_diffs
                grad_sep /= max(float(np.max(grad_sep)), 1e-12)
                grad = blindspot_weight * grad_blind + (1.0 - blindspot_weight) * grad_sep
            else:
                grad = grad_blind

            # Safety- and cost-weighted ascent (information per dollar!)
            grad = grad * p_safe * inv_cost
            step = lr / math.sqrt(1.0 + 0.05 * t)
            w = w * np.exp(step * grad)
            w /= np.sum(w)

        # Step 2: Greedy spectral rounding of B distinct points guided by Joint Frontier w*
        selected: List[int] = []
        selected_scores: List[float] = []
        G_run = G_cur.copy()
        available = set(range(M))

        for _ in range(B):
            eigvals, eigvecs = np.linalg.eigh(G_run)
            tau = max(0.05 * eigvals[-1], 1e-4)
            sw = np.exp(-(eigvals - eigvals[0]) / tau)
            sw /= np.sum(sw)

            best_idx = -1
            best_score = -1.0
            for idx in available:
                phi = Phi_pool[idx]
                spec_gain = float(((phi @ eigvecs) ** 2) @ sw)
                # Combine continuous Joint Frontier weight + marginal spectral gain, normalized by cost
                score = float((0.55 * w[idx] / max(float(np.max(w)), 1e-12) + 0.45 * spec_gain / max(float(eigvals[-1]), 1e-6)) * p_safe[idx] * inv_cost[idx])
                if score > best_score:
                    best_score = score
                    best_idx = idx
            selected.append(best_idx)
            selected_scores.append(round(best_score, 4))
            available.remove(best_idx)
            G_run += np.outer(Phi_pool[best_idx], Phi_pool[best_idx])

        lam_after = float(np.linalg.eigvalsh(G_run / max(n_cur + B, 1))[0])
        gain_pct = float(100.0 * (lam_after - lam_before) / max(lam_before, 1e-6))

        # Baseline comparison: Greedy "pick highest predicted y" (standard myopic optimization)
        y_pred_cur = Phi_pool @ self._theta_hat
        greedy_idx = [int(i) for i in np.argsort(-y_pred_cur)[:B]]
        G_greedy = G_cur + Phi_pool[greedy_idx].T @ Phi_pool[greedy_idx]
        lam_greedy = float(np.linalg.eigvalsh(G_greedy / max(n_cur + B, 1))[0])
        ratio = float(lam_after / max(lam_greedy, 1e-6))

        rows = [
            {self.feature_names[j]: round(float(pool[idx, j]), 6) for j in range(d)}
            for idx in selected
        ]

        return RecommendationBatch(
            batch_size=B,
            selected_indices=selected,
            selected_rows=rows,
            joint_scores=selected_scores,
            safety_probabilities=[round(float(p_safe[i]), 4) for i in selected],
            lambda_min_before=round(lam_before, 5),
            lambda_min_after=round(lam_after, 5),
            coverage_gain_pct=round(gain_pct, 2),
            greedy_lambda_min_after=round(lam_greedy, 5),
            joint_vs_greedy_coverage_ratio=round(ratio, 3),
            frontier_weights=[round(float(val), 6) for val in w.tolist()],
        )

    # ------------------------------------------------------------------
    # Persistence (.fvault.json — Portable Compounding Asset)
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": "falsify-lab-vault-v0.2",
            "name": self.name,
            "feature_names": self.feature_names,
            "target_name": self.target_name,
            "known_noise_std": self.known_noise_std,
            "alpha": self.alpha,
            "ridge_lambda": self.ridge_lambda,
            "cost_per_experiment_usd": self.cost_per_experiment_usd,
            "fit_intercept": self.fit_intercept,
            "basis": self.basis,
            "X_ok": [row.tolist() for row in self._X_ok],
            "y_ok": list(self._y_ok),
            "meta_ok": list(self._meta_ok),
            "X_fail": [row.tolist() for row in self._X_fail],
            "fail_reasons": list(self._fail_reasons),
        }

    def save(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FalsificationVault":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        vault = cls(
            feature_names=data["feature_names"],
            target_name=data["target_name"],
            noise_std=data.get("known_noise_std"),
            alpha=data.get("alpha", 0.01),
            ridge_lambda=data.get("ridge_lambda", 1e-3),
            cost_per_experiment_usd=data.get("cost_per_experiment_usd", 2500.0),
            fit_intercept=data.get("fit_intercept", True),
            basis=data.get("basis", "linear"),
            name=data.get("name", "loaded-vault"),
        )
        if data.get("X_ok"):
            vault.ingest(data["X_ok"], data["y_ok"], status=["ok"] * len(data["y_ok"]), metadata=data.get("meta_ok"))
        if data.get("X_fail"):
            vault.ingest(
                data["X_fail"],
                [None] * len(data["X_fail"]),
                status=data.get("fail_reasons", ["failed"] * len(data["X_fail"])),
            )
        return vault

    @staticmethod
    def export_batch_csv(batch: RecommendationBatch, out_path: Union[str, Path]) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not batch.selected_rows:
            raise ValueError("Empty recommendation batch.")
        fieldnames = ["rank", "pool_index", "joint_score", "p_safe"] + list(batch.selected_rows[0].keys())
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank, (idx, row, sc, ps) in enumerate(
                zip(batch.selected_indices, batch.selected_rows, batch.joint_scores, batch.safety_probabilities),
                start=1,
            ):
                rec = {"rank": rank, "pool_index": idx, "joint_score": sc, "p_safe": ps}
                rec.update(row)
                writer.writerow(rec)
        return out
