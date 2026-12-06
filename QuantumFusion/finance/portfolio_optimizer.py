"""FinTech Quantum-Inspired Portfolio QUBO Optimizer (Markowitz + Cardinality)."""

from dataclasses import dataclass
import numpy as np

from QuantumFusion.optimizer.bifurcation_solver import SimulatedBifurcationSolver


@dataclass(frozen=True)
class PortfolioResult:
    """Optimized asset selection and risk/return metrics."""

    selected_indices: list[int]
    selected_assets: list[str]
    expected_return: float
    portfolio_risk_std: float
    execution_time_s: float
    peak_rss_delta_mb: float


class PortfolioQUBOOptimizer:
    """Solves constrained Markowitz portfolio selection using bSBM."""

    def __init__(
        self,
        risk_aversion: float = 0.5,
        cardinality_penalty: float | None = None,
        num_agents: int = 64,
        steps: int = 400,
        seed: int = 42,
    ) -> None:
        self.risk_aversion = risk_aversion
        self.cardinality_penalty = cardinality_penalty
        self.solver = SimulatedBifurcationSolver(
            num_agents=num_agents,
            steps=steps,
            seed=seed,
        )

    def optimize(
        self,
        expected_returns: np.ndarray,
        covariance: np.ndarray,
        target_assets: int,
        asset_names: list[str] | None = None,
    ) -> PortfolioResult:
        """Select `target_assets` maximizing (return - risk_aversion * variance)."""
        mu = np.asarray(expected_returns, dtype=np.float64)
        cov = np.asarray(covariance, dtype=np.float64)
        n = mu.shape[0]
        if cov.shape != (n, n):
            raise ValueError("covariance must have shape (N, N).")
        if not 1 <= target_assets <= n:
            raise ValueError("target_assets must be between 1 and N.")

        names = asset_names or [f"ASSET_{i}" for i in range(n)]
        penalty = (
            self.cardinality_penalty
            if self.cardinality_penalty is not None
            else float(np.max(np.abs(mu)) + np.max(np.abs(cov)) * self.risk_aversion) * 4.0 + 1.0
        )

        # QUBO: min lambda * x^T Cov x - mu^T x + P * (sum(x) - K)^2
        # Note: (sum x_i - K)^2 = sum x_i^2 + 2 sum_{i<j} x_i x_j - 2K sum x_i + K^2
        # Since x_i^2 = x_i for binary x_i, linear term gets P*(1 - 2K) on diagonal
        Q = self.risk_aversion * cov.copy()
        Q += penalty * np.ones((n, n), dtype=np.float64)
        np.fill_diagonal(Q, np.diag(Q) - mu - 2.0 * penalty * target_assets)

        res = self.solver.solve_qubo(Q)
        x = res.binary.astype(np.float64)
        selected = [i for i in range(n) if x[i] > 0.5]

        # Enforce exact cardinality if bSBM landed slightly off by greedy swap
        if len(selected) != target_assets:
            scores = mu - self.risk_aversion * np.diag(cov)
            if len(selected) > target_assets:
                selected = sorted(selected, key=lambda i: scores[i], reverse=True)[:target_assets]
            else:
                remaining = [i for i in range(n) if i not in selected]
                remaining.sort(key=lambda i: scores[i], reverse=True)
                selected.extend(remaining[: target_assets - len(selected)])
            selected.sort()
            x = np.zeros(n, dtype=np.float64)
            x[selected] = 1.0

        weights = x / max(1, len(selected))
        port_ret = float(weights @ mu)
        port_var = float(weights @ cov @ weights)

        return PortfolioResult(
            selected_indices=selected,
            selected_assets=[names[i] for i in selected],
            expected_return=port_ret,
            portfolio_risk_std=float(np.sqrt(max(0.0, port_var))),
            execution_time_s=res.execution_time_s,
            peak_rss_delta_mb=res.peak_rss_delta_mb,
        )
