"""Quantum-Inspired Ballistic Simulated Bifurcation (bSBM) Ising/QUBO Optimizer.

Solves large combinatorial optimization problems (Ising, QUBO, Max-Cut) by
simulating coupled nonlinear oscillator dynamics in vectorized NumPy,
achieving millisecond-scale solutions with megabytes of RAM.
"""

from dataclasses import dataclass
import time
import numpy as np

from QuantumFusion.core.memory_manager import MemoryManager


@dataclass
class IsingResult:
    """Result from the Quantum-Inspired Simulated Bifurcation solver."""

    spins: np.ndarray
    energy: float
    num_variables: int
    num_agents: int
    steps: int
    execution_time_s: float
    peak_rss_delta_mb: float

    @property
    def binary(self) -> np.ndarray:
        """Convert {-1, +1} spins to {0, 1} binary vector."""
        return ((self.spins + 1) // 2).astype(np.int8)


def qubo_to_ising(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert QUBO min x^T Q x (x in {0,1}^n) to Ising min -0.5 s^T J s - h^T s + offset."""
    Q_sym = 0.5 * (Q + Q.T)
    diag = np.diag(Q_sym)
    row_sum = Q_sym.sum(axis=1)

    J = -0.5 * Q_sym
    np.fill_diagonal(J, 0.0)
    h = -0.5 * row_sum
    offset = 0.25 * Q_sym.sum() + 0.25 * diag.sum()
    return J, h, float(offset)


class SimulatedBifurcationSolver:
    """Vectorized Ballistic Simulated Bifurcation Machine (bSBM)."""

    def __init__(
        self,
        num_agents: int = 64,
        steps: int = 400,
        dt: float = 0.5,
        a0: float = 1.0,
        seed: int | None = 42,
    ) -> None:
        self.num_agents = num_agents
        self.steps = steps
        self.dt = dt
        self.a0 = a0
        self.seed = seed

    def solve_ising(
        self,
        J: np.ndarray,
        h: np.ndarray | None = None,
    ) -> IsingResult:
        """Minimize E(s) = -0.5 * s^T J s - h^T s over s in {-1, +1}^N."""
        J = np.asarray(J, dtype=np.float64)
        n = J.shape[0]
        if J.shape != (n, n):
            raise ValueError("J must be a square (N, N) matrix.")
        J = 0.5 * (J + J.T)
        np.fill_diagonal(J, 0.0)

        h_vec = np.zeros(n, dtype=np.float64) if h is None else np.asarray(h, dtype=np.float64)
        if h_vec.shape != (n,):
            raise ValueError("h must have shape (N,).")

        # Scale coupling strength c0 using Frobenius norm (Goto et al. heuristic)
        j_norm = np.linalg.norm(J)
        c0 = (0.5 * self.a0 / (j_norm / np.sqrt(n))) if j_norm > 0 else 0.5

        rng = np.random.default_rng(self.seed)
        X = rng.uniform(-0.05, 0.05, size=(self.num_agents, n))
        Y = rng.uniform(-0.05, 0.05, size=(self.num_agents, n))

        rss_before = MemoryManager.current_process_rss_bytes()
        t0 = time.perf_counter()

        for step in range(self.steps):
            a_t = self.a0 * (step + 1) / self.steps
            force = -(self.a0 - a_t) * X + c0 * (X @ J + h_vec)
            Y += force * self.dt
            X += self.a0 * Y * self.dt

            # Ballistic inelastic walls at |X| > 1
            over = np.abs(X) > 1.0
            if np.any(over):
                X = np.clip(X, -1.0, 1.0)
                Y[over] = 0.0

        spins_all = np.where(X >= 0.0, 1.0, -1.0)
        energies = -0.5 * np.sum((spins_all @ J) * spins_all, axis=1) - spins_all @ h_vec
        best_idx = int(np.argmin(energies))
        best_spins = spins_all[best_idx].astype(np.int8)
        best_energy = float(energies[best_idx])

        elapsed = time.perf_counter() - t0
        rss_after = MemoryManager.current_process_rss_bytes()
        rss_delta_mb = max(0.0, (rss_after - rss_before) / (1024**2))

        return IsingResult(
            spins=best_spins,
            energy=best_energy,
            num_variables=n,
            num_agents=self.num_agents,
            steps=self.steps,
            execution_time_s=elapsed,
            peak_rss_delta_mb=rss_delta_mb,
        )

    def solve_qubo(self, Q: np.ndarray) -> IsingResult:
        """Minimize x^T Q x over binary x in {0, 1}^N."""
        J, h, offset = qubo_to_ising(np.asarray(Q, dtype=np.float64))
        res = self.solve_ising(J, h)
        res.energy += offset
        return res

    def solve_max_cut(self, adjacency: np.ndarray) -> tuple[float, IsingResult]:
        """Maximize cut weight on an undirected weighted graph."""
        W = np.asarray(adjacency, dtype=np.float64)
        W = 0.5 * (W + W.T)
        np.fill_diagonal(W, 0.0)
        # Max-Cut = 0.25 * sum_{i,j} W_ij (1 - s_i s_j) -> minimize s^T W s => J = -W
        res = self.solve_ising(J=-W)
        cut_value = 0.25 * float(np.sum(W) - np.sum((res.spins @ W) * res.spins))
        return cut_value, res
