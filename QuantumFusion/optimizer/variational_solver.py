"""Hybrid Quantum-Classical Variational Solver (VQE / QAOA loop)."""

from dataclasses import dataclass
import time
from typing import Any, Callable

import numpy as np
from qiskit import QuantumCircuit


@dataclass
class VariationalResult:
    """Output of a hybrid quantum-classical variational optimization."""

    best_params: np.ndarray
    best_cost: float
    history: list[float]
    iterations: int
    execution_time_s: float


class VariationalQuantumSolver:
    """Optimizes parameterized quantum circuits using SPSA against a QFE backend."""

    def __init__(
        self,
        engine: Any,
        shots: int = 512,
        max_iter: int = 40,
        lr: float = 0.25,
        perturbation: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.engine = engine
        self.shots = shots
        self.max_iter = max_iter
        self.lr = lr
        self.perturbation = perturbation
        self.seed = seed

    def _evaluate(
        self,
        circuit: QuantumCircuit,
        params: np.ndarray,
        cost_fn: Callable[[dict[str, int]], float],
    ) -> float:
        bound = circuit.assign_parameters(params.tolist(), inplace=False)
        res = self.engine.run(bound, shots=self.shots)
        return float(cost_fn(res.counts))

    def minimize(
        self,
        circuit: QuantumCircuit,
        cost_fn: Callable[[dict[str, int]], float],
        initial_params: np.ndarray | list[float] | None = None,
    ) -> VariationalResult:
        """Minimize `cost_fn(counts)` over `circuit.parameters` using SPSA."""
        num_params = len(circuit.parameters)
        if num_params == 0:
            raise ValueError("Circuit has no trainable parameters.")

        rng = np.random.default_rng(self.seed)
        theta = (
            rng.uniform(-np.pi, np.pi, size=num_params)
            if initial_params is None
            else np.asarray(initial_params, dtype=np.float64).copy()
        )

        t0 = time.perf_counter()
        best_cost = self._evaluate(circuit, theta, cost_fn)
        best_params = theta.copy()
        history = [best_cost]

        for k in range(1, self.max_iter + 1):
            ak = self.lr / (k**0.5)
            ck = self.perturbation / (k**0.15)
            delta = rng.choice([-1.0, 1.0], size=num_params)

            c_plus = self._evaluate(circuit, theta + ck * delta, cost_fn)
            c_minus = self._evaluate(circuit, theta - ck * delta, cost_fn)
            grad = (c_plus - c_minus) / (2.0 * ck * delta)
            theta = theta - ak * grad

            cur_cost = self._evaluate(circuit, theta, cost_fn)
            history.append(cur_cost)
            if cur_cost < best_cost:
                best_cost = cur_cost
                best_params = theta.copy()

        return VariationalResult(
            best_params=best_params,
            best_cost=best_cost,
            history=history,
            iterations=self.max_iter,
            execution_time_s=time.perf_counter() - t0,
        )
