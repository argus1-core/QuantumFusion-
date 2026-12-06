"""Tests for Quantum-Inspired Simulated Bifurcation (bSBM) Optimizer."""

import numpy as np

from QuantumFusion.optimizer import SimulatedBifurcationSolver


def test_sbm_solves_exact_small_max_cut() -> None:
    # Complete bipartite K_{2,2} (4-cycle) has exact Max-Cut = 4.0
    W = np.array(
        [
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=float,
    )
    solver = SimulatedBifurcationSolver(num_agents=32, steps=200, seed=7)
    cut, res = solver.solve_max_cut(W)
    assert cut == 4.0
    assert res.num_variables == 4


def test_sbm_solves_exact_qubo() -> None:
    # min -3 x0 - 2 x1 + 4 x0 x1 -> x=(1, 0) gives -3
    Q = np.array([[-3.0, 2.0], [2.0, -2.0]])
    solver = SimulatedBifurcationSolver(num_agents=16, steps=200, seed=1)
    res = solver.solve_qubo(Q)
    assert tuple(res.binary.tolist()) == (1, 0)
    assert abs(res.energy - (-3.0)) < 1e-9


def test_sbm_200_variables_fast_and_low_ram() -> None:
    rng = np.random.default_rng(123)
    n = 200
    upper = rng.integers(0, 2, size=(n, n)).astype(float)
    upper = np.triu(upper, k=1)
    W = upper + upper.T

    solver = SimulatedBifurcationSolver(num_agents=64, steps=300, seed=42)
    cut, res = solver.solve_max_cut(W)

    # Random Erdős-Rényi G(200, 0.5) has ~9950 edges; random cut ~4975, optimal > 5400
    total_edges = W.sum() / 2.0
    assert cut > total_edges * 0.54
    assert res.execution_time_s < 2.0
    assert res.peak_rss_delta_mb < 20.0
