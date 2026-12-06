"""Unified CLI entry point for Quantum Fusion Engine (`python -m QuantumFusion`)."""

import argparse
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from QuantumFusion import QuantumFusionCore
from QuantumFusion.benchmarks.performance_test import main as run_perf_bench
from QuantumFusion.benchmarks.quantum_crypto_exam import main as run_crypto_exam
from QuantumFusion.hardware import HardwareNoiseProfile, NoisyQPUDigitalTwin
from QuantumFusion.optimizer import (
    CircuitCutter,
    SimulatedBifurcationSolver,
    VariationalQuantumSolver,
)


def cmd_info() -> None:
    engine = QuantumFusionCore()
    budget = engine.memory_manager.inspect_budget(28)
    print("=== Quantum Fusion Engine (QFE) System Info ===")
    print(f"CPU threads : {engine.cpu_engine.profile.recommended_threads}/{engine.cpu_engine.profile.logical_threads}")
    print(f"GPU profile : {engine.gpu_engine.profile}")
    print(f"RAM avail   : {budget.available_ram_gb:.2f} GiB (safe budget: {budget.safe_budget_gb:.2f} GiB)")


def cmd_demo() -> None:
    engine = QuantumFusionCore()
    cmd_info()
    print("\n--- 1. Stabilizer (50-qubit GHZ) ---")
    qc50 = QuantumCircuit(50)
    qc50.h(0)
    for q in range(49):
        qc50.cx(q, q + 1)
    qc50.measure_all()
    r1 = engine.run(qc50, shots=512)
    print(f"method={r1.method}, time={r1.execution_time_s:.4f}s, RSS+={r1.peak_rss_delta_mb:.2f} MB")

    print("\n--- 2. Feynman Path (50-qubit Non-Clifford, KB RAM) ---")
    qc_fp = QuantumCircuit(50)
    for q in range(10):
        qc_fp.h(q)
    for q in range(49):
        qc_fp.cx(q, q + 1)
    qc_fp.t(0)
    r2 = engine.run(qc_fp, shots=512, method="feynman_path")
    print(f"method={r2.method}, time={r2.execution_time_s:.4f}s, RSS+={r2.peak_rss_delta_mb:.2f} MB")

    print("\n--- 3. Circuit Cutter (36-qubit 3-block circuit) ---")
    qc36 = QuantumCircuit(36)
    for s in (0, 12, 24):
        qc36.h(s)
        for q in range(s, s + 11):
            qc36.cx(q, q + 1)
    part = CircuitCutter(engine).cut_and_run(qc36, shots=256)
    print(f"subcircuits={part.subcircuit_sizes}, time={part.result.execution_time_s:.4f}s")

    print("\n--- 4. Quantum-Inspired bSBM (200-node Max-Cut) ---")
    rng = np.random.default_rng(7)
    u = np.triu(rng.integers(0, 2, size=(200, 200)).astype(float), k=1)
    cut, r4 = SimulatedBifurcationSolver(num_agents=64, steps=250, seed=42).solve_max_cut(u + u.T)
    print(f"cut={int(cut)}, time={r4.execution_time_s:.4f}s, RSS+={r4.peak_rss_delta_mb:.2f} MB")

    print("\n--- 5. Hybrid VQE/QAOA Variational Solver ---")
    theta = ParameterVector("theta", 2)
    vqc = QuantumCircuit(2)
    vqc.ry(theta[0], 0)
    vqc.ry(theta[1], 1)
    vqc.cx(0, 1)
    vqc.measure_all()

    def cost_fn(counts: dict[str, int]) -> float:
        tot = sum(counts.values())
        return sum(
            ((1.0 if bs[0] == "0" else -1.0) + (1.0 if bs[1] == "0" else -1.0)) * (c / tot)
            for bs, c in counts.items()
        )

    vres = VariationalQuantumSolver(engine, shots=256, max_iter=25, lr=0.4).minimize(vqc, cost_fn)
    print(f"best_cost={vres.best_cost:.3f}, time={vres.execution_time_s:.4f}s")

    print("\n--- 6. Noisy-QPU Digital Twin ---")
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    bell.measure_all()
    twin_res = NoisyQPUDigitalTwin(HardwareNoiseProfile()).submit(bell, shots=1024)
    print(f"counts={twin_res.counts}, time={twin_res.execution_time_s:.4f}s")


def main() -> None:
    parser = argparse.ArgumentParser(prog="QuantumFusion", description="Quantum Fusion Engine (QFE) CLI")
    parser.add_argument("command", choices=["info", "demo", "bench", "exam"], default="demo", nargs="?")
    args = parser.parse_args()

    if args.command == "info":
        cmd_info()
    elif args.command == "demo":
        cmd_demo()
    elif args.command == "bench":
        run_perf_bench()
    elif args.command == "exam":
        run_crypto_exam()


if __name__ == "__main__":
    main()
