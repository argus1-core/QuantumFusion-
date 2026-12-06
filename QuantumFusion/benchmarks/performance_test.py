"""Performance benchmarks comparing QFE intelligent routing against naive baselines."""

from dataclasses import dataclass
import time
from typing import Callable

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from QuantumFusion import QuantumFusionCore


@dataclass
class BenchmarkRow:
    name: str
    qubits: int
    qfe_method: str
    qfe_time_s: float
    qfe_rss_delta_mb: float
    baseline_time_s: float | None
    notes: str


def make_ghz_circuit(num_qubits: int) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits)
    qc.h(0)
    for q in range(num_qubits - 1):
        qc.cx(q, q + 1)
    qc.measure_all()
    return qc


def make_non_clifford_shallow(num_qubits: int) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits)
    for q in range(num_qubits):
        qc.ry(0.37 * (q + 1), q)
    for q in range(num_qubits - 1):
        qc.cx(q, q + 1)
    for q in range(num_qubits):
        qc.rz(0.19, q)
    qc.measure_all()
    return qc


def time_naive_statevector(circuit: QuantumCircuit, shots: int = 512) -> float | None:
    if circuit.num_qubits > 22:
        return None
    sim = AerSimulator(method="statevector")
    t0 = time.perf_counter()
    sim.run(circuit, shots=shots).result()
    return time.perf_counter() - t0


def run_benchmarks() -> list[BenchmarkRow]:
    engine = QuantumFusionCore()
    cases: list[tuple[str, Callable[[], QuantumCircuit]]] = [
        ("GHZ-16 (Clifford)", lambda: make_ghz_circuit(16)),
        ("GHZ-50 (Clifford)", lambda: make_ghz_circuit(50)),
        ("Shallow Variational-16", lambda: make_non_clifford_shallow(16)),
        ("Shallow Variational-32", lambda: make_non_clifford_shallow(32)),
    ]

    rows: list[BenchmarkRow] = []
    for name, builder in cases:
        qc = builder()
        res = engine.run(qc, shots=512)
        baseline = time_naive_statevector(qc, shots=512)
        notes = (
            "Naive SV skipped (>22q)"
            if baseline is None
            else f"Speedup: {baseline / max(res.execution_time_s, 1e-6):.2f}x"
        )
        rows.append(
            BenchmarkRow(
                name=name,
                qubits=qc.num_qubits,
                qfe_method=res.method,
                qfe_time_s=res.execution_time_s,
                qfe_rss_delta_mb=res.peak_rss_delta_mb,
                baseline_time_s=baseline,
                notes=notes,
            )
        )
    return rows


def main() -> None:
    engine = QuantumFusionCore()
    print("=== Quantum Fusion Engine (QFE) Benchmark ===")
    print(
        f"CPU threads: {engine.cpu_engine.profile.recommended_threads}/"
        f"{engine.cpu_engine.profile.logical_threads} | "
        f"GPU available: {engine.gpu_engine.profile.available}"
    )
    print(
        f"{'Workload':<26} {'Q':>3} {'QFE Method':<22} "
        f"{'QFE (s)':>9} {'Base (s)':>9} {'RSS+ (MB)':>10}  Notes"
    )
    print("-" * 96)
    for row in run_benchmarks():
        base_str = f"{row.baseline_time_s:9.4f}" if row.baseline_time_s else "      N/A"
        print(
            f"{row.name:<26} {row.qubits:>3} {row.qfe_method:<22} "
            f"{row.qfe_time_s:9.4f} {base_str} {row.qfe_rss_delta_mb:10.2f}  {row.notes}"
        )


if __name__ == "__main__":
    main()
