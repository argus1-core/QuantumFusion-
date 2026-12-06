"""Shared Qiskit Aer execution helper to avoid duplicate runner logic."""

import time
from typing import Any

from qiskit import transpile
from qiskit_aer import AerSimulator

from QuantumFusion.core.memory_manager import MemoryManager
from QuantumFusion.simulators.base import SimulationResult


def execute_aer_circuit(
    circuit: Any,
    method: str,
    shots: int = 1024,
    device: str = "CPU",
    cpu_options: dict[str, int] | None = None,
    extra_options: dict[str, Any] | None = None,
) -> SimulationResult:
    """Transpile and run a Qiskit circuit on AerSimulator with timing & RSS tracking."""
    options: dict[str, Any] = {}
    if cpu_options and device == "CPU":
        options.update(cpu_options)
    if extra_options:
        options.update(extra_options)

    simulator = AerSimulator(method=method, device=device, **options)

    # Ensure circuit has measurements so counts are always produced.
    run_circuit = circuit
    if getattr(circuit, "num_clbits", 0) == 0:
        run_circuit = circuit.copy()
        run_circuit.measure_all()

    rss_before = MemoryManager.current_process_rss_bytes()
    t0 = time.perf_counter()

    compiled = transpile(run_circuit, simulator, optimization_level=0)
    job = simulator.run(compiled, shots=shots)
    result = job.result()
    counts = dict(result.get_counts(compiled))

    elapsed = time.perf_counter() - t0
    rss_after = MemoryManager.current_process_rss_bytes()
    rss_delta_mb = max(0.0, (rss_after - rss_before) / (1024**2))

    return SimulationResult(
        counts=counts,
        method=method,
        device=device,
        num_qubits=circuit.num_qubits,
        shots=shots,
        execution_time_s=elapsed,
        peak_rss_delta_mb=rss_delta_mb,
        metadata={"backend_name": simulator.name},
    )
