"""Exact Statevector simulator backend."""

from typing import Any

from QuantumFusion.simulators.aer_runner import execute_aer_circuit
from QuantumFusion.simulators.base import BaseSimulator, SimulationResult


class StatevectorSimulator(BaseSimulator):
    """Runs exact full-amplitude statevector simulation via Qiskit Aer."""

    method_name = "statevector"

    def run(
        self,
        circuit: Any,
        shots: int = 1024,
        device: str = "CPU",
        cpu_options: dict[str, int] | None = None,
    ) -> SimulationResult:
        return execute_aer_circuit(
            circuit=circuit,
            method=self.method_name,
            shots=shots,
            device=device,
            cpu_options=cpu_options,
        )
