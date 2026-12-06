"""Clifford Stabilizer simulator backend."""

from typing import Any

from QuantumFusion.simulators.aer_runner import execute_aer_circuit
from QuantumFusion.simulators.base import BaseSimulator, SimulationResult


class StabilizerSimulator(BaseSimulator):
    """Runs polynomial-time stabilizer simulation for Clifford circuits."""

    method_name = "stabilizer"

    def run(
        self,
        circuit: Any,
        shots: int = 1024,
        device: str = "CPU",
        cpu_options: dict[str, int] | None = None,
    ) -> SimulationResult:
        # Stabilizer runs on CPU in Qiskit Aer.
        return execute_aer_circuit(
            circuit=circuit,
            method=self.method_name,
            shots=shots,
            device="CPU",
            cpu_options=cpu_options,
        )
