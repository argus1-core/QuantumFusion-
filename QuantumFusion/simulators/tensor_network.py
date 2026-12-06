"""Tensor Network (Matrix Product State) simulator backend."""

from typing import Any

from QuantumFusion.simulators.aer_runner import execute_aer_circuit
from QuantumFusion.simulators.base import BaseSimulator, SimulationResult


class TensorNetworkSimulator(BaseSimulator):
    """Runs Matrix Product State (MPS) tensor-network simulation via Qiskit Aer."""

    method_name = "matrix_product_state"

    def __init__(self, max_bond_dimension: int = 64) -> None:
        self.max_bond_dimension = max_bond_dimension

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
            device="CPU",
            cpu_options=cpu_options,
            extra_options={
                "matrix_product_state_max_bond_dimension": self.max_bond_dimension
            },
        )
