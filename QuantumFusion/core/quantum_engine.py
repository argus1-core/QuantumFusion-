"""Unified Quantum Programming Interface for Quantum Fusion Engine (QFE)."""

from typing import Any

from QuantumFusion.core.cpu_engine import CPUEngine
from QuantumFusion.core.gpu_engine import GPUEngine
from QuantumFusion.core.memory_manager import MemoryManager
from QuantumFusion.optimizer.intelligent_router import (
    IntelligentRouter,
    RoutingDecision,
)
from QuantumFusion.simulators.base import BaseSimulator, SimulationResult
from QuantumFusion.simulators.cuda_statevector import CUDAStatevectorSimulator
from QuantumFusion.simulators.feynman_path import FeynmanPathSimulator
from QuantumFusion.simulators.native_jit_statevector import NativeJITStatevectorSimulator
from QuantumFusion.simulators.stabilizer import StabilizerSimulator
from QuantumFusion.simulators.statevector import StatevectorSimulator
from QuantumFusion.simulators.tensor_network import TensorNetworkSimulator


class QuantumFusionCore:
    """Unified entry point coordinating CPU/GPU, memory checks, and simulation routing."""

    def __init__(
        self,
        max_threads: int | None = None,
        safety_fraction: float = 0.75,
        max_bond_dimension: int = 64,
    ) -> None:
        self.cpu_engine = CPUEngine(max_threads=max_threads)
        self.gpu_engine = GPUEngine()
        self.memory_manager = MemoryManager(safety_fraction=safety_fraction)
        self.router = IntelligentRouter(
            memory_manager=self.memory_manager,
            gpu_engine=self.gpu_engine,
        )
        self._backends: dict[str, BaseSimulator] = {
            "statevector": StatevectorSimulator(),
            "stabilizer": StabilizerSimulator(),
            "matrix_product_state": TensorNetworkSimulator(
                max_bond_dimension=max_bond_dimension
            ),
            "feynman_path": FeynmanPathSimulator(),
            "native_jit_statevector": NativeJITStatevectorSimulator(),
            "cuda_statevector": CUDAStatevectorSimulator(),
        }

    @staticmethod
    def _normalize_circuit(circuit: Any) -> Any:
        """Accept Qiskit QuantumCircuit or Cirq Circuit and normalize to Qiskit."""
        from qiskit import QuantumCircuit

        if isinstance(circuit, QuantumCircuit):
            return circuit

        try:
            import cirq

            if isinstance(circuit, cirq.Circuit):
                qasm_str = cirq.qasm(circuit)
                return QuantumCircuit.from_qasm_str(qasm_str)
        except ImportError:
            pass

        raise TypeError(
            f"Unsupported circuit type: {type(circuit).__name__}. "
            "Expected qiskit.QuantumCircuit or cirq.Circuit."
        )

    def compute_amplitude(self, circuit: Any, bitstring: str) -> complex:
        """Compute exact <bitstring|U|0^n> in KB-scale RAM via FeynmanPathSimulator."""
        qiskit_circuit = self._normalize_circuit(circuit)
        feynman = self._backends["feynman_path"]
        assert isinstance(feynman, FeynmanPathSimulator)
        return feynman.compute_amplitude(qiskit_circuit, bitstring)

    def analyze(
        self,
        circuit: Any,
        method: str = "auto",
        prefer_gpu: bool = True,
    ) -> RoutingDecision:
        """Analyze a circuit and return the routing decision without executing."""
        qiskit_circuit = self._normalize_circuit(circuit)
        return self.router.route(
            qiskit_circuit, method=method, prefer_gpu=prefer_gpu
        )

    def run(
        self,
        circuit: Any,
        shots: int = 1024,
        method: str = "auto",
        prefer_gpu: bool = True,
    ) -> SimulationResult:
        """Route and execute a quantum circuit on the optimal QFE backend."""
        qiskit_circuit = self._normalize_circuit(circuit)
        decision = self.router.route(
            qiskit_circuit, method=method, prefer_gpu=prefer_gpu
        )

        backend = self._backends.get(decision.method)
        if backend is None:
            raise ValueError(f"Unknown simulation method: {decision.method}")

        result = backend.run(
            circuit=qiskit_circuit,
            shots=shots,
            device=decision.device,
            cpu_options=self.cpu_engine.aer_options(),
        )
        result.routing_reason = decision.reason
        result.metadata["cpu_threads"] = self.cpu_engine.profile.recommended_threads
        result.metadata["available_ram_gb"] = round(
            decision.memory_budget.available_ram_gb, 2
        )
        return result
