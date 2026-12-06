"""QPU Hardware Bridge, OpenQASM exporter, and Noisy-QPU Digital Twin."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Any

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from QuantumFusion.core.memory_manager import MemoryManager
from QuantumFusion.simulators.base import SimulationResult


@dataclass(frozen=True)
class HardwareNoiseProfile:
    """Realistic gate and readout error rates for a QPU digital twin."""

    name: str = "generic_nisq_qpu"
    single_qubit_error: float = 0.001
    two_qubit_error: float = 0.01
    readout_error: float = 0.02


def export_openqasm(circuit: QuantumCircuit, version: int = 2) -> str:
    """Export a Qiskit QuantumCircuit to OpenQASM 2.0 or 3.0."""
    if version == 2:
        from qiskit.qasm2 import dumps as qasm2_dumps

        return qasm2_dumps(circuit)
    if version == 3:
        from qiskit.qasm3 import dumps as qasm3_dumps

        return qasm3_dumps(circuit)
    raise ValueError("OpenQASM version must be 2 or 3.")


class QPUAdapter(ABC):
    """Abstract adapter for connecting QFE to a real or digital-twin QPU."""

    @abstractmethod
    def submit(self, circuit: QuantumCircuit, shots: int = 1024) -> SimulationResult:
        """Execute a circuit on the target QPU backend."""


class NoisyQPUDigitalTwin(QPUAdapter):
    """Simulates a realistic noisy Quantum Processor on the local machine."""

    def __init__(self, profile: HardwareNoiseProfile | None = None) -> None:
        self.profile = profile or HardwareNoiseProfile()
        self.noise_model = self._build_noise_model(self.profile)

    @staticmethod
    def _build_noise_model(profile: HardwareNoiseProfile) -> NoiseModel:
        noise = NoiseModel()
        err_1q = depolarizing_error(profile.single_qubit_error, 1)
        err_2q = depolarizing_error(profile.two_qubit_error, 2)
        noise.add_all_qubit_quantum_error(
            err_1q, ["id", "x", "y", "z", "h", "s", "sdg", "sx", "rx", "ry", "rz"]
        )
        noise.add_all_qubit_quantum_error(err_2q, ["cx", "cz", "ecr"])
        p_ro = profile.readout_error
        ro_err = ReadoutError([[1 - p_ro, p_ro], [p_ro, 1 - p_ro]])
        noise.add_all_qubit_readout_error(ro_err)
        return noise

    def submit(self, circuit: QuantumCircuit, shots: int = 1024) -> SimulationResult:
        run_circuit = circuit
        if run_circuit.num_clbits == 0:
            run_circuit = circuit.copy()
            run_circuit.measure_all()

        sim = AerSimulator(noise_model=self.noise_model)
        rss_before = MemoryManager.current_process_rss_bytes()
        t0 = time.perf_counter()

        compiled = transpile(run_circuit, sim, optimization_level=0)
        counts = dict(sim.run(compiled, shots=shots).result().get_counts(compiled))

        elapsed = time.perf_counter() - t0
        rss_delta_mb = max(
            0.0, (MemoryManager.current_process_rss_bytes() - rss_before) / (1024**2)
        )
        return SimulationResult(
            counts=counts,
            method="noisy_qpu_digital_twin",
            device="CPU",
            num_qubits=circuit.num_qubits,
            shots=shots,
            execution_time_s=elapsed,
            peak_rss_delta_mb=rss_delta_mb,
            routing_reason=f"Simulated noisy QPU profile '{self.profile.name}'.",
            metadata={"noise_profile": self.profile.name},
        )


class CloudQPUAdapter(QPUAdapter):
    """Extensible hook for connecting QFE to real cloud QPUs (IBM/Braket/IonQ)."""

    def __init__(
        self,
        provider: str,
        backend_name: str,
        api_token: str | None = None,
    ) -> None:
        import os

        self.provider = provider
        self.backend_name = backend_name
        self.api_token = api_token or os.environ.get("IBM_QUANTUM_TOKEN")

    def check_qpu_readiness(self, circuit: QuantumCircuit) -> dict[str, Any]:
        """Validate circuit qubit count, depth, and OpenQASM serialization."""
        qasm2 = export_openqasm(circuit, version=2)
        return {
            "provider": self.provider,
            "backend": self.backend_name,
            "num_qubits": circuit.num_qubits,
            "depth": circuit.depth(),
            "token_configured": bool(self.api_token),
            "qasm2_bytes": len(qasm2.encode("utf-8")),
            "ready_for_submission": bool(self.api_token),
        }

    def prepare_payload(self, circuit: QuantumCircuit, shots: int = 1024) -> dict[str, Any]:
        """Serialize circuit into OpenQASM 2.0 payload ready for cloud submission."""
        return {
            "provider": self.provider,
            "backend": self.backend_name,
            "shots": shots,
            "qasm2": export_openqasm(circuit, version=2),
        }

    def submit(self, circuit: QuantumCircuit, shots: int = 1024) -> SimulationResult:
        if not self.api_token:
            raise RuntimeError(
                f"CloudQPUAdapter('{self.provider}/{self.backend_name}') requires an api_token "
                "(or IBM_QUANTUM_TOKEN env var). Use prepare_payload() or NoisyQPUDigitalTwin for local testing."
            )
        raise NotImplementedError(
            f"Live network submission for provider '{self.provider}' requires provider SDK credentials."
        )
