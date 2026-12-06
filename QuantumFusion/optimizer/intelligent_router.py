"""Intelligent circuit analyzer and simulation-method router."""

from dataclasses import dataclass
from typing import Any

from QuantumFusion.core.gpu_engine import GPUEngine
from QuantumFusion.core.memory_manager import MemoryBudget, MemoryManager

CLIFFORD_GATES = frozenset(
    {
        "id",
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdg",
        "sx",
        "sxdg",
        "cx",
        "cy",
        "cz",
        "swap",
        "ecr",
    }
)
NON_UNITARY_OPS = frozenset({"measure", "barrier", "reset", "delay"})
TWO_QUBIT_GATES = frozenset(
    {"cx", "cy", "cz", "swap", "ecr", "cp", "crx", "cry", "crz", "rxx", "ryy", "rzz"}
)


@dataclass(frozen=True)
class CircuitProfile:
    """Structural summary of a quantum circuit."""

    num_qubits: int
    depth: int
    total_ops: int
    two_qubit_ops: int
    is_clifford: bool


@dataclass(frozen=True)
class RoutingDecision:
    """Selected simulation strategy, hardware target, and rationale."""

    method: str
    device: str
    reason: str
    profile: CircuitProfile
    memory_budget: MemoryBudget


class IntelligentRouter:
    """Selects the optimal simulation method and hardware target for a circuit."""

    def __init__(
        self,
        memory_manager: MemoryManager | None = None,
        gpu_engine: GPUEngine | None = None,
        statevector_qubit_soft_limit: int | None = None,
    ) -> None:
        self.memory_manager = memory_manager or MemoryManager()
        self.gpu_engine = gpu_engine or GPUEngine()
        self.statevector_qubit_soft_limit = statevector_qubit_soft_limit

    @staticmethod
    def profile_circuit(circuit: Any) -> CircuitProfile:
        """Extract gate-set, depth, and entanglement metrics from a Qiskit circuit."""
        ops = circuit.count_ops()
        unitary_ops = {k: v for k, v in ops.items() if k not in NON_UNITARY_OPS}
        is_clifford = all(gate in CLIFFORD_GATES for gate in unitary_ops)
        two_qubit_ops = sum(
            count for gate, count in unitary_ops.items() if gate in TWO_QUBIT_GATES
        )
        return CircuitProfile(
            num_qubits=circuit.num_qubits,
            depth=circuit.depth(),
            total_ops=sum(unitary_ops.values()),
            two_qubit_ops=two_qubit_ops,
            is_clifford=is_clifford,
        )

    def route(
        self,
        circuit: Any,
        method: str = "auto",
        prefer_gpu: bool = True,
    ) -> RoutingDecision:
        """Decide which simulator backend and device to use."""
        profile = self.profile_circuit(circuit)
        budget = self.memory_manager.inspect_budget(profile.num_qubits)

        if method != "auto":
            if method == "statevector" and not budget.statevector_fits:
                raise MemoryError(
                    f"Statevector for {profile.num_qubits} qubits requires "
                    f"{budget.estimated_statevector_bytes / (1024**3):.2f} GiB, "
                    f"exceeding safe RAM budget ({budget.safe_budget_gb:.2f} GiB)."
                )
            device = (
                self.gpu_engine.select_device(prefer_gpu)
                if method == "statevector"
                else "CPU"
            )
            return RoutingDecision(
                method=method,
                device=device,
                reason=f"Explicitly requested method='{method}'.",
                profile=profile,
                memory_budget=budget,
            )

        # 1. Clifford circuits -> exact polynomial-time Stabilizer.
        if profile.is_clifford:
            return RoutingDecision(
                method="stabilizer",
                device="CPU",
                reason=(
                    "Circuit contains only Clifford gates; using polynomial-time "
                    "Stabilizer simulation."
                ),
                profile=profile,
                memory_budget=budget,
            )

        # 2. If exact statevector exceeds live safe RAM (or optional soft limit) -> Tensor Network (MPS).
        exceeds_soft_limit = (
            self.statevector_qubit_soft_limit is not None
            and profile.num_qubits > self.statevector_qubit_soft_limit
        )
        if not budget.statevector_fits or exceeds_soft_limit:
            if budget.estimated_mps_bytes <= budget.safe_budget_bytes:
                return RoutingDecision(
                    method="matrix_product_state",
                    device="CPU",
                    reason=(
                        f"Non-Clifford {profile.num_qubits}-qubit circuit exceeds "
                        f"statevector threshold/budget; routing to Tensor Network (MPS)."
                    ),
                    profile=profile,
                    memory_budget=budget,
                )
            raise MemoryError(
                f"Neither statevector nor MPS fits in safe RAM budget "
                f"({budget.safe_budget_gb:.2f} GiB) for {profile.num_qubits} qubits."
            )

        # 3. Small/medium non-Clifford circuits -> exact Statevector.
        device = self.gpu_engine.select_device(prefer_gpu)
        return RoutingDecision(
            method="statevector",
            device=device,
            reason=(
                f"Non-Clifford {profile.num_qubits}-qubit circuit fits comfortably "
                f"in safe RAM ({budget.safe_budget_gb:.2f} GiB); using exact Statevector."
            ),
            profile=profile,
            memory_budget=budget,
        )
