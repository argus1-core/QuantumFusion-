"""Memory inspection and estimation for quantum circuit simulation."""

from dataclasses import dataclass
import os
import psutil


@dataclass(frozen=True)
class MemoryBudget:
    """Snapshot of host RAM and estimated circuit memory requirements."""

    total_ram_bytes: int
    available_ram_bytes: int
    safe_budget_bytes: int
    estimated_statevector_bytes: int
    estimated_mps_bytes: int
    estimated_stabilizer_bytes: int

    @property
    def available_ram_gb(self) -> float:
        return self.available_ram_bytes / (1024**3)

    @property
    def safe_budget_gb(self) -> float:
        return self.safe_budget_bytes / (1024**3)

    @property
    def statevector_fits(self) -> bool:
        return self.estimated_statevector_bytes <= self.safe_budget_bytes


class MemoryManager:
    """Monitors system RAM and estimates memory footprints per simulation method."""

    def __init__(self, safety_fraction: float = 0.75) -> None:
        if not 0.1 <= safety_fraction <= 0.95:
            raise ValueError("safety_fraction must be between 0.1 and 0.95")
        self.safety_fraction = safety_fraction

    @staticmethod
    def current_process_rss_bytes() -> int:
        """Return current process resident set size (RSS) in bytes."""
        return psutil.Process(os.getpid()).memory_info().rss

    @staticmethod
    def estimate_statevector_bytes(num_qubits: int, precision: str = "double") -> int:
        """Estimate complex statevector memory: 2^n * bytes_per_amplitude."""
        bytes_per_amp = 16 if precision == "double" else 8
        if num_qubits > 60:
            # Avoid huge integer shifts while still signalling infeasibility.
            return 1 << 64
        return (1 << num_qubits) * bytes_per_amp

    @staticmethod
    def estimate_mps_bytes(num_qubits: int, max_bond_dim: int = 64) -> int:
        """Estimate Matrix Product State memory: O(n * d * chi^2 * 16)."""
        return max(1, num_qubits) * 2 * (max_bond_dim**2) * 16

    @staticmethod
    def estimate_stabilizer_bytes(num_qubits: int) -> int:
        """Estimate Clifford stabilizer tableau memory: O(n^2) bits/bytes."""
        # Aaronson-Gottesman tableau is ~2n x (2n+1) bits; byte-packed ~4n^2 bytes.
        return max(1024, 4 * (num_qubits**2))

    def inspect_budget(
        self,
        num_qubits: int,
        precision: str = "double",
        max_bond_dim: int = 64,
    ) -> MemoryBudget:
        """Inspect current available RAM and compare against simulator estimates."""
        vm = psutil.virtual_memory()
        safe_budget = int(vm.available * self.safety_fraction)
        return MemoryBudget(
            total_ram_bytes=vm.total,
            available_ram_bytes=vm.available,
            safe_budget_bytes=safe_budget,
            estimated_statevector_bytes=self.estimate_statevector_bytes(
                num_qubits, precision=precision
            ),
            estimated_mps_bytes=self.estimate_mps_bytes(
                num_qubits, max_bond_dim=max_bond_dim
            ),
            estimated_stabilizer_bytes=self.estimate_stabilizer_bytes(num_qubits),
        )
