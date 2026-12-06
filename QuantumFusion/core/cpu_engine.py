"""CPU hardware detection and parallel execution configuration."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class CPUProfile:
    """Detected CPU capabilities and recommended Aer threading settings."""

    logical_threads: int
    recommended_threads: int


class CPUEngine:
    """Manages multi-threaded CPU execution parameters for simulation backends."""

    def __init__(self, max_threads: int | None = None) -> None:
        detected = os.cpu_count() or 1
        if max_threads is not None:
            if max_threads < 1:
                raise ValueError("max_threads must be >= 1")
            recommended = min(detected, max_threads)
        else:
            # Reserve 1 thread for OS/UI responsiveness on multi-core laptops.
            recommended = max(1, detected - 1) if detected > 2 else detected
        self.profile = CPUProfile(
            logical_threads=detected,
            recommended_threads=recommended,
        )

    def aer_options(self) -> dict[str, int]:
        """Return Qiskit Aer CPU threading options."""
        return {
            "max_parallel_threads": self.profile.recommended_threads,
            "max_parallel_experiments": 1,
            "max_parallel_shots": 0,
        }
