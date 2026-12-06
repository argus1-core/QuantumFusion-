"""Base interfaces and data structures for QFE simulators."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SimulationResult:
    """Standardized output returned by all Quantum Fusion Engine simulators."""

    counts: dict[str, int]
    method: str
    device: str
    num_qubits: int
    shots: int
    execution_time_s: float
    peak_rss_delta_mb: float
    routing_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseSimulator(ABC):
    """Abstract base class for QFE simulation backends."""

    method_name: str = "base"

    @abstractmethod
    def run(
        self,
        circuit: Any,
        shots: int = 1024,
        device: str = "CPU",
        cpu_options: dict[str, int] | None = None,
    ) -> SimulationResult:
        """Execute the circuit and return a SimulationResult."""
