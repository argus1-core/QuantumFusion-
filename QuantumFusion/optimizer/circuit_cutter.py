"""Automatic Circuit Partitioning & Knitting for large multi-block circuits."""

from collections import defaultdict
from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from qiskit import QuantumCircuit

from QuantumFusion.core.memory_manager import MemoryManager
from QuantumFusion.simulators.base import SimulationResult


@dataclass(frozen=True)
class PartitionedExecution:
    """Summary of subcircuits executed and combined."""

    num_subcircuits: int
    subcircuit_sizes: list[int]
    result: SimulationResult


class CircuitCutter:
    """Splits circuits into independent qubit components and reconstructs results."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine

    @staticmethod
    def find_qubit_components(circuit: QuantumCircuit) -> list[list[int]]:
        """Group qubits into connected components based on multi-qubit operations."""
        n = circuit.num_qubits
        parent = list(range(n))
        qubit_idx = {q: i for i, q in enumerate(circuit.qubits)}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for inst in circuit.data:
            if inst.operation.name in ("barrier", "measure"):
                continue
            qargs = [qubit_idx[q] for q in inst.qubits]
            for q in qargs[1:]:
                union(qargs[0], q)

        groups: dict[int, list[int]] = defaultdict(list)
        for q in range(n):
            groups[find(q)].append(q)
        return [sorted(qs) for qs in groups.values()]

    @staticmethod
    def extract_subcircuit(circuit: QuantumCircuit, qubits: list[int]) -> QuantumCircuit:
        """Build a standalone QuantumCircuit containing only operations on `qubits`."""
        qubit_idx = {q: i for i, q in enumerate(circuit.qubits)}
        local_map = {orig: new for new, orig in enumerate(qubits)}
        sub = QuantumCircuit(len(qubits))

        for inst in circuit.data:
            if inst.operation.name in ("measure", "barrier"):
                continue
            qargs = [qubit_idx[q] for q in inst.qubits]
            if all(q in local_map for q in qargs):
                sub.append(inst.operation, [local_map[q] for q in qargs])
        sub.measure_all()
        return sub

    def cut_and_run(
        self,
        circuit: QuantumCircuit,
        shots: int = 1024,
        seed: int = 42,
    ) -> PartitionedExecution:
        """Partition circuit into connected components, run each, and recombine counts."""
        components = self.find_qubit_components(circuit)
        if len(components) == 1:
            res = self.engine.run(circuit, shots=shots)
            return PartitionedExecution(
                num_subcircuits=1,
                subcircuit_sizes=[circuit.num_qubits],
                result=res,
            )

        rss_before = MemoryManager.current_process_rss_bytes()
        t0 = time.perf_counter()

        rng = np.random.default_rng(seed)
        sub_samples: list[tuple[list[int], list[str]]] = []

        for comp in components:
            sub_qc = self.extract_subcircuit(circuit, comp)
            sub_res = self.engine.run(sub_qc, shots=shots)
            keys = list(sub_res.counts.keys())
            probs = np.array([sub_res.counts[k] for k in keys], dtype=np.float64)
            probs /= probs.sum()
            drawn = rng.choice(keys, size=shots, p=probs).tolist()
            sub_samples.append((comp, drawn))

        n = circuit.num_qubits
        combined_counts: dict[str, int] = defaultdict(int)
        for shot_idx in range(shots):
            bits = ["0"] * n
            for comp, drawn in sub_samples:
                sub_bs = drawn[shot_idx]
                sub_len = len(comp)
                # Qiskit bitstring is little-endian: rightmost char is local qubit 0
                for local_q, orig_q in enumerate(comp):
                    bits[n - 1 - orig_q] = sub_bs[sub_len - 1 - local_q]
            combined_counts["".join(bits)] += 1

        elapsed = time.perf_counter() - t0
        rss_delta_mb = max(
            0.0, (MemoryManager.current_process_rss_bytes() - rss_before) / (1024**2)
        )

        result = SimulationResult(
            counts=dict(combined_counts),
            method="circuit_cutting",
            device="CPU",
            num_qubits=n,
            shots=shots,
            execution_time_s=elapsed,
            peak_rss_delta_mb=rss_delta_mb,
            routing_reason=(
                f"Partitioned {n}-qubit circuit into {len(components)} independent "
                f"subcircuits { [len(c) for c in components] }."
            ),
            metadata={"subcircuit_sizes": [len(c) for c in components]},
        )
        return PartitionedExecution(
            num_subcircuits=len(components),
            subcircuit_sizes=[len(c) for c in components],
            result=result,
        )
