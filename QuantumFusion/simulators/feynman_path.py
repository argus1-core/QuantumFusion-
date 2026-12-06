"""Zero-statevector Feynman Path Integral simulator (KB-scale RAM)."""

import cmath
import math
import time
from typing import Any, Iterable

from QuantumFusion.core.memory_manager import MemoryManager
from QuantumFusion.simulators.base import BaseSimulator, SimulationResult

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _gate_matrix_1q(name: str, params: list[float]) -> tuple[complex, complex, complex, complex] | None:
    """Return 2x2 unitary (u00, u01, u10, u11) for branching 1-qubit gates."""
    if name == "h":
        return (_INV_SQRT2, _INV_SQRT2, _INV_SQRT2, -_INV_SQRT2)
    if name == "sx":
        return (0.5 + 0.5j, 0.5 - 0.5j, 0.5 - 0.5j, 0.5 + 0.5j)
    if name == "sxdg":
        return (0.5 - 0.5j, 0.5 + 0.5j, 0.5 + 0.5j, 0.5 - 0.5j)
    if name == "rx":
        theta = float(params[0])
        c = math.cos(theta / 2.0)
        s = -1j * math.sin(theta / 2.0)
        return (c, s, s, c)
    if name == "ry":
        theta = float(params[0])
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        return (c, -s, s, c)
    if name in ("u", "u3"):
        theta, phi, lam = float(params[0]), float(params[1]), float(params[2])
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        return (
            c,
            -cmath.exp(1j * lam) * s,
            cmath.exp(1j * phi) * s,
            cmath.exp(1j * (phi + lam)) * c,
        )
    return None


class FeynmanPathSimulator(BaseSimulator):
    """Computes exact amplitudes <x|U|0^n> via depth-first path summation.

    Memory complexity is O(num_gates) (kilobytes even for 50-100+ qubits),
    avoiding the exponential 2^n statevector allocation.
    """

    method_name = "feynman_path"

    def __init__(self, max_branching_gates: int = 24) -> None:
        self.max_branching_gates = max_branching_gates

    @staticmethod
    def _compile_ops(circuit: Any) -> tuple[int, list[tuple[Any, ...]], int]:
        """Extract compact integer-indexed gate tuples from a Qiskit circuit."""
        qubit_index = {q: idx for idx, q in enumerate(circuit.qubits)}
        ops: list[tuple[Any, ...]] = []
        branch_count = 0

        for inst in circuit.data:
            name = inst.operation.name
            if name in ("measure", "barrier", "reset", "delay"):
                continue
            qargs = [qubit_index[q] for q in inst.qubits]
            params = [float(p) for p in inst.operation.params]

            mat = _gate_matrix_1q(name, params) if len(qargs) == 1 else None
            if mat is not None:
                branch_count += 1
                ops.append(("branch1q", qargs[0], mat))
                continue

            if name == "id":
                continue
            if name == "x":
                ops.append(("x", qargs[0]))
            elif name == "y":
                ops.append(("y", qargs[0]))
            elif name == "z":
                ops.append(("phase1q", qargs[0], -1.0 + 0j))
            elif name == "s":
                ops.append(("phase1q", qargs[0], 1j))
            elif name == "sdg":
                ops.append(("phase1q", qargs[0], -1j))
            elif name == "t":
                ops.append(("phase1q", qargs[0], cmath.exp(1j * math.pi / 4.0)))
            elif name == "tdg":
                ops.append(("phase1q", qargs[0], cmath.exp(-1j * math.pi / 4.0)))
            elif name in ("p", "u1"):
                ops.append(("phase1q", qargs[0], cmath.exp(1j * params[0])))
            elif name == "rz":
                half = params[0] / 2.0
                ops.append(("rz", qargs[0], cmath.exp(-1j * half), cmath.exp(1j * half)))
            elif name == "cx":
                ops.append(("cx", qargs[0], qargs[1]))
            elif name == "cz":
                ops.append(("cz", qargs[0], qargs[1]))
            elif name == "cp":
                ops.append(("cp", qargs[0], qargs[1], cmath.exp(1j * params[0])))
            elif name == "swap":
                ops.append(("swap", qargs[0], qargs[1]))
            else:
                raise ValueError(
                    f"Unsupported gate '{name}' in FeynmanPathSimulator."
                )

        return circuit.num_qubits, ops, branch_count

    def compute_amplitude(self, circuit: Any, bitstring: str) -> complex:
        """Compute exact <bitstring|U|0^n> using O(num_gates) KB-scale memory.

        Bitstring follows Qiskit convention: leftmost char is qubit n-1,
        rightmost char is qubit 0.
        """
        n, ops, branch_count = self._compile_ops(circuit)
        if len(bitstring) != n:
            raise ValueError(f"Expected {n}-bit string, got length {len(bitstring)}.")
        if branch_count > self.max_branching_gates:
            raise ValueError(
                f"Circuit has {branch_count} branching gates (limit={self.max_branching_gates})."
            )

        target_int = int(bitstring, 2)
        total_ops = len(ops)
        total_amp = 0j

        def dfs(op_idx: int, state: int, amp: complex) -> None:
            nonlocal total_amp
            while op_idx < total_ops:
                op = ops[op_idx]
                kind = op[0]

                if kind == "branch1q":
                    q = op[1]
                    u00, u01, u10, u11 = op[2]
                    bit = (state >> q) & 1
                    c0 = u01 if bit else u00
                    c1 = u11 if bit else u10
                    if abs(c0) > 1e-15:
                        dfs(op_idx + 1, state & ~(1 << q), amp * c0)
                    if abs(c1) > 1e-15:
                        dfs(op_idx + 1, state | (1 << q), amp * c1)
                    return

                if kind == "x":
                    state ^= 1 << op[1]
                elif kind == "y":
                    q = op[1]
                    bit = (state >> q) & 1
                    amp *= -1j if bit else 1j
                    state ^= 1 << q
                elif kind == "phase1q":
                    if (state >> op[1]) & 1:
                        amp *= op[2]
                elif kind == "rz":
                    amp *= op[3] if ((state >> op[1]) & 1) else op[2]
                elif kind == "cx":
                    if (state >> op[1]) & 1:
                        state ^= 1 << op[2]
                elif kind == "cz":
                    if ((state >> op[1]) & 1) and ((state >> op[2]) & 1):
                        amp = -amp
                elif kind == "cp":
                    if ((state >> op[1]) & 1) and ((state >> op[2]) & 1):
                        amp *= op[3]
                elif kind == "swap":
                    q0, q1 = op[1], op[2]
                    b0 = (state >> q0) & 1
                    b1 = (state >> q1) & 1
                    if b0 != b1:
                        state ^= (1 << q0) | (1 << q1)

                op_idx += 1

            if state == target_int:
                total_amp += amp

        dfs(0, 0, 1.0 + 0j)
        return total_amp

    def compute_probabilities(
        self, circuit: Any, bitstrings: Iterable[str]
    ) -> dict[str, float]:
        """Compute exact probabilities |<x|U|0^n>|^2 for selected bitstrings."""
        return {bs: abs(self.compute_amplitude(circuit, bs)) ** 2 for bs in bitstrings}

    def run(
        self,
        circuit: Any,
        shots: int = 1024,
        device: str = "CPU",
        cpu_options: dict[str, int] | None = None,
        target_bitstrings: list[str] | None = None,
    ) -> SimulationResult:
        """Evaluate exact amplitudes/probabilities for target bitstrings in KB RAM."""
        n = circuit.num_qubits
        if target_bitstrings is None:
            # Default: evaluate |0...0> and |1...1> (or small basis if n <= 6)
            if n <= 6:
                target_bitstrings = [format(i, f"0{n}b") for i in range(1 << n)]
            else:
                target_bitstrings = ["0" * n, "1" * n]

        rss_before = MemoryManager.current_process_rss_bytes()
        t0 = time.perf_counter()

        probs = self.compute_probabilities(circuit, target_bitstrings)
        counts = {
            bs: int(round(prob * shots))
            for bs, prob in probs.items()
            if round(prob * shots) > 0
        }

        elapsed = time.perf_counter() - t0
        rss_after = MemoryManager.current_process_rss_bytes()
        rss_delta_mb = max(0.0, (rss_after - rss_before) / (1024**2))

        return SimulationResult(
            counts=counts,
            method=self.method_name,
            device="CPU",
            num_qubits=n,
            shots=shots,
            execution_time_s=elapsed,
            peak_rss_delta_mb=rss_delta_mb,
            metadata={"probabilities": probs},
        )
