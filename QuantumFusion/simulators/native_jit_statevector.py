"""Native LLVM JIT 24-core Statevector simulator (compiled to x86_64 machine code)."""

import cmath
import math
import time
from typing import Any

import numpy as np
from numba import njit, prange

from QuantumFusion.core.memory_manager import MemoryManager
from QuantumFusion.simulators.base import BaseSimulator, SimulationResult
from QuantumFusion.simulators.feynman_path import _gate_matrix_1q


@njit(parallel=True)
def _apply_1q_gate(
    sv: np.ndarray,
    target: int,
    u00: complex,
    u01: complex,
    u10: complex,
    u11: complex,
) -> None:
    """Apply a 1-qubit unitary in-place across all 2^(n-1) pairs in parallel."""
    dim = sv.shape[0]
    step = 1 << (target + 1)
    half = 1 << target
    num_blocks = dim // step

    for b in prange(num_blocks):
        base = b * step
        for offset in range(half):
            i0 = base + offset
            i1 = i0 + half
            a0 = sv[i0]
            a1 = sv[i1]
            sv[i0] = u00 * a0 + u01 * a1
            sv[i1] = u10 * a0 + u11 * a1


@njit(parallel=True)
def _apply_cx_gate(sv: np.ndarray, control: int, target: int) -> None:
    """Apply CNOT in-place across all basis states in parallel."""
    dim = sv.shape[0]
    c_mask = 1 << control
    t_mask = 1 << target

    for i in prange(dim):
        if (i & c_mask) and not (i & t_mask):
            j = i | t_mask
            tmp = sv[i]
            sv[i] = sv[j]
            sv[j] = tmp


@njit(parallel=True)
def _apply_cz_gate(sv: np.ndarray, control: int, target: int) -> None:
    """Apply CZ in-place across all basis states in parallel."""
    dim = sv.shape[0]
    mask = (1 << control) | (1 << target)
    for i in prange(dim):
        if (i & mask) == mask:
            sv[i] = -sv[i]


def _get_1q_matrix(name: str, params: list[float]) -> tuple[complex, complex, complex, complex]:
    mat = _gate_matrix_1q(name, params)
    if mat is not None:
        return mat
    if name == "id":
        return (1.0 + 0j, 0j, 0j, 1.0 + 0j)
    if name == "x":
        return (0j, 1.0 + 0j, 1.0 + 0j, 0j)
    if name == "y":
        return (0j, -1j, 1j, 0j)
    if name == "z":
        return (1.0 + 0j, 0j, 0j, -1.0 + 0j)
    if name == "s":
        return (1.0 + 0j, 0j, 0j, 1j)
    if name == "sdg":
        return (1.0 + 0j, 0j, 0j, -1j)
    if name == "t":
        return (1.0 + 0j, 0j, 0j, cmath.exp(1j * math.pi / 4.0))
    if name == "tdg":
        return (1.0 + 0j, 0j, 0j, cmath.exp(-1j * math.pi / 4.0))
    if name in ("p", "u1"):
        return (1.0 + 0j, 0j, 0j, cmath.exp(1j * float(params[0])))
    if name == "rz":
        half = float(params[0]) / 2.0
        return (cmath.exp(-1j * half), 0j, 0j, cmath.exp(1j * half))
    raise ValueError(f"Unsupported 1q gate '{name}' in NativeJITStatevectorSimulator.")


class NativeJITStatevectorSimulator(BaseSimulator):
    """24-core LLVM JIT compiled statevector simulator (zero Qiskit Aer overhead)."""

    method_name = "native_jit_statevector"

    def run(
        self,
        circuit: Any,
        shots: int = 1024,
        device: str = "CPU",
        cpu_options: dict[str, int] | None = None,
        seed: int = 42,
    ) -> SimulationResult:
        n = circuit.num_qubits
        dim = 1 << n
        qubit_index = {q: idx for idx, q in enumerate(circuit.qubits)}

        rss_before = MemoryManager.current_process_rss_bytes()
        t0 = time.perf_counter()

        sv = np.zeros(dim, dtype=np.complex128)
        sv[0] = 1.0 + 0j

        for inst in circuit.data:
            name = inst.operation.name
            if name in ("measure", "barrier", "reset", "delay"):
                continue
            qargs = [qubit_index[q] for q in inst.qubits]
            params = [float(p) for p in inst.operation.params]

            if len(qargs) == 1:
                u00, u01, u10, u11 = _get_1q_matrix(name, params)
                _apply_1q_gate(sv, qargs[0], u00, u01, u10, u11)
            elif name == "cx":
                _apply_cx_gate(sv, qargs[0], qargs[1])
            elif name == "cz":
                _apply_cz_gate(sv, qargs[0], qargs[1])
            else:
                raise ValueError(
                    f"Unsupported multi-qubit gate '{name}' in NativeJITStatevectorSimulator."
                )

        probs = (sv.real * sv.real + sv.imag * sv.imag)
        probs /= probs.sum()

        rng = np.random.default_rng(seed)
        samples = rng.choice(dim, size=shots, p=probs)
        counts: dict[str, int] = {}
        unique, freqs = np.unique(samples, return_counts=True)
        for idx_val, freq in zip(unique.tolist(), freqs.tolist()):
            counts[format(idx_val, f"0{n}b")] = int(freq)

        elapsed = time.perf_counter() - t0
        rss_delta_mb = max(
            0.0, (MemoryManager.current_process_rss_bytes() - rss_before) / (1024**2)
        )
        return SimulationResult(
            counts=counts,
            method=self.method_name,
            device="CPU (LLVM JIT)",
            num_qubits=n,
            shots=shots,
            execution_time_s=elapsed,
            peak_rss_delta_mb=rss_delta_mb,
        )
