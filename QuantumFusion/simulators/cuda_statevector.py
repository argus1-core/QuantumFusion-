"""CUDA GPU Statevector simulator via CuPy (for NVIDIA RTX GPUs)."""

import time
from typing import Any

import numpy as np

from QuantumFusion.core.memory_manager import MemoryManager
from QuantumFusion.simulators.base import BaseSimulator, SimulationResult
from QuantumFusion.simulators.native_jit_statevector import _get_1q_matrix


class CUDAStatevectorSimulator(BaseSimulator):
    """Runs exact statevector simulation on NVIDIA CUDA GPUs via CuPy."""

    method_name = "cuda_statevector"

    def run(
        self,
        circuit: Any,
        shots: int = 1024,
        device: str = "GPU",
        cpu_options: dict[str, int] | None = None,
        seed: int = 42,
    ) -> SimulationResult:
        try:
            import cupy as cp
        except ImportError as exc:
            raise RuntimeError(
                "CuPy is not installed. Install with `pip install cupy-cuda12x` to enable NVIDIA CUDA GPU simulation."
            ) from exc

        n = circuit.num_qubits
        dim = 1 << n
        qubit_index = {q: idx for idx, q in enumerate(circuit.qubits)}

        rss_before = MemoryManager.current_process_rss_bytes()
        t0 = time.perf_counter()

        sv = cp.zeros(dim, dtype=cp.complex128)
        sv[0] = 1.0 + 0j

        for inst in circuit.data:
            name = inst.operation.name
            if name in ("measure", "barrier", "reset", "delay"):
                continue
            qargs = [qubit_index[q] for q in inst.qubits]
            params = [float(p) for p in inst.operation.params]

            if len(qargs) == 1:
                u00, u01, u10, u11 = _get_1q_matrix(name, params)
                t = qargs[0]
                step = 1 << (t + 1)
                half = 1 << t
                sv_view = sv.reshape(-1, step)
                a0 = sv_view[:, :half].copy()
                a1 = sv_view[:, half:].copy()
                sv_view[:, :half] = u00 * a0 + u01 * a1
                sv_view[:, half:] = u10 * a0 + u11 * a1
            elif name == "cx":
                c, t = qargs[0], qargs[1]
                idx = cp.arange(dim, dtype=cp.int64)
                mask = ((idx & (1 << c)) != 0) & ((idx & (1 << t)) == 0)
                src = idx[mask]
                dst = src | (1 << t)
                tmp = sv[src].copy()
                sv[src] = sv[dst]
                sv[dst] = tmp
            elif name == "cz":
                c, t = qargs[0], qargs[1]
                idx = cp.arange(dim, dtype=cp.int64)
                mask = ((idx & (1 << c)) != 0) & ((idx & (1 << t)) != 0)
                sv[mask] = -sv[mask]
            else:
                raise ValueError(f"Unsupported multi-qubit gate '{name}' in CUDAStatevectorSimulator.")

        probs = cp.asnumpy(cp.abs(sv) ** 2)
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
            device="GPU (CUDA CuPy)",
            num_qubits=n,
            shots=shots,
            execution_time_s=elapsed,
            peak_rss_delta_mb=rss_delta_mb,
        )
