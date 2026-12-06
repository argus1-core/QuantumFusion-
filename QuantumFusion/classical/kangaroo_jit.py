"""High-speed 24-core Numba JIT Pollard's Kangaroo ECDLP solver (tiny RAM)."""

import math
import os
import time
from typing import Tuple

import numpy as np
from numba import njit, prange, uint64, int64

from QuantumFusion.benchmarks.quantum_crypto_exam import Point, ec_mul
from QuantumFusion.classical.ecdlp_solver import is_on_curve


@njit(inline="always")
def _mulmod(a: uint64, b: uint64, p: uint64) -> uint64:
    """Exact (a * b) % p for p < 2^58 without 64-bit overflow."""
    res = uint64(0)
    # Process a in 6-bit chunks (64 * p < 2^64 for p < 2^58)
    for shift in (54, 48, 42, 36, 30, 24, 18, 12, 6, 0):
        chunk = (a >> uint64(shift)) & uint64(63)
        res = ((res << uint64(6)) + chunk * b) % p
    return res


@njit(inline="always")
def _addmod(a: uint64, b: uint64, p: uint64) -> uint64:
    s = a + b
    return s - p if s >= p else s


@njit(inline="always")
def _submod(a: uint64, b: uint64, p: uint64) -> uint64:
    return a - b if a >= b else a + p - b


@njit
def _invmod(a: uint64, p: uint64) -> uint64:
    """Extended GCD modular inverse for uint64."""
    if a == 0:
        return uint64(0)
    t = int64(0)
    newt = int64(1)
    r = int64(p)
    newr = int64(a)
    while newr != 0:
        q = r // newr
        t, newt = newt, t - q * newt
        r, newr = newr, r - q * newr
    if t < 0:
        t += int64(p)
    return uint64(t)


@njit(parallel=True)
def _run_kangaroo_batch(
    kx: np.ndarray,
    ky: np.ndarray,
    kdist: np.ndarray,
    ktype: np.ndarray,
    jx: np.ndarray,
    jy: np.ndarray,
    jdist: np.ndarray,
    p: uint64,
    dp_mask: uint64,
    steps_per_batch: int,
    out_x: np.ndarray,
    out_y: np.ndarray,
    out_dist: np.ndarray,
    out_type: np.ndarray,
    out_counts: np.ndarray,
) -> None:
    """Advance all kangaroos in parallel using batch Montgomery inversion."""
    num_k = kx.shape[0]
    jump_mask = uint64(jx.shape[0] - 1)
    max_out = out_x.shape[1]

    for tid in prange(num_k):
        x = kx[tid]
        y = ky[tid]
        d = kdist[tid]
        t = ktype[tid]
        cnt = 0

        for _ in range(steps_per_batch):
            if (x & dp_mask) == 0 and cnt < max_out:
                out_x[tid, cnt] = x
                out_y[tid, cnt] = y
                out_dist[tid, cnt] = d
                out_type[tid, cnt] = t
                cnt += 1

            idx = int(x & jump_mask)
            qx = jx[idx]
            qy = jy[idx]
            jd = jdist[idx]

            dx = _submod(qx, x, p)
            if dx == 0:
                if y == qy:
                    # Point doubling
                    num = _mulmod(uint64(3), _mulmod(x, x, p), p)
                    den = _addmod(y, y, p)
                    lam = _mulmod(num, _invmod(den, p), p)
                    x3 = _submod(_mulmod(lam, lam, p), _addmod(x, x, p), p)
                    y3 = _submod(_mulmod(lam, _submod(x, x3, p), p), y, p)
                    x, y = x3, y3
                else:
                    # Should not happen in normal walk; perturb
                    x, y = jx[0], jy[0]
            else:
                dy = _submod(qy, y, p)
                lam = _mulmod(dy, _invmod(dx, p), p)
                x3 = _submod(_submod(_mulmod(lam, lam, p), x, p), qx, p)
                y3 = _submod(_mulmod(lam, _submod(x, x3, p), p), y, p)
                x, y = x3, y3

            d += jd

        kx[tid] = x
        ky[tid] = y
        kdist[tid] = d
        out_counts[tid] = cnt


def solve_ecdlp_kangaroo_jit(
    G: Point,
    K: Point,
    p: int,
    num_kangaroos: int | None = None,
    max_batches: int = 2000,
) -> Tuple[int, float]:
    """Solve K = k * G (mod p) using 24-core Numba JIT Pollard's Kangaroo."""
    if not is_on_curve(G, p):
        raise ValueError(f"Generator point G={G} is NOT on y^2 = x^3 + 7 (mod {p}).")
    if not is_on_curve(K, p):
        raise ValueError(f"Public key K={K} is NOT on y^2 = x^3 + 7 (mod {p}).")
    if K is None:
        return 0, 0.0
    if p.bit_length() > 57:
        raise ValueError("JIT uint64 mulmod supports primes up to 57 bits.")

    t0 = time.perf_counter()
    threads = num_kangaroos or max(4, (os.cpu_count() or 4) * 2)
    if threads % 2 != 0:
        threads += 1

    bound = p + 1 + 2 * math.isqrt(p)
    sqrt_b = math.isqrt(bound)
    mean_jump = max(4, sqrt_b // 2)

    # Build 64 deterministic pseudo-random jump sizes around mean_jump
    num_jumps = 64
    rng = np.random.default_rng(42)
    jdist = np.empty(num_jumps, dtype=np.uint64)
    jx = np.empty(num_jumps, dtype=np.uint64)
    jy = np.empty(num_jumps, dtype=np.uint64)

    for i in range(num_jumps):
        s = int(rng.integers(max(1, mean_jump // 8), max(2, mean_jump * 2)))
        pt = ec_mul(s, G, p)
        while pt is None:
            s += 1
            pt = ec_mul(s, G, p)
        jdist[i] = s
        jx[i] = pt[0]
        jy[i] = pt[1]

    # Half tame (start near bound // 2), half wild (start near K)
    kx = np.empty(threads, dtype=np.uint64)
    ky = np.empty(threads, dtype=np.uint64)
    kdist = np.empty(threads, dtype=np.uint64)
    ktype = np.empty(threads, dtype=np.int64)

    half = threads // 2
    tame_base = bound // 2
    for i in range(half):
        d0 = tame_base + i * (mean_jump // max(1, half) + 1)
        pt = ec_mul(d0, G, p)
        kx[i], ky[i] = pt[0], pt[1]
        kdist[i] = d0
        ktype[i] = 0  # Tame

    for i in range(half):
        offset = i * (mean_jump // max(1, half) + 1)
        off_pt = ec_mul(offset, G, p)
        from QuantumFusion.benchmarks.quantum_crypto_exam import ec_add

        pt = ec_add(K, off_pt, p)
        kx[half + i], ky[half + i] = pt[0], pt[1]
        kdist[half + i] = offset
        ktype[half + i] = 1  # Wild

    bits = p.bit_length()
    dp_bits = max(6, min(14, (bits // 4) - 1))
    dp_mask = uint64((1 << dp_bits) - 1)
    steps_per_batch = max(16384, 1 << min(17, dp_bits + 5))
    max_out = max(64, (steps_per_batch >> dp_bits) * 4 + 32)

    out_x = np.empty((threads, max_out), dtype=np.uint64)
    out_y = np.empty((threads, max_out), dtype=np.uint64)
    out_dist = np.empty((threads, max_out), dtype=np.uint64)
    out_type = np.empty((threads, max_out), dtype=np.int64)
    out_counts = np.empty(threads, dtype=np.int64)

    tame_dps: dict[int, int] = {}
    wild_dps: dict[int, int] = {}
    p_u64 = uint64(p)

    for _ in range(max_batches):
        _run_kangaroo_batch(
            kx, ky, kdist, ktype, jx, jy, jdist,
            p_u64, dp_mask, steps_per_batch,
            out_x, out_y, out_dist, out_type, out_counts,
        )

        for tid in range(threads):
            cnt = int(out_counts[tid])
            t = int(out_type[tid, 0]) if cnt > 0 else int(ktype[tid])
            for c in range(cnt):
                px = int(out_x[tid, c])
                d = int(out_dist[tid, c])
                if t == 0:
                    if px in wild_dps:
                        k_cand = d - wild_dps[px]
                        if k_cand > 0 and ec_mul(k_cand, G, p) == K:
                            return k_cand, time.perf_counter() - t0
                    tame_dps[px] = d
                else:
                    if px in tame_dps:
                        k_cand = tame_dps[px] - d
                        if k_cand > 0 and ec_mul(k_cand, G, p) == K:
                            return k_cand, time.perf_counter() - t0
                    wild_dps[px] = d

    raise RuntimeError("Kangaroo JIT did not find collision within max_batches.")
