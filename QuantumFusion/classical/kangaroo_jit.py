"""High-speed 24-core Numba JIT Pollard's Kangaroo with Montgomery Batch Inversion."""

import math
import os
import time
from typing import Tuple

import numpy as np
from numba import int64, njit, prange, uint64

from QuantumFusion.benchmarks.quantum_crypto_exam import Point, ec_add, ec_mul
from QuantumFusion.classical.ecdlp_solver import is_on_curve


@njit(inline="always")
def _mulmod(a: uint64, b: uint64, p: uint64) -> uint64:
    """Exact (a * b) % p for p < 2^60 without 64-bit overflow (4-bit chunks)."""
    res = uint64(0)
    for shift in (56, 52, 48, 44, 40, 36, 32, 28, 24, 20, 16, 12, 8, 4, 0):
        chunk = (a >> uint64(shift)) & uint64(15)
        res = ((res << uint64(4)) + chunk * b) % p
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
    out_dist: np.ndarray,
    out_type: np.ndarray,
    out_counts: np.ndarray,
    group_size: int,
) -> None:
    """Advance groups of `group_size` kangaroos per thread using Montgomery Batch Inversion."""
    total_k = kx.shape[0]
    num_groups = total_k // group_size
    jump_mask = uint64(jx.shape[0] - 1)
    max_out = out_x.shape[1]

    for g in prange(num_groups):
        base = g * group_size
        # Local scratchpad per thread group
        dx_arr = np.empty(group_size, dtype=np.uint64)
        prod_arr = np.empty(group_size, dtype=np.uint64)
        idx_arr = np.empty(group_size, dtype=np.int64)

        for _ in range(steps_per_batch):
            # 1. Check distinguished points & collect dx = jx[idx] - kx
            acc = uint64(1)
            for i in range(group_size):
                tid = base + i
                x = kx[tid]
                if (x & dp_mask) == 0:
                    c = out_counts[tid]
                    if c < max_out:
                        out_x[tid, c] = x
                        out_dist[tid, c] = kdist[tid]
                        out_type[tid, c] = ktype[tid]
                        out_counts[tid] = c + 1

                j_idx = int(x & jump_mask)
                idx_arr[i] = j_idx
                dx = _submod(jx[j_idx], x, p)
                dx_arr[i] = dx
                if dx != 0:
                    acc = _mulmod(acc, dx, p)
                prod_arr[i] = acc

            # 2. ONE single modular inverse for all `group_size` kangaroos!
            inv_acc = _invmod(acc, p)

            # 3. Unwind Montgomery prefix products & update each kangaroo
            for i in range(group_size - 1, -1, -1):
                tid = base + i
                dx = dx_arr[i]
                x = kx[tid]
                y = ky[tid]
                j_idx = idx_arr[i]
                qx = jx[j_idx]
                qy = jy[j_idx]

                if dx == 0:
                    if y == qy:
                        num = _mulmod(uint64(3), _mulmod(x, x, p), p)
                        den = _addmod(y, y, p)
                        lam = _mulmod(num, _invmod(den, p), p)
                        x3 = _submod(_mulmod(lam, lam, p), _addmod(x, x, p), p)
                        y3 = _submod(_mulmod(lam, _submod(x, x3, p), p), y, p)
                        kx[tid] = x3
                        ky[tid] = y3
                    else:
                        kx[tid] = jx[0]
                        ky[tid] = jy[0]
                else:
                    prev_prod = prod_arr[i - 1] if i > 0 else uint64(1)
                    inv_dx = _mulmod(inv_acc, prev_prod, p)
                    inv_acc = _mulmod(inv_acc, dx, p)

                    dy = _submod(qy, y, p)
                    lam = _mulmod(dy, inv_dx, p)
                    x3 = _submod(_submod(_mulmod(lam, lam, p), x, p), qx, p)
                    y3 = _submod(_mulmod(lam, _submod(x, x3, p), p), y, p)
                    kx[tid] = x3
                    ky[tid] = y3

                kdist[tid] += jdist[j_idx]


def solve_ecdlp_kangaroo_jit(
    G: Point,
    K: Point,
    p: int,
    num_workers: int | None = None,
    group_size: int = 32,
    max_batches: int = 4000,
) -> Tuple[int, float]:
    """Solve K = k * G (mod p) up to 60-bit using 24-core Batch-Inversion Kangaroo."""
    if not is_on_curve(G, p):
        raise ValueError(f"Generator point G={G} is NOT on y^2 = x^3 + 7 (mod {p}).")
    if not is_on_curve(K, p):
        raise ValueError(f"Public key K={K} is NOT on y^2 = x^3 + 7 (mod {p}).")
    if K is None:
        return 0, 0.0
    if p.bit_length() > 60:
        raise ValueError("JIT uint64 mulmod supports primes up to 60 bits.")

    t0 = time.perf_counter()
    workers = num_workers or max(2, os.cpu_count() or 4)
    if workers % 2 != 0:
        workers += 1
    total_k = workers * group_size

    bound = p + 1 + 2 * math.isqrt(p)
    sqrt_b = math.isqrt(bound)
    mean_jump = max(4, sqrt_b // 2)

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

    kx = np.empty(total_k, dtype=np.uint64)
    ky = np.empty(total_k, dtype=np.uint64)
    kdist = np.empty(total_k, dtype=np.uint64)
    ktype = np.empty(total_k, dtype=np.int64)

    half = total_k // 2
    tame_base = bound // 2
    step_spread = max(1, mean_jump // max(1, half))
    for i in range(half):
        d0 = tame_base + i * step_spread
        pt = ec_mul(d0, G, p)
        kx[i], ky[i] = pt[0], pt[1]
        kdist[i] = d0
        ktype[i] = 0

    for i in range(half):
        offset = i * step_spread
        off_pt = ec_mul(offset, G, p)
        pt = ec_add(K, off_pt, p)
        kx[half + i], ky[half + i] = pt[0], pt[1]
        kdist[half + i] = offset
        ktype[half + i] = 1

    bits = p.bit_length()
    dp_bits = max(6, min(14, (bits // 4) - 1))
    dp_mask = uint64((1 << dp_bits) - 1)
    steps_per_batch = max(2048, 1 << min(13, dp_bits + 2))
    max_out = max(64, (steps_per_batch >> dp_bits) * 4 + 32)

    out_x = np.empty((total_k, max_out), dtype=np.uint64)
    out_dist = np.empty((total_k, max_out), dtype=np.uint64)
    out_type = np.empty((total_k, max_out), dtype=np.int64)
    out_counts = np.zeros(total_k, dtype=np.int64)

    tame_dps: dict[int, int] = {}
    wild_dps: dict[int, int] = {}
    p_u64 = uint64(p)

    for _ in range(max_batches):
        out_counts.fill(0)
        _run_kangaroo_batch(
            kx, ky, kdist, ktype, jx, jy, jdist,
            p_u64, dp_mask, steps_per_batch,
            out_x, out_dist, out_type, out_counts, group_size,
        )

        for tid in range(total_k):
            cnt = int(out_counts[tid])
            for c in range(cnt):
                px = int(out_x[tid, c])
                d = int(out_dist[tid, c])
                t = int(out_type[tid, c])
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
