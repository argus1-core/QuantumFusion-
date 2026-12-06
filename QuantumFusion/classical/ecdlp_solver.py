"""Classical Hybrid ECDLP solvers (BSGS + low-RAM Parallel Pollard's Rho) for QFE."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
import random
import time
from typing import Tuple

from QuantumFusion.benchmarks.quantum_crypto_exam import Point, ec_add, ec_mul


def is_on_curve(P: Point, p: int, b: int = 7) -> bool:
    """Return True if P lies on y^2 = x^3 + b (mod p) (or is point at infinity)."""
    if P is None:
        return True
    x, y = P
    return (y * y - (pow(x, 3, p) + b)) % p == 0


def _neg_point(P: Point, p: int) -> Point:
    return None if P is None else (P[0], (-P[1]) % p)


def solve_ecdlp_bsgs(
    G: Point,
    K: Point,
    p: int,
    max_order: int | None = None,
) -> Tuple[int, float]:
    """Solve K = k * G (mod p) using Baby-Step Giant-Step in O(sqrt(N)) time."""
    if not is_on_curve(G, p):
        raise ValueError(f"Generator point G={G} is NOT on y^2 = x^3 + 7 (mod {p}).")
    if not is_on_curve(K, p):
        raise ValueError(f"Public key K={K} is NOT on y^2 = x^3 + 7 (mod {p}).")
    if K is None:
        return 0, 0.0

    bound = max_order or (p + 1 + 2 * math.isqrt(p) + 2)
    m = math.isqrt(bound) + 1

    t0 = time.perf_counter()
    baby_steps: dict[Point, int] = {}
    cur: Point = None
    for j in range(m):
        if cur not in baby_steps:
            baby_steps[cur] = j
        cur = ec_add(cur, G, p)

    neg_mG = _neg_point(ec_mul(m, G, p), p)
    gamma = K
    for i in range(m + 1):
        if gamma in baby_steps:
            k = i * m + baby_steps[gamma]
            if k > 0 and ec_mul(k, G, p) == K:
                return k, time.perf_counter() - t0
        gamma = ec_add(gamma, neg_mG, p)

    raise RuntimeError("ECDLP key not found within Hasse bound.")


def _rho_worker(
    args: tuple[Point, Point, int, int, int, int],
) -> list[tuple[Point, int, int]]:
    """Run one random walk batch and return distinguished points (point, a, b)."""
    G, K, p, dp_mask, steps_per_batch, seed = args
    rng = random.Random(seed)

    # Build 16 deterministic pseudo-random additive steps R_i = u_i*G + v_i*K
    num_branches = 16
    branch_pts: list[Point] = []
    branch_u: list[int] = []
    branch_v: list[int] = []
    for i in range(num_branches):
        u = (i * 2654435761 + 17) % p
        v = (i * 1597334677 + 31) % p
        branch_u.append(u)
        branch_v.append(v)
        branch_pts.append(ec_add(ec_mul(u, G, p), ec_mul(v, K, p), p))

    a = rng.randrange(1, p)
    b = rng.randrange(1, p)
    X = ec_add(ec_mul(a, G, p), ec_mul(b, K, p), p)

    dps: list[tuple[Point, int, int]] = []
    for _ in range(steps_per_batch):
        if X is None or (X[0] & dp_mask) == 0:
            dps.append((X, a, b))
        idx = 0 if X is None else (X[0] & (num_branches - 1))
        X = ec_add(X, branch_pts[idx], p)
        a += branch_u[idx]
        b += branch_v[idx]
    return dps


def solve_ecdlp_pollard_rho(
    G: Point,
    K: Point,
    p: int,
    order: int | None = None,
    workers: int | None = None,
    dp_bits: int | None = None,
    max_batches: int = 2000,
) -> Tuple[int, float]:
    """Solve K = k * G (mod p) with O(1)-like tiny RAM via Distinguished-Point Pollard's Rho."""
    if not is_on_curve(G, p):
        raise ValueError(f"Generator point G={G} is NOT on y^2 = x^3 + 7 (mod {p}).")
    if not is_on_curve(K, p):
        raise ValueError(f"Public key K={K} is NOT on y^2 = x^3 + 7 (mod {p}).")
    if K is None:
        return 0, 0.0

    num_workers = workers or max(1, (os.cpu_count() or 2) - 1)
    bits = p.bit_length()
    if dp_bits is None:
        dp_bits = max(4, min(14, bits // 4))
    dp_mask = (1 << dp_bits) - 1
    steps_per_batch = max(4096, 1 << min(16, dp_bits + 4))

    t0 = time.perf_counter()
    table: dict[Point, tuple[int, int]] = {}

    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        seed_counter = 1
        for _ in range(max_batches):
            futures = [
                pool.submit(
                    _rho_worker,
                    (G, K, p, dp_mask, steps_per_batch, seed_counter + w),
                )
                for w in range(num_workers)
            ]
            seed_counter += num_workers

            for fut in as_completed(futures):
                for pt, a2, b2 in fut.result():
                    if pt in table:
                        a1, b1 = table[pt]
                        db = b1 - b2
                        da = a2 - a1
                        if db == 0:
                            continue
                        if order is not None:
                            g = math.gcd(db % order, order)
                            if g < 64 and (da % g) == 0:
                                n_red = order // g
                                k0 = ((da // g) * pow((db // g) % n_red, -1, n_red)) % n_red
                                for j in range(g):
                                    k_cand = k0 + j * n_red
                                    if k_cand > 0 and ec_mul(k_cand, G, p) == K:
                                        return k_cand, time.perf_counter() - t0
                        else:
                            g_gcd = math.gcd(abs(db), abs(da))
                            if g_gcd > 0:
                                db_red = db // g_gcd
                                da_red = da // g_gcd
                                if abs(db_red) == 1:
                                    k_cand = da_red * db_red
                                    if k_cand > 0 and ec_mul(k_cand, G, p) == K:
                                        return k_cand, time.perf_counter() - t0
                    else:
                        table[pt] = (a2, b2)

    raise RuntimeError("Pollard's Rho did not find collision within max_batches.")


def solve_ecdlp_adaptive(
    G: Point,
    K: Point,
    p: int,
    bsgs_max_bits: int = 48,
) -> Tuple[int, str, float]:
    """Automatically choose BSGS (fast for <=48-bit) or low-RAM Pollard's Rho."""
    if p.bit_length() <= bsgs_max_bits:
        k, dt = solve_ecdlp_bsgs(G, K, p)
        return k, "bsgs", dt
    k, dt = solve_ecdlp_pollard_rho(G, K, p)
    return k, "pollard_rho_dp", dt
