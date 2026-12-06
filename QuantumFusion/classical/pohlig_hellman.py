"""Pohlig-Hellman + Chinese Remainder Theorem (CRT) ECDLP Solver.

Splits a large ECDLP K = k * G (where group order N factors into smaller
prime powers q_i^e_i) into small independent subproblems, solves each part,
and recombines the exact full private key k via CRT.

Note: Requires composite order N with tractable prime factors; a 200-bit
prime-order curve (such as Bitcoin secp256k1) cannot be split this way.
"""

import time
from typing import Iterable, Tuple

from QuantumFusion.benchmarks.quantum_crypto_exam import Point, ec_add, ec_mul
from QuantumFusion.classical.ecdlp_solver import is_on_curve, solve_ecdlp_bsgs


def chinese_remainder(residues: list[int], moduli: list[int]) -> int:
    """Combine x = r_i (mod m_i) for pairwise coprime moduli via CRT."""
    total_mod = 1
    for m in moduli:
        total_mod *= m

    x = 0
    for r_i, m_i in zip(residues, moduli):
        M_i = total_mod // m_i
        inv = pow(M_i, -1, m_i)
        x = (x + r_i * M_i * inv) % total_mod
    return x


def _solve_prime_power(
    G: Point,
    K: Point,
    p: int,
    order: int,
    q: int,
    e: int,
) -> int:
    """Recover k mod q^e using Pohlig-Hellman lifting."""
    gamma = ec_mul(order // q, G, p)
    k_qe = 0
    q_pow = 1

    for j in range(e):
        # Remove known lower digits: K_j = K - k_qe * G
        kG = ec_mul(k_qe, G, p)
        neg_kG = None if kG is None else (kG[0], (-kG[1]) % p)
        K_j = ec_add(K, neg_kG, p)

        exp = order // (q_pow * q)
        H_j = ec_mul(exp, K_j, p)

        if H_j is None:
            d_j = 0
        else:
            d_j, _ = solve_ecdlp_bsgs(gamma, H_j, p, max_order=q + 1)

        k_qe += d_j * q_pow
        q_pow *= q

    return k_qe


def solve_ecdlp_pohlig_hellman(
    G: Point,
    K: Point,
    p: int,
    order_factors: Iterable[Tuple[int, int]],
) -> Tuple[int, float]:
    """Solve K = k * G (mod p) by splitting into prime-power subgroups + CRT."""
    if not is_on_curve(G, p):
        raise ValueError(f"Generator G={G} is NOT on y^2 = x^3 + 7 (mod {p}).")
    if not is_on_curve(K, p):
        raise ValueError(f"Public key K={K} is NOT on y^2 = x^3 + 7 (mod {p}).")

    factors = list(order_factors)
    order = 1
    for q, e in factors:
        order *= q**e

    t0 = time.perf_counter()
    residues: list[int] = []
    moduli: list[int] = []

    for q, e in factors:
        r_i = _solve_prime_power(G, K, p, order, q, e)
        residues.append(r_i)
        moduli.append(q**e)

    k = chinese_remainder(residues, moduli)
    if ec_mul(k, G, p) != K:
        raise RuntimeError("Pohlig-Hellman CRT reconstruction failed verification.")
    return k, time.perf_counter() - t0
