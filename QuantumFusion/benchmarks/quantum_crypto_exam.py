"""Quantum Cryptanalysis Exam for Quantum Fusion Engine (QFE).

Tests QFE on two real quantum cryptanalysis challenges without revealing
the secret factors or private key to the engine:
1. Shor's Quantum Period Finding for integer factorization (N = 15).
2. Shor's ECDLP Attack on a mathematically valid toy secp256k1 curve:
   y^2 = x^3 + 7 (mod 13), prime order q = 7, G = (7, 5).
"""

from collections import Counter
from fractions import Fraction
import math
from typing import Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, UnitaryGate

from QuantumFusion import QuantumFusionCore

Point = Tuple[int, int] | None


# ---------------------------------------------------------------------------
# Elliptic Curve Arithmetic over F_p: y^2 = x^3 + 7 (mod p)
# ---------------------------------------------------------------------------

def ec_add(P: Point, Q: Point, p: int) -> Point:
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return None
    if P == Q:
        slope = ((3 * x1 * x1) * pow(2 * y1, -1, p)) % p
    else:
        slope = ((y2 - y1) * pow(x2 - x1, -1, p)) % p
    x3 = (slope * slope - x1 - x2) % p
    y3 = (slope * (x1 - x3) - y1) % p
    return (x3, y3)


def ec_mul(k: int, P: Point, p: int) -> Point:
    result: Point = None
    addend = P
    while k > 0:
        if k & 1:
            result = ec_add(result, addend, p)
        addend = ec_add(addend, addend, p)
        k >>= 1
    return result


# ---------------------------------------------------------------------------
# Exam 1: Shor's Period Finding for N = 15, a = 7
# ---------------------------------------------------------------------------

def build_shor_n15_circuit(n_count: int = 4) -> QuantumCircuit:
    """Build 8-qubit Shor period-finding circuit for a=7, N=15."""
    qc = QuantumCircuit(n_count + 4, n_count)
    # Initialize work register to |1>
    qc.x(n_count)
    # Superposition on counting register
    for q in range(n_count):
        qc.h(q)

    # Controlled modular multiplication U^(2^j) |y> = |7^(2^j) y mod 15>
    # Using exact 4-qubit permutation unitaries for j = 0, 1, 2, 3
    for j in range(n_count):
        multiplier = pow(7, 1 << j, 15)
        u_mat = np.zeros((16, 16), dtype=complex)
        for y in range(16):
            target = (multiplier * y) % 15 if y < 15 else y
            u_mat[target, y] = 1.0
        c_gate = UnitaryGate(u_mat, label=f"7^{1<<j}mod15").control(1)
        qc.append(c_gate, [j, n_count, n_count + 1, n_count + 2, n_count + 3])

    # Inverse QFT on counting register
    qc.append(QFTGate(n_count).inverse(), range(n_count))
    qc.measure(range(n_count), range(n_count))
    return qc


def solve_shor_n15(engine: QuantumFusionCore, shots: int = 1024) -> Tuple[int, int, str]:
    """Run Shor N=15 circuit on QFE and extract prime factors (3, 5)."""
    n_count = 4
    qc = build_shor_n15_circuit(n_count=n_count)
    res = engine.run(qc, shots=shots)

    for bitstring, _ in sorted(res.counts.items(), key=lambda kv: kv[1], reverse=True):
        val = int(bitstring, 2)
        if val == 0:
            continue
        phase = val / (1 << n_count)
        frac = Fraction(phase).limit_denominator(15)
        r = frac.denominator
        if r % 2 == 0 and r > 0:
            guess1 = math.gcd(pow(7, r // 2) - 1, 15)
            guess2 = math.gcd(pow(7, r // 2) + 1, 15)
            for g in (guess1, guess2):
                if 1 < g < 15:
                    other = 15 // g
                    return min(g, other), max(g, other), res.method

    raise RuntimeError("Shor N=15 failed to recover non-trivial factors.")


# ---------------------------------------------------------------------------
# Exam 2: Shor's ECDLP on Toy secp256k1: y^2 = x^3 + 7 (mod 13), order q = 7
# ---------------------------------------------------------------------------

def build_ecdlp_circuit(
    G: Point,
    K: Point,
    p: int = 13,
    n_reg: int = 3,
) -> QuantumCircuit:
    """Build Shor ECDLP circuit computing |a>|b>|aG + bK> then IQFT on a, b.

    Only public parameters (G, K, p) are used; the secret scalar k is NOT
    passed anywhere into the circuit or QFE.
    """
    n_target = 3  # 8 states cover all 7 points on y^2 = x^3 + 7 (mod 13)
    total_qubits = 2 * n_reg + n_target
    qc = QuantumCircuit(total_qubits, 2 * n_reg)

    # Put registers a and b in uniform superposition
    for q in range(2 * n_reg):
        qc.h(q)

    # Map all valid curve points (including None = point at infinity) to 0..6
    curve_points: list[Point] = [None] + [
        (x, y) for x in range(p) for y in range(p) if (y * y - (x**3 + 7)) % p == 0
    ]
    point_to_idx = {pt: idx for idx, pt in enumerate(curve_points)}

    # Build reversible permutation oracle |a>|b>|t> -> |a>|b>|(t + idx(aG + bK)) mod 8>
    dim = 1 << total_qubits
    oracle_mat = np.zeros((dim, dim), dtype=complex)
    ab_mask = (1 << (2 * n_reg)) - 1
    reg_mask = (1 << n_reg) - 1

    for basis in range(dim):
        ab = basis & ab_mask
        a_val = ab & reg_mask
        b_val = (ab >> n_reg) & reg_mask
        t_val = basis >> (2 * n_reg)

        pt = ec_add(ec_mul(a_val, G, p), ec_mul(b_val, K, p), p)
        f_ab = point_to_idx[pt]
        new_t = (t_val + f_ab) & 0b111
        out_basis = ab | (new_t << (2 * n_reg))
        oracle_mat[out_basis, basis] = 1.0

    qc.append(UnitaryGate(oracle_mat, label="ECDLP_Oracle"), range(total_qubits))

    # Apply Inverse QFT to register a and register b
    qc.append(QFTGate(n_reg).inverse(), range(0, n_reg))
    qc.append(QFTGate(n_reg).inverse(), range(n_reg, 2 * n_reg))

    qc.measure(range(2 * n_reg), range(2 * n_reg))
    return qc


def solve_ecdlp_toy_secp256k1(
    engine: QuantumFusionCore,
    G: Point,
    K: Point,
    p: int = 13,
    order: int = 7,
    n_reg: int = 4,
    shots: int = 2048,
) -> Tuple[int, str, float]:
    """Recover private key k such that K = k * G using QFE quantum measurements."""
    qc = build_ecdlp_circuit(G=G, K=K, p=p, n_reg=n_reg)
    res = engine.run(qc, shots=shots)

    candidates: Counter[int] = Counter()
    scale = 1 << n_reg

    for bitstring, count in res.counts.items():
        # Qiskit bitstring is little-endian: b is upper bits, a is lower bits
        val = int(bitstring, 2)
        m_a = val & ((1 << n_reg) - 1)
        m_b = (val >> n_reg) & ((1 << n_reg) - 1)

        s_a = round(order * m_a / scale) % order
        s_b = round(order * m_b / scale) % order
        if s_a != 0:
            k_guess = (s_b * pow(s_a, -1, order)) % order
            if k_guess != 0:
                candidates[k_guess] += count

    if not candidates:
        raise RuntimeError("ECDLP exam failed to produce a non-zero key candidate.")

    best_k = candidates.most_common(1)[0][0]
    return best_k, res.method, res.execution_time_s


def main() -> None:
    engine = QuantumFusionCore()
    print("=== Quantum Fusion Engine: Cryptanalysis Exam ===")

    # 1. Shor N=15
    p1, p2, method1 = solve_shor_n15(engine)
    print(f"[Exam 1] Shor N=15 -> Factors: {p1} x {p2} (method={method1})")

    # 2. Toy secp256k1 ECDLP (y^2 = x^3 + 7 mod 13, order 7)
    G = (7, 5)
    secret_k = 5  # Kept secret from QFE; only K is passed!
    K = ec_mul(secret_k, G, 13)
    recovered_k, method2, elapsed = solve_ecdlp_toy_secp256k1(engine, G=G, K=K)
    print(
        f"[Exam 2] Toy secp256k1 ECDLP | Public G={G}, K={K} | "
        f"Recovered k={recovered_k} (actual={secret_k}) | "
        f"method={method2}, time={elapsed:.4f}s"
    )


if __name__ == "__main__":
    main()
