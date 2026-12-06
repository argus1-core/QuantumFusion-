"""Tests for QFE Quantum Cryptanalysis Exam (Shor N=15 & Toy secp256k1 ECDLP)."""

from QuantumFusion import QuantumFusionCore
from QuantumFusion.benchmarks.quantum_crypto_exam import (
    ec_mul,
    solve_ecdlp_toy_secp256k1,
    solve_shor_n15,
)
from QuantumFusion.classical.ecdlp_solver import (
    solve_ecdlp_bsgs,
    solve_ecdlp_pollard_rho,
)
from QuantumFusion.classical.pohlig_hellman import solve_ecdlp_pohlig_hellman


def test_shor_factors_15() -> None:
    engine = QuantumFusionCore()
    f1, f2, method = solve_shor_n15(engine, shots=1024)
    assert (f1, f2) == (3, 5)
    assert method == "statevector"


def test_ecdlp_recovers_hidden_private_key() -> None:
    engine = QuantumFusionCore()
    G = (7, 5)
    for secret_k in (2, 4, 5):
        K = ec_mul(secret_k, G, p=13)
        recovered_k, method, _ = solve_ecdlp_toy_secp256k1(
            engine, G=G, K=K, p=13, order=7, n_reg=4, shots=2048
        )
        assert recovered_k == secret_k
        assert method == "statevector"


def test_classical_bsgs_and_pollard_rho_low_ram() -> None:
    p = 4294967291
    G = (2, 1005604009)
    secret_k = 123456789
    K = ec_mul(secret_k, G, p)
    found_bsgs, _ = solve_ecdlp_bsgs(G, K, p)
    assert found_bsgs == secret_k

    # Test low-RAM parallel Pollard's Rho on toy curve (p=13, order=7)
    G_small = (7, 5)
    K_small = ec_mul(5, G_small, 13)
    found_rho, _ = solve_ecdlp_pollard_rho(G_small, K_small, p=13, order=7, workers=2)
    assert found_rho == 5


def test_pohlig_hellman_crt_recombines_subgroups() -> None:
    # Curve y^2 = x^3 + 7 (mod 17) has order 9 = 3^2 with G=(1, 5)
    p = 17
    G = (1, 5)
    for secret_k in (2, 5, 8):
        K = ec_mul(secret_k, G, p)
        recovered, _ = solve_ecdlp_pohlig_hellman(G, K, p, order_factors=[(3, 2)])
        assert recovered == secret_k
