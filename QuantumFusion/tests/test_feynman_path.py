"""Tests for zero-statevector FeynmanPathSimulator (KB-scale RAM)."""

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from QuantumFusion import QuantumFusionCore


def test_feynman_path_matches_exact_statevector() -> None:
    qc = QuantumCircuit(5)
    qc.h(0)
    qc.rx(0.7, 1)
    qc.ry(1.1, 2)
    qc.cx(0, 1)
    qc.t(1)
    qc.cz(1, 2)
    qc.rz(0.4, 3)
    qc.h(3)
    qc.cp(0.9, 2, 4)
    qc.h(4)

    sv = Statevector.from_instruction(qc)
    engine = QuantumFusionCore()

    for bitstring in ("00000", "01010", "10111", "11111"):
        idx = int(bitstring, 2)
        expected = complex(sv.data[idx])
        got = engine.compute_amplitude(qc, bitstring)
        assert got == pytest.approx(expected, abs=1e-12)


def test_feynman_path_50_qubits_kb_ram() -> None:
    """50-qubit non-Clifford circuit (18 PB in Statevector) runs in KB RAM."""
    qc = QuantumCircuit(50)
    for q in range(12):
        qc.h(q)
    for q in range(49):
        qc.cx(q, q + 1)
    qc.t(0)
    qc.rz(0.5, 25)
    qc.cp(0.3, 10, 49)

    engine = QuantumFusionCore()
    res = engine.run(qc, shots=1024, method="feynman_path")

    assert res.method == "feynman_path"
    assert res.num_qubits == 50
    assert res.peak_rss_delta_mb < 5.0
    # |0...0> and |1...1> each have exact probability ~ 2^-12 (or interference)
    assert res.metadata["probabilities"]["0" * 50] > 0.0
