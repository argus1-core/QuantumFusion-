"""Pytest suite for Quantum Fusion Engine (QFE)."""

import cirq
import pytest
from qiskit import QuantumCircuit

from QuantumFusion import QuantumFusionCore
from QuantumFusion.core.memory_manager import MemoryManager


def test_bell_state_routes_to_stabilizer_and_is_correlated() -> None:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()

    engine = QuantumFusionCore()
    res = engine.run(qc, shots=500)

    assert res.method == "stabilizer"
    assert set(res.counts.keys()).issubset({"00", "11"})
    assert sum(res.counts.values()) == 500


def test_large_clifford_ghz_50_qubits() -> None:
    qc = QuantumCircuit(50)
    qc.h(0)
    for q in range(49):
        qc.cx(q, q + 1)
    qc.measure_all()

    engine = QuantumFusionCore()
    res = engine.run(qc, shots=100)

    assert res.method == "stabilizer"
    assert res.num_qubits == 50
    assert set(res.counts.keys()).issubset({"0" * 50, "1" * 50})


def test_non_clifford_small_routes_to_statevector() -> None:
    qc = QuantumCircuit(4)
    qc.rx(0.7, 0)
    qc.ry(1.1, 1)
    qc.cx(0, 1)
    qc.rz(0.4, 2)
    qc.measure_all()

    engine = QuantumFusionCore()
    res = engine.run(qc, shots=256)

    assert res.method == "statevector"
    assert sum(res.counts.values()) == 256


def test_non_clifford_large_routes_to_tensor_network() -> None:
    qc = QuantumCircuit(31)
    for q in range(31):
        qc.ry(0.25, q)
    for q in range(30):
        qc.cx(q, q + 1)
    qc.measure_all()

    engine = QuantumFusionCore()
    res = engine.run(qc, shots=128)

    assert res.method == "matrix_product_state"
    assert res.num_qubits == 31
    assert sum(res.counts.values()) == 128


def test_cirq_circuit_support() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.H(q0),
        cirq.CNOT(q0, q1),
        cirq.measure(q0, q1, key="m"),
    )

    engine = QuantumFusionCore()
    res = engine.run(circuit, shots=200)

    assert res.method == "stabilizer"
    assert sum(res.counts.values()) == 200


def test_memory_guard_rejects_impossible_statevector() -> None:
    qc = QuantumCircuit(40)
    qc.ry(0.5, 0)
    qc.measure_all()

    engine = QuantumFusionCore()
    with pytest.raises(MemoryError):
        engine.run(qc, method="statevector")


def test_memory_manager_estimates() -> None:
    mm = MemoryManager()
    assert mm.estimate_statevector_bytes(20) == (1 << 20) * 16
    budget = mm.inspect_budget(10)
    assert budget.statevector_fits is True
