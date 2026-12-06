"""Tests for QPU Bridge, Circuit Cutter, and Hybrid Variational Solver."""

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from QuantumFusion import QuantumFusionCore
from QuantumFusion.hardware import (
    CloudQPUAdapter,
    HardwareNoiseProfile,
    NoisyQPUDigitalTwin,
    export_openqasm,
)
from QuantumFusion.optimizer import CircuitCutter, VariationalQuantumSolver


def test_qpu_bridge_openqasm_and_noisy_digital_twin() -> None:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()

    qasm2 = export_openqasm(qc, version=2)
    assert "OPENQASM 2.0;" in qasm2
    assert "cx q[0],q[1];" in qasm2

    twin = NoisyQPUDigitalTwin(
        HardwareNoiseProfile(name="test_nisq", two_qubit_error=0.05, readout_error=0.03)
    )
    res = twin.submit(qc, shots=2000)
    assert res.method == "noisy_qpu_digital_twin"
    assert sum(res.counts.values()) == 2000
    # Ideal Bell has only 00/11; noisy twin should still be mostly 00/11
    correlated = res.counts.get("00", 0) + res.counts.get("11", 0)
    assert correlated > 1500

    cloud = CloudQPUAdapter(provider="ibm_quantum", backend_name="ibm_brisbane")
    payload = cloud.prepare_payload(qc, shots=512)
    assert payload["backend"] == "ibm_brisbane"
    assert "OPENQASM 2.0;" in payload["qasm2"]
    readiness = cloud.check_qpu_readiness(qc)
    assert readiness["num_qubits"] == 2
    assert readiness["qasm2_bytes"] > 0


def test_native_jit_statevector_bell_and_non_clifford() -> None:
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.rx(0.6, 2)
    qc.cz(1, 2)

    engine = QuantumFusionCore()
    res = engine.run(qc, shots=512, method="native_jit_statevector")
    assert res.method == "native_jit_statevector"
    assert sum(res.counts.values()) == 512


def test_circuit_cutter_splits_36_qubit_multi_block() -> None:
    # 36 qubits in 3 independent 12-qubit GHZ blocks (1 TB naive statevector)
    qc = QuantumCircuit(36)
    for start in (0, 12, 24):
        qc.h(start)
        for q in range(start, start + 11):
            qc.cx(q, q + 1)

    engine = QuantumFusionCore()
    cutter = CircuitCutter(engine)
    part = cutter.cut_and_run(qc, shots=256)

    assert part.num_subcircuits == 3
    assert part.subcircuit_sizes == [12, 12, 12]
    assert part.result.method == "circuit_cutting"
    assert sum(part.result.counts.values()) == 256


def test_variational_solver_minimizes_cost() -> None:
    theta = ParameterVector("theta", 2)
    qc = QuantumCircuit(2)
    qc.ry(theta[0], 0)
    qc.ry(theta[1], 1)
    qc.cx(0, 1)
    qc.measure_all()

    # Minimize expectation of Z0 + Z1 (ground state |11> gives -2.0)
    def cost_fn(counts: dict[str, int]) -> float:
        total = sum(counts.values())
        exp = 0.0
        for bs, c in counts.items():
            z1 = 1.0 if bs[0] == "0" else -1.0
            z0 = 1.0 if bs[1] == "0" else -1.0
            exp += (z0 + z1) * (c / total)
        return exp

    engine = QuantumFusionCore()
    solver = VariationalQuantumSolver(engine, shots=512, max_iter=35, lr=0.4, seed=7)
    res = solver.minimize(qc, cost_fn=cost_fn, initial_params=[0.2, 0.2])

    assert res.best_cost < -1.5
    assert res.iterations == 35
