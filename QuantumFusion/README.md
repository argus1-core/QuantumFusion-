# Quantum Fusion Engine (QFE)

A hybrid, memory-adaptive quantum simulation and quantum-inspired optimization engine designed to run efficiently on laptops, workstations, and cloud-connected QPU workflows.

## Architecture

```
QuantumFusion/
├── __main__.py                 # Unified CLI (`python -m QuantumFusion [info|demo|bench|exam]`)
├── core/
│   ├── cpu_engine.py           # Multi-thread CPU configuration
│   ├── gpu_engine.py           # Aer-GPU, CUDA runtime, and Windows GPU hardware probe
│   ├── memory_manager.py       # Live RAM inspection & memory estimation
│   └── quantum_engine.py       # Unified QuantumFusionCore API (Qiskit + Cirq)
├── simulators/
│   ├── base.py                 # BaseSimulator & SimulationResult
│   ├── aer_runner.py           # Shared Aer execution + timing/RSS tracking
│   ├── statevector.py          # Exact full-amplitude simulator
│   ├── stabilizer.py           # Polynomial-time Clifford simulator (50-1000+ qubits)
│   ├── tensor_network.py       # Matrix Product State (MPS) simulator
│   └── feynman_path.py         # Zero-statevector exact amplitude solver (KB-scale RAM)
├── optimizer/
│   ├── intelligent_router.py   # Hardware-adaptive gate-set + RAM router
│   ├── bifurcation_solver.py   # Quantum-Inspired bSBM Ising/QUBO/Max-Cut optimizer
│   ├── circuit_cutter.py       # Automatic multi-block circuit partitioning
│   └── variational_solver.py   # Hybrid VQE/QAOA SPSA optimization loop
├── hardware/
│   └── qpu_bridge.py           # OpenQASM 2.0/3.0 export, Noisy-QPU Digital Twin, Cloud QPU hook
├── classical/
│   ├── ecdlp_solver.py         # Hybrid BSGS + Low-RAM Parallel Pollard's Rho ECDLP solver
│   ├── kangaroo_jit.py         # 24-core Numba LLVM JIT Pollard's Kangaroo (56-bit in ~3s)
│   └── pohlig_hellman.py       # Pohlig-Hellman + CRT subgroup splitter
├── pqc/
│   └── cbom_scanner.py         # Post-Quantum Cryptography (NIST FIPS 203/204/205) & CBOM Scanner
├── finance/
│   └── portfolio_optimizer.py  # FinTech Markowitz Portfolio QUBO Optimizer (via bSBM)
├── benchmarks/
│   ├── performance_test.py     # QFE vs naive Statevector benchmark
│   ├── generate_report.py      # Generates benchmark charts & BENCHMARK_REPORT.md
│   └── quantum_crypto_exam.py  # Shor N=15 & Toy secp256k1 ECDLP exam
└── tests/                      # 22 automated pytest verification tests
```

## Quick Start

```powershell
# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Run full showcase demo
python -m QuantumFusion demo

# Run system hardware info / benchmarks / crypto exam
python -m QuantumFusion info
python -m QuantumFusion bench
python -m QuantumFusion exam

# Run all 18 tests
python -m pytest QuantumFusion/tests -v
```
