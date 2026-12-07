# Quantum Fusion Engine (QFE) v2.0

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-22%20passed-brightgreen.svg)](QuantumFusion/tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **A hybrid, memory-adaptive Quantum Simulation, Post-Quantum Cryptography (NIST PQC), and FinTech Optimization engine built to run on standard laptops, multi-core workstations, and cloud-connected QPUs.**

---

## Why Quantum Fusion Engine?

Most quantum simulators force a single execution strategy and crash with out-of-memory errors as qubit counts grow. **Quantum Fusion Engine (QFE)** inspects your circuit structure and live system RAM (`MemoryManager`) before execution, automatically routing workloads across the fastest, lowest-memory backend:

- **24-Core Native LLVM JIT Statevector** (`native_jit_statevector.py`) — Compiles quantum gates directly to native x86_64 machine code (**12x faster** than Qiskit Aer on 18-qubit non-Clifford benchmarks: `0.0140s` vs `0.1689s`).
- **Zero-Statevector Feynman Path Integral** (`feynman_path.py`) — Evaluates exact amplitudes on **50-qubit** non-Clifford circuits in **`0.0282s`** using **`0.01 MB`** (KB-scale) RAM.
- **Clifford Stabilizer Engine** (`stabilizer.py`) — Simulates **50–1,000+ qubit** Clifford circuits in sub-second time (`0.6957s` for 50q GHZ).
- **Tensor Network (MPS) & Automatic Circuit Cutter** (`tensor_network.py`, `circuit_cutter.py`) — Partitions large multi-block circuits (e.g., **36-qubit** 3-block circuits) into tractable subcircuits.
- **Quantum-Inspired `bSBM` Optimizer & FinTech Portfolio QUBO** (`bifurcation_solver.py`, `portfolio_optimizer.py`) — Solves **500-node Max-Cut** ($2^{500}$ search space) in **`1.29s–3.09s`** using `< 1 MB` RAM, and optimizes constrained Markowitz portfolios.
- **Post-Quantum Cryptography (PQC) CBOM Scanner** (`cbom_scanner.py`) — Audits codebases for quantum-vulnerable `RSA` / `ECC` / `secp256k1` and maps migrations to **NIST FIPS 203 (`ML-KEM`), FIPS 204 (`ML-DSA`), and FIPS 205 (`SLH-DSA`)**.
- **QPU Hardware Bridge & Noisy Digital Twin** (`qpu_bridge.py`) — Exports **OpenQASM 2.0/3.0**, simulates realistic gate/readout noise locally, and prepares payloads for cloud QPUs.

---

## Verified Benchmarks

![QFE Benchmark Chart](QuantumFusion/benchmarks/qfe_benchmark_chart.png)

| Workload | Engine / Method | Time (s) | RSS Delta (MB) |
| :--- | :--- | ---: | ---: |
| **18q Non-Clifford (LLVM JIT)** | `native_jit_statevector` | **0.0140** | 6.03 |
| **18q Non-Clifford (Aer SV)** | `statevector` | 0.1689 | 3.58 |
| **50q GHZ (Stabilizer)** | `stabilizer` | 0.6957 | 15.15 |
| **50q Non-Clifford (Feynman KB)** | `feynman_path` | **0.0282** | **0.01** |
| **36q 3-Block (Circuit Cutter)** | `circuit_cutting` | 2.0619 | 0.63 |
| **500-Node Max-Cut (bSBM)** | `bSBM` | 3.0858 | 0.98 |

---

## Quick Start

```powershell
# 1. Clone and enter the repository
git clone https://github.com/argus1-core/QuantumFusion-.git
cd QuantumFusion-

# 2. Create virtual environment and install QFE v2.0
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r QuantumFusion/requirements.txt
pip install -e . --no-deps

# 3. Run the unified CLI showcase
qfe demo
```

Other CLI commands:
```powershell
qfe info    # Show detected CPU threads, GPU hardware, and safe RAM budget
qfe bench   # Run QFE vs baseline performance benchmarks
qfe exam    # Run Shor N=15 & Toy secp256k1 ECDLP cryptanalysis exam
pytest QuantumFusion/tests -v
```

---

## Project Structure

```text
QuantumFusion/
├── __main__.py                 # Unified CLI (`qfe [info|demo|bench|exam]`)
├── core/                       # CPU, GPU, MemoryManager, and QuantumFusionCore
├── simulators/                 # Statevector, Stabilizer, MPS, Feynman Path, LLVM JIT, CUDA
├── optimizer/                  # IntelligentRouter, bSBM, CircuitCutter, VQE/QAOA
├── pqc/                        # NIST FIPS 203/204/205 CBOM & Quantum-Risk Scanner
├── finance/                    # Markowitz Portfolio QUBO Optimizer
├── hardware/                   # OpenQASM Exporter, Noisy Digital Twin, Cloud QPU Bridge
├── classical/                  # Hybrid BSGS, Low-RAM Pollard's Rho, JIT Kangaroo, Pohlig-Hellman
├── benchmarks/                 # Performance & Cryptanalysis exams + HTML Dashboard
└── tests/                      # 22 automated pytest verification tests
```
