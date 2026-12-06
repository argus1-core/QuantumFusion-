# Quantum Fusion Engine (QFE) — Benchmark Report

- **CPU Threads:** `23/24`
- **GPU Detected:** `NVIDIA GeForce RTX 5060 Laptop GPU`

![QFE Benchmark Chart](benchmarks/qfe_benchmark_chart.png)

| Workload | Engine / Method | Time (s) | RSS Delta (MB) |
| :--- | :--- | ---: | ---: |
| 18q Non-Clifford (LLVM JIT) | `native_jit_statevector` | 0.0140 | 6.03 |
| 18q Non-Clifford (Aer SV) | `statevector` | 0.1689 | 3.58 |
| 50q GHZ (Stabilizer) | `stabilizer` | 0.6957 | 15.15 |
| 50q Non-Clifford (Feynman KB) | `feynman_path` | 0.0282 | 0.01 |
| 36q 3-Block (Circuit Cutter) | `circuit_cutting` | 2.0619 | 0.63 |
| 500-Node Max-Cut (bSBM) | `bSBM` | 3.0858 | 0.98 |
