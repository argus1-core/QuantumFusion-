"""Generate publication-ready QFE benchmark charts and Markdown report."""

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit

from QuantumFusion import QuantumFusionCore
from QuantumFusion.optimizer import CircuitCutter, SimulatedBifurcationSolver


def main() -> None:
    engine = QuantumFusionCore()
    out_dir = Path(__file__).resolve().parent
    chart_path = out_dir / "qfe_benchmark_chart.png"
    report_path = out_dir.parent / "BENCHMARK_REPORT.md"

    # Warm up LLVM JIT once before timing
    warm = QuantumCircuit(4)
    warm.h(0)
    warm.cx(0, 1)
    engine.run(warm, shots=64, method="native_jit_statevector")

    results: list[dict[str, object]] = []

    # 1. Native JIT Statevector vs Aer Statevector (18 qubits)
    qc18 = QuantumCircuit(18)
    for q in range(18):
        qc18.ry(0.31 * (q + 1), q)
    for q in range(17):
        qc18.cx(q, q + 1)
    r_jit = engine.run(qc18, shots=512, method="native_jit_statevector")
    results.append({
        "workload": "18q Non-Clifford (LLVM JIT)",
        "method": r_jit.method,
        "time_s": r_jit.execution_time_s,
        "rss_mb": r_jit.peak_rss_delta_mb,
    })

    r_sv = engine.run(qc18, shots=512, method="statevector")
    results.append({
        "workload": "18q Non-Clifford (Aer SV)",
        "method": r_sv.method,
        "time_s": r_sv.execution_time_s,
        "rss_mb": r_sv.peak_rss_delta_mb,
    })

    # 2. 50-qubit GHZ Stabilizer
    qc50_stab = QuantumCircuit(50)
    qc50_stab.h(0)
    for q in range(49):
        qc50_stab.cx(q, q + 1)
    qc50_stab.measure_all()
    r_stab = engine.run(qc50_stab, shots=512)
    results.append({
        "workload": "50q GHZ (Stabilizer)",
        "method": r_stab.method,
        "time_s": r_stab.execution_time_s,
        "rss_mb": r_stab.peak_rss_delta_mb,
    })

    # 3. 50-qubit Non-Clifford Feynman Path (KB RAM)
    qc50_fp = QuantumCircuit(50)
    for q in range(10):
        qc50_fp.h(q)
    for q in range(49):
        qc50_fp.cx(q, q + 1)
    qc50_fp.t(0)
    r_fp = engine.run(qc50_fp, shots=512, method="feynman_path")
    results.append({
        "workload": "50q Non-Clifford (Feynman KB)",
        "method": r_fp.method,
        "time_s": r_fp.execution_time_s,
        "rss_mb": r_fp.peak_rss_delta_mb,
    })

    # 4. 36-qubit Circuit Cutter
    qc36 = QuantumCircuit(36)
    for s in (0, 12, 24):
        qc36.h(s)
        for q in range(s, s + 11):
            qc36.cx(q, q + 1)
    part = CircuitCutter(engine).cut_and_run(qc36, shots=256)
    results.append({
        "workload": "36q 3-Block (Circuit Cutter)",
        "method": part.result.method,
        "time_s": part.result.execution_time_s,
        "rss_mb": part.result.peak_rss_delta_mb,
    })

    # 5. 500-node Max-Cut bSBM
    rng = np.random.default_rng(7)
    u = np.triu(rng.integers(0, 2, size=(500, 500)).astype(float), k=1)
    _, r_sbm = SimulatedBifurcationSolver(num_agents=64, steps=300, seed=42).solve_max_cut(u + u.T)
    results.append({
        "workload": "500-Node Max-Cut (bSBM)",
        "method": "bSBM",
        "time_s": r_sbm.execution_time_s,
        "rss_mb": r_sbm.peak_rss_delta_mb,
    })

    # Plot chart
    labels = [str(r["workload"]) for r in results]
    times = [float(r["time_s"]) for r in results]
    rss = [float(r["rss_mb"]) for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    y_pos = np.arange(len(labels))

    ax1.barh(y_pos, times, color="#2563eb")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Execution Time (seconds)")
    ax1.set_title("QFE Execution Speed Across Engines")

    ax2.barh(y_pos, rss, color="#10b981")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Peak RSS Delta (MB)")
    ax2.set_title("QFE Memory Footprint (MB)")

    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)

    # Write Markdown Report
    lines = [
        "# Quantum Fusion Engine (QFE) — Benchmark Report",
        "",
        f"- **CPU Threads:** `{engine.cpu_engine.profile.recommended_threads}/{engine.cpu_engine.profile.logical_threads}`",
        f"- **GPU Detected:** `{engine.gpu_engine.profile.device_name}`",
        "",
        "![QFE Benchmark Chart](benchmarks/qfe_benchmark_chart.png)",
        "",
        "| Workload | Engine / Method | Time (s) | RSS Delta (MB) |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['workload']} | `{r['method']}` | {float(r['time_s']):.4f} | {float(r['rss_mb']):.2f} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {chart_path} and {report_path}")


if __name__ == "__main__":
    main()
