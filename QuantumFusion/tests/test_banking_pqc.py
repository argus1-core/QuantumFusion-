"""Tests for PQC CBOM Quantum-Risk Scanner and FinTech Portfolio Optimizer."""

from pathlib import Path
import numpy as np

from QuantumFusion.finance import PortfolioQUBOOptimizer
from QuantumFusion.pqc import QuantumRiskScanner


def test_pqc_cbom_scanner_detects_vulnerable_and_safe_crypto(tmp_path: Path) -> None:
    legacy_file = tmp_path / "legacy_bank.py"
    legacy_file.write_text(
        'KEY_ALGO = "RSA-2048"\nCURVE = "secp256k1"\nHASH = "MD5"\n',
        encoding="utf-8",
    )
    pqc_file = tmp_path / "pqc_bank.py"
    pqc_file.write_text(
        'KEM = "ML-KEM-768"  # FIPS 203\nSIG = "ML-DSA-65"  # FIPS 204\n',
        encoding="utf-8",
    )

    scanner = QuantumRiskScanner()
    report = scanner.scan_path(tmp_path)

    assert report.scanned_files == 2
    assert report.critical_count == 2  # RSA-2048 + secp256k1
    assert report.moderate_count == 1  # MD5
    assert report.safe_count == 2  # ML-KEM + ML-DSA
    assert 0.0 < report.readiness_score < 100.0


def test_portfolio_qubo_optimizer_selects_high_return_low_risk_assets() -> None:
    # 20 assets: first 5 have high return and low variance
    rng = np.random.default_rng(10)
    n = 20
    mu = np.concatenate([np.full(5, 0.25), rng.uniform(0.01, 0.06, size=n - 5)])
    cov = np.eye(n) * 0.04
    names = [f"STOCK_{i}" for i in range(n)]

    opt = PortfolioQUBOOptimizer(risk_aversion=0.5, num_agents=64, steps=300, seed=42)
    res = opt.optimize(expected_returns=mu, covariance=cov, target_assets=5, asset_names=names)

    assert len(res.selected_indices) == 5
    assert res.selected_indices == [0, 1, 2, 3, 4]
    assert res.expected_return > 0.20
    assert res.execution_time_s < 1.0
