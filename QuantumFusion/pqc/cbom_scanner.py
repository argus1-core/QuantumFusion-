"""Post-Quantum Cryptography (PQC) & Quantum-Risk CBOM Scanner."""

from dataclasses import dataclass, field
from pathlib import Path
import re


@dataclass(frozen=True)
class CryptoFinding:
    """Single cryptographic primitive detected in a codebase."""

    file_path: str
    line_number: int
    algorithm: str
    risk_level: str  # CRITICAL_SHOR | MODERATE_GROVER | QUANTUM_SAFE
    recommendation: str


@dataclass
class CBOMReport:
    """Cryptographic Bill of Materials (CBOM) and Quantum Readiness Report."""

    scanned_files: int
    findings: list[CryptoFinding] = field(default_factory=list)

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.risk_level == "CRITICAL_SHOR")

    @property
    def moderate_count(self) -> int:
        return sum(1 for f in self.findings if f.risk_level == "MODERATE_GROVER")

    @property
    def safe_count(self) -> int:
        return sum(1 for f in self.findings if f.risk_level == "QUANTUM_SAFE")

    @property
    def readiness_score(self) -> float:
        """0-100 score reflecting ratio of quantum-safe vs vulnerable findings."""
        total = len(self.findings)
        if total == 0:
            return 100.0
        weighted_safe = self.safe_count + 0.5 * self.moderate_count
        return round(100.0 * weighted_safe / total, 1)


_RULES: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(r"\b(ML-KEM|ML_KEM|Kyber|ML-DSA|ML_DSA|Dilithium|SLH-DSA|SPHINCS\+|FIPS 203|FIPS 204|FIPS 205)\b", re.IGNORECASE),
        "NIST PQC Standard",
        "QUANTUM_SAFE",
        "Compliant with NIST Post-Quantum Cryptography standards.",
    ),
    (
        re.compile(r"\b(RSA|RSA-2048|RSA-4096|PKCS1|RS256)\b", re.IGNORECASE),
        "RSA",
        "CRITICAL_SHOR",
        "Migrate key exchange to ML-KEM-768 (NIST FIPS 203) and signatures to ML-DSA-65 (FIPS 204).",
    ),
    (
        re.compile(r"\b(ECDSA|ECDH|secp256k1|secp256r1|P-256|ES256|Ed25519|X25519)\b", re.IGNORECASE),
        "ECC / ECDSA / ECDH",
        "CRITICAL_SHOR",
        "Deploy Hybrid (ECDH + ML-KEM) or migrate signatures to ML-DSA (FIPS 204) / SLH-DSA (FIPS 205).",
    ),
    (
        re.compile(r"\b(Diffie-Hellman|DH_PARAMETERS|DSA)\b", re.IGNORECASE),
        "DH / DSA",
        "CRITICAL_SHOR",
        "Replace with ML-KEM (FIPS 203) / ML-DSA (FIPS 204) to prevent Harvest-Now-Decrypt-Later attacks.",
    ),
    (
        re.compile(r"\b(SHA-1|SHA1|MD5|3DES|RC4)\b", re.IGNORECASE),
        "Legacy Hash / Cipher",
        "MODERATE_GROVER",
        "Upgrade to SHA-256 / SHA-3-256 or AES-256-GCM for Grover resistance.",
    ),
]

_SCAN_EXTENSIONS = frozenset(
    {".py", ".js", ".ts", ".go", ".rs", ".java", ".yaml", ".yml", ".json", ".toml", ".pem", ".env"}
)
_SKIP_DIRS = frozenset({".venv", ".git", "__pycache__", "node_modules", ".pytest_cache"})


class QuantumRiskScanner:
    """Scans repositories/files to produce a Cryptographic Bill of Materials (CBOM)."""

    def scan_path(self, target: str | Path) -> CBOMReport:
        root = Path(target)
        files: list[Path]
        if root.is_file():
            files = [root]
        else:
            files = [
                p
                for p in root.rglob("*")
                if p.is_file()
                and p.suffix.lower() in _SCAN_EXTENSIONS
                and not any(part in _SKIP_DIRS for part in p.parts)
            ]

        findings: list[CryptoFinding] = []
        for fpath in files:
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                for pattern, algo, risk, rec in _RULES:
                    if pattern.search(line):
                        findings.append(
                            CryptoFinding(
                                file_path=str(fpath),
                                line_number=line_no,
                                algorithm=algo,
                                risk_level=risk,
                                recommendation=rec,
                            )
                        )
                        break

        return CBOMReport(scanned_files=len(files), findings=findings)
