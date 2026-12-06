"""GPU detection and acceleration capability probe."""

from dataclasses import dataclass
import subprocess


@dataclass(frozen=True)
class GPUProfile:
    """Detected GPU hardware and compute-runtime status."""

    available: bool
    device_name: str | None
    backend: str
    aer_gpu_available: bool = False
    cuda_runtime_available: bool = False
    hardware_detected: bool = False


class GPUEngine:
    """Probes Aer-GPU, CUDA Python runtimes, and Windows GPU hardware."""

    def __init__(self) -> None:
        self.profile = self._detect()

    @staticmethod
    def _detect_aer_gpu() -> bool:
        try:
            from qiskit_aer import AerSimulator

            return "GPU" in AerSimulator().available_devices()
        except Exception:
            return False

    @staticmethod
    def _detect_cuda_runtime() -> tuple[bool, str | None]:
        for mod_name in ("cupy", "torch"):
            try:
                if mod_name == "cupy":
                    import cupy as cp

                    if cp.cuda.runtime.getDeviceCount() > 0:
                        props = cp.cuda.runtime.getDeviceProperties(0)
                        name = props["name"].decode("utf-8", errors="ignore")
                        return True, name
                else:
                    import torch

                    if torch.cuda.is_available():
                        return True, torch.cuda.get_device_name(0)
            except Exception:
                continue
        return False, None

    @staticmethod
    def _detect_windows_nvidia_hw() -> str | None:
        try:
            out = subprocess.check_output(
                ["pnputil", "/enum-devices", "/class", "Display"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            for line in out.splitlines():
                if "Device Description:" in line and "NVIDIA" in line.upper():
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
        return None

    @classmethod
    def _detect(cls) -> GPUProfile:
        aer_gpu = cls._detect_aer_gpu()
        cuda_ok, cuda_name = cls._detect_cuda_runtime()
        hw_name = cuda_name or cls._detect_windows_nvidia_hw()
        hw_detected = hw_name is not None

        if aer_gpu:
            return GPUProfile(
                available=True,
                device_name=hw_name or "CUDA GPU (Aer)",
                backend="GPU",
                aer_gpu_available=True,
                cuda_runtime_available=cuda_ok,
                hardware_detected=True,
            )
        return GPUProfile(
            available=False,
            device_name=hw_name,
            backend="CPU",
            aer_gpu_available=False,
            cuda_runtime_available=cuda_ok,
            hardware_detected=hw_detected,
        )

    def select_device(self, prefer_gpu: bool = True) -> str:
        """Return 'GPU' if Aer-GPU is requested and available, otherwise 'CPU'."""
        if prefer_gpu and self.profile.aer_gpu_available:
            return "GPU"
        return "CPU"
