"""
GPU monitoring — nvidia-ml-py (pynvml) is the primary scanner.
PyTorch CUDA is used for live memory-allocated stats when available.
This means GPUs are listed even when PyTorch is CPU-only.
"""

import logging
from typing import Any, Dict, List

import torch

logger = logging.getLogger(__name__)

# ── nvidia-ml-py (same import name as deprecated pynvml) ─────────────────────
_nvml_ok = False
try:
    import pynvml
    pynvml.nvmlInit()
    _nvml_ok = True
    logger.info("nvidia-ml-py initialised — %d GPU(s) visible",
                pynvml.nvmlDeviceGetCount())
except Exception as exc:
    logger.warning("nvidia-ml-py unavailable (%s) — GPU list falls back to PyTorch CUDA", exc)


# Architecture lookup: key = major * 10 + minor  (e.g. SM 8.6 → key 86)
_ARCH_MAP = {
    120: "Blackwell",       # RTX 5000 series (consumer)
    100: "Blackwell",       # B100 / B200 (datacenter)
    90:  "Hopper",          # H100
    89:  "Ada Lovelace",    # RTX 4000 series
    87:  "Ampere",          # Jetson AGX Orin
    86:  "Ampere",          # RTX 3000 series (GA10x)
    80:  "Ampere",          # A100 (GA100)
    75:  "Turing",          # RTX 2000 series
    72:  "Volta",           # Jetson Xavier
    70:  "Volta",           # V100
    61:  "Pascal",          # GTX 10xx (GP10x)
    60:  "Pascal",          # P100 (GP100)
    53:  "Maxwell",
    52:  "Maxwell",
    50:  "Maxwell",
}

# CUDA cores per streaming multiprocessor — used to compute total core count
# when NVML doesn't report it directly (common on newer/pre-release drivers).
_CORES_PER_SM = {
    120: 128,   # Blackwell consumer (RTX 5000)
    100: 128,   # Blackwell datacenter (B100/B200)
    90:  128,   # Hopper
    89:  128,   # Ada Lovelace
    86:  128,   # Ampere GA10x
    80:   64,   # Ampere GA100 (different die than GA10x — half the cores/SM)
    75:   64,   # Turing
    72:   64,   # Volta
    70:   64,   # Volta
    61:  128,   # Pascal GP10x
    60:   64,   # Pascal GP100
    53:  128,   # Maxwell
    52:  128,
    50:  128,
}


def _arch_name(major: int, minor: int) -> str:
    key = major * 10 + minor
    if key in _ARCH_MAP:
        return _ARCH_MAP[key]
    # Fall back to major-only lookup, then a raw SM string for unknown chips
    key_major = major * 10
    return _ARCH_MAP.get(key_major, f"SM {major}.{minor}")


def _cuda_cores_nvml(handle) -> int:
    """Total CUDA cores from NVML (works on most modern drivers)."""
    try:
        return int(pynvml.nvmlDeviceGetNumGpuCores(handle))
    except Exception:
        return 0


def _cuda_cores_torch(props) -> int:
    """Total CUDA cores from torch device properties (SM count × cores-per-SM).

    Preferred over NVML for newer architectures where the NVML call may return 0
    or an incorrect value on early driver versions.
    """
    key = props.major * 10 + props.minor
    cores_per_sm = _CORES_PER_SM.get(key, _CORES_PER_SM.get(props.major * 10, 128))
    return props.multi_processor_count * cores_per_sm


# ── GPUMonitor ────────────────────────────────────────────────────────────────

class GPUMonitor:

    def list_gpus(self) -> List[Dict[str, Any]]:
        """Return a list of NVIDIA GPUs detected on the system.

        Uses nvidia-ml-py as the primary source so GPUs appear in the list
        even when PyTorch was built without CUDA.  Falls back to torch.cuda
        if NVML is not available (e.g. no driver installed).
        """
        # ── Primary path: nvidia-ml-py ──────────────────────────────────────
        if _nvml_ok:
            count = pynvml.nvmlDeviceGetCount()
            if count == 0:
                return [_cpu_fallback()]
            gpus = []
            for i in range(count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                mem  = pynvml.nvmlDeviceGetMemoryInfo(handle)
                vram_gb = round(mem.total / 1024 ** 3, 1)

                try:
                    cc = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                    major, minor = cc
                    arch = _arch_name(major, minor)
                except Exception:
                    major, minor = 0, 0
                    arch = "Unknown"

                # Prefer torch for CUDA core count — more reliable on new
                # architectures where NVML may return 0 on early drivers.
                cuda_ready = torch.cuda.is_available() and i < torch.cuda.device_count()
                cuda_cores = 0
                if cuda_ready:
                    try:
                        cuda_cores = _cuda_cores_torch(torch.cuda.get_device_properties(i))
                    except Exception:
                        pass
                if cuda_cores == 0:
                    cuda_cores = _cuda_cores_nvml(handle)

                gpus.append({
                    "index":      i,
                    "name":       name,
                    "vram_gb":    vram_gb,
                    "arch":       arch,
                    "cuda_cores": cuda_cores,
                    "available":  cuda_ready,
                    "cuda_ready": cuda_ready,
                })
            return gpus

        # ── Fallback path: torch.cuda ───────────────────────────────────────
        if not torch.cuda.is_available():
            return [_cpu_fallback()]

        gpus = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({
                "index":      i,
                "name":       p.name,
                "vram_gb":    round(p.total_memory / 1024 ** 3, 1),
                "arch":       _arch_name(p.major, p.minor),
                "cuda_cores": _cuda_cores_torch(p),
                "available":  True,
                "cuda_ready": True,
            })
        return gpus

    def get_stats(self) -> Dict[str, Any]:
        """Live per-GPU stats polled by the frontend every ~1.5 seconds.

        Memory figures come from NVML (total VRAM used by all processes) rather
        than torch.cuda.memory_allocated, which only counts tensors owned by
        this process and would under-report during TripoSG inference.
        """
        if not _nvml_ok and not torch.cuda.is_available():
            return {"available": False, "gpus": []}

        n = pynvml.nvmlDeviceGetCount() if _nvml_ok else torch.cuda.device_count()
        if n == 0:
            return {"available": False, "gpus": []}

        stats_list = []
        for i in range(n):
            # Start with PyTorch memory as a baseline; NVML will overwrite
            # these with the more accurate system-wide values below.
            if torch.cuda.is_available() and i < torch.cuda.device_count():
                p     = torch.cuda.get_device_properties(i)
                total = p.total_memory / 1024 ** 3
                used  = torch.cuda.memory_allocated(i) / 1024 ** 3
            else:
                total = 0.0
                used  = 0.0

            s: Dict[str, Any] = {
                "index":            i,
                "util_percent":     0.0,
                "vram_used_gb":     round(used, 2),
                "vram_total_gb":    round(total, 1),
                "vram_used_percent": round(used / total * 100, 1) if total else 0.0,
                "temp_c":   0.0,
                "power_w":  0.0,
                "fan_percent": 0.0,
            }

            if _nvml_ok:
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    util   = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    s["util_percent"] = float(util.gpu)
                    s["temp_c"] = float(
                        pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                    )
                    try:
                        s["power_w"] = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000, 1)
                    except pynvml.NVMLError:
                        pass
                    try:
                        if pynvml.nvmlDeviceGetNumFans(handle) > 0:
                            s["fan_percent"] = float(
                                pynvml.nvmlDeviceGetFanSpeed_v2(handle, 0)
                            )
                    except pynvml.NVMLError:
                        pass
                    # Overwrite memory with system-wide NVML figures
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    s["vram_used_gb"]      = round(mem.used  / 1024 ** 3, 2)
                    s["vram_total_gb"]     = round(mem.total / 1024 ** 3, 1)
                    s["vram_used_percent"] = round(mem.used  / mem.total * 100, 1)
                except Exception as exc:
                    logger.debug("NVML error GPU %d: %s", i, exc)

            stats_list.append(s)

        return {"available": True, "gpus": stats_list}


def _cpu_fallback() -> Dict[str, Any]:
    """Placeholder entry returned when no CUDA-capable GPU is found."""
    return {
        "index": -1, "name": "No CUDA GPU detected", "vram_gb": 0.0,
        "arch": "—", "cuda_cores": 0, "available": False, "cuda_ready": False,
    }
