from pydantic import BaseModel, Field
from typing import Optional


class GenerateRequest(BaseModel):
    """Request body for POST /api/generate (text-to-3D)."""

    prompt: str = Field(..., min_length=1, max_length=500)

    # "final" is the only quality exposed in the UI; "custom" is kept for
    # programmatic use (e.g. scripts that want to override steps/guidance).
    quality: str = Field("preview", pattern="^(preview|final|custom)$")

    gpu_index: int = Field(0, ge=0)

    # steps and guidance_scale are only used when quality == "custom".
    # They are ignored for "final" — the pipeline uses hardcoded optimal values.
    steps: Optional[int] = Field(None, ge=8, le=256)
    guidance_scale: Optional[float] = Field(None, ge=1.0, le=30.0)


class GPUInfo(BaseModel):
    """Static GPU properties returned by GET /api/gpu/list."""

    index: int
    name: str
    vram_gb: float
    arch: str          # e.g. "Blackwell", "Ada Lovelace"
    cuda_cores: int
    available: bool = True   # False when CUDA is not usable (e.g. CPU-only PyTorch)


class GPUStat(BaseModel):
    """Live GPU metrics returned by GET /api/gpu/stats (polled every ~1.5 s)."""

    index: int
    util_percent: float        # GPU core utilisation 0–100
    vram_used_gb: float
    vram_total_gb: float
    vram_used_percent: float
    temp_c: float
    power_w: float
    fan_percent: float         # 0 if the GPU has no fan sensor


class GPUStatsResponse(BaseModel):
    available: bool
    gpus: list[GPUStat] = []
