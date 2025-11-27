from __future__ import annotations

import os
from typing import Optional

import torch


def get_preferred_device(requested: Optional[str] = None) -> torch.device:
    """Return a torch.device, preferring CUDA when available."""

    env_device = requested or os.getenv("LLM_CUDA_LAB_DEVICE", "cuda")
    env_device = env_device.lower()

    if env_device in {"cuda", "gpu"} and torch.cuda.is_available():
        return torch.device("cuda")

    if env_device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")
