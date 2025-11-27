from __future__ import annotations

import contextlib
from typing import Iterator

import torch


def log_memory(device: torch.device) -> str:
    """Return a string with current memory stats when CUDA is available."""

    if device.type != "cuda" or not torch.cuda.is_initialized():
        return "CUDA memory stats unavailable"

    stats = torch.cuda.memory_stats(device)
    allocated = stats.get("allocated_bytes.all.current", 0) / 1e6
    reserved = stats.get("reserved_bytes.all.current", 0) / 1e6
    return f"allocated={allocated:.1f}MB reserved={reserved:.1f}MB"


@contextlib.contextmanager
def cuda_profiler(activity_name: str) -> Iterator[None]:
    """Light-weight context that syncs CUDA streams before/after the block."""

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
