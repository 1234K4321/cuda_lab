#!/usr/bin/env python3
from __future__ import annotations

import tyro
from dataclasses import dataclass

import torch
from torch.profiler import ProfilerActivity, profile

from llm_cuda_lab.kernels import fused_bias_gelu, rmsnorm_residual
from llm_cuda_lab.utils import get_preferred_device


@dataclass
class Args:
    device: str = "auto"
    steps: int = 5


def main(args: Args) -> None:
    device = get_preferred_device(None if args.device == "auto" else args.device)
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    x = torch.randn(256, 2048, device=device, requires_grad=True)
    bias = torch.randn(2048, device=device, requires_grad=True)
    residual = torch.randn_like(x)
    weight = torch.ones(2048, device=device)

    with profile(activities=activities, record_shapes=True) as prof:
        for _ in range(args.steps):
            y = fused_bias_gelu(x, bias)
            z = rmsnorm_residual(x, weight, residual)
            loss = (y + z).sum()
            loss.backward()

    sort_by = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
    print(prof.key_averages().table(sort_by=sort_by, row_limit=10))


if __name__ == "__main__":
    main(tyro.cli(Args))
