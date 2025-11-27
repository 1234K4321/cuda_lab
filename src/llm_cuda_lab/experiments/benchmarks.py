from __future__ import annotations

import time
from dataclasses import asdict
from typing import Dict, List

import torch
from torch import nn

from ..kernels import fused_bias_gelu, rmsnorm_residual
from ..models import TinyCUDALLM, TinyTrainerConfig
from ..utils import get_preferred_device


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_bias_gelu(device: torch.device | None = None) -> Dict[str, float]:
    device = device or get_preferred_device()
    batch, hidden = 512, 4096
    x = torch.randn(batch, hidden, device=device, requires_grad=True)
    bias = torch.randn(hidden, device=device, requires_grad=True)

    def _zero_grads() -> None:
        if x.grad is not None:
            x.grad.zero_()
        if bias.grad is not None:
            bias.grad.zero_()

    def run_baseline() -> torch.Tensor:
        y = torch.nn.functional.gelu(x + bias, approximate="tanh")
        return y

    def run_fused() -> torch.Tensor:
        y = fused_bias_gelu(x, bias)
        return y

    for _ in range(3):
        run_baseline().sum().backward(retain_graph=True)
        run_fused().sum().backward(retain_graph=True)

    baseline_times: List[float] = []
    fused_times: List[float] = []
    for _ in range(10):
        _synchronize(device)
        t0 = time.perf_counter()
        run_baseline().sum().backward(retain_graph=True)
        _synchronize(device)
        baseline_times.append(time.perf_counter() - t0)
        _zero_grads()

        _synchronize(device)
        t0 = time.perf_counter()
        run_fused().sum().backward(retain_graph=True)
        _synchronize(device)
        fused_times.append(time.perf_counter() - t0)
        _zero_grads()

    return {
        "baseline_ms": 1000 * sum(baseline_times) / len(baseline_times),
        "fused_ms": 1000 * sum(fused_times) / len(fused_times),
        "speedup": sum(baseline_times) / sum(fused_times),
    }


def benchmark_rmsnorm(device: torch.device | None = None) -> Dict[str, float]:
    device = device or get_preferred_device()
    batch, hidden = 1024, 2048
    x = torch.randn(batch, hidden, device=device)
    residual = torch.randn_like(x)
    weight = torch.ones(hidden, device=device, requires_grad=False)

    def baseline() -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        normed = x / rms
        return normed * weight + residual

    def fused() -> torch.Tensor:
        return rmsnorm_residual(x, weight, residual)

    for _ in range(5):
        baseline()
        fused()

    baseline_times: List[float] = []
    fused_times: List[float] = []
    for _ in range(20):
        _synchronize(device)
        t0 = time.perf_counter()
        baseline()
        _synchronize(device)
        baseline_times.append(time.perf_counter() - t0)

        _synchronize(device)
        t0 = time.perf_counter()
        fused()
        _synchronize(device)
        fused_times.append(time.perf_counter() - t0)

    return {
        "baseline_ms": 1000 * sum(baseline_times) / len(baseline_times),
        "fused_ms": 1000 * sum(fused_times) / len(fused_times),
        "speedup": sum(baseline_times) / sum(fused_times),
    }


def benchmark_end_to_end(steps: int = 5, device: torch.device | None = None) -> Dict[str, float]:
    device = device or get_preferred_device()
    cfg = TinyTrainerConfig(seq_len=64, embed_dim=128, num_layers=2, mlp_dim=512, num_heads=4, vocab_size=1024)
    model = TinyCUDALLM(cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)

    loss_fn = nn.CrossEntropyLoss()
    tokens_per_step = cfg.seq_len * 8  # 8 mini-batches
    total_tokens = tokens_per_step * steps
    start = time.perf_counter()

    for step in range(steps):
        batch = torch.randint(0, cfg.vocab_size, (8, cfg.seq_len), device=device)
        logits = model(batch)
        loss = loss_fn(logits.view(-1, cfg.vocab_size), batch.view(-1))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

    _synchronize(device)
    elapsed = time.perf_counter() - start
    tokens_per_sec = total_tokens / elapsed
    return {"tokens_per_sec": tokens_per_sec, "steps": steps, "elapsed": elapsed}
