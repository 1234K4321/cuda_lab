from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import torch
from torch.autograd import Function
from torch.utils.cpp_extension import load

_EXT: Optional[torch.types.ModuleType] = None


def _load_extension() -> Optional[torch.types.ModuleType]:
    global _EXT
    if _EXT is not None:
        return _EXT

    if not torch.cuda.is_available() or torch.version.cuda is None:
        return None

    this_dir = Path(__file__).parent
    sources = [
        str(this_dir / "fused_bias_gelu.cpp"),
        str(this_dir / "fused_bias_gelu_kernel.cu"),
    ]

    try:
        _EXT = load(
            name="fused_bias_gelu_ext",
            sources=sources,
            extra_cuda_cflags=["-O3", "-lineinfo"],
            extra_cflags=["-O3"],
            verbose=False,
        )
    except (RuntimeError, OSError) as exc:
        print(f"[llm_cuda_lab] Failed to build CUDA extension: {exc}")
        _EXT = None
    return _EXT


def _gelu_grad(x: torch.Tensor) -> torch.Tensor:
    beta = math.sqrt(2.0 / math.pi)
    kappa = 0.044715
    x_cube = x * x * x
    tanh_arg = beta * (x + kappa * x_cube)
    tanh_out = torch.tanh(tanh_arg)
    left = 0.5 * (1.0 + tanh_out)
    sech_sq = 1.0 - tanh_out * tanh_out
    right = 0.5 * x * beta * (1.0 + 3.0 * kappa * x * x) * sech_sq
    return left + right


class _FusedBiasGeluFn(Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(input, bias)
        ctx.use_cuda_kernel = bool(input.is_cuda and bias.is_cuda and _load_extension())

        if ctx.use_cuda_kernel:
            ext = _load_extension()
            assert ext is not None
            return ext.fused_bias_gelu_forward(input, bias)

        expand_shape = [1] * (input.dim() - 1) + [bias.numel()]
        bias_view = bias.view(*expand_shape)
        return torch.nn.functional.gelu(input + bias_view, approximate="tanh")

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        input, bias = ctx.saved_tensors
        if ctx.use_cuda_kernel:
            ext = _load_extension()
            assert ext is not None
            grad_input, grad_bias = ext.fused_bias_gelu_backward(grad_output.contiguous(), input, bias)
            return grad_input, grad_bias

        expand_shape = [1] * (input.dim() - 1) + [bias.numel()]
        bias_view = bias.view(*expand_shape)
        z = input + bias_view
        grad = grad_output * _gelu_grad(z)
        grad_bias = grad.view(-1, bias.shape[-1]).sum(0)
        return grad, grad_bias


def fused_bias_gelu(input: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Apply the fused Bias+GELU op. Falls back to PyTorch when CUDA is missing."""

    if bias.dim() != 1:
        bias = bias.view(-1)
    return _FusedBiasGeluFn.apply(input, bias)
