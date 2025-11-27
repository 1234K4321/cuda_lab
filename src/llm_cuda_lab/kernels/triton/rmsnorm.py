from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - triton is optional
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _rmsnorm_residual_kernel(  # type: ignore[misc]
        x_ptr,
        res_ptr,
        w_ptr,
        out_ptr,
        stride,
        res_stride,
        out_stride,
        n_cols,
        eps,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols

        x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0)
        res = tl.load(res_ptr + row * res_stride + cols, mask=mask, other=0.0)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)

        rms = tl.sqrt(tl.sum(x * x, axis=0) / n_cols + eps)
        inv_rms = 1.0 / rms
        normed = x * inv_rms
        out = normed * w + res
        tl.store(out_ptr + row * out_stride + cols, out, mask=mask)
else:
    _rmsnorm_residual_kernel = None


def rmsnorm_residual(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused RMSNorm + residual add implemented in Triton."""

    if triton is None or x.device.type != "cuda":
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = x / rms
        return normed * weight + residual

    assert weight.dim() == 1 and weight.numel() == x.shape[-1]
    output = torch.empty_like(x)

    grid = (x.shape[0],)
    BLOCK = triton.next_power_of_2(x.shape[-1])
    BLOCK = min(128, BLOCK)

    _rmsnorm_residual_kernel[grid](
        x,
        residual,
        weight,
        output,
        x.stride(0),
        residual.stride(0),
        output.stride(0),
        x.shape[-1],
        eps,
        BLOCK=BLOCK,
        num_warps=4,
    )
    return output
