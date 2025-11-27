"""Kernel wrappers for CUDA/Triton extensions."""

from .cpp_extension.bias_gelu import fused_bias_gelu
from .triton.rmsnorm import rmsnorm_residual

__all__ = ["fused_bias_gelu", "rmsnorm_residual"]
