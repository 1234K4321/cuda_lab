from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ..kernels import fused_bias_gelu, rmsnorm_residual


@dataclass
class BlockConfig:
    embed_dim: int = 256
    mlp_dim: int = 1024
    num_heads: int = 4
    dropout: float = 0.1


class FusedMLP(nn.Module):
    """Two-layer MLP that uses the custom fused bias+GELU kernel."""

    def __init__(self, embed_dim: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear1 = nn.Linear(embed_dim, mlp_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(mlp_dim))
        self.linear2 = nn.Linear(mlp_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        h = self.linear1(x)
        h = fused_bias_gelu(h, self.bias)
        h = self.dropout(h)
        return self.linear2(h)


class CustomTransformerBlock(nn.Module):
    """Transformer block that mixes PyTorch ops with custom CUDA/Triton kernels."""

    def __init__(self, cfg: BlockConfig) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            cfg.embed_dim,
            cfg.num_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.mlp = FusedMLP(cfg.embed_dim, cfg.mlp_dim, dropout=cfg.dropout)
        self.attn_weight = nn.Parameter(torch.ones(cfg.embed_dim))
        self.mlp_weight = nn.Parameter(torch.ones(cfg.embed_dim))
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        attn_out = self.dropout(attn_out)
        x = rmsnorm_residual(attn_out, self.attn_weight, residual=x)

        mlp_out = self.mlp(x)
        mlp_out = self.dropout(mlp_out)
        x = rmsnorm_residual(mlp_out, self.mlp_weight, residual=x)
        return x


__all__ = ["CustomTransformerBlock", "FusedMLP", "BlockConfig"]
