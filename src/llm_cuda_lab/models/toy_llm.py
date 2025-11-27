from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .transformer_block import BlockConfig, CustomTransformerBlock


@dataclass
class TinyTrainerConfig:
    vocab_size: int = 2048
    seq_len: int = 128
    embed_dim: int = 256
    num_layers: int = 2
    mlp_dim: int = 1024
    num_heads: int = 4
    dropout: float = 0.1


class TinyCUDALLM(nn.Module):
    """A bite-sized decoder-only Transformer that plugs in custom kernels."""

    def __init__(self, cfg: TinyTrainerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.seq_len, cfg.embed_dim))
        block_cfg = BlockConfig(
            embed_dim=cfg.embed_dim,
            mlp_dim=cfg.mlp_dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
        )
        self.blocks = nn.ModuleList([CustomTransformerBlock(block_cfg) for _ in range(cfg.num_layers)])
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        bsz, seq_len = tokens.shape
        tok = self.token_emb(tokens)
        pos = self.pos_emb[:, :seq_len, :]
        x = tok + pos
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.head(x)
        return logits

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, steps: int) -> torch.Tensor:
        self.eval()
        out = prompt
        for _ in range(steps):
            logits = self(out[:, -self.cfg.seq_len :])
            next_token = torch.argmax(logits[:, -1], dim=-1, keepdim=True)
            out = torch.cat([out, next_token], dim=-1)
        return out


__all__ = ["TinyCUDALLM", "TinyTrainerConfig"]
