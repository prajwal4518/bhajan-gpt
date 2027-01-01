"""Classic GPT-2 Base Model and named Model Presets (ADR-0004)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F

ModelPreset = Literal["tiny-cpu", "bhajan-gpu"]
ArchitectureMode = Literal["classic", "modern"]

_VALID_PRESETS: frozenset[str] = frozenset(get_args(ModelPreset))
_VALID_MODES: frozenset[str] = frozenset(get_args(ArchitectureMode))


@dataclass(frozen=True)
class GPTConfig:
    """Hyperparameters, Model Preset, and Architecture Mode for BhajanGPT."""

    vocab_size: int
    context_length: int
    n_layers: int
    n_heads: int
    d_model: int
    dropout: float = 0.0
    preset: ModelPreset | None = None
    architecture_mode: ArchitectureMode = "classic"

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.context_length < 1:
            raise ValueError(f"context_length must be >= 1, got {self.context_length}")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {self.n_heads}")
        if self.d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {self.d_model}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.preset is not None and self.preset not in _VALID_PRESETS:
            raise ValueError(f"Unknown Model Preset: {self.preset!r}")
        if self.architecture_mode not in _VALID_MODES:
            raise ValueError(f"Unknown architecture_mode: {self.architecture_mode!r}")


def preset_config(
    preset: ModelPreset,
    *,
    vocab_size: int,
    architecture_mode: ArchitectureMode = "classic",
    dropout: float = 0.0,
) -> GPTConfig:
    """Build a named Model Preset configuration (tiny-cpu or bhajan-gpu)."""
    if preset == "tiny-cpu":
        return GPTConfig(
            vocab_size=vocab_size,
            context_length=64,
            n_layers=2,
            n_heads=4,
            d_model=64,
            dropout=dropout,
            preset=preset,
            architecture_mode=architecture_mode,
        )
    if preset == "bhajan-gpu":
        return GPTConfig(
            vocab_size=vocab_size,
            context_length=256,
            n_layers=5,
            n_heads=4,
            d_model=256,
            dropout=dropout,
            preset=preset,
            architecture_mode=architecture_mode,
        )
    raise ValueError(f"Unknown Model Preset: {preset!r} (expected 'tiny-cpu' or 'bhajan-gpu')")


class CausalSelfAttention(nn.Module):
    """Multi-head causal scaled dot-product self-attention."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_model = config.d_model
        self.head_dim = config.d_model // config.n_heads

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        mask = torch.tril(
            torch.ones(config.context_length, config.context_length, dtype=torch.bool)
        )
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, channels = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(channels, dim=-1)

        # Reshape (B, T, C) -> (B, H, T, head_dim)
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask: torch.Tensor = self.causal_mask  # type: ignore[assignment]
        scores = scores.masked_fill(~causal_mask[:seq_len, :seq_len], float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        out = weights @ v  # (B, H, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        return self.resid_dropout(self.out_proj(out))


class FeedForwardMLP(nn.Module):
    """Position-wise GPT-2 feed-forward network (C -> 4C -> C with GELU)."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(config.d_model, 4 * config.d_model)
        self.act = nn.GELU()
        self.proj = nn.Linear(4 * config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(self.act(self.fc(x))))


class TransformerBlock(nn.Module):
    """Classic GPT-2 Pre-LayerNorm Transformer block (Communicate -> Think with residuals)."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = FeedForwardMLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class BhajanGPT(nn.Module):
    """Decoder-only autoregressive GPT Base Model with weight tying."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if config.architecture_mode != "classic":
            raise NotImplementedError(
                f"ArchitectureMode {config.architecture_mode!r} is scheduled for Issue #10"
            )
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.context_length, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share token embedding weights with output projection.
        self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2 * self.config.n_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        for block in self.blocks:
            assert isinstance(block, TransformerBlock)
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=resid_std)

    def num_parameters(self) -> int:
        """Count unique learnable parameters (avoiding double-counting tied weights)."""
        seen: set[int] = set()
        total = 0
        for param in self.parameters():
            if id(param) not in seen:
                seen.add(id(param))
                total += param.numel()
        return total

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Map (B, T) token IDs to (B, T, V) logits and optional cross-entropy loss."""
        if token_ids.ndim != 2:
            raise ValueError(f"token_ids must have shape (B, T), got {tuple(token_ids.shape)}")
        batch_size, seq_len = token_ids.shape
        if batch_size < 1:
            raise ValueError(f"batch size must be >= 1, got {batch_size}")
        if seq_len < 1 or seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length {seq_len} out of bounds for "
                f"context_length={self.config.context_length}"
            )
        if targets is not None and targets.shape != token_ids.shape:
            raise ValueError(
                f"targets shape {tuple(targets.shape)} must match "
                f"token_ids shape {tuple(token_ids.shape)}"
            )

        positions = torch.arange(seq_len, device=token_ids.device)
        x = self.drop(self.tok_emb(token_ids) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size),
            targets.reshape(-1),
            ignore_index=-100,
        )
        return logits, loss
