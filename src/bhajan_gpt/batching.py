"""Sliding Context Window batching over tokenized Bhajan Dataset Splits."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from bhajan_gpt.corpus import Bhajan
from bhajan_gpt.tokenizer import Tokenizer


def format_bhajan(bhajan: Bhajan) -> str:
    """Render a normalized Bhajan's title, optional Chorus, and ordered Stanzas as plain text."""
    parts = [part for part in (bhajan.title, bhajan.chorus, *bhajan.stanzas) if part]
    return "\n".join(parts)


def encode_bhajans(
    bhajans: Sequence[Bhajan],
    tokenizer: Tokenizer,
    *,
    end_token: str | None = "<|endoftext|>",
) -> list[int]:
    """Encode a sequence of Bhajans optionally separated and terminated by end_token."""
    end_id: int | None = None
    if end_token is not None:
        if end_token not in tokenizer.special_tokens:
            raise ValueError(f"Tokenizer is missing required end token {end_token!r}")
        end_id = tokenizer.special_tokens[end_token]

    stream: list[int] = []
    for bhajan in bhajans:
        text = format_bhajan(bhajan)
        if text:
            stream.extend(tokenizer.encode(text))
        if end_id is not None:
            stream.append(end_id)
    return stream


class ContextWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding Context Window yielding (x, y) pairs with y shifted right by one token."""

    def __init__(self, token_ids: Sequence[int], *, context_length: int) -> None:
        if context_length < 1:
            raise ValueError(f"context_length must be >= 1, got {context_length}")
        if len(token_ids) <= context_length:
            raise ValueError(
                f"Need at least {context_length + 1} tokens for context_length={context_length}, "
                f"got {len(token_ids)}"
            )
        self._tokens = torch.tensor(list(token_ids), dtype=torch.long)
        self.context_length = context_length

    def __len__(self) -> int:
        return len(self._tokens) - self.context_length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        x = self._tokens[index : index + self.context_length]
        y = self._tokens[index + 1 : index + 1 + self.context_length]
        return x, y


def make_dataloader(
    token_ids: Sequence[int],
    *,
    context_length: int,
    batch_size: int,
    shuffle: bool = False,
    seed: int | None = None,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Create a DataLoader yielding (x, y) Context Window batches of shape (B, T)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    dataset = ContextWindowDataset(token_ids, context_length=context_length)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )
