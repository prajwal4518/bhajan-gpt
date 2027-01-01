"""Seeded autoregressive decoding for BhajanGPT (greedy, temperature, top-k, top-p, stop tokens)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from bhajan_gpt.model import BhajanGPT
from bhajan_gpt.tokenizer import Tokenizer


def _sample_next_token(
    next_logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    greedy: bool,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if greedy or temperature == 0.0:
        return torch.argmax(next_logits, dim=-1, keepdim=True)

    shifted = next_logits - next_logits.max(dim=-1, keepdim=True).values
    scaled = shifted / temperature

    if top_k is not None and top_k < scaled.size(-1):
        top_vals, top_idx = torch.topk(scaled, k=top_k, dim=-1)
        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, top_idx, top_vals)

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cumulative_probs >= top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_indices, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate(
    model: BhajanGPT,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    greedy: bool = False,
    stop_token_ids: Sequence[int] = (),
    seed: int | None = None,
) -> torch.Tensor:
    """Autoregressively decode up to max_new_tokens following prompt_ids of shape (B, T)."""
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if top_p is not None and (not math.isfinite(top_p) or not (0.0 < top_p <= 1.0)):
        raise ValueError(f"top_p must be finite and in (0, 1], got {top_p}")
    if prompt_ids.ndim != 2 or prompt_ids.size(0) < 1 or prompt_ids.size(1) < 1:
        raise ValueError(
            f"prompt_ids must have shape (B >= 1, T >= 1), got {tuple(prompt_ids.shape)}"
        )

    device = next(model.parameters()).device
    out = prompt_ids.to(device).clone()
    generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    stop_tensor = (
        torch.tensor(list(stop_token_ids), dtype=torch.long, device=device)
        if stop_token_ids
        else None
    )
    pad_stop_id = stop_tensor[0] if stop_tensor is not None else None
    finished = torch.zeros(out.size(0), dtype=torch.bool, device=device)
    context_length = model.config.context_length

    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            window = out[:, -context_length:]
            logits, _ = model(window)
            next_id = _sample_next_token(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                greedy=greedy,
                generator=generator,
            )
            if stop_tensor is not None and pad_stop_id is not None:
                next_id = torch.where(finished.unsqueeze(1), pad_stop_id, next_id)
                out = torch.cat((out, next_id), dim=1)
                finished |= torch.isin(next_id.squeeze(-1), stop_tensor)
                if finished.all():
                    break
            else:
                out = torch.cat((out, next_id), dim=1)
    finally:
        model.train(was_training)

    return out


def _resolve_stop_token_ids(tokenizer: Tokenizer, stop_tokens: Sequence[str]) -> list[int]:
    stop_ids: list[int] = []
    specials = tokenizer.special_tokens
    for token_str in stop_tokens:
        if token_str in specials:
            stop_ids.append(specials[token_str])
            continue
        encoded = tokenizer.encode(token_str)
        if len(encoded) != 1:
            raise ValueError(
                f"Stop token {token_str!r} must map to a single token ID, got {len(encoded)}"
            )
        stop_ids.append(encoded[0])
    return stop_ids


def generate_text(
    model: BhajanGPT,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    greedy: bool = False,
    stop_tokens: Sequence[str] = ("<|endoftext|>",),
    seed: int | None = None,
) -> str:
    """Encode prompt, generate continuation, exclude trailing stop token, and decode to text."""
    encoded_prompt = tokenizer.encode(prompt)
    if not encoded_prompt:
        raise ValueError("prompt must encode to at least one token")

    stop_ids = _resolve_stop_token_ids(tokenizer, stop_tokens)
    prompt_tensor = torch.tensor([encoded_prompt], dtype=torch.long)
    output_ids = generate(
        model,
        prompt_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
        stop_token_ids=stop_ids,
        seed=seed,
    )[0].tolist()

    stop_id_set = set(stop_ids)
    continuation = output_ids[len(encoded_prompt) :]
    if continuation and continuation[-1] in stop_id_set:
        continuation = continuation[:-1]

    return tokenizer.decode(encoded_prompt + continuation)
