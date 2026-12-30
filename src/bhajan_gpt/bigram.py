"""Minimal Bigram language-model baseline sharing the token-in / logits-out contract."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from bhajan_gpt.corpus import load_bhajans
from bhajan_gpt.tokenizer import CharTokenizer, Tokenizer


class BigramLanguageModel(nn.Module):
    """Single-token lookup baseline: predicts next-token logits from the current token only."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        self.vocab_size = vocab_size
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
        nn.init.normal_(self.token_embedding_table.weight, mean=0.0, std=0.02)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Map token IDs of shape (B, T) to logits (B, T, V) and optional cross-entropy loss."""
        logits = self.token_embedding_table(token_ids)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample max_new_tokens following token_ids."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        if token_ids.ndim != 2 or token_ids.size(0) < 1 or token_ids.size(1) < 1:
            raise ValueError(
                f"token_ids must have shape (B >= 1, T >= 1), got {tuple(token_ids.shape)}"
            )

        out = token_ids.clone()
        for _ in range(max_new_tokens):
            logits, _ = self(out[:, -1:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)
            out = torch.cat((out, next_id), dim=1)
        return out


def train_bigram(
    text: str,
    tokenizer: Tokenizer,
    *,
    steps: int = 200,
    lr: float = 1e-1,
    seed: int = 42,
) -> tuple[BigramLanguageModel, list[float]]:
    """Train a BigramLanguageModel on text via AdamW and return (model, loss_history)."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    encoded = tokenizer.encode(text)
    if len(encoded) < 2:
        raise ValueError("Need at least 2 encoded tokens to form next-token (x, y) pairs")

    torch.manual_seed(seed)
    model = BigramLanguageModel(vocab_size=tokenizer.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    tokens = torch.tensor(encoded, dtype=torch.long)
    x = tokens[:-1].unsqueeze(0)
    y = tokens[1:].unsqueeze(0)

    losses: list[float] = []
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        assert loss is not None
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    model.eval()
    return model, losses


def main(argv: Sequence[str] | None = None) -> int:
    """CLI demo: train Bigram on a JSONL Bhajan Corpus / Test Fixture and print sample text."""
    parser = argparse.ArgumentParser(
        prog="python -m bhajan_gpt.bigram",
        description="Train the character Bigram baseline on CPU and generate Devanagari text.",
    )
    parser.add_argument(
        "--corpus",
        default="tests/fixtures/bhajans_sample.jsonl",
        help="Path to a JSONL Bhajan Corpus or Test Fixture.",
    )
    parser.add_argument("--steps", type=int, default=200, help="Optimization steps.")
    parser.add_argument("--lr", type=float, default=1e-1, help="AdamW learning rate.")
    parser.add_argument("--prompt", default="", help="Optional Devanagari starting prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=80, help="Tokens to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args(argv)

    bhajans = load_bhajans(args.corpus)
    texts = ["\n".join(filter(None, [b.title, b.chorus, *b.stanzas])) for b in bhajans]
    corpus_text = "<|endoftext|>".join(texts) + "<|endoftext|>"

    tokenizer = CharTokenizer.train([corpus_text])
    model, losses = train_bigram(
        corpus_text, tokenizer, steps=args.steps, lr=args.lr, seed=args.seed
    )

    start_text = args.prompt or texts[0][0]
    start_ids = torch.tensor([tokenizer.encode(start_text)], dtype=torch.long)
    gen = torch.Generator().manual_seed(args.seed)
    generated = model.generate(start_ids, max_new_tokens=args.max_new_tokens, generator=gen)

    print(
        f"V={tokenizer.vocab_size} | ln(V)={math.log(tokenizer.vocab_size):.2f} | "
        f"step0={losses[0]:.2f} -> step{len(losses) - 1}={losses[-1]:.2f} "
        f"(ppl={math.exp(losses[-1]):.2f})"
    )
    print(f"Generated: {tokenizer.decode(generated[0].tolist())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
