"""Stage 2 Supervised Fine-Tuning (SFT) and Chat Model decoding for BhajanGPT."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import torch
from torch.utils.data import DataLoader, Dataset

from bhajan_gpt.corpus import Bhajan, load_bhajans, split_corpus
from bhajan_gpt.generation import generate
from bhajan_gpt.model import BhajanGPT
from bhajan_gpt.pretraining import (
    PrecisionMode,
    PretrainingConfig,
    PretrainingResult,
    load_checkpoint,
    pretrain,
    resolve_runtime_precision,
)
from bhajan_gpt.tokenizer import Tokenizer

IGNORE_INDEX = -100
EOS_TOKEN = "<|endoftext|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"
_REQUIRED_CHAT_TOKENS: tuple[str, ...] = (USER_TOKEN, ASSISTANT_TOKEN, END_TOKEN)


@dataclass(frozen=True)
class ConversationExample:
    """Single user prompt paired with a target assistant reply for SFT."""

    prompt: str
    reply: str

    def __post_init__(self) -> None:
        if not self.prompt.strip():
            raise ValueError("ConversationExample prompt must be non-empty")
        if not self.reply.strip():
            raise ValueError("ConversationExample reply must be non-empty")


@dataclass(frozen=True)
class EncodedConversation:
    """Tokenized ConversationExample with shifted targets and assistant-only loss mask."""

    input_ids: list[int]
    target_ids: list[int]
    loss_mask: list[bool]


def format_conversation_prompt(prompt: str) -> str:
    """Format a user prompt with reserved turn-boundary tokens for Chat Model inference."""
    if not prompt.strip():
        raise ValueError("prompt must be non-empty")
    return f"{USER_TOKEN}{prompt}{ASSISTANT_TOKEN}"


def build_conversation_examples(bhajans: Sequence[Bhajan]) -> list[ConversationExample]:
    """Derive deterministic Devanagari Conversation Examples from normalized Bhajans."""
    examples: list[ConversationExample] = []
    for bhajan in bhajans:
        body_parts = [part for part in (bhajan.chorus, *bhajan.stanzas) if part]
        if bhajan.title and body_parts:
            examples.append(
                ConversationExample(prompt=bhajan.title, reply="\n".join(body_parts))
            )
        if bhajan.chorus and bhajan.stanzas:
            examples.append(
                ConversationExample(prompt=bhajan.chorus, reply=bhajan.stanzas[0])
            )
    if not examples:
        raise ValueError("Could not build any Conversation Examples from the supplied Bhajans")
    return examples


def _require_chat_tokens(tokenizer: Tokenizer) -> dict[str, int]:
    specials = tokenizer.special_tokens
    missing = [tok for tok in _REQUIRED_CHAT_TOKENS if tok not in specials]
    if missing:
        raise ValueError(f"Tokenizer is missing required SFT special tokens: {missing}")
    return specials


def _validate_no_special_tokens(
    text: str, specials: dict[str, int], *, field_name: str
) -> None:
    for tok in specials:
        if tok in text:
            raise ValueError(
                f"{field_name} must not contain reserved special token {tok!r}"
            )


def encode_conversation(
    example: ConversationExample,
    tokenizer: Tokenizer,
    *,
    context_length: int,
) -> EncodedConversation:
    """Encode a ConversationExample with user-target masking and guaranteed <|end|> retention."""
    if context_length < 3:
        raise ValueError(f"context_length must be >= 3 for SFT, got {context_length}")

    specials = _require_chat_tokens(tokenizer)
    _validate_no_special_tokens(example.prompt, specials, field_name="prompt")
    _validate_no_special_tokens(example.reply, specials, field_name="reply")

    prefix_ids = [
        specials[USER_TOKEN],
        *tokenizer.encode(example.prompt),
        specials[ASSISTANT_TOKEN],
    ]
    if len(prefix_ids) >= context_length:
        raise ValueError(
            f"Encoded prompt prefix length ({len(prefix_ids)}) must be < "
            f"context_length ({context_length}) to leave room for reply tokens and {END_TOKEN}"
        )

    reply_body_ids = tokenizer.encode(example.reply)
    max_reply_body = context_length - len(prefix_ids)
    reply_ids = [*reply_body_ids[:max_reply_body], specials[END_TOKEN]]

    tokens = prefix_ids + reply_ids
    input_ids = tokens[:-1]
    raw_targets = tokens[1:]
    first_active = len(prefix_ids) - 1

    loss_mask = [idx >= first_active for idx in range(len(raw_targets))]
    target_ids = [
        tok if active else IGNORE_INDEX
        for tok, active in zip(raw_targets, loss_mask, strict=True)
    ]
    return EncodedConversation(
        input_ids=input_ids,
        target_ids=target_ids,
        loss_mask=loss_mask,
    )


class SFTDataset(Dataset[EncodedConversation]):
    """Dataset of encoded Conversation Examples, skipping prompts that exceed context_length."""

    def __init__(
        self,
        examples: Sequence[ConversationExample],
        tokenizer: Tokenizer,
        *,
        context_length: int,
    ) -> None:
        if not examples:
            raise ValueError("Need at least one ConversationExample for SFTDataset")
        if context_length < 3:
            raise ValueError(f"context_length must be >= 3 for SFT, got {context_length}")
        specials = _require_chat_tokens(tokenizer)

        items: list[EncodedConversation] = []
        for ex in examples:
            _validate_no_special_tokens(ex.prompt, specials, field_name="prompt")
            _validate_no_special_tokens(ex.reply, specials, field_name="reply")
            prefix_len = len(tokenizer.encode(ex.prompt)) + 2
            if prefix_len >= context_length:
                continue
            items.append(encode_conversation(ex, tokenizer, context_length=context_length))

        if not items:
            raise ValueError(
                f"No Conversation Examples fit within context_length={context_length}"
            )
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> EncodedConversation:
        return self._items[index]


def make_sft_dataloader(
    examples: Sequence[ConversationExample],
    tokenizer: Tokenizer,
    *,
    context_length: int,
    batch_size: int,
    shuffle: bool = False,
    seed: int | None = None,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Create a padded DataLoader yielding (x, y) tensors with IGNORE_INDEX on prompt/pad slots."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    specials = _require_chat_tokens(tokenizer)
    pad_id = specials[END_TOKEN]
    dataset = SFTDataset(examples, tokenizer, context_length=context_length)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None

    def collate(batch: list[EncodedConversation]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(item.input_ids) for item in batch)
        x = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        y = torch.full((len(batch), max_len), IGNORE_INDEX, dtype=torch.long)
        for row, item in enumerate(batch):
            seq_len = len(item.input_ids)
            x[row, :seq_len] = torch.tensor(item.input_ids, dtype=torch.long)
            y[row, :seq_len] = torch.tensor(item.target_ids, dtype=torch.long)
        return x, y

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=collate,
    )


@dataclass(frozen=True)
class SFTConfig:
    """Hyperparameters for Stage 2 Supervised Fine-Tuning (SFT) on top of a Base Model."""

    steps: int = 40
    max_lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    eval_interval: int | None = 10
    seed: int | None = 42
    device: str = "auto"
    precision: PrecisionMode = "auto"

    def __post_init__(self) -> None:
        self.to_pretraining_config()

    def to_pretraining_config(self) -> PretrainingConfig:
        return PretrainingConfig(
            steps=self.steps,
            max_lr=self.max_lr,
            min_lr=self.min_lr,
            warmup_steps=self.warmup_steps,
            weight_decay=self.weight_decay,
            max_grad_norm=self.max_grad_norm,
            eval_interval=self.eval_interval,
            seed=self.seed,
            device=self.device,
            precision=self.precision,
        )


def sft_from_base_checkpoint(
    base_checkpoint_path: Path | str,
    train_examples: Sequence[ConversationExample],
    val_examples: Sequence[ConversationExample] | None = None,
    *,
    config: SFTConfig,
    batch_size: int = 4,
    chat_checkpoint_path: Path | str | None = None,
    log_progress: bool = False,
) -> tuple[BhajanGPT, Tokenizer, PretrainingResult]:
    """Load a Base Model checkpoint, run assistant-only masked SFT, and return the Chat Model."""
    runtime = resolve_runtime_precision(config.device, config.precision)
    base_ckpt = load_checkpoint(base_checkpoint_path, device=runtime.device)
    model = base_ckpt.model
    tokenizer = base_ckpt.tokenizer

    train_loader = make_sft_dataloader(
        train_examples,
        tokenizer,
        context_length=model.config.context_length,
        batch_size=batch_size,
        shuffle=True,
        seed=config.seed,
    )
    val_loader = (
        make_sft_dataloader(
            val_examples,
            tokenizer,
            context_length=model.config.context_length,
            batch_size=batch_size,
            shuffle=False,
        )
        if val_examples
        else None
    )

    result = pretrain(
        model,
        train_loader,
        val_loader,
        config=config.to_pretraining_config(),
        tokenizer=tokenizer,
        checkpoint_path=chat_checkpoint_path,
        log_progress=log_progress,
    )
    return model, tokenizer, result


def _decode_continuation(
    model: BhajanGPT,
    tokenizer: Tokenizer,
    prompt_ids: list[int],
    *,
    stop_ids: Sequence[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    greedy: bool,
    seed: int | None,
) -> str:
    output_ids = generate(
        model,
        torch.tensor([prompt_ids], dtype=torch.long),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
        stop_token_ids=stop_ids,
        seed=seed,
    )[0].tolist()

    reply_ids = output_ids[len(prompt_ids) :]
    stop_set = set(stop_ids)
    if reply_ids and reply_ids[-1] in stop_set:
        reply_ids = reply_ids[:-1]
    return tokenizer.decode(reply_ids)


def chat_reply(
    model: BhajanGPT,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_k: int | None = 20,
    top_p: float | None = 0.9,
    greedy: bool = False,
    seed: int | None = None,
) -> str:
    """Decode a turn-based Chat Model reply, stopping cleanly at <|end|>."""
    specials = _require_chat_tokens(tokenizer)
    _validate_no_special_tokens(prompt, specials, field_name="prompt")
    formatted = format_conversation_prompt(prompt)
    prompt_ids = tokenizer.encode(formatted)

    if len(prompt_ids) > model.config.context_length:
        raise ValueError(
            f"Encoded prompt length ({len(prompt_ids)}) exceeds "
            f"context_length ({model.config.context_length})"
        )

    stop_ids = [specials[END_TOKEN]]
    if EOS_TOKEN in specials:
        stop_ids.append(specials[EOS_TOKEN])

    return _decode_continuation(
        model,
        tokenizer,
        prompt_ids,
        stop_ids=stop_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
        seed=seed,
    )


@dataclass(frozen=True)
class ComparisonRow:
    """Side-by-side Base Model continuation vs. Chat Model reply on the same prompt."""

    prompt: str
    base_reply: str
    chat_reply: str


def compare_base_and_chat(
    base_model: BhajanGPT,
    chat_model: BhajanGPT,
    tokenizer: Tokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 60,
    temperature: float = 0.7,
    top_k: int | None = 20,
    top_p: float | None = 0.9,
    greedy: bool = False,
    seed: int | None = 42,
) -> list[ComparisonRow]:
    """Compare Base Model raw continuation and Chat Model turn-based reply on identical prompts."""
    rows: list[ComparisonRow] = []
    specials = tokenizer.special_tokens
    eos_stop_ids = [specials[EOS_TOKEN]] if EOS_TOKEN in specials else []
    for prompt in prompts:
        base_prompt_ids = tokenizer.encode(prompt)
        if not base_prompt_ids:
            raise ValueError("prompt must encode to at least one token")
        base_continuation = _decode_continuation(
            base_model,
            tokenizer,
            base_prompt_ids,
            stop_ids=eos_stop_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            greedy=greedy,
            seed=seed,
        )
        chat_out = chat_reply(
            chat_model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            greedy=greedy,
            seed=seed,
        )
        rows.append(
            ComparisonRow(prompt=prompt, base_reply=base_continuation, chat_reply=chat_out)
        )
    return rows


def _print_comparison(row: ComparisonRow) -> None:
    print(f"Prompt: {row.prompt}")
    print(f"Base Model: {row.base_reply}")
    print(f"Chat Model: {row.chat_reply}")


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
) -> int:
    """CLI utility: run Stage 2 SFT and interactively compare Base Model vs. Chat Model."""
    parser = argparse.ArgumentParser(
        prog="python -m bhajan_gpt.sft",
        description="Run Stage 2 SFT from a Base Model checkpoint and compare Base vs. Chat Model.",
    )
    parser.add_argument("--base-checkpoint", required=True, help="Path to Base Model checkpoint.")
    parser.add_argument(
        "--corpus",
        default="tests/fixtures/bhajans_sample.jsonl",
        help="Path to a JSONL Bhajan Corpus or Test Fixture.",
    )
    parser.add_argument(
        "--chat-checkpoint",
        default=None,
        help="Output (or existing, with --compare-only) Chat Model checkpoint path.",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Skip SFT and compare --base-checkpoint against an existing --chat-checkpoint.",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="Explicit Devanagari prompts to compare Base Model vs. Chat Model.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive prompt loop comparing Base Model vs. Chat Model.",
    )
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, or cuda.")
    parser.add_argument("--precision", choices=get_args(PrecisionMode), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    runtime = resolve_runtime_precision(args.device, args.precision)
    base_ckpt = load_checkpoint(args.base_checkpoint, device=runtime.device)
    default_prompts: list[str] = []

    if args.compare_only:
        if args.chat_checkpoint is None:
            raise ValueError("--chat-checkpoint is required when using --compare-only")
        chat_ckpt = load_checkpoint(args.chat_checkpoint, device=runtime.device)
        chat_model = chat_ckpt.model
        tokenizer = base_ckpt.tokenizer
    else:
        bhajans = load_bhajans(args.corpus)
        val_ratio = 0.34 if len(bhajans) < 10 else 0.1
        split = split_corpus(bhajans, val_ratio=val_ratio, seed=args.seed)
        train_examples = build_conversation_examples(split.train)
        val_examples = build_conversation_examples(split.val)
        default_prompts = [train_examples[0].prompt]

        chat_model, tokenizer, result = sft_from_base_checkpoint(
            args.base_checkpoint,
            train_examples,
            val_examples,
            config=SFTConfig(
                steps=args.steps,
                max_lr=args.max_lr,
                min_lr=args.min_lr,
                warmup_steps=args.warmup_steps,
                eval_interval=args.eval_interval,
                seed=args.seed,
                device=str(runtime.device),
                precision=runtime.precision,
            ),
            batch_size=args.batch_size,
            chat_checkpoint_path=args.chat_checkpoint,
            log_progress=True,
        )
        print(
            f"SFT complete | step={result.step} | train_loss={result.train_losses[-1]:.3f}"
            + (
                f" | val_loss={result.eval_history[-1].val_loss:.3f} | "
                f"val_ppl={result.eval_history[-1].perplexity:.2f}"
                if result.eval_history
                else ""
            )
        )

    prompts_to_run = list(args.prompts) if args.prompts else default_prompts
    for row in compare_base_and_chat(
        base_ckpt.model,
        chat_model,
        tokenizer,
        prompts_to_run,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
    ):
        _print_comparison(row)

    if args.interactive:
        while True:
            try:
                user_prompt = input_fn("Prompt (blank to quit)> ").strip()
            except EOFError:
                break
            if not user_prompt or user_prompt.lower() in {"quit", "exit"}:
                break
            row = compare_base_and_chat(
                base_ckpt.model,
                chat_model,
                tokenizer,
                [user_prompt],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                seed=args.seed,
            )[0]
            _print_comparison(row)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
