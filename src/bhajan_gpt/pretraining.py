"""Pretraining loop, evaluation, and self-describing checkpoints for BhajanGPT."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from bhajan_gpt.batching import encode_bhajans, format_bhajan, make_dataloader
from bhajan_gpt.bpe import BPETokenizer
from bhajan_gpt.corpus import load_bhajans, split_corpus
from bhajan_gpt.generation import generate_text
from bhajan_gpt.model import BhajanGPT, GPTConfig, preset_config
from bhajan_gpt.tokenizer import CharTokenizer, Tokenizer


@dataclass(frozen=True)
class PretrainingConfig:
    """Hyperparameters for a Pretraining run."""

    steps: int = 100
    max_lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 10
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    eval_interval: int | None = 20
    schedule_steps: int | None = None
    seed: int | None = None
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.schedule_steps is not None and self.schedule_steps < self.steps:
            raise ValueError(
                f"schedule_steps ({self.schedule_steps}) must be >= steps ({self.steps})"
            )
        if not math.isfinite(self.max_lr) or self.max_lr <= 0.0:
            raise ValueError(f"max_lr must be finite and > 0, got {self.max_lr}")
        if not math.isfinite(self.min_lr) or self.min_lr < 0.0 or self.min_lr > self.max_lr:
            raise ValueError(
                f"min_lr ({self.min_lr}) must satisfy 0 <= min_lr <= max_lr ({self.max_lr})"
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay}")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be finite and > 0, got {self.max_grad_norm}")
        if self.eval_interval is not None and self.eval_interval < 1:
            raise ValueError(f"eval_interval must be >= 1, got {self.eval_interval}")


@dataclass(frozen=True)
class EvalSnapshot:
    """Periodic validation loss and perplexity measurement during Pretraining."""

    step: int
    val_loss: float
    perplexity: float


@dataclass(frozen=True)
class PretrainingResult:
    """Summary of a completed Pretraining run."""

    step: int
    train_losses: list[float]
    eval_history: list[EvalSnapshot]
    final_lr: float


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Self-describing checkpoint reloaded from disk."""

    model: BhajanGPT
    optimizer_state_dict: dict[str, Any]
    step: int
    config: GPTConfig
    tokenizer: Tokenizer
    rng_state: torch.Tensor | None = None


def cosine_lr(
    step: int,
    *,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
) -> float:
    """Compute linear warmup followed by cosine decay learning rate for zero-indexed step."""
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if not math.isfinite(max_lr) or max_lr <= 0.0:
        raise ValueError(f"max_lr must be finite and > 0, got {max_lr}")
    if not math.isfinite(min_lr) or min_lr < 0.0 or min_lr > max_lr:
        raise ValueError(f"min_lr ({min_lr}) must satisfy 0 <= min_lr <= max_lr ({max_lr})")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")

    if step >= total_steps:
        return min_lr

    eff_warmup = min(warmup_steps, total_steps)
    if eff_warmup > 0 and step < eff_warmup:
        return max_lr * (step + 1) / eff_warmup

    if total_steps == 1:
        return max_lr

    decay_start = max(eff_warmup - 1, 0)
    decay_end = total_steps - 1
    if step >= decay_end or decay_end <= decay_start:
        return min_lr

    progress = (step - decay_start) / (decay_end - decay_start)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


@torch.no_grad()
def evaluate_loss(
    model: BhajanGPT,
    dataloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: str | torch.device = "cpu",
) -> tuple[float, float]:
    """Evaluate token-weighted loss and perplexity without mutating train/eval mode."""
    was_training = model.training
    rng_state = torch.get_rng_state()
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            _, loss = model(x, y)
            assert loss is not None
            valid_tokens = int((y != -100).sum().item())
            if valid_tokens == 0:
                continue
            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens
    finally:
        torch.set_rng_state(rng_state)
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("Cannot evaluate loss on an empty dataloader or all-masked targets")

    mean_loss = total_loss / total_tokens
    return mean_loss, math.exp(mean_loss)


def build_optimizer(model: BhajanGPT, *, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Create AdamW with weight decay applied only to 2D+ weight tensors."""
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr)


def _cycle_batches(
    dataloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    while True:
        yielded = False
        for batch in dataloader:
            yielded = True
            yield batch
        if not yielded:
            raise ValueError("Cannot run Pretraining on an empty dataloader")


def _serialize_tokenizer(tokenizer: Tokenizer) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tok_path = Path(tmp_dir) / "tokenizer.json"
        tokenizer.save(tok_path)
        data = json.loads(tok_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "type" not in data:
        raise ValueError("Tokenizer.save() must emit a JSON object with a 'type' field")
    return data


def _deserialize_tokenizer(payload: dict[str, Any]) -> Tokenizer:
    tok_type = payload.get("type")
    loaders: dict[str, type[CharTokenizer] | type[BPETokenizer]] = {
        "char": CharTokenizer,
        "bpe": BPETokenizer,
    }
    loader_cls = loaders.get(str(tok_type))
    if loader_cls is None:
        raise ValueError(f"Unsupported Tokenizer type in checkpoint: {tok_type!r}")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tok_path = Path(tmp_dir) / "tokenizer.json"
        tok_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return loader_cls.load(tok_path)


def save_checkpoint(
    path: Path | str,
    *,
    model: BhajanGPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokenizer: Tokenizer,
) -> Path:
    """Atomically save a self-describing checkpoint with weights, optimizer, metadata, Tokenizer."""
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
            f"model.config.vocab_size ({model.config.vocab_size})"
        )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")

    payload = {
        "step": step,
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "tokenizer": _serialize_tokenizer(tokenizer),
        "rng_state": torch.get_rng_state(),
    }

    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return out_path


def load_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> LoadedCheckpoint:
    """Reload a self-describing checkpoint, reconstructing BhajanGPT and its Tokenizer."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a dict")

    config = GPTConfig(**payload["model_config"])
    tokenizer = _deserialize_tokenizer(payload["tokenizer"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            f"Checkpoint Tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
            f"checkpoint model config vocab_size ({config.vocab_size})"
        )

    model = BhajanGPT(config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    step = int(payload["step"])
    raw_rng = payload.get("rng_state")
    rng_state = raw_rng.cpu() if isinstance(raw_rng, torch.Tensor) else None

    return LoadedCheckpoint(
        model=model,
        optimizer_state_dict=payload["optimizer_state_dict"],
        step=step,
        config=config,
        tokenizer=tokenizer,
        rng_state=rng_state,
    )


def pretrain(
    model: BhajanGPT,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]] | None = None,
    *,
    config: PretrainingConfig,
    tokenizer: Tokenizer | None = None,
    checkpoint_path: Path | str | None = None,
    resume_from: Path | str | LoadedCheckpoint | None = None,
) -> PretrainingResult:
    """Run local Pretraining with AdamW, warmup + cosine LR, gradient clipping, and checkpoints."""
    device = torch.device(config.device)
    model.to(device)

    start_step = 0
    resolved_tokenizer = tokenizer
    if resume_from is not None:
        ckpt = (
            resume_from
            if isinstance(resume_from, LoadedCheckpoint)
            else load_checkpoint(resume_from, device=device)
        )
        if ckpt.config != model.config:
            raise ValueError(
                f"Checkpoint config {ckpt.config} does not match model config {model.config}"
            )
        if ckpt.step >= config.steps:
            raise ValueError(
                f"Checkpoint is already at step {ckpt.step}, "
                f"which is >= target steps {config.steps}"
            )
        if resolved_tokenizer is None:
            resolved_tokenizer = ckpt.tokenizer
        elif _serialize_tokenizer(resolved_tokenizer) != _serialize_tokenizer(ckpt.tokenizer):
            raise ValueError("Provided Tokenizer does not match checkpoint Tokenizer")

        model.load_state_dict(ckpt.model.state_dict())
        num_saved_groups = len(ckpt.optimizer_state_dict.get("param_groups", ()))
        if num_saved_groups == 1:
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config.max_lr, weight_decay=config.weight_decay
            )
        else:
            optimizer = build_optimizer(model, lr=config.max_lr, weight_decay=config.weight_decay)
        optimizer.load_state_dict(ckpt.optimizer_state_dict)
        start_step = ckpt.step
        rng_to_restore = ckpt.rng_state
    else:
        if config.seed is not None:
            torch.manual_seed(config.seed)
        optimizer = build_optimizer(model, lr=config.max_lr, weight_decay=config.weight_decay)
        rng_to_restore = None

    if checkpoint_path is not None and resolved_tokenizer is None:
        raise ValueError("tokenizer is required when saving a checkpoint")

    total_schedule_steps = config.schedule_steps or config.steps
    batch_iter = _cycle_batches(train_loader)
    for _ in range(start_step):
        next(batch_iter)
    if rng_to_restore is not None:
        torch.set_rng_state(rng_to_restore)

    train_losses: list[float] = []
    eval_history: list[EvalSnapshot] = []
    current_lr = config.max_lr
    completed_step = start_step

    model.train()
    for step_idx in range(start_step, config.steps):
        current_lr = cosine_lr(
            step_idx,
            max_lr=config.max_lr,
            min_lr=config.min_lr,
            warmup_steps=config.warmup_steps,
            total_steps=total_schedule_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        x, y = next(batch_iter)
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()

        completed_step = step_idx + 1
        train_losses.append(loss.item())

        if (
            val_loader is not None
            and config.eval_interval is not None
            and (completed_step % config.eval_interval == 0 or completed_step == config.steps)
        ):
            val_loss, ppl = evaluate_loss(model, val_loader, device=device)
            eval_history.append(
                EvalSnapshot(step=completed_step, val_loss=val_loss, perplexity=ppl)
            )

    if checkpoint_path is not None:
        assert resolved_tokenizer is not None
        save_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            step=completed_step,
            tokenizer=resolved_tokenizer,
        )

    return PretrainingResult(
        step=completed_step,
        train_losses=train_losses,
        eval_history=eval_history,
        final_lr=current_lr,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI utility: run local Pretraining, save a self-describing checkpoint, and sample text."""
    parser = argparse.ArgumentParser(
        prog="python -m bhajan_gpt.pretraining",
        description="Run local Pretraining for BhajanGPT and generate a sample continuation.",
    )
    parser.add_argument(
        "--corpus",
        default="tests/fixtures/bhajans_sample.jsonl",
        help="Path to a JSONL Bhajan Corpus or Test Fixture.",
    )
    parser.add_argument("--tokenizer", choices=("char", "bpe"), default="char")
    parser.add_argument("--vocab-size", type=int, default=512, help="BPE target vocab size.")
    parser.add_argument("--preset", choices=("tiny-cpu", "bhajan-gpu"), default="tiny-cpu")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--checkpoint", default=None, help="Optional output checkpoint path.")
    parser.add_argument("--resume-from", default=None, help="Optional checkpoint path to resume.")
    parser.add_argument("--prompt", default="", help="Optional Devanagari starting prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    bhajans = load_bhajans(args.corpus)
    val_ratio = 0.34 if len(bhajans) < 10 else 0.1
    split = split_corpus(bhajans, val_ratio=val_ratio, seed=args.seed)
    texts = [format_bhajan(b) for b in bhajans]

    loaded_ckpt: LoadedCheckpoint | None = None
    if args.resume_from is not None:
        loaded_ckpt = load_checkpoint(args.resume_from)
        tokenizer: Tokenizer = loaded_ckpt.tokenizer
        model_cfg = loaded_ckpt.config
        model = loaded_ckpt.model
    else:
        tokenizer = (
            CharTokenizer.train(texts)
            if args.tokenizer == "char"
            else BPETokenizer.train(texts, vocab_size=args.vocab_size)
        )
        model_cfg = preset_config(args.preset, vocab_size=tokenizer.vocab_size)
        torch.manual_seed(args.seed)
        model = BhajanGPT(model_cfg)

    train_tokens = encode_bhajans(split.train, tokenizer)
    val_tokens = encode_bhajans(split.val, tokenizer)
    context_length = min(model_cfg.context_length, len(train_tokens) - 1, len(val_tokens) - 1)

    train_loader = make_dataloader(
        train_tokens,
        context_length=context_length,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    val_loader = make_dataloader(
        val_tokens,
        context_length=context_length,
        batch_size=args.batch_size,
        shuffle=False,
    )

    cfg = PretrainingConfig(
        steps=args.steps,
        max_lr=args.max_lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        eval_interval=args.eval_interval,
        seed=args.seed,
    )
    result = pretrain(
        model,
        train_loader,
        val_loader,
        config=cfg,
        tokenizer=tokenizer,
        checkpoint_path=args.checkpoint,
        resume_from=loaded_ckpt,
    )

    summary = (
        f"preset={model_cfg.preset} | params={model.num_parameters():,} | "
        f"step={result.step} | train_loss={result.train_losses[-1]:.3f}"
    )
    if result.eval_history:
        last_eval = result.eval_history[-1]
        summary += f" | val_loss={last_eval.val_loss:.3f} | val_ppl={last_eval.perplexity:.2f}"
    print(summary)

    prompt = args.prompt or texts[0][:6]
    sample = generate_text(
        model,
        tokenizer,
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )
    print(f"Generated: {sample}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
