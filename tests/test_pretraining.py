"""Tests at the Language Model Lifecycle seam for Pretraining and checkpoints."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from bhajan_gpt.batching import encode_bhajans, format_bhajan, make_dataloader
from bhajan_gpt.bpe import BPETokenizer
from bhajan_gpt.corpus import DatasetSplit, load_bhajans, split_corpus
from bhajan_gpt.model import BhajanGPT, preset_config
from bhajan_gpt.pretraining import (
    PretrainingConfig,
    cosine_lr,
    evaluate_loss,
    load_checkpoint,
    pretrain,
    resolve_runtime_precision,
    save_checkpoint,
)
from bhajan_gpt.pretraining import main as pretraining_main
from bhajan_gpt.tokenizer import CharTokenizer, Tokenizer

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bhajans_sample.jsonl"


def _fixture_splits_and_char_tokenizer() -> tuple[DatasetSplit, CharTokenizer, list[str]]:
    bhajans = load_bhajans(FIXTURE_PATH)
    split = split_corpus(bhajans, val_ratio=0.34, seed=42)
    texts = [format_bhajan(b) for b in bhajans]
    return split, CharTokenizer.train(texts), texts


def test_cosine_lr_follows_linear_warmup_and_cosine_decay_bounds() -> None:
    """cosine_lr ramps linearly through warmup, decays along a cosine curve, and clamps."""
    kwargs = dict(max_lr=1e-2, min_lr=1e-3, warmup_steps=4, total_steps=12)

    assert cosine_lr(0, **kwargs) == pytest.approx(0.0025)
    assert cosine_lr(1, **kwargs) == pytest.approx(0.0050)
    assert cosine_lr(3, **kwargs) == pytest.approx(0.01)
    assert cosine_lr(7, **kwargs) == pytest.approx(0.0055)
    assert cosine_lr(11, **kwargs) == pytest.approx(0.001)
    assert cosine_lr(20, **kwargs) == pytest.approx(0.001)

    # Without warmup: starts at max_lr and ends at min_lr.
    assert cosine_lr(0, max_lr=1e-2, min_lr=1e-3, warmup_steps=0, total_steps=5) == pytest.approx(
        1e-2
    )
    assert cosine_lr(4, max_lr=1e-2, min_lr=1e-3, warmup_steps=0, total_steps=5) == pytest.approx(
        1e-3
    )

    # Short run with warmup_steps > total_steps: reaches max_lr at final step and clamps after.
    assert cosine_lr(4, max_lr=1e-2, min_lr=1e-3, warmup_steps=10, total_steps=5) == pytest.approx(
        1e-2
    )
    assert cosine_lr(5, max_lr=1e-2, min_lr=1e-3, warmup_steps=10, total_steps=5) == pytest.approx(
        1e-3
    )

    with pytest.raises(ValueError):
        cosine_lr(-1, **kwargs)
    with pytest.raises(ValueError):
        cosine_lr(0, max_lr=1e-3, min_lr=1e-2, warmup_steps=1, total_steps=5)
    with pytest.raises(ValueError):
        cosine_lr(0, max_lr=1e-2, min_lr=1e-3, warmup_steps=1, total_steps=0)


def test_evaluate_loss_returns_finite_perplexity_and_preserves_training_mode() -> None:
    """evaluate_loss disables dropout deterministically and restores prior training mode."""
    split, tokenizer, _ = _fixture_splits_and_char_tokenizer()
    val_loader = make_dataloader(
        encode_bhajans(split.val, tokenizer),
        context_length=16,
        batch_size=2,
        shuffle=False,
    )

    torch.manual_seed(0)
    model = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size, dropout=0.25))
    model.train()

    loss_a, ppl_a = evaluate_loss(model, val_loader)
    assert model.training is True
    loss_b, ppl_b = evaluate_loss(model, val_loader)

    assert math.isfinite(loss_a) and loss_a > 0.0
    assert ppl_a == pytest.approx(math.exp(loss_a))
    assert loss_a == pytest.approx(loss_b)
    assert ppl_a == pytest.approx(ppl_b)


def test_pretrain_decreases_loss_reports_val_perplexity_and_clips_gradients() -> None:
    """Pretraining tiny-cpu on the 3-Bhajan Test Fixture reduces loss, logs ppl, and clips grads."""
    split, tokenizer, _ = _fixture_splits_and_char_tokenizer()

    train_loader = make_dataloader(
        encode_bhajans(split.train, tokenizer),
        context_length=16,
        batch_size=4,
        shuffle=True,
        seed=42,
    )
    train_eval_loader = make_dataloader(
        encode_bhajans(split.train, tokenizer),
        context_length=16,
        batch_size=4,
        shuffle=False,
    )
    val_loader = make_dataloader(
        encode_bhajans(split.val, tokenizer),
        context_length=16,
        batch_size=4,
        shuffle=False,
    )

    torch.manual_seed(42)
    model = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size))
    initial_train_loss, _ = evaluate_loss(model, train_eval_loader)

    cfg = PretrainingConfig(
        steps=24,
        max_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=4,
        weight_decay=0.01,
        max_grad_norm=1.0,
        eval_interval=8,
        seed=42,
    )

    result = pretrain(model, train_loader, val_loader, config=cfg)
    final_train_loss, _ = evaluate_loss(model, train_eval_loader)

    assert result.step == 24
    assert len(result.train_losses) == 24
    assert all(math.isfinite(loss) for loss in result.train_losses)
    assert final_train_loss < initial_train_loss - 0.3
    assert sum(result.train_losses[-4:]) / 4 < sum(result.train_losses[:4]) / 4

    assert [snap.step for snap in result.eval_history] == [8, 16, 24]
    for snap in result.eval_history:
        assert math.isfinite(snap.val_loss) and snap.val_loss > 0.0
        assert snap.perplexity == pytest.approx(math.exp(snap.val_loss))

    assert result.final_lr == pytest.approx(
        cosine_lr(23, max_lr=1e-3, min_lr=1e-4, warmup_steps=4, total_steps=24)
    )

    # Verify max_grad_norm actively bounds parameter updates on identical init + batch.
    torch.manual_seed(99)
    model_clipped = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size))
    torch.manual_seed(99)
    model_loose = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size))
    init_weights = [p.detach().clone() for p in model_clipped.parameters()]

    pretrain(
        model_clipped,
        train_eval_loader,
        config=PretrainingConfig(steps=1, max_lr=1e-2, warmup_steps=0, max_grad_norm=1e-12),
    )
    pretrain(
        model_loose,
        train_eval_loader,
        config=PretrainingConfig(steps=1, max_lr=1e-2, warmup_steps=0, max_grad_norm=100.0),
    )
    delta_clipped = sum(
        (p.detach() - w).norm().item()
        for p, w in zip(model_clipped.parameters(), init_weights, strict=True)
    )
    delta_loose = sum(
        (p.detach() - w).norm().item()
        for p, w in zip(model_loose.parameters(), init_weights, strict=True)
    )
    assert delta_clipped < delta_loose * 0.05

    with pytest.raises(ValueError):
        PretrainingConfig(steps=0)
    with pytest.raises(ValueError):
        PretrainingConfig(max_grad_norm=0.0)
    with pytest.raises(ValueError):
        PretrainingConfig(eval_interval=0)


def test_checkpoint_roundtrip_restores_weights_metadata_and_both_tokenizers(
    tmp_path: Path,
) -> None:
    """Checkpoint reload restores exact logits, metadata, optimizer state, and Tokenizer."""
    bhajans = load_bhajans(FIXTURE_PATH)
    texts = [format_bhajan(b) for b in bhajans]
    sample_text = texts[0]

    tokenizers: list[tuple[str, Tokenizer]] = [
        ("char", CharTokenizer.train(texts)),
        ("bpe", BPETokenizer.train(texts, vocab_size=340)),
    ]

    for label, tokenizer in tokenizers:
        train_loader = make_dataloader(
            encode_bhajans(bhajans, tokenizer),
            context_length=16,
            batch_size=2,
            shuffle=False,
        )
        torch.manual_seed(7)
        model = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size))
        ckpt_path = tmp_path / f"{label}_ckpt.pt"

        pretrain(
            model,
            train_loader,
            config=PretrainingConfig(steps=6, warmup_steps=2, eval_interval=None, seed=7),
            tokenizer=tokenizer,
            checkpoint_path=ckpt_path,
        )

        probe = torch.tensor([tokenizer.encode(sample_text)[:12]], dtype=torch.long)
        model.eval()
        with torch.no_grad():
            logits_before, _ = model(probe)

        loaded = load_checkpoint(ckpt_path)
        assert loaded.step == 6
        assert loaded.config == model.config
        assert loaded.config.preset == "tiny-cpu"
        assert loaded.config.architecture_mode == "classic"
        assert loaded.model.config == model.config
        assert loaded.model.lm_head.weight is loaded.model.tok_emb.weight
        assert loaded.optimizer_state_dict["state"]
        assert loaded.tokenizer.vocab_size == tokenizer.vocab_size
        assert loaded.tokenizer.encode(sample_text) == tokenizer.encode(sample_text)
        assert loaded.tokenizer.decode(loaded.tokenizer.encode(sample_text)) == sample_text

        loaded.model.eval()
        with torch.no_grad():
            logits_after, _ = loaded.model(probe)
        assert torch.equal(logits_before, logits_after)

    # Direct save_checkpoint with a standard 1-group AdamW must resume cleanly in pretrain().
    char_tok = CharTokenizer.train(texts)
    direct_model = BhajanGPT(preset_config("tiny-cpu", vocab_size=char_tok.vocab_size))
    direct_opt = torch.optim.AdamW(direct_model.parameters(), lr=1e-3)
    direct_path = tmp_path / "direct.pt"
    save_checkpoint(
        direct_path, model=direct_model, optimizer=direct_opt, step=2, tokenizer=char_tok
    )
    direct_loader = make_dataloader(
        encode_bhajans(bhajans, char_tok), context_length=16, batch_size=2, shuffle=False
    )
    resumed = pretrain(
        BhajanGPT(preset_config("tiny-cpu", vocab_size=char_tok.vocab_size)),
        direct_loader,
        config=PretrainingConfig(steps=4, warmup_steps=1, eval_interval=None),
        resume_from=direct_path,
    )
    assert resumed.step == 4

    # Mismatched Tokenizer vocab_size is rejected on save.
    wrong_tok = BPETokenizer.train(texts, vocab_size=340)
    with pytest.raises(ValueError, match="vocab_size"):
        save_checkpoint(
            tmp_path / "bad.pt",
            model=direct_model,
            optimizer=direct_opt,
            step=1,
            tokenizer=wrong_tok,
        )


def test_pretrain_resumes_identically_to_uninterrupted_run(tmp_path: Path) -> None:
    """Resuming from a mid-run checkpoint matches uninterrupted Pretraining step-for-step."""
    split, tokenizer, _ = _fixture_splits_and_char_tokenizer()
    train_tokens = encode_bhajans(split.train, tokenizer)
    val_tokens = encode_bhajans(split.val, tokenizer)

    def make_loaders() -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
        return (
            make_dataloader(train_tokens, context_length=16, batch_size=4, shuffle=False),
            make_dataloader(val_tokens, context_length=16, batch_size=4, shuffle=False),
        )

    # Uninterrupted 12-step baseline.
    torch.manual_seed(11)
    model_full = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size, dropout=0.1))
    tr_full, va_full = make_loaders()
    res_full = pretrain(
        model_full,
        tr_full,
        va_full,
        config=PretrainingConfig(
            steps=12, schedule_steps=12, warmup_steps=3, eval_interval=4, seed=11
        ),
    )

    # Split run: 0..6 saved, then resumed 6..12 on the exact same 12-step schedule.
    ckpt_path = tmp_path / "resume_ckpt.pt"
    torch.manual_seed(11)
    model_p1 = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size, dropout=0.1))
    tr_p1, va_p1 = make_loaders()
    res_p1 = pretrain(
        model_p1,
        tr_p1,
        va_p1,
        config=PretrainingConfig(
            steps=6, schedule_steps=12, warmup_steps=3, eval_interval=4, seed=11
        ),
        tokenizer=tokenizer,
        checkpoint_path=ckpt_path,
    )
    assert res_p1.step == 6

    model_p2 = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size, dropout=0.1))
    tr_p2, va_p2 = make_loaders()
    res_p2 = pretrain(
        model_p2,
        tr_p2,
        va_p2,
        config=PretrainingConfig(
            steps=12, schedule_steps=12, warmup_steps=3, eval_interval=4, seed=11
        ),
        tokenizer=tokenizer,
        checkpoint_path=ckpt_path,
        resume_from=ckpt_path,
    )

    assert res_p2.step == 12
    assert len(res_p2.train_losses) == 6
    assert res_p1.train_losses + res_p2.train_losses == pytest.approx(
        res_full.train_losses, abs=1e-6
    )
    assert res_p2.final_lr == pytest.approx(res_full.final_lr)
    assert [snap.step for snap in res_p2.eval_history] == [8, 12]
    for p_resumed, p_full in zip(model_p2.parameters(), model_full.parameters(), strict=True):
        assert torch.allclose(p_resumed, p_full, atol=1e-6)

    reloaded = load_checkpoint(ckpt_path)
    assert reloaded.step == 12

    # Resuming at/past target steps or with a mismatched Tokenizer fails loudly.
    with pytest.raises(ValueError, match="already at step"):
        pretrain(
            model_p2,
            tr_p2,
            config=PretrainingConfig(steps=12, warmup_steps=3, eval_interval=None),
            resume_from=ckpt_path,
        )

    other_tok = CharTokenizer(chars=sorted(set("अआइईउऊ")))
    with pytest.raises(ValueError, match="Tokenizer"):
        pretrain(
            model_p2,
            tr_p2,
            config=PretrainingConfig(steps=14, warmup_steps=3, eval_interval=None),
            tokenizer=other_tok,
            resume_from=ckpt_path,
        )


def test_pretraining_cli_runs_end_to_end_and_saves_reloadable_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """python -m bhajan_gpt.pretraining runs CPU Pretraining, saves a checkpoint, and samples."""
    ckpt_path = tmp_path / "cli_ckpt.pt"
    exit_code = pretraining_main(
        [
            "--corpus",
            str(FIXTURE_PATH),
            "--steps",
            "6",
            "--eval-interval",
            "3",
            "--batch-size",
            "2",
            "--checkpoint",
            str(ckpt_path),
            "--max-new-tokens",
            "12",
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0
    assert ckpt_path.exists()

    loaded = load_checkpoint(ckpt_path)
    assert loaded.step == 6
    assert loaded.config.preset == "tiny-cpu"

    out = capsys.readouterr().out
    assert "step=6" in out
    assert "val_ppl=" in out
    assert "Generated:" in out


def test_resolve_runtime_precision_selects_cpu_fp32_and_cuda_mixed_precision() -> None:
    """CPU always uses fp32; CUDA T4 auto-picks fp16+GradScaler; bf16-capable CUDA picks bf16."""
    # Local CPU: auto and explicit mixed modes safely resolve to fp32 without GradScaler.
    for requested in ("auto", "fp32", "fp16", "bf16"):
        rt = resolve_runtime_precision(
            device="auto", precision=requested, cuda_available=False, bf16_supported=False
        )
        assert rt.device == torch.device("cpu")
        assert rt.precision == "fp32"
        assert rt.autocast_dtype is None
        assert rt.use_grad_scaler is False

    # Colab T4 (CUDA without bf16): auto picks fp16 + GradScaler.
    t4_auto = resolve_runtime_precision(
        device="auto", precision="auto", cuda_available=True, bf16_supported=False
    )
    assert t4_auto.device == torch.device("cuda")
    assert t4_auto.precision == "fp16"
    assert t4_auto.autocast_dtype is torch.float16
    assert t4_auto.use_grad_scaler is True

    # Ampere+ GPU (CUDA with bf16): auto picks bf16 without GradScaler.
    ampere_auto = resolve_runtime_precision(
        device="auto", precision="auto", cuda_available=True, bf16_supported=True
    )
    assert ampere_auto.device == torch.device("cuda")
    assert ampere_auto.precision == "bf16"
    assert ampere_auto.autocast_dtype is torch.bfloat16
    assert ampere_auto.use_grad_scaler is False

    # Explicit CUDA fp32 disables autocast and scaler.
    cuda_fp32 = resolve_runtime_precision(
        device="cuda", precision="fp32", cuda_available=True, bf16_supported=False
    )
    assert cuda_fp32.device == torch.device("cuda")
    assert cuda_fp32.precision == "fp32"
    assert cuda_fp32.autocast_dtype is None
    assert cuda_fp32.use_grad_scaler is False

    # Invalid precision or requesting CUDA when unavailable raises ValueError.
    with pytest.raises(ValueError, match="precision"):
        resolve_runtime_precision(device="cpu", precision="int8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CUDA"):
        resolve_runtime_precision(device="cuda", precision="auto", cuda_available=False)


def test_pretrain_supports_precision_periodic_checkpoints_and_metrics_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Trainer uses CPU fp32 cleanly, persists scaler state, checkpoints, and logs metrics."""
    with pytest.raises(ValueError, match="precision"):
        PretrainingConfig(precision="int8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="checkpoint_interval"):
        PretrainingConfig(checkpoint_interval=0)

    # Verify optional GradScaler state_dict round-trips safely under weights_only=True.
    split, char_tok, _ = _fixture_splits_and_char_tokenizer()
    model = BhajanGPT(preset_config("tiny-cpu", vocab_size=char_tok.vocab_size))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    fake_scaler_state = {
        "scale": 65536.0,
        "growth_factor": 2.0,
        "backoff_factor": 0.5,
        "growth_interval": 2000,
        "_growth_tracker": 0,
    }
    scaler_ckpt = tmp_path / "with_scaler.pt"
    save_checkpoint(
        scaler_ckpt,
        model=model,
        optimizer=opt,
        step=5,
        tokenizer=char_tok,
        scaler_state_dict=fake_scaler_state,
    )
    loaded_scaler = load_checkpoint(scaler_ckpt)
    assert loaded_scaler.scaler_state_dict == fake_scaler_state

    # Verify CLI with BPE, --device cpu, --precision auto, periodic checkpoints, and resume metrics.
    ckpt_path = tmp_path / "bpe_gpu_runner.pt"
    metrics_path = tmp_path / "metrics.json"
    common_args = [
        "--corpus",
        str(FIXTURE_PATH),
        "--tokenizer",
        "bpe",
        "--vocab-size",
        "340",
        "--preset",
        "tiny-cpu",
        "--device",
        "cpu",
        "--precision",
        "auto",
        "--eval-interval",
        "3",
        "--checkpoint-interval",
        "3",
        "--batch-size",
        "2",
        "--checkpoint",
        str(ckpt_path),
        "--metrics-out",
        str(metrics_path),
        "--max-new-tokens",
        "10",
        "--seed",
        "42",
    ]
    assert pretraining_main([*common_args, "--steps", "3"]) == 0
    assert ckpt_path.exists() and metrics_path.exists()

    # Resuming to step 6 preserves prior steps 1..3 in metrics.json instead of overwriting.
    assert (
        pretraining_main([*common_args, "--steps", "6", "--resume-from", str(ckpt_path)]) == 0
    )

    loaded = load_checkpoint(ckpt_path)
    assert loaded.step == 6
    assert isinstance(loaded.tokenizer, BPETokenizer)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["step"] == 6
    assert metrics["preset"] == "tiny-cpu"
    assert metrics["device"] == "cpu"
    assert metrics["precision"] == "fp32"
    assert len(metrics["train_losses"]) == 6
    assert [row["step"] for row in metrics["eval_history"]] == [3, 6]
    assert all(math.isfinite(row["perplexity"]) for row in metrics["eval_history"])

    out = capsys.readouterr().out
    assert "precision=fp32" in out


def test_colab_t4_notebook_is_thin_orchestration_only() -> None:
    """Thin Colab T4 notebook only orchestrates Drive/repo/install/CLI with zero duplicated code."""
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_t4_pretraining.ipynb"
    assert nb_path.exists(), f"Missing Colab runner notebook: {nb_path}"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5

    code_source = "\n".join(
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    )
    for required in (
        "including_emulation=False",
        "drive.mount",
        "prajwal4518/bhajan-gpt",
        "pip install --no-deps /content/bhajan-gpt",
        "bhajan_gpt.pretraining",
        '"--preset", "bhajan-gpu"',
        '"--tokenizer", "bpe"',
        '"--precision", "auto"',
        "--checkpoint-interval",
        "load_checkpoint",
        "generate_text",
    ):
        assert required in code_source, f"Notebook missing required orchestration step: {required}"

    for forbidden in (
        "class BhajanGPT",
        "class CausalSelfAttention",
        "class BPETokenizer",
        "class CharTokenizer",
        "def pretrain(",
        "def cosine_lr(",
        "def generate(",
    ):
        assert forbidden not in code_source, f"Notebook duplicates package code: {forbidden}"
