"""Tests at the Language Model Lifecycle seam for classic GPT-2 (bhajan_gpt.model)."""

import math
from pathlib import Path

import pytest
import torch

from bhajan_gpt.batching import encode_bhajans, format_bhajan, make_dataloader
from bhajan_gpt.bpe import BPETokenizer
from bhajan_gpt.corpus import load_bhajans, split_corpus
from bhajan_gpt.model import BhajanGPT, GPTConfig, preset_config
from bhajan_gpt.tokenizer import CharTokenizer

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bhajans_sample.jsonl"


def test_presets_instantiate_with_weight_tying_and_expected_param_budgets() -> None:
    """Named tiny-cpu and bhajan-gpu Model Presets enforce weight tying and param budgets."""
    tiny_cfg = preset_config("tiny-cpu", vocab_size=2048)
    tiny_model = BhajanGPT(tiny_cfg)
    assert tiny_model.lm_head.weight is tiny_model.tok_emb.weight
    assert 100_000 <= tiny_model.num_parameters() <= 400_000

    gpu_cfg = preset_config("bhajan-gpu", vocab_size=2048)
    gpu_model = BhajanGPT(gpu_cfg)
    assert gpu_model.lm_head.weight is gpu_model.tok_emb.weight
    assert 3_000_000 <= gpu_model.num_parameters() <= 6_000_000
    gpu_logits, _ = gpu_model(torch.randint(0, 2048, (1, 4)))
    assert gpu_logits.shape == (1, 4, 2048) and torch.isfinite(gpu_logits).all()

    with pytest.raises(ValueError, match="Model Preset"):
        preset_config("invalid", vocab_size=64)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Model Preset"):
        GPTConfig(
            vocab_size=64,
            context_length=16,
            n_layers=1,
            n_heads=2,
            d_model=16,
            preset="bogus",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="divisible"):
        GPTConfig(vocab_size=64, context_length=16, n_layers=1, n_heads=3, d_model=64)


def test_bhajan_gpt_forward_returns_logits_shape_and_guards_invalid_inputs() -> None:
    """BhajanGPT maps (B, T) -> (B, T, V), checks ln(V) loss, and rejects bad shapes."""
    torch.manual_seed(0)
    cfg = preset_config("tiny-cpu", vocab_size=65)
    model = BhajanGPT(cfg)
    model.eval()

    token_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))

    logits_only, no_loss = model(token_ids)
    assert logits_only.shape == (2, 16, 65)
    assert no_loss is None

    logits, loss = model(token_ids, targets)
    assert logits.shape == (2, 16, 65)
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)
    assert abs(loss.item() - math.log(65)) < 0.3

    with pytest.raises(ValueError, match="context_length"):
        model(torch.randint(0, cfg.vocab_size, (1, cfg.context_length + 1)))

    with pytest.raises(ValueError, match="batch"):
        model(torch.empty((0, 4), dtype=torch.long))

    with pytest.raises(ValueError, match="targets"):
        model(token_ids, torch.randint(0, cfg.vocab_size, (4, 8)))


def test_bhajan_gpt_is_strictly_causal_and_mixes_past_context() -> None:
    """Perturbing any future token never alters earlier logits, while affecting later positions."""
    torch.manual_seed(42)
    cfg = preset_config("tiny-cpu", vocab_size=64)
    model = BhajanGPT(cfg)
    model.eval()

    x_base = torch.randint(0, cfg.vocab_size, (2, 12))
    logits_base, _ = model(x_base)

    for pivot in (1, 6, 11):
        x_perturbed = x_base.clone()
        x_perturbed[:, pivot] = (x_base[:, pivot] + 1) % cfg.vocab_size
        logits_perturbed, _ = model(x_perturbed)

        assert torch.allclose(
            logits_base[:, :pivot, :], logits_perturbed[:, :pivot, :], atol=1e-6
        )
        if pivot < x_base.size(1) - 1:
            assert not torch.allclose(
                logits_base[:, pivot + 1 :, :], logits_perturbed[:, pivot + 1 :, :], atol=1e-5
            )


def test_bhajan_gpt_runs_end_to_end_with_dataset_split_and_both_tokenizers() -> None:
    """End-to-end CPU check: DatasetSplit -> Char/BPE Tokenizer -> DataLoader -> BhajanGPT."""
    bhajans = load_bhajans(FIXTURE_PATH)
    split = split_corpus(bhajans, val_ratio=0.34, seed=42)
    texts = [format_bhajan(b) for b in bhajans]

    for tokenizer in (CharTokenizer.train(texts), BPETokenizer.train(texts, vocab_size=360)):
        token_ids = encode_bhajans(split.train, tokenizer)
        loader = make_dataloader(token_ids, context_length=16, batch_size=2, shuffle=False)
        x_batch, y_batch = next(iter(loader))

        cfg = preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size)
        model = BhajanGPT(cfg)
        logits, loss = model(x_batch, y_batch)

        assert logits.shape == (2, 16, tokenizer.vocab_size)
        assert loss is not None and torch.isfinite(loss)

        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
