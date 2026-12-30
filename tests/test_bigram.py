"""Tests at the Bigram baseline seam (bhajan_gpt.bigram)."""

import math
from pathlib import Path

import pytest
import torch

from bhajan_gpt.bigram import BigramLanguageModel, main, train_bigram
from bhajan_gpt.corpus import load_bhajans
from bhajan_gpt.tokenizer import CharTokenizer

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bhajans_sample.jsonl"


def test_bigram_forward_returns_expected_logit_shape_and_untrained_loss_near_ln_v() -> None:
    """Bigram forward maps (B, T) -> (B, T, V) logits with step-0 loss near ln(V)."""
    torch.manual_seed(0)
    vocab_size = 65
    model = BigramLanguageModel(vocab_size=vocab_size)

    idx = torch.randint(0, vocab_size, (2, 8))
    targets = torch.randint(0, vocab_size, (2, 8))

    logits_only, no_loss = model(idx)
    assert logits_only.shape == (2, 8, vocab_size)
    assert no_loss is None

    logits, loss = model(idx, targets)
    assert logits.shape == (2, 8, vocab_size)
    assert loss is not None
    assert loss.ndim == 0
    assert abs(loss.item() - math.log(vocab_size)) < 0.2


def test_train_bigram_lowers_loss_and_generates_devanagari_on_test_fixture() -> None:
    """Bigram trains on the 3-Bhajan Test Fixture on CPU, lowers loss, and decodes output."""
    bhajans = load_bhajans(FIXTURE_PATH)
    bhajan_texts = [
        "\n".join(filter(None, [b.title, b.chorus, *b.stanzas]))
        for b in bhajans
    ]
    corpus_text = "<|endoftext|>".join(bhajan_texts) + "<|endoftext|>"
    tokenizer = CharTokenizer.train([corpus_text])

    model, losses = train_bigram(corpus_text, tokenizer, steps=150, lr=1e-1, seed=42)

    assert len(losses) == 150
    assert abs(losses[0] - math.log(tokenizer.vocab_size)) < 0.5
    assert losses[-1] < losses[0] * 0.6

    prompt_ids = tokenizer.encode("ए")
    start = torch.tensor([prompt_ids], dtype=torch.long)

    gen_a = torch.Generator().manual_seed(7)
    gen_b = torch.Generator().manual_seed(7)
    out_a = model.generate(start, max_new_tokens=40, generator=gen_a)
    out_b = model.generate(start, max_new_tokens=40, generator=gen_b)

    assert out_a.shape == (1, len(prompt_ids) + 40)
    assert torch.equal(out_a, out_b)

    decoded = tokenizer.decode(out_a[0].tolist())
    assert decoded.startswith("ए")
    generated_tail = decoded[len("ए") :]
    assert any("\u0900" <= ch <= "\u097f" for ch in generated_tail)

    with pytest.raises(ValueError, match="shape"):
        model.generate(torch.empty((0, 1), dtype=torch.long), max_new_tokens=5)


def test_bigram_cli_trains_and_prints_devanagari_sample(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI entrypoint trains Bigram on the Test Fixture and prints loss & Devanagari output."""
    exit_code = main(
        [
            "--corpus",
            str(FIXTURE_PATH),
            "--steps",
            "60",
            "--max-new-tokens",
            "20",
            "--seed",
            "42",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "ln(V)=" in captured
    assert "Generated:" in captured
