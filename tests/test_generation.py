"""Tests at the Language Model Lifecycle seam for autoregressive decoding."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from bhajan_gpt.batching import format_bhajan
from bhajan_gpt.corpus import load_bhajans
from bhajan_gpt.generation import generate, generate_text
from bhajan_gpt.model import BhajanGPT, GPTConfig, preset_config
from bhajan_gpt.tokenizer import CharTokenizer

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bhajans_sample.jsonl"


def test_generate_is_deterministic_under_fixed_seed_and_respects_greedy_mode() -> None:
    """Fixed seeds are deterministic, greedy matches temperature=0, and mode is restored."""
    torch.manual_seed(0)
    model = BhajanGPT(preset_config("tiny-cpu", vocab_size=48, dropout=0.2))
    model.train()
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    out_a = generate(model, prompt, max_new_tokens=10, temperature=0.9, seed=123)
    assert model.training is True
    out_b = generate(model, prompt, max_new_tokens=10, temperature=0.9, seed=123)
    out_other = generate(model, prompt, max_new_tokens=10, temperature=0.9, seed=999)

    assert out_a.shape == (1, 14)
    assert torch.equal(out_a, out_b)
    assert not torch.equal(out_a, out_other)

    greedy_a = generate(model, prompt, max_new_tokens=8, greedy=True, seed=1)
    greedy_b = generate(model, prompt, max_new_tokens=8, temperature=0.0, seed=999)
    assert torch.equal(greedy_a, greedy_b)


def test_generate_crops_to_context_window_when_output_exceeds_context_length() -> None:
    """Autoregressive decoding crops input history to context_length instead of failing."""
    torch.manual_seed(1)
    cfg = GPTConfig(vocab_size=32, context_length=8, n_layers=1, n_heads=2, d_model=16)
    model = BhajanGPT(cfg)
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)

    out = generate(model, prompt, max_new_tokens=10, greedy=True)
    assert out.shape == (1, 16)
    assert torch.equal(out[:, :6], prompt)


def test_generate_enforces_top_k_top_p_and_temperature_controls() -> None:
    """top_k and top_p restrict sampled candidates and temperature scales output diversity."""
    torch.manual_seed(5)
    model = BhajanGPT(preset_config("tiny-cpu", vocab_size=40))
    model.eval()
    prompt = torch.tensor([[3, 7, 11, 15]], dtype=torch.long)

    with torch.no_grad():
        step0_logits, _ = model(prompt)
    next_logits = step0_logits[0, -1]

    # top_k=2 must only ever emit the top 2 token IDs.
    top2_ids = set(torch.topk(next_logits, k=2).indices.tolist())
    sampled_top_k = {
        int(generate(model, prompt, max_new_tokens=1, temperature=1.0, top_k=2, seed=s)[0, -1])
        for s in range(30)
    }
    assert sampled_top_k.issubset(top2_ids)

    # Exact top_p nucleus boundary includes the minimal set whose cumulative probability >= top_p.
    argmax_id = int(torch.argmax(next_logits).item())
    probs = F.softmax(next_logits, dim=-1)
    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    exact_top3_p = float(sorted_probs[:3].sum().item())
    expected_nucleus = set(sorted_ids[:3].tolist())

    sampled_tiny_p = {
        int(generate(model, prompt, max_new_tokens=1, temperature=1.0, top_p=1e-6, seed=s)[0, -1])
        for s in range(15)
    }
    assert sampled_tiny_p == {argmax_id}

    sampled_nucleus = {
        int(
            generate(model, prompt, max_new_tokens=1, temperature=1.0, top_p=exact_top3_p, seed=s)[
                0, -1
            ]
        )
        for s in range(40)
    }
    assert sampled_nucleus.issubset(expected_nucleus)

    # Tiny positive temperature stays numerically stable (no inf/NaN) and collapses onto argmax.
    tiny_temp = generate(model, prompt, max_new_tokens=1, temperature=1e-39, seed=0)
    assert int(tiny_temp[0, -1].item()) == argmax_id

    low_temp = {
        int(generate(model, prompt, max_new_tokens=1, temperature=0.01, seed=s)[0, -1])
        for s in range(20)
    }
    high_temp = {
        int(generate(model, prompt, max_new_tokens=1, temperature=2.0, seed=s)[0, -1])
        for s in range(20)
    }
    assert low_temp == {argmax_id}
    assert len(high_temp) > len(low_temp)


def test_generate_freezes_finished_rows_for_multi_batch_stop_tokens() -> None:
    """In batched decoding (B > 1), rows that hit a stop token freeze while other rows continue."""
    torch.manual_seed(12)
    model = BhajanGPT(preset_config("tiny-cpu", vocab_size=40))
    row0 = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    row1 = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
    row0_stop = int(generate(model, row0, max_new_tokens=1, greedy=True)[0, -1].item())
    row1_next = int(generate(model, row1, max_new_tokens=1, greedy=True)[0, -1].item())
    assert row0_stop != row1_next

    batched = torch.cat((row0, row1), dim=0)
    out = generate(
        model,
        batched,
        max_new_tokens=5,
        greedy=True,
        stop_token_ids=(row0_stop,),
    )
    assert out.shape == (2, 9)
    # Row 0 hit stop token on step 1 and stays frozen at row0_stop for all subsequent steps.
    assert out[0, 4:].tolist() == [row0_stop] * 5
    # Row 1 kept generating normally without prematurely stopping.
    assert int(out[1, 4].item()) == row1_next


def test_generate_and_generate_text_handle_stop_tokens_and_invalid_args() -> None:
    """Stop tokens end decoding early, generate_text returns Devanagari, and bad args fail."""
    bhajans = load_bhajans(FIXTURE_PATH)
    texts = [format_bhajan(b) for b in bhajans]
    tokenizer = CharTokenizer.train(texts)
    torch.manual_seed(9)
    model = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size))

    prompt_text = texts[0][:6]
    prompt_ids = torch.tensor([tokenizer.encode(prompt_text)], dtype=torch.long)

    first_next_id = int(generate(model, prompt_ids, max_new_tokens=1, greedy=True)[0, -1].item())
    stopped_ids = generate(
        model,
        prompt_ids,
        max_new_tokens=10,
        greedy=True,
        stop_token_ids=(first_next_id,),
    )
    assert stopped_ids.shape == (1, prompt_ids.size(1) + 1)
    assert int(stopped_ids[0, -1].item()) == first_next_id

    stop_str = tokenizer.decode([first_next_id])
    stopped_text = generate_text(
        model,
        tokenizer,
        prompt_text,
        max_new_tokens=10,
        greedy=True,
        stop_tokens=(stop_str,),
    )
    assert stopped_text == prompt_text

    full_text = generate_text(
        model,
        tokenizer,
        prompt_text,
        max_new_tokens=6,
        greedy=True,
        stop_tokens=(),
    )
    assert full_text.startswith(prompt_text)
    assert len(full_text) > len(prompt_text)

    with pytest.raises(ValueError):
        generate(model, prompt_ids, max_new_tokens=-1)
    with pytest.raises(ValueError):
        generate(model, prompt_ids, max_new_tokens=4, temperature=-0.1)
    with pytest.raises(ValueError):
        generate(model, prompt_ids, max_new_tokens=4, temperature=float("nan"))
    with pytest.raises(ValueError):
        generate(model, prompt_ids, max_new_tokens=4, temperature=float("inf"))
    with pytest.raises(ValueError):
        generate(model, prompt_ids, max_new_tokens=4, top_k=0)
    with pytest.raises(ValueError):
        generate(model, prompt_ids, max_new_tokens=4, top_p=0.0)
    with pytest.raises(ValueError):
        generate(model, prompt_ids, max_new_tokens=4, top_p=float("nan"))
    with pytest.raises(ValueError):
        generate(model, prompt_ids, max_new_tokens=4, top_p=1.5)
    with pytest.raises(ValueError):
        generate(model, torch.empty((1, 0), dtype=torch.long), max_new_tokens=4)
