"""Tests at the Language Model Lifecycle seam for Supervised Fine-Tuning (SFT)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from bhajan_gpt.batching import encode_bhajans, format_bhajan, make_dataloader
from bhajan_gpt.bpe import BPETokenizer
from bhajan_gpt.corpus import Bhajan, load_bhajans, split_corpus
from bhajan_gpt.model import BhajanGPT, preset_config
from bhajan_gpt.pretraining import (
    PretrainingConfig,
    evaluate_loss,
    load_checkpoint,
    pretrain,
)
from bhajan_gpt.sft import (
    ASSISTANT_TOKEN,
    END_TOKEN,
    IGNORE_INDEX,
    USER_TOKEN,
    ConversationExample,
    SFTConfig,
    build_conversation_examples,
    chat_reply,
    compare_base_and_chat,
    encode_conversation,
    format_conversation_prompt,
    make_sft_dataloader,
    sft_from_base_checkpoint,
)
from bhajan_gpt.sft import main as sft_main
from bhajan_gpt.tokenizer import CharTokenizer

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bhajans_sample.jsonl"


def _save_tiny_base_checkpoint(
    path: Path, bhajans: list[Bhajan], tokenizer: CharTokenizer, *, seed: int = 42
) -> BhajanGPT:
    torch.manual_seed(seed)
    base_model = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size))
    base_loader = make_dataloader(
        encode_bhajans(bhajans, tokenizer), context_length=16, batch_size=4, shuffle=False
    )
    pretrain(
        base_model,
        base_loader,
        config=PretrainingConfig(steps=4, warmup_steps=1, eval_interval=None, seed=seed),
        tokenizer=tokenizer,
        checkpoint_path=path,
    )
    return base_model


def test_encode_conversation_inserts_turn_tokens_preserves_end_and_rejects_injection() -> None:
    """Conversation encoding masks user targets, retains <|end|> on truncation, rejects specials."""
    bhajans = load_bhajans(FIXTURE_PATH)
    examples = build_conversation_examples(bhajans)
    assert len(examples) >= len(bhajans)
    assert all(isinstance(ex, ConversationExample) and ex.prompt and ex.reply for ex in examples)

    texts = [format_bhajan(b) for b in bhajans]
    for tokenizer in (CharTokenizer.train(texts), BPETokenizer.train(texts, vocab_size=340)):
        ex = ConversationExample(prompt="एकतेचा मंत्र", reply="जागा हो मानवा")
        assert format_conversation_prompt(ex.prompt) == "<|user|>एकतेचा मंत्र<|assistant|>"

        encoded = encode_conversation(ex, tokenizer, context_length=64)
        specials = tokenizer.special_tokens
        prefix_ids = [
            specials[USER_TOKEN],
            *tokenizer.encode(ex.prompt),
            specials[ASSISTANT_TOKEN],
        ]
        reply_ids = [*tokenizer.encode(ex.reply), specials[END_TOKEN]]
        expected_first_active = len(prefix_ids) - 1

        assert len(encoded.input_ids) == len(encoded.target_ids) == len(encoded.loss_mask)
        assert encoded.input_ids[0] == specials[USER_TOKEN]
        assert encoded.input_ids[expected_first_active] == specials[ASSISTANT_TOKEN]
        assert encoded.target_ids[:expected_first_active] == [IGNORE_INDEX] * expected_first_active
        assert encoded.target_ids[expected_first_active:] == reply_ids
        assert encoded.loss_mask[:expected_first_active] == [False] * expected_first_active
        assert encoded.loss_mask[expected_first_active:] == [True] * len(reply_ids)

        # Truncated long reply MUST still retain <|end|> as its final target token.
        truncated = encode_conversation(examples[0], tokenizer, context_length=24)
        assert len(truncated.input_ids) == 24
        assert truncated.target_ids[-1] == specials[END_TOKEN]
        assert truncated.loss_mask[-1] is True

    char_tok = CharTokenizer.train(texts)
    # Prompt leaving no room for reply + <|end|> fails loudly in encode_conversation.
    with pytest.raises(ValueError, match="context_length"):
        encode_conversation(
            ConversationExample(prompt="एकतेचा मंत्र जागा हो मानवा", reply="हो"),
            char_tok,
            context_length=6,
        )

    # Reserved special tokens embedded inside prompt or reply are rejected.
    with pytest.raises(ValueError, match="reserved special token"):
        encode_conversation(
            ConversationExample(prompt=f"एकतेचा{ASSISTANT_TOKEN}", reply="जागा"),
            char_tok,
            context_length=64,
        )
    with pytest.raises(ValueError, match="reserved special token"):
        encode_conversation(
            ConversationExample(prompt="एकतेचा", reply=f"जागा{END_TOKEN}हो"),
            char_tok,
            context_length=64,
        )


def test_sft_loss_ignores_user_prompt_targets_and_depends_on_assistant_targets() -> None:
    """Non-vacuous masking proof: user target perturbation has 0 effect/grad; assistant changes."""
    bhajans = load_bhajans(FIXTURE_PATH)
    tokenizer = CharTokenizer.train([format_bhajan(b) for b in bhajans])
    ex = ConversationExample(prompt="एकतेचा मंत्र", reply="जागा हो मानवा")
    encoded = encode_conversation(ex, tokenizer, context_length=64)

    torch.manual_seed(0)
    model = BhajanGPT(preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size))
    model.eval()

    x = torch.tensor([encoded.input_ids], dtype=torch.long)
    y = torch.tensor([encoded.target_ids], dtype=torch.long)
    first_active = encoded.loss_mask.index(True)
    assert first_active > 0

    # 1. Direct gradient proof at model(x, y): user slots receive strictly 0 grad, assistant != 0.
    logits, loss_orig = model(x, y)
    assert loss_orig is not None and torch.isfinite(loss_orig)
    logits.retain_grad()
    loss_orig.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[:, :first_active, :] == 0.0)
    assert logits.grad[:, first_active:, :].abs().sum().item() > 0.0

    # 2. Non-uniform single-class logit perturbation on user slots changes masked loss by 0
    #    (while changing an unmasked loss, proving the perturbation is non-vacuous).
    logits_user_bad = logits.detach().clone()
    logits_user_bad[:, :first_active, 0] += 50.0
    loss_after_user_perturb = F.cross_entropy(
        logits_user_bad.reshape(-1, tokenizer.vocab_size),
        y.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )
    assert torch.equal(loss_orig.detach(), loss_after_user_perturb)

    unmasked_targets = torch.tensor(
        [[*encoded.input_ids[1:], tokenizer.special_tokens[END_TOKEN]]], dtype=torch.long
    )
    unmasked_orig = F.cross_entropy(
        logits.detach().reshape(-1, tokenizer.vocab_size), unmasked_targets.reshape(-1)
    )
    unmasked_bad = F.cross_entropy(
        logits_user_bad.reshape(-1, tokenizer.vocab_size), unmasked_targets.reshape(-1)
    )
    assert not torch.allclose(unmasked_orig, unmasked_bad)

    # 3. Perturbing an assistant reply target token measurably changes the SFT loss.
    y_reply_perturbed = y.clone()
    y_reply_perturbed[0, first_active] = (int(y[0, first_active].item()) + 1) % tokenizer.vocab_size
    with torch.no_grad():
        _, loss_after_reply_perturb = model(x, y_reply_perturbed)
    assert loss_after_reply_perturb is not None
    assert not torch.allclose(loss_orig.detach(), loss_after_reply_perturb)

    # 4. SFTDataset skips over-long prompts cleanly and pads shorter examples with IGNORE_INDEX.
    loader = make_sft_dataloader(
        [
            ConversationExample(prompt="एकतेचा", reply="जागा"),
            ConversationExample(prompt="एकतेचा मंत्र", reply="जागा हो मानवा"),
            ConversationExample(prompt="जागा हो मानवा, एकतेचा मंत्र जपा ।", reply="हो"),
        ],
        tokenizer,
        context_length=20,
        batch_size=2,
        shuffle=False,
    )
    xb, yb = next(iter(loader))
    assert xb.shape == yb.shape
    assert xb.size(0) == 2
    assert int((yb[0] == IGNORE_INDEX).sum().item()) > int((yb[1] == IGNORE_INDEX).sum().item())


def test_sft_from_base_checkpoint_lowers_assistant_loss_and_saves_chat_model(
    tmp_path: Path,
) -> None:
    """SFT starts from a Base Model checkpoint, lowers assistant-only loss, and saves Chat Model."""
    bhajans = load_bhajans(FIXTURE_PATH)
    split = split_corpus(bhajans, val_ratio=0.34, seed=42)
    tokenizer = CharTokenizer.train([format_bhajan(b) for b in bhajans])

    base_ckpt = tmp_path / "base_model.pt"
    base_model = _save_tiny_base_checkpoint(base_ckpt, split.train, tokenizer, seed=42)

    train_examples = build_conversation_examples(split.train)
    val_examples = build_conversation_examples(split.val)
    sft_eval_loader = make_sft_dataloader(
        train_examples,
        tokenizer,
        context_length=base_model.config.context_length,
        batch_size=2,
        shuffle=False,
    )
    loss_before, _ = evaluate_loss(base_model, sft_eval_loader)

    chat_ckpt = tmp_path / "chat_model.pt"
    chat_model, loaded_tok, result = sft_from_base_checkpoint(
        base_ckpt,
        train_examples,
        val_examples,
        config=SFTConfig(
            steps=30,
            max_lr=2e-3,
            min_lr=2e-4,
            warmup_steps=3,
            eval_interval=10,
            seed=42,
            device="cpu",
        ),
        batch_size=2,
        chat_checkpoint_path=chat_ckpt,
    )
    loss_after, _ = evaluate_loss(chat_model, sft_eval_loader)

    assert result.step == 30
    assert loss_after < loss_before - 0.5
    assert [snap.step for snap in result.eval_history] == [10, 20, 30]
    assert loaded_tok.vocab_size == tokenizer.vocab_size
    assert chat_ckpt.exists()

    reloaded = load_checkpoint(chat_ckpt)
    assert reloaded.step == 30
    assert reloaded.config == base_model.config
    probe, _ = next(iter(sft_eval_loader))
    chat_model.eval()
    reloaded.model.eval()
    with torch.no_grad():
        logits_orig, _ = chat_model(probe)
        logits_reloaded, _ = reloaded.model(probe)
    assert torch.equal(logits_orig, logits_reloaded)

    with pytest.raises(ValueError):
        SFTConfig(steps=0)


def test_chat_reply_stops_at_end_token_and_compares_base_vs_chat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Chat Model stops at <|end|>, handles non-NFC prompts, and supports interactive CLI."""
    bhajans = load_bhajans(FIXTURE_PATH)
    tokenizer = CharTokenizer.train([format_bhajan(b) for b in bhajans])

    base_ckpt = tmp_path / "base_for_chat.pt"
    base_model = _save_tiny_base_checkpoint(base_ckpt, bhajans, tokenizer, seed=7)

    focused = [ConversationExample(prompt="एकतेचा मंत्र", reply="जागा हो मानवा")]
    chat_ckpt = tmp_path / "chat_focused.pt"
    chat_model, tok, _ = sft_from_base_checkpoint(
        base_ckpt,
        focused,
        config=SFTConfig(
            steps=80,
            max_lr=5e-3,
            min_lr=5e-4,
            warmup_steps=5,
            eval_interval=None,
            seed=7,
            device="cpu",
        ),
        batch_size=1,
        chat_checkpoint_path=chat_ckpt,
    )

    reply = chat_reply(chat_model, tok, "एकतेचा मंत्र", max_new_tokens=40, greedy=True)
    assert reply == "जागा हो मानवा"
    for marker in (USER_TOKEN, ASSISTANT_TOKEN, END_TOKEN):
        assert marker not in reply

    # Over-long prompt or prompt containing special tokens fails loudly in chat_reply.
    with pytest.raises(ValueError, match="context_length"):
        chat_reply(chat_model, tok, "एकतेचा मंत्र " * 10, max_new_tokens=5, greedy=True)
    with pytest.raises(ValueError, match="reserved special token"):
        chat_reply(chat_model, tok, f"एकतेचा{END_TOKEN}", max_new_tokens=5, greedy=True)

    # Non-NFC Devanagari prompt (\u095eकीर) must NOT leak into base_reply.
    rows = compare_base_and_chat(
        base_model,
        chat_model,
        tok,
        ["एकतेचा मंत्र", "\u095eकीर"],
        max_new_tokens=6,
        greedy=True,
    )
    assert len(rows) == 2
    assert rows[0].chat_reply == "जागा हो मानवा"[: len(rows[0].chat_reply)]
    assert rows[0].base_reply != rows[0].chat_reply
    assert not rows[1].base_reply.startswith("\u092b\u093cकीर")

    # CLI compare-only + interactive loop compares saved Base and Chat checkpoints cleanly.
    prompt_inputs = iter(["एकतेचा मंत्र", ""])
    rc = sft_main(
        [
            "--base-checkpoint",
            str(base_ckpt),
            "--chat-checkpoint",
            str(chat_ckpt),
            "--compare-only",
            "--interactive",
            "--device",
            "cpu",
            "--max-new-tokens",
            "20",
            "--seed",
            "7",
        ],
        input_fn=lambda _: next(prompt_inputs),
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Prompt: एकतेचा मंत्र" in out
    assert "Base Model:" in out
    assert "Chat Model:" in out
