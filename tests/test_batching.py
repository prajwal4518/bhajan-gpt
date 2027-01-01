"""Tests at the sliding Context Window batching seam (bhajan_gpt.batching)."""

from pathlib import Path

import pytest
import torch

from bhajan_gpt.batching import (
    ContextWindowDataset,
    encode_bhajans,
    format_bhajan,
    make_dataloader,
)
from bhajan_gpt.bpe import BPETokenizer
from bhajan_gpt.corpus import load_bhajans, split_corpus
from bhajan_gpt.tokenizer import CharTokenizer

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bhajans_sample.jsonl"


def test_context_window_dataset_and_dataloader_emit_shifted_next_token_pairs() -> None:
    """Sliding Context Window yields exact (x, y) pairs where y is x shifted by 1 token."""
    stream = [10, 20, 30, 40, 50, 60]
    dataset = ContextWindowDataset(stream, context_length=3)

    assert len(dataset) == 3
    x0, y0 = dataset[0]
    x1, y1 = dataset[1]
    x2, y2 = dataset[2]

    assert x0.tolist() == [10, 20, 30] and y0.tolist() == [20, 30, 40]
    assert x1.tolist() == [20, 30, 40] and y1.tolist() == [30, 40, 50]
    assert x2.tolist() == [30, 40, 50] and y2.tolist() == [40, 50, 60]
    assert x0.dtype == torch.long and y0.dtype == torch.long

    batches = list(make_dataloader(stream, context_length=3, batch_size=2, shuffle=False))
    assert len(batches) == 2
    assert batches[0][0].shape == (2, 3) and batches[0][1].shape == (2, 3)
    assert batches[1][0].shape == (1, 3) and batches[1][1].shape == (1, 3)

    shuffled_a = [
        x.tolist()
        for x, _ in make_dataloader(stream, context_length=3, batch_size=2, shuffle=True, seed=7)
    ]
    shuffled_b = [
        x.tolist()
        for x, _ in make_dataloader(stream, context_length=3, batch_size=2, shuffle=True, seed=7)
    ]
    assert shuffled_a == shuffled_b


def test_context_window_dataset_rejects_invalid_length_or_too_short_stream() -> None:
    """Invalid context_length or streams too short for even one pair raise ValueError."""
    with pytest.raises(ValueError, match="context_length"):
        ContextWindowDataset([1, 2, 3], context_length=0)

    with pytest.raises(ValueError, match="tokens"):
        ContextWindowDataset([1, 2, 3], context_length=3)


def test_encode_bhajans_works_with_char_bpe_and_no_special_tokenizers() -> None:
    """DatasetSplit Bhajans encode cleanly under any Tokenizer (with or without end_token)."""
    bhajans = load_bhajans(FIXTURE_PATH)
    split = split_corpus(bhajans, val_ratio=0.34, seed=42)
    texts = [format_bhajan(b) for b in bhajans]

    for tokenizer in (CharTokenizer.train(texts), BPETokenizer.train(texts, vocab_size=360)):
        token_ids = encode_bhajans(split.train, tokenizer)
        eot_id = tokenizer.special_tokens["<|endoftext|>"]
        assert token_ids.count(eot_id) == len(split.train)
        assert token_ids[-1] == eot_id

        loader = make_dataloader(token_ids, context_length=8, batch_size=2, shuffle=False)
        x_batch, y_batch = next(iter(loader))
        assert x_batch.shape == (2, 8)
        assert y_batch.shape == (2, 8)
        assert torch.equal(x_batch[:, 1:], y_batch[:, :-1])

    bare_tok = CharTokenizer.train(texts, special_tokens=())
    bare_ids = encode_bhajans(split.train, bare_tok, end_token=None)
    assert len(bare_ids) > 8
