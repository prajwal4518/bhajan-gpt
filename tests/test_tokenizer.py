"""Tests at the Tokenizer seam (bhajan_gpt.tokenizer)."""

from pathlib import Path

import pytest

from bhajan_gpt.corpus import load_bhajans
from bhajan_gpt.tokenizer import DEFAULT_SPECIAL_TOKENS, CharTokenizer, Tokenizer

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bhajans_sample.jsonl"


def test_char_tokenizer_round_trips_devanagari_and_atomic_special_tokens() -> None:
    """CharTokenizer losslessly encodes and decodes Marathi/Hindi Devanagari and special tokens."""
    corpus_texts = [
        "तुकड्यादास म्हणे सगळे मिळून गाऊ ।",
        "\u095eकीर बने जो मन से ॥",
    ]
    tokenizer = CharTokenizer.train(corpus_texts)

    assert isinstance(tokenizer, Tokenizer)
    assert set(DEFAULT_SPECIAL_TOKENS).issubset(tokenizer.special_tokens.keys())
    assert tokenizer.vocab_size > len(DEFAULT_SPECIAL_TOKENS)

    sample = "<|user|>तुकड्यादास म्हणे \u092b\u093cकीर ।<|assistant|>सगळे ॥<|end|><|endoftext|>"
    token_ids = tokenizer.encode(sample)

    # Each special token must appear as a single atomic token ID, not split character-by-character.
    for token_str in DEFAULT_SPECIAL_TOKENS:
        assert tokenizer.special_tokens[token_str] in token_ids
        assert tokenizer.encode(token_str) == [tokenizer.special_tokens[token_str]]

    assert tokenizer.decode(token_ids) == sample


def test_char_tokenizer_raises_on_unknown_character_or_invalid_id() -> None:
    """Encoding an unseen character or decoding an out-of-range ID raises ValueError."""
    tokenizer = CharTokenizer.train(["भजन"])

    with pytest.raises(ValueError, match="Unknown"):
        tokenizer.encode("भजनZ")

    with pytest.raises(ValueError, match="Unknown"):
        tokenizer.decode([tokenizer.vocab_size + 5])


def test_char_tokenizer_save_and_load_are_deterministic(tmp_path: Path) -> None:
    """Saving and loading a CharTokenizer produces deterministic JSON and identical IDs."""
    bhajans = load_bhajans(FIXTURE_PATH)
    texts = [
        "\n".join(filter(None, [b.title, b.chorus, *b.stanzas]))
        for b in bhajans
    ]
    tokenizer = CharTokenizer.train(texts)

    path_a = tmp_path / "tok_a.json"
    path_b = tmp_path / "tok_b.json"
    tokenizer.save(path_a)
    tokenizer.save(path_b)

    assert path_a.read_text(encoding="utf-8") == path_b.read_text(encoding="utf-8")

    reloaded = CharTokenizer.load(path_a)
    assert reloaded.vocab_size == tokenizer.vocab_size
    assert reloaded.special_tokens == tokenizer.special_tokens
    sample = f"<|user|>{texts[0]}<|end|>"
    assert reloaded.encode(sample) == tokenizer.encode(sample)
    assert reloaded.decode(reloaded.encode(sample)) == sample


def test_char_tokenizer_init_validates_vocab_invariants() -> None:
    """Direct construction rejects empty specials, overlaps, multi-char, or non-NFC chars."""
    with pytest.raises(ValueError, match="special"):
        CharTokenizer(["अ"], special_tokens=[""])

    with pytest.raises(ValueError, match="overlap"):
        CharTokenizer(["अ"], special_tokens=["अ"])

    with pytest.raises(ValueError, match="single"):
        CharTokenizer(["भजन"], special_tokens=[])

    with pytest.raises(ValueError, match="NFC"):
        CharTokenizer(["\u095e"], special_tokens=[])
