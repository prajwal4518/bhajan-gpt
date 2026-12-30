"""Tests at the Tokenizer seam for from-scratch Devanagari BPE (bhajan_gpt.bpe)."""

import unicodedata
from pathlib import Path

import pytest

from bhajan_gpt.bpe import BPETokenizer, TokenizerComparison, compare_tokenizers, main
from bhajan_gpt.corpus import load_bhajans
from bhajan_gpt.tokenizer import DEFAULT_SPECIAL_TOKENS, CharTokenizer, Tokenizer

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bhajans_sample.jsonl"


def _load_fixture_texts() -> list[str]:
    bhajans = load_bhajans(FIXTURE_PATH)
    return ["\n".join(filter(None, [b.title, b.chorus, *b.stanzas])) for b in bhajans]


def test_bpe_tokenizer_round_trips_devanagari_unseen_chars_and_atomic_special_tokens() -> None:
    """BPETokenizer losslessly round-trips Devanagari, unseen chars, and repeated special tokens."""
    training_texts = [
        "तुकड्यादास म्हणे सगळे मिळून भजन गाऊ । भजन भजन ॥<|endoftext|>",
        "\u095eकीर बने जो मन से, भजन और प्रेम का मार्ग ॥<|endoftext|>",
        "<|user|>भजन<|assistant|>सगळे भजन<|end|>",
        "<|user|>सत्य भजन<|assistant|>प्रेम भजन<|end|>",
    ]
    tokenizer = BPETokenizer.train(training_texts, vocab_size=320)

    assert isinstance(tokenizer, Tokenizer)
    assert set(DEFAULT_SPECIAL_TOKENS).issubset(tokenizer.special_tokens.keys())
    assert tokenizer.vocab_size <= 320

    sample = (
        "<|user|>तुकड्यादास म्हणे \u095eकीर Z🚀 ।<|assistant|>सगळे भजन ॥<|end|><|endoftext|>"
    )
    token_ids = tokenizer.encode(sample)

    for special in DEFAULT_SPECIAL_TOKENS:
        assert tokenizer.encode(special) == [tokenizer.special_tokens[special]]
        assert tokenizer.special_tokens[special] in token_ids

    assert tokenizer.decode(token_ids) == unicodedata.normalize("NFC", sample)

    with pytest.raises(ValueError, match="Unknown"):
        tokenizer.decode([tokenizer.vocab_size + 10])


def test_bpe_tokenizer_rejects_invalid_vocab_size_and_duplicate_merges() -> None:
    """Training rejects too-small vocab_size; direct init rejects duplicate merge pairs."""
    with pytest.raises(ValueError, match="vocab_size"):
        BPETokenizer.train(["भजन"], vocab_size=256)

    with pytest.raises(ValueError, match="Duplicate"):
        BPETokenizer(merges=[(65, 66), (65, 66)])


def test_bpe_tokenizer_train_save_and_load_are_deterministic(tmp_path: Path) -> None:
    """Two independent train runs produce byte-identical JSON and identical reloaded encodings."""
    texts = _load_fixture_texts()
    tok_a = BPETokenizer.train(texts, vocab_size=360)
    tok_b = BPETokenizer.train(texts, vocab_size=360)

    path_a = tmp_path / "bpe_a.json"
    path_b = tmp_path / "bpe_b.json"
    tok_a.save(path_a)
    tok_b.save(path_b)

    assert path_a.read_text(encoding="utf-8") == path_b.read_text(encoding="utf-8")

    reloaded = BPETokenizer.load(path_a)
    assert reloaded.vocab_size == tok_a.vocab_size
    assert reloaded.special_tokens == tok_a.special_tokens
    sample = f"<|user|>{texts[1]}<|assistant|>{texts[0]}<|end|><|endoftext|>"
    assert reloaded.encode(sample) == tok_a.encode(sample)
    assert reloaded.decode(reloaded.encode(sample)) == sample

    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"type": "char", "chars": [], "special_tokens": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="bpe"):
        BPETokenizer.load(wrong)


def test_bpe_tokenizer_achieves_strictly_fewer_tokens_than_char_tokenizer() -> None:
    """Trained Devanagari BPE produces strictly fewer tokens than CharTokenizer on Test Fixture."""
    texts = _load_fixture_texts()
    full_text = "\n\n".join(texts)

    char_tok = CharTokenizer.train(texts)
    bpe_tok = BPETokenizer.train(texts, vocab_size=400)

    char_count = len(char_tok.encode(full_text))
    bpe_count = len(bpe_tok.encode(full_text))
    utf8_bytes = len(full_text.encode("utf-8"))

    assert bpe_count < char_count < utf8_bytes
    assert bpe_tok.decode(bpe_tok.encode(full_text)) == full_text


def test_compare_tokenizers_reports_english_char_and_devanagari_bpe_ratios() -> None:
    """Comparison utility ranks Devanagari BPE best, then Char, then English-centric BPE."""
    texts = _load_fixture_texts()

    results = compare_tokenizers(texts, bpe_vocab_size=400)
    by_name = {item.name: item for item in results}

    assert set(by_name.keys()) == {"english-bpe", "char", "devanagari-bpe"}
    assert all(isinstance(item, TokenizerComparison) for item in results)
    assert (
        by_name["devanagari-bpe"].token_count
        < by_name["char"].token_count
        < by_name["english-bpe"].token_count
    )
    assert (
        by_name["devanagari-bpe"].chars_per_token
        > by_name["char"].chars_per_token
        > by_name["english-bpe"].chars_per_token
    )
    assert (
        by_name["devanagari-bpe"].bytes_per_token
        > by_name["char"].bytes_per_token
        > by_name["english-bpe"].bytes_per_token
    )


def test_compare_tokenizers_handles_single_line_texts_without_newlines() -> None:
    """Comparing multiple single-line strings does not inject synthetic newlines."""
    results = compare_tokenizers(["भजन गाऊ भजन", "सत्य धर्म भजन"], bpe_vocab_size=300)
    by_name = {item.name: item for item in results}

    # Exact total code points across both strings is 11 + 13 = 24 -> CharTokenizer emits 24 tokens.
    assert by_name["char"].token_count == 24
    assert by_name["devanagari-bpe"].token_count < by_name["english-bpe"].token_count


def test_bpe_cli_prints_comparison_and_optionally_saves_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI prints compression comparison and saves reloadable BPE artifact when requested."""
    out_file = tmp_path / "bpe.json"
    exit_code = main(
        [
            "--corpus",
            str(FIXTURE_PATH),
            "--vocab-size",
            "400",
            "--save",
            str(out_file),
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "english-bpe" in out
    assert "char" in out
    assert "devanagari-bpe" in out
    assert out_file.exists()
    reloaded = BPETokenizer.load(out_file)
    assert reloaded.vocab_size <= 400
