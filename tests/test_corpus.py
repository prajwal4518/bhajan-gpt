"""Tests at the corpus pipeline seam (bhajan_gpt.corpus)."""

from pathlib import Path

import pytest

from bhajan_gpt.corpus import (
    Bhajan,
    CorpusStats,
    DatasetSplit,
    detect_language,
    load_bhajans,
    normalize_bhajan,
    split_corpus,
    summarize_corpus,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bhajans_sample.jsonl"


def test_normalize_bhajan_canonicalizes_devanagari_nfc_and_fields() -> None:
    """Precomposed and decomposed Devanagari nukta collapse to the same canonical Bhajan."""
    precomposed = normalize_bhajan(
        {
            "id": 101,
            "source_url": "https://example.invalid/bhajan/101",
            "title": "  \u095eकीर की बात  ",
            "chorus": "\u095eकीर चल रे मनवा ।",
            "stanzas": ["  पहला कडवा \u095eकीर का ॥  ", ""],
            "language": "Hindi",
        }
    )
    decomposed = normalize_bhajan(
        {
            "id": 101,
            "source_url": "https://example.invalid/bhajan/101",
            "title": "\u092b\u093cकीर की बात",
            "chorus": "\u092b\u093cकीर चल रे मनवा ।",
            "stanzas": ["पहला कडवा \u092b\u093cकीर का ॥"],
            "language": "hindi",
        }
    )

    assert isinstance(precomposed, Bhajan)
    assert precomposed == decomposed
    assert precomposed.title == "\u092b\u093cकीर की बात"
    assert precomposed.chorus == "\u092b\u093cकीर चल रे मनवा ।"
    assert precomposed.stanzas == ("पहला कडवा \u092b\u093cकीर का ॥",)
    assert precomposed.language == "hindi"


def test_load_bhajans_reads_committed_three_bhajan_fixture() -> None:
    """Loading the committed 3-Bhajan Test Fixture yields Marathi, Hindi, and mixed NFC Bhajans."""
    bhajans = load_bhajans(FIXTURE_PATH)

    assert len(bhajans) == 3
    assert [b.id for b in bhajans] == [1, 2, 3]
    assert [b.language for b in bhajans] == ["marathi", "hindi", "mixed"]
    assert bhajans[0].chorus == "जागा हो मानवा, एकतेचा मंत्र जपा ।"
    assert bhajans[1].stanzas[0].startswith("\u092b\u093cकीर")
    assert bhajans[2].chorus is None
    assert all(len(b.stanzas) == 2 for b in bhajans)
    assert "\u0933" in bhajans[0].stanzas[1]


def test_normalize_bhajan_handles_null_fields_and_missing_source_url() -> None:
    """Null or omitted text fields normalize to empty values rather than literal 'None'."""
    with_nulls = normalize_bhajan(
        {
            "id": 9,
            "source_url": None,
            "title": None,
            "chorus": None,
            "stanzas": ["  पहला  ", None],
            "language": None,
        }
    )
    omitted_url = normalize_bhajan({"id": 10, "title": "शीर्षक", "stanzas": ["कडवे"]})

    assert with_nulls.source_url == ""
    assert with_nulls.title == ""
    assert with_nulls.chorus is None
    assert with_nulls.stanzas == ("पहला",)
    assert with_nulls.language == "unknown"
    assert omitted_url.source_url == ""

    stats = summarize_corpus([with_nulls, omitted_url])
    assert any("9" in w and "source_url" in w for w in stats.warnings)
    assert any("9" in w and "title" in w.lower() for w in stats.warnings)
    assert any("10" in w and "source_url" in w for w in stats.warnings)


def test_normalize_bhajan_rejects_string_stanzas() -> None:
    """Passing a bare string for stanzas raises TypeError instead of splitting characters."""
    with pytest.raises(TypeError):
        normalize_bhajan(
            {
                "id": 11,
                "source_url": "https://example.invalid/bhajan/11",
                "title": "शीर्षक",
                "stanzas": "पहला कडवा",
            }
        )


def test_summarize_corpus_counts_chars_languages_and_missing_field_warnings() -> None:
    """CorpusStats reports total Bhajans, exact char count, Language distribution, and warnings."""
    bhajans = [
        normalize_bhajan(
            {
                "id": 1,
                "source_url": "https://example.invalid/bhajan/1",
                "title": "एकता",
                "chorus": "साथ",
                "stanzas": ["प्रेम"],
                "language": "marathi",
            }
        ),
        normalize_bhajan(
            {
                "id": 2,
                "source_url": "https://example.invalid/bhajan/2",
                "title": "",
                "chorus": None,
                "stanzas": [],
                "language": "invalid-lang",
            }
        ),
    ]

    stats = summarize_corpus(bhajans)

    assert isinstance(stats, CorpusStats)
    assert stats.total_bhajans == 2
    assert stats.total_chars == 12
    assert stats.language_counts == {"marathi": 1, "unknown": 1}
    assert any("2" in w and "title" in w.lower() for w in stats.warnings)
    assert any("2" in w and "stanza" in w.lower() for w in stats.warnings)


def test_split_corpus_partitions_deterministically_by_whole_bhajan() -> None:
    """DatasetSplit keeps every Bhajan whole with zero train/val leakage and seeded determinism."""
    bhajans = load_bhajans(FIXTURE_PATH)

    split_a = split_corpus(bhajans, val_ratio=0.34, seed=42)
    split_b = split_corpus(bhajans, val_ratio=0.34, seed=42)

    assert isinstance(split_a, DatasetSplit)
    assert split_a == split_b
    assert len(split_a.train) == 2
    assert len(split_a.val) == 1

    train_ids = {b.id for b in split_a.train}
    val_ids = {b.id for b in split_a.val}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == {1, 2, 3}


def test_split_corpus_rejects_invalid_ratio_or_too_few_bhajans() -> None:
    """Splitting rejects ratios outside (0, 1) or corpora too small to form both splits."""
    bhajans = load_bhajans(FIXTURE_PATH)

    with pytest.raises(ValueError):
        split_corpus(bhajans, val_ratio=0.0)
    with pytest.raises(ValueError):
        split_corpus(bhajans, val_ratio=1.0)
    with pytest.raises(ValueError):
        split_corpus(bhajans[:1], val_ratio=0.5)


def test_split_corpus_rejects_duplicate_ids_and_is_order_independent() -> None:
    """Splitting rejects duplicate Bhajan IDs and ignores input enumeration order."""
    bhajans = load_bhajans(FIXTURE_PATH)

    assert split_corpus(bhajans, val_ratio=0.34, seed=42) == split_corpus(
        list(reversed(bhajans)), val_ratio=0.34, seed=42
    )

    with pytest.raises(ValueError):
        split_corpus([bhajans[0], bhajans[0], bhajans[1]], val_ratio=0.34, seed=42)


def test_detect_language_classifies_marathi_hindi_mixed_and_unknown() -> None:
    """Devanagari marker heuristic distinguishes marathi, hindi, mixed, and unknown."""
    assert detect_language("तुकड्यादास म्हणे सगळे भेदभाव नाही आहे") == "marathi"
    assert detect_language("तुकड्यादास कहे सत्य मार्ग है और प्रेम नहीं") == "hindi"
    assert detect_language("तुकड्यादास म्हणे सगळे आहे और प्रेम है नहीं") == "mixed"
    assert detect_language("ॐ शांति") == "unknown"
