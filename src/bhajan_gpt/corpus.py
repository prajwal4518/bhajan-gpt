"""Bhajan Corpus normalization, summary statistics, and whole-Bhajan Dataset Splits."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, get_args

Language = Literal["marathi", "hindi", "mixed", "unknown"]
_VALID_LANGUAGES: frozenset[str] = frozenset(get_args(Language))
_DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u097F]+")
_MARATHI_MARKERS: frozenset[str] = frozenset(
    {
        "म्हणे",
        "आहे",
        "आहेत",
        "नाही",
        "नाहीं",
        "माझा",
        "माझी",
        "तुझा",
        "तुझी",
        "आम्ही",
        "तुम्ही",
        "होय",
        "होसी",
        "पाहे",
        "पाहें",
        "करू",
        "जयाची",
        "त्यांचे",
        "त्यांत",
        "त्यांतचि",
        "हेच",
        "सगळे",
        "गावचे",
        "होती",
        "लागले",
    }
)
_HINDI_MARKERS: frozenset[str] = frozenset(
    {
        "कहे",
        "कहें",
        "है",
        "हैं",
        "नहीं",
        "और",
        "क्या",
        "क्यों",
        "कोई",
        "मेरा",
        "तेरा",
        "वही",
        "यही",
        "करो",
        "चलो",
        "अपना",
        "तुम्हारा",
        "हमारा",
        "जिसने",
        "गया",
        "रहा",
        "रही",
        "था",
        "थी",
        "थे",
    }
)


@dataclass(frozen=True)
class Bhajan:
    """Canonical normalized representation of a single Bhajan."""

    id: int
    source_url: str
    title: str
    chorus: str | None
    stanzas: tuple[str, ...]
    language: Language


@dataclass(frozen=True)
class CorpusStats:
    """Summary metrics and data-quality warnings for a Bhajan Corpus."""

    total_bhajans: int
    total_chars: int
    language_counts: dict[Language, int]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class DatasetSplit:
    """Whole-Bhajan partition of a Bhajan Corpus into train and val subsets."""

    train: tuple[Bhajan, ...]
    val: tuple[Bhajan, ...]


def _nfc_clean(value: Any) -> str:
    if value is None:
        return ""
    return unicodedata.normalize("NFC", str(value)).strip()


def _normalize_language(raw: Any) -> Language:
    if isinstance(raw, str):
        candidate = raw.strip().lower()
        if candidate in _VALID_LANGUAGES:
            return candidate  # type: ignore[return-value]
    return "unknown"


def detect_language(text: str) -> Language:
    """Heuristically classify Devanagari text as marathi, hindi, mixed, or unknown."""
    normalized = unicodedata.normalize("NFC", text)
    words = _DEVANAGARI_WORD_RE.findall(normalized)

    marathi_score = sum(1 for word in words if word in _MARATHI_MARKERS)
    marathi_score += 2 * normalized.count("\u0933")  # Marathi-distinct letter ळ
    hindi_score = sum(1 for word in words if word in _HINDI_MARKERS)

    if marathi_score == 0 and hindi_score == 0:
        return "unknown"
    if marathi_score > 0 and hindi_score == 0:
        return "marathi"
    if hindi_score > 0 and marathi_score == 0:
        return "hindi"
    if marathi_score >= 2 * hindi_score:
        return "marathi"
    if hindi_score >= 2 * marathi_score:
        return "hindi"
    return "mixed"


def normalize_bhajan(raw: Mapping[str, Any]) -> Bhajan:
    """Normalize raw Bhajan fields into a canonical Unicode NFC Bhajan."""
    chorus_text = _nfc_clean(raw.get("chorus"))
    chorus = chorus_text or None

    raw_stanzas = raw.get("stanzas")
    if isinstance(raw_stanzas, (str, bytes)):
        raise TypeError("stanzas must be a sequence of strings, not a bare string")
    stanzas = tuple(
        cleaned
        for item in (raw_stanzas or ())
        if item is not None and (cleaned := _nfc_clean(item))
    )

    raw_url = raw.get("source_url")
    source_url = str(raw_url).strip() if raw_url is not None else ""

    return Bhajan(
        id=int(raw["id"]),
        source_url=source_url,
        title=_nfc_clean(raw.get("title")),
        chorus=chorus,
        stanzas=stanzas,
        language=_normalize_language(raw.get("language")),
    )


def load_bhajans(path: Path | str) -> list[Bhajan]:
    """Load and normalize Bhajans from a UTF-8 JSONL file."""
    bhajans: list[Bhajan] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            bhajans.append(normalize_bhajan(json.loads(stripped)))
    return bhajans


def save_bhajans(bhajans: Sequence[Bhajan], path: Path | str) -> None:
    """Write normalized Bhajans to a UTF-8 JSONL file."""
    out_file = Path(path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as handle:
        for bhajan in bhajans:
            handle.write(json.dumps(asdict(bhajan), ensure_ascii=False) + "\n")


def summarize_corpus(bhajans: Sequence[Bhajan]) -> CorpusStats:
    """Compute counts, Language distribution, and missing-field warnings for a Bhajan Corpus."""
    total_chars = 0
    languages: Counter[Language] = Counter()
    warnings: list[str] = []

    for bhajan in bhajans:
        total_chars += len(bhajan.title)
        if bhajan.chorus is not None:
            total_chars += len(bhajan.chorus)
        total_chars += sum(len(stanza) for stanza in bhajan.stanzas)

        languages[bhajan.language] += 1

        if not bhajan.title:
            warnings.append(f"Bhajan {bhajan.id}: missing title")
        if not bhajan.stanzas:
            warnings.append(f"Bhajan {bhajan.id}: missing stanzas")
        if not bhajan.source_url:
            warnings.append(f"Bhajan {bhajan.id}: missing source_url")

    return CorpusStats(
        total_bhajans=len(bhajans),
        total_chars=total_chars,
        language_counts=dict(languages),
        warnings=tuple(warnings),
    )


def split_corpus(
    bhajans: Sequence[Bhajan],
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> DatasetSplit:
    """Partition a Bhajan Corpus deterministically by whole Bhajan."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    if len(bhajans) < 2:
        raise ValueError("Need at least 2 Bhajans to form both train and val splits")

    seen_ids: set[int] = set()
    for bhajan in bhajans:
        if bhajan.id in seen_ids:
            raise ValueError(f"Duplicate Bhajan id {bhajan.id} cannot be safely split")
        seen_ids.add(bhajan.id)

    shuffled = sorted(bhajans, key=lambda b: b.id)
    random.Random(seed).shuffle(shuffled)

    val_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * val_ratio)))
    return DatasetSplit(
        train=tuple(shuffled[val_count:]),
        val=tuple(shuffled[:val_count]),
    )
