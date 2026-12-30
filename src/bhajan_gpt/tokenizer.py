"""Shared Tokenizer protocol and from-scratch Devanagari Tokenizers (ADR-0003)."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
)


@runtime_checkable
class Tokenizer(Protocol):
    """Shared reversible text <-> token ID contract for all Tokenizers.

    Round-trip losslessness holds over NFC-normalized text:
    ``decode(encode(text)) == unicodedata.normalize("NFC", text)``.
    """

    @property
    def vocab_size(self) -> int:
        """Total number of tokens (regular + special)."""

    @property
    def special_tokens(self) -> dict[str, int]:
        """Mapping of reserved special token strings to their integer IDs."""

    def encode(self, text: str) -> list[int]:
        """Encode text into integer token IDs."""

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode integer token IDs back into text."""

    def save(self, path: Path | str) -> None:
        """Persist the Tokenizer deterministically to disk."""

    @classmethod
    def load(cls, path: Path | str) -> Tokenizer:
        """Reload a persisted Tokenizer from disk."""


def _compile_special_pattern(special_tokens: Sequence[str]) -> re.Pattern[str] | None:
    if not special_tokens:
        return None
    escaped = [re.escape(tok) for tok in sorted(special_tokens, key=len, reverse=True)]
    return re.compile("(" + "|".join(escaped) + ")")


def _iter_segments(
    text: str,
    pattern: re.Pattern[str] | None,
    special_set: frozenset[str],
) -> Iterator[tuple[str, bool]]:
    """Yield (segment, is_special) with non-special text canonicalized to Unicode NFC."""
    parts = pattern.split(text) if pattern is not None else [text]
    for part in parts:
        if not part:
            continue
        if part in special_set:
            yield part, True
        else:
            yield unicodedata.normalize("NFC", part), False


class CharTokenizer:
    """From-scratch character-level Devanagari Tokenizer with atomic special tokens."""

    def __init__(
        self,
        chars: Sequence[str],
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> None:
        unique_chars = list(dict.fromkeys(chars))
        unique_specials = list(dict.fromkeys(special_tokens))

        for tok in unique_specials:
            if not tok:
                raise ValueError("Reserved special tokens must be non-empty strings")

        for ch in unique_chars:
            if len(ch) != 1:
                raise ValueError(f"Each char token must be a single code point, got {ch!r}")
            if unicodedata.normalize("NFC", ch) != ch:
                raise ValueError(f"Char token must be Unicode NFC-normalized, got {ch!r}")

        overlap = set(unique_chars) & set(unique_specials)
        if overlap:
            raise ValueError(f"Chars and special_tokens must not overlap: {sorted(overlap)}")

        self._chars: list[str] = unique_chars
        self._id_to_token: list[str] = [*unique_chars, *unique_specials]
        self._token_to_id: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self._id_to_token)
        }
        self._special_tokens: dict[str, int] = {
            tok: self._token_to_id[tok] for tok in unique_specials
        }
        self._special_set: frozenset[str] = frozenset(unique_specials)
        self._special_pattern = _compile_special_pattern(unique_specials)

    @classmethod
    def train(
        cls,
        texts: Sequence[str],
        *,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> CharTokenizer:
        """Build a deterministic sorted character vocabulary over NFC-normalized texts."""
        unique_specials = list(dict.fromkeys(special_tokens))
        special_set = frozenset(unique_specials)
        pattern = _compile_special_pattern(unique_specials)
        char_set: set[str] = set()

        for text in texts:
            for segment, is_special in _iter_segments(text, pattern, special_set):
                if not is_special:
                    char_set.update(segment)

        return cls(sorted(char_set), special_tokens=unique_specials)

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_token)

    @property
    def special_tokens(self) -> dict[str, int]:
        return dict(self._special_tokens)

    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for segment, is_special in _iter_segments(text, self._special_pattern, self._special_set):
            if is_special:
                token_ids.append(self._special_tokens[segment])
                continue
            for ch in segment:
                token_id = self._token_to_id.get(ch)
                if token_id is None:
                    raise ValueError(f"Unknown character during encode: {ch!r}")
                token_ids.append(token_id)
        return token_ids

    def decode(self, token_ids: Sequence[int]) -> str:
        pieces: list[str] = []
        for token_id in token_ids:
            if not (0 <= token_id < len(self._id_to_token)):
                raise ValueError(f"Unknown token ID during decode: {token_id}")
            pieces.append(self._id_to_token[token_id])
        return "".join(pieces)

    def save(self, path: Path | str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "char",
            "chars": self._chars,
            "special_tokens": list(self._special_tokens.keys()),
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | str) -> CharTokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "char":
            raise ValueError(f"Expected char tokenizer artifact, got type={payload.get('type')!r}")
        return cls(
            chars=payload["chars"],
            special_tokens=payload["special_tokens"],
        )
