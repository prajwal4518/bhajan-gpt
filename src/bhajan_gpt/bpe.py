"""From-scratch byte-level Devanagari BPE Tokenizer and comparison utility (ADR-0003)."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from bhajan_gpt.corpus import load_bhajans
from bhajan_gpt.tokenizer import (
    DEFAULT_SPECIAL_TOKENS,
    CharTokenizer,
    Tokenizer,
    _compile_special_pattern,
    _iter_segments,
)

_NUM_BASE_BYTES = 256
_CHUNK_RE = re.compile(r"\s+|\S+")
_ENGLISH_BASELINE_TEXTS: tuple[str, ...] = (
    "the quick brown fox jumps over the lazy dog and runs through the village garden",
    "learning language models from scratch teaches attention tokenization and training",
    "transformers process token sequences using embeddings attention layers and linear heads",
    "the training loop computes cross entropy loss and updates parameters with adam",
)


def _validate_special_tokens(special_tokens: Sequence[str]) -> list[str]:
    unique_specials = list(dict.fromkeys(special_tokens))
    for tok in unique_specials:
        if not tok:
            raise ValueError("Reserved special tokens must be non-empty strings")
    return unique_specials


def _merge_pair(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace every non-overlapping occurrence of pair (a, b) in ids with new_id."""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """From-scratch byte-level BPE Tokenizer with atomic special tokens."""

    def __init__(
        self,
        merges: Sequence[tuple[int, int]] = (),
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> None:
        unique_specials = _validate_special_tokens(special_tokens)

        self._merges: list[tuple[int, int]] = []
        self._merge_to_id: dict[tuple[int, int], int] = {}
        self._id_to_bytes: list[bytes] = [bytes([i]) for i in range(_NUM_BASE_BYTES)]

        for offset, (left, right) in enumerate(merges):
            new_id = _NUM_BASE_BYTES + offset
            if not (0 <= left < new_id and 0 <= right < new_id):
                raise ValueError(
                    f"Invalid BPE merge {(left, right)} for token ID {new_id}"
                )
            pair = (int(left), int(right))
            if pair in self._merge_to_id:
                raise ValueError(f"Duplicate BPE merge pair: {pair}")
            self._merges.append(pair)
            self._merge_to_id[pair] = new_id
            self._id_to_bytes.append(self._id_to_bytes[left] + self._id_to_bytes[right])

        base_special_id = len(self._id_to_bytes)
        self._special_tokens: dict[str, int] = {
            tok: base_special_id + idx for idx, tok in enumerate(unique_specials)
        }
        self._id_to_special: dict[int, str] = {
            tok_id: tok for tok, tok_id in self._special_tokens.items()
        }
        self._special_set: frozenset[str] = frozenset(unique_specials)
        self._special_pattern = _compile_special_pattern(unique_specials)

    @classmethod
    def train(
        cls,
        texts: Sequence[str],
        *,
        vocab_size: int,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> BPETokenizer:
        """Train byte-level BPE merges over NFC-normalized texts up to vocab_size."""
        unique_specials = _validate_special_tokens(special_tokens)

        min_vocab = _NUM_BASE_BYTES + len(unique_specials)
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size must be at least {min_vocab} "
                f"(256 bytes + {len(unique_specials)} special tokens), got {vocab_size}"
            )

        special_set = frozenset(unique_specials)
        pattern = _compile_special_pattern(unique_specials)

        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for segment, is_special in _iter_segments(text, pattern, special_set):
                if is_special:
                    continue
                for chunk in _CHUNK_RE.findall(segment):
                    byte_ids = tuple(chunk.encode("utf-8"))
                    if len(byte_ids) >= 2:
                        chunk_counts[byte_ids] += 1

        max_merges = vocab_size - min_vocab
        merges: list[tuple[int, int]] = []

        for step in range(max_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for seq, freq in chunk_counts.items():
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_freq = min(pair_counts.items(), key=lambda item: (-item[1], item[0]))
            if best_freq < 2:
                break

            new_id = _NUM_BASE_BYTES + step
            merges.append(best_pair)
            updated: Counter[tuple[int, ...]] = Counter()
            for seq, freq in chunk_counts.items():
                updated[_merge_pair(seq, best_pair, new_id)] += freq
            chunk_counts = updated

        return cls(merges=merges, special_tokens=unique_specials)

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_bytes) + len(self._special_tokens)

    @property
    def special_tokens(self) -> dict[str, int]:
        return dict(self._special_tokens)

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = tuple(chunk.encode("utf-8"))
        while len(ids) >= 2:
            best_pair: tuple[int, int] | None = None
            best_id = self.vocab_size
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                merged_id = self._merge_to_id.get(pair)
                if merged_id is not None and merged_id < best_id:
                    best_id = merged_id
                    best_pair = pair
            if best_pair is None:
                break
            ids = _merge_pair(ids, best_pair, best_id)
        return list(ids)

    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for segment, is_special in _iter_segments(text, self._special_pattern, self._special_set):
            if is_special:
                token_ids.append(self._special_tokens[segment])
                continue
            for chunk in _CHUNK_RE.findall(segment):
                token_ids.extend(self._encode_chunk(chunk))
        return token_ids

    def decode(self, token_ids: Sequence[int]) -> str:
        pieces: list[str] = []
        byte_buf = bytearray()
        num_byte_tokens = len(self._id_to_bytes)

        for token_id in token_ids:
            if 0 <= token_id < num_byte_tokens:
                byte_buf.extend(self._id_to_bytes[token_id])
            elif token_id in self._id_to_special:
                if byte_buf:
                    pieces.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                pieces.append(self._id_to_special[token_id])
            else:
                raise ValueError(f"Unknown token ID during decode: {token_id}")

        if byte_buf:
            pieces.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(pieces)

    def save(self, path: Path | str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "bpe",
            "merges": [[left, right] for left, right in self._merges],
            "special_tokens": list(self._special_tokens.keys()),
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | str) -> BPETokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "bpe":
            raise ValueError(f"Expected bpe tokenizer artifact, got type={payload.get('type')!r}")
        merges = [(int(pair[0]), int(pair[1])) for pair in payload["merges"]]
        return cls(merges=merges, special_tokens=payload["special_tokens"])


@dataclass(frozen=True)
class TokenizerComparison:
    """Compression metrics for one Tokenizer evaluated across a shared text collection."""

    name: str
    vocab_size: int
    token_count: int
    chars_per_token: float
    bytes_per_token: float


def _measure(name: str, tokenizer: Tokenizer, texts: Sequence[str]) -> TokenizerComparison:
    token_count = 0
    total_chars = 0
    total_bytes = 0
    for text in texts:
        nfc_text = unicodedata.normalize("NFC", text)
        token_count += len(tokenizer.encode(nfc_text))
        total_chars += len(nfc_text)
        total_bytes += len(nfc_text.encode("utf-8"))
    return TokenizerComparison(
        name=name,
        vocab_size=tokenizer.vocab_size,
        token_count=token_count,
        chars_per_token=total_chars / token_count,
        bytes_per_token=total_bytes / token_count,
    )


def compare_tokenizers(
    texts: Sequence[str],
    *,
    bpe_vocab_size: int = 2048,
    devanagari_bpe: BPETokenizer | None = None,
) -> list[TokenizerComparison]:
    """Compare English-centric BPE, CharTokenizer, and custom Devanagari BPE on texts."""
    non_empty = [text for text in texts if text]
    if not non_empty:
        raise ValueError("Need non-empty texts to compare Tokenizers")

    english_bpe = BPETokenizer.train(_ENGLISH_BASELINE_TEXTS, vocab_size=320)
    char_tok = CharTokenizer.train(non_empty)
    bpe_tok = (
        devanagari_bpe
        if devanagari_bpe is not None
        else BPETokenizer.train(non_empty, vocab_size=bpe_vocab_size)
    )

    return [
        _measure("english-bpe", english_bpe, non_empty),
        _measure("char", char_tok, non_empty),
        _measure("devanagari-bpe", bpe_tok, non_empty),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI utility: train Devanagari BPE, compare compression ratios, and optionally save."""
    parser = argparse.ArgumentParser(
        prog="python -m bhajan_gpt.bpe",
        description="Train custom Devanagari BPE and compare compression ratios.",
    )
    parser.add_argument(
        "--corpus",
        default="tests/fixtures/bhajans_sample.jsonl",
        help="Path to a JSONL Bhajan Corpus or Test Fixture.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=2048,
        help="Target vocabulary size for Devanagari BPE (default 2048, must be >= 256 + specials).",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Optional path to persist the trained Devanagari BPETokenizer JSON.",
    )
    args = parser.parse_args(argv)

    bhajans = load_bhajans(args.corpus)
    texts = ["\n".join(filter(None, [b.title, b.chorus, *b.stanzas])) for b in bhajans]
    bpe_tok = BPETokenizer.train(texts, vocab_size=args.vocab_size)
    if args.save is not None:
        bpe_tok.save(args.save)

    rows = compare_tokenizers(texts, devanagari_bpe=bpe_tok)
    print(f"{'Tokenizer':<16} {'Vocab':>6} {'Tokens':>8} {'Chars/Tok':>10} {'Bytes/Tok':>10}")
    print("-" * 54)
    for row in rows:
        print(
            f"{row.name:<16} {row.vocab_size:>6} {row.token_count:>8} "
            f"{row.chars_per_token:>10.2f} {row.bytes_per_token:>10.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
