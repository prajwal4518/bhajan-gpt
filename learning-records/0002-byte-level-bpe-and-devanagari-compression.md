# Byte-level BPE and Devanagari subword compression

Established why English-centric byte-level BPE shatters Devanagari (3 UTF-8 bytes per character), why starting from all 256 UTF-8 bytes eliminates unknown-token errors on any Unicode string, and why BPE `encode()` must merge pairs in lowest-rank training order rather than arbitrary order.

## Evidence

Scored 3/3 on Lesson 03's balanced recall check on the first attempt.

## Implications

Ready to implement `BPETokenizer` from scratch in Issue #5 via `/tdd` without re-teaching UTF-8 byte encoding or BPE merge rank priority.
