# Bhajan-GPT Resources

Curated primary sources used to ground lessons and reference sheets. Only verified sources opened during sessions are listed here.

## Knowledge

- [Unicode Standard Annex #15 (UAX #15): Unicode Normalization Forms](https://unicode.org/reports/tr15/)
  Official Unicode Consortium specification defining canonical vs. compatibility equivalence, `NFC`/`NFD`/`NFKC`/`NFKD`, combining classes, and the Composition Exclusion Table. Use for: why visually identical Devanagari strings differ in code points and why **NFC** is our canonical normalization standard.
- [Python `unicodedata` Standard Library Documentation](https://docs.python.org/3/library/unicodedata.html)
  Official Python 3 reference for `unicodedata.normalize()`, `unicodedata.is_normalized()`, and Unicode character metadata. Use for: implementing and testing Devanagari normalization in the corpus pipeline.

## Gaps

Primary sources to fetch and verify in upcoming modules:
- Byte-Pair Encoding & Devanagari tokenization (Sennrich et al. 2016; Karpathy `minbpe`) — needed for Issue #4/#5.
- Transformer & GPT-2 architecture (Vaswani et al. 2017; Radford et al. 2019; PyTorch `torch.nn` docs) — needed for Issue #6/#7.
- Modern upgrades (RMSNorm, RoPE, SwiGLU, KV Cache papers/specs) — needed for Issue #10.
- Retrieval-Augmented Generation & LoRA (Lewis et al. 2020; Hu et al. 2021) — needed for Issue #11/#12.
