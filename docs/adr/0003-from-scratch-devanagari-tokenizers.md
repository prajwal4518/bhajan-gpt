# From-scratch Devanagari tokenizers (Character then BPE)

We implement our **Tokenizers** from scratch in two stages—first a character-level Devanagari **Tokenizer**, then a custom Byte-Pair Encoding (BPE) **Tokenizer** trained on the **Bhajan Corpus**—instead of importing `tiktoken` or SentencePiece. Hand-rolling both teaches how text becomes token IDs and avoids English-centric vocabularies that shatter Devanagari UTF-8 bytes into long, wasteful token sequences.

## Considered Options

- **Use `tiktoken` (GPT-2 / `cl100k_base`)**: Production-fast with zero tokenizer code, but fragments Marathi/Hindi Devanagari into many byte-level tokens per character, wasting the small **Context Window** and hiding how BPE works.
- **Train SentencePiece / HuggingFace `tokenizers`**: Produces compact Devanagari vocabularies quickly, but obscures the merge algorithm that is a core learning objective.

## Consequences

- Checkpoints and embedding tables are bound to our custom **Tokenizer** artifact format; changing the vocabulary or normalization rules requires retraining downstream models.
- The two-stage progression means the training pipeline accepts any **Tokenizer** conforming to a single encode/decode interface.
