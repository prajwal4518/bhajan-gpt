# Dual Architecture Modes: classic GPT-2 baseline plus modern upgrades

We build the classic GPT-2 transformer block first (learned positional embeddings, Pre-LayerNorm, GELU MLP, standard causal attention) and then add modern upgrades (RMSNorm, RoPE, SwiGLU, KV Cache) behind selectable **Architecture Mode** configuration rather than building a Llama-style architecture from day one. This keeps the initial transformer minimal and readable when learning fundamentals, while enabling clean A/B comparisons of training stability, loss, and decoding latency on the same **Bhajan Corpus**.

## Considered Options

- **Modern Llama/Gemma architecture only**: Fewer code paths, but front-loads RoPE rotary math, gated SwiGLU projections, and KV-cache state management before the core attention mechanism is internalized.
- **Separate parallel model codebases**: Keeps each implementation isolated, but duplicates training, checkpointing, and generation plumbing and makes controlled comparisons harder.

## Consequences

- Model checkpoints must record their **Architecture Mode** metadata so inference and checkpoint resumption reconstruct the exact matching block components.
- Both modes share the same token-in / logits-out contract so training, sampling, and tests work identically across them.
