# Bhajan-GPT Resources

Curated primary sources used to ground lessons and reference sheets. Only verified sources opened during sessions are listed here.

## Knowledge

- [Unicode Standard Annex #15 (UAX #15): Unicode Normalization Forms](https://unicode.org/reports/tr15/)
  Official Unicode Consortium specification defining canonical vs. compatibility equivalence, `NFC`/`NFD`/`NFKC`/`NFKD`, combining classes, and the Composition Exclusion Table. Use for: why visually identical Devanagari strings differ in code points and why **NFC** is our canonical normalization standard.
- [Python `unicodedata` Standard Library Documentation](https://docs.python.org/3/library/unicodedata.html)
  Official Python 3 reference for `unicodedata.normalize()`, `unicodedata.is_normalized()`, and Unicode character metadata. Use for: implementing and testing Devanagari normalization in the corpus pipeline.
- [PyTorch `torch.nn.Embedding` Documentation](https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html)
  Official PyTorch reference for learnable integer-ID-to-vector lookup tables. Use for: Bigram token-to-logit tables (Issue #4) and GPT token/positional embeddings (Issue #6).
- [PyTorch `torch.nn.functional.cross_entropy` Documentation](https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)
  Official PyTorch reference combining `log_softmax` and negative log-likelihood loss cleanly from raw logits. Use for: next-token language modeling loss and **SFT** `ignore_index` masking.
- [PyTorch `torch.multinomial` Documentation](https://pytorch.org/docs/stable/generated/torch.multinomial.html)
  Official PyTorch reference for sampling token indices from probability distributions. Use for: autoregressive next-token decoding in Bigram and GPT models.
- [Paper: _Neural Machine Translation of Rare Words with Subword Units_ — Sennrich, Haddow & Birch (ACL 2016 / arXiv:1508.07909)](https://arxiv.org/abs/1508.07909)
  Foundational paper adapting Byte-Pair Encoding (BPE) from compression to open-vocabulary subword tokenization. Use for: understanding iterative pair merging and why subwords solve OOV words.
- [Repo: `karpathy/minbpe` — Minimal, clean code for the BPE algorithm](https://github.com/karpathy/minbpe)
  Clean educational reference implementation of byte-level BPE (`BasicTokenizer` and `RegexTokenizer`) showing training merges, rank-ordered encoding, and special-token handling. Use for: designing and verifying our from-scratch Devanagari BPE **Tokenizer** (Issue #5).
- [Paper: _Attention Is All You Need_ — Vaswani et al. (NeurIPS 2017 / arXiv:1706.03762)](https://arxiv.org/abs/1706.03762)
  Foundational paper introducing Scaled Dot-Product Attention (`softmax(QK^T / sqrt(d_k)) V`) and Multi-Head Attention. Use for: building causal multi-head self-attention and transformer blocks (Issue #6).
- [PyTorch `torch.nn.LayerNorm` Documentation](https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)
  Official PyTorch reference for feature-wise Layer Normalization. Use for: GPT-2 Pre-LayerNorm sub-blocks and final LayerNorm (Issue #6).
- [PyTorch `torch.nn.GELU` Documentation](https://pytorch.org/docs/stable/generated/torch.nn.GELU.html)
  Official PyTorch reference for Gaussian Error Linear Units. Use for: classic GPT-2 feed-forward MLP activation (Issue #6).
- [PyTorch `torch.tril` Documentation](https://pytorch.org/docs/stable/generated/torch.tril.html)
  Official PyTorch reference for lower-triangular matrix masks. Use for: causal attention masking so tokens never attend to future positions (Issue #6).
- [Paper: _Decoupled Weight Decay Regularization_ — Loshchilov & Hutter (ICLR 2019 / arXiv:1711.05101)](https://arxiv.org/abs/1711.05101)
  Foundational paper introducing AdamW by decoupling weight decay from adaptive gradient scaling. Use for: understanding why AdamW generalizes better than L2-regularized Adam during **Pretraining** (Issue #7).
- [Paper: _SGDR: Stochastic Gradient Descent with Warm Restarts_ — Loshchilov & Hutter (ICLR 2017 / arXiv:1608.03983)](https://arxiv.org/abs/1608.03983)
  Introduces cosine annealing learning-rate decay schedules. Use for: warmup + cosine learning-rate scheduling in `pretraining.py` (Issue #7).
- [PyTorch `torch.optim.AdamW` Documentation](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
  Official PyTorch reference for decoupled weight decay AdamW optimization. Use for: parameter-group optimizer construction and checkpoint state persistence (Issue #7).
- [PyTorch `torch.nn.utils.clip_grad_norm_` Documentation](https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
  Official PyTorch reference for global gradient norm clipping. Use for: stabilizing **Pretraining** against noisy gradient spikes (Issue #7).
- [Paper: _The Curious Case of Neural Text Degeneration_ — Holtzman et al. (ICLR 2020 / arXiv:1904.09751)](https://arxiv.org/abs/1904.09751)
  Demonstrates why likelihood-maximizing greedy decoding loops and introduces nucleus (`top_p`) sampling. Use for: autoregressive decoding knobs in `generation.py` (Issue #7).
- [Paper: _Mixed Precision Training_ — Micikevicius et al. (ICLR 2018 / arXiv:1710.03740)](https://arxiv.org/abs/1710.03740)
  Introduces FP32 master weights, FP16 forward/backward arithmetic, and dynamic loss scaling to prevent gradient underflow. Use for: understanding CUDA `fp16` mixed precision on Colab T4 (Issue #8).
- [PyTorch Automatic Mixed Precision (`torch.amp`) Documentation](https://pytorch.org/docs/stable/amp.html)
  Official PyTorch reference for `torch.amp.autocast` and `torch.amp.GradScaler`. Use for: device-agnostic mixed-precision **Pretraining** in `pretraining.py` (Issue #8).
- [PyTorch Automatic Mixed Precision Examples](https://pytorch.org/docs/stable/notes/amp_examples.html)
  Official PyTorch recipes for `GradScaler`, unscaling before `clip_grad_norm_`, and checkpointing scaler state. Use for: implementing and resuming CUDA `fp16` **Pretraining** cleanly (Issue #8).
- [Paper: _Training language models to follow instructions with human feedback_ — Ouyang et al. (NeurIPS 2022 / arXiv:2203.02155)](https://arxiv.org/abs/2203.02155)
  Foundational InstructGPT paper detailing Stage 2 **Supervised Fine-Tuning (SFT)** on prompt/demonstration pairs to adapt a **Base Model** into a turn-following **Chat Model**. Use for: **SFT** formatting, assistant-only loss masking, and small-model boundary analysis (Issue #9).

## Gaps

Primary sources to fetch and verify in upcoming modules:
- Modern upgrades (RMSNorm, RoPE, SwiGLU, KV Cache papers/specs) — needed for Issue #10.
- Retrieval-Augmented Generation & LoRA (Lewis et al. 2020; Hu et al. 2021) — needed for Issue #11/#12.
