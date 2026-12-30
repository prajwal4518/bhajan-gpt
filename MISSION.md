# Mission: Build Bhajan-GPT From Scratch

## Why
As a DevOps engineer moving into MLOps and LLMOps, I want to stop treating Large Language Models as black-box APIs and build a real GPT-style model from scratch in Python and PyTorch on Rashtrasant Tukdoji Maharaj's Marathi and Hindi **Bhajans**, plus a **Grounded Q&A** capstone that accurately answers thematic and poetic-meaning questions with verifiable **Citations**.

## Success looks like
- Acquire, clean (Unicode NFC), and whole-**Bhajan** split the **Bhajan Corpus** locally without committing scraped third-party content or source domains to git.
- Implement both a character-level Devanagari **Tokenizer** and a custom from-scratch BPE **Tokenizer** and measure real compression gains.
- Build and pretrain a classic GPT-2 **Base Model** from scratch (`tiny-cpu` locally on Intel i5; `bhajan-gpu` on Colab T4), run Stage 2 **Supervised Fine-Tuning (SFT)** into a **Chat Model**, and compare against modern **Architecture Mode** upgrades (RMSNorm, RoPE, SwiGLU, KV Cache).
- Ship a **Grounded Q&A** capstone returning verifiable **Citations** (canonical source ID/URL + verbatim excerpt) for questions on Gandhiji, religion, and poetic meaning — and explain the exact trade-offs across **Pretraining**, **SFT**, **Grounded Q&A**, and LoRA.

## Constraints
- Local machine is CPU-only Intel Core i5 (WSL2); use CPU-only PyTorch locally via `uv` and reserve Google Colab T4 GPU for full training runs via a thin notebook importing the package.
- Keep lessons short (~5 minutes), concrete (input → output data flow first), and interactive before coding small TDD vertical slices.
- Never hardcode third-party source domains or commit bulk scraped data to public files or GitHub issues.

## Out of scope
- Production web serving, Kubernetes/Terraform deployment, or distributed multi-GPU training.
- RLHF/DPO preference alignment or custom CUDA/Triton kernels.
- Relying on the small ~3M–6M parameter from-scratch model as a factual citation engine.
