# Two-track architecture: from-scratch GPT plus separate Grounded Q&A

We build a 100% from-scratch GPT (**Base Model** and **Chat Model**) trained on the **Bhajan Corpus** in Modules 1–8, and a separate **Grounded Q&A** subsystem (retrieval over the **Bhajan Corpus** with an optional pretrained multilingual model / LoRA) in Module 9. Combining both tracks lets us master every transformer internal firsthand while still answering thematic and poetic-meaning questions with accurate, verifiable **Citations**.

## Considered Options

- **From-scratch GPT only**: Fails the Q&A goal — a ~3M–6M parameter model trained solely on ~2,100 **Bhajans** cannot reliably produce exact canonical source URLs or nuanced prose explanations of Gandhiji, religion, and poetic meaning.
- **RAG / LoRA on a pretrained LLM only**: Delivers accurate Q&A faster, but leaves transformer internals (attention, tokenization, pretraining, SFT loss masking) a black box.

## Consequences

- The **Chat Model** (SFT on the from-scratch **Base Model**) exists to teach SFT mechanics and expose small-model boundaries empirically, not to serve as the factual Q&A engine.
- **Grounded Q&A** is decoupled from the from-scratch model weights and depends only on the normalized **Bhajan Corpus**.
