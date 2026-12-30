# Bhajan-GPT

Bhajan-GPT is an educational from-scratch GPT language model and citation-backed question-answering system built around Rashtrasant Tukdoji Maharaj's Marathi and Hindi bhajans.

## Bhajan Domain & Corpus

**Bhajan**:
A devotional poem composed by Rashtrasant Tukdoji Maharaj, identified by its canonical source ID and URL, consisting of a title, an optional **Chorus**, ordered **Stanzas**, and a **Language** tag.
_Avoid_: Song, poem, hymn, document, record

**Chorus**:
The repeating refrain of a **Bhajan**, traditionally sung between **Stanzas** (known in Marathi/Hindi as *tek* / टेक).
_Avoid_: Tek, refrain, hook

**Stanza**:
A single verse block within a **Bhajan**, ordered sequentially after the **Chorus**.
_Avoid_: Kadve, paragraph, chunk, verse

**Language**:
The language classification of a **Bhajan**: `marathi`, `hindi`, `mixed`, or `unknown`.
_Avoid_: Locale, dialect

**Raw Snapshot**:
An unmodified local capture of source pages fetched from the configured source site before normalization.
_Avoid_: Raw data, scrape dump, cache

**Bhajan Corpus**:
The complete normalized collection of **Bhajans** used for **Tokenizer** training, **Pretraining**, and **Grounded Q&A**.
_Avoid_: Dataset, data, corpus dump

**Test Fixture**:
A tiny, version-controlled sample of **Bhajans** used for offline verification without requiring the full **Bhajan Corpus**.
_Avoid_: Mock data, sample corpus, mini dataset

**Dataset Split**:
A partition of the **Bhajan Corpus** into training and validation subsets assigned strictly by whole **Bhajan** so no **Bhajan** spans both subsets.
_Avoid_: Train/val slice, token split, fold

## Tokenization & Modeling

**Tokenizer**:
A reversible mapping between **Bhajan** text and integer token sequences, built either at the character level or as a subword vocabulary learned from the **Bhajan Corpus**.
_Avoid_: Encoder, vocab, parser

**Context Window**:
The fixed maximum length of a token sequence the model inspects at one time when predicting the next token.
_Avoid_: Block size, sequence length, chunk size

**Model Preset**:
A named capacity profile for a **Base Model** tailored to a target hardware tier, separating fast local CPU development from GPU training.
_Avoid_: Config, size tier, flavor

**Architecture Mode**:
The selectable transformer block design—classic GPT-2 baseline or modern upgraded variant—supported within the same model family for direct comparison.
_Avoid_: Model version, variant, backbone

## Training Stages & Capabilities

**Pretraining**:
Next-token prediction training over the **Bhajan Corpus** that produces a **Base Model**.
_Avoid_: Training, language modeling run

**Base Model**:
A from-scratch autoregressive language model produced by **Pretraining** on the **Bhajan Corpus**, capturing **Bhajan** rhythm, vocabulary, and structure.
_Avoid_: The model, GPT, pretrained weights

**Conversation Example**:
A single user prompt paired with a target assistant reply used during **Supervised Fine-Tuning (SFT)**.
_Avoid_: Chat sample, SFT row, Q&A pair

**Supervised Fine-Tuning (SFT)**:
Second-stage training of a **Base Model** on **Conversation Examples**, where learning signal is applied only to assistant replies and masked on user prompts.
_Avoid_: Fine-tuning, chat tuning, instruction tuning

**Chat Model**:
A **Base Model** adapted through **Supervised Fine-Tuning (SFT)** to follow turn-based user/assistant prompts.
_Avoid_: Assistant model, fine-tuned GPT, chatbot

**Grounded Q&A**:
The retrieval-backed question-answering capability over the **Bhajan Corpus** that answers thematic and poetic-meaning questions with verifiable **Citations**.
_Avoid_: RAG, search, Bhajan chat

**Citation**:
A verifiable reference attached to a **Grounded Q&A** answer, pairing a **Bhajan**'s canonical source ID and URL with the supporting excerpt from that **Bhajan**.
_Avoid_: Source, link, reference
