# CME 295 — Practical LLM Engineering

[Course playlist](https://www.youtube.com/watch?v=Ub3GoFaUcds&list=PLoROMvodv4rOCXd21gf0CF4xr35yINeOy)

Lecture 1 - Transformer: lnkd.in/dGnQW39t

Lecture 2 - Transformer-Based Models & Tricks: lnkd.in/dT_VEpVH

Lecture 3 - Tranformers & Large Language Models: lnkd.in/dwjjpjaP

Lecture 4 - LLM Training: lnkd.in/dSi_xCEN

Lecture 5 - LLM tuning: lnkd.in/dUK5djpB

Lecture 6 - LLM Reasoning: lnkd.in/dAGQTNAM

Lecture 7 - Agentic LLMs: lnkd.in/dWD4j7vm

Lecture 8 - LLM Evaluation: lnkd.in/ddxE5zvb

Lecture 9 - Recap & Current Trends: lnkd.in/dGsTd8jN

---

## ch0 — SmallGPT on TinyStories

A complete GPT-style language model trained from scratch on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset.  
Educational implementation covering BPE tokenization, causal self-attention, training, inference, and model analysis.

**→ [Open Architecture Diagram](ch0_tiny_llm/architecture_diagram.html)**

The diagram covers:

| Section | Contents |
|---|---|
| **① BPE Tokenizer** | Training phase, vocabulary structure (2 000 tokens), encoding example |
| **② SmallGPT Architecture** | Full forward pass with tensor shapes, causal mask, model config |
| **③ Training Pipeline** | Data prep → StoryDataset → AdamW + cosine LR → checkpointing |
| **④ Inference Pipeline** | Load → encode → autoregressive generation loop → decode |
| **⑤ File Map** | Role of each source file |

### Project structure

```
ch0_tiny_llm/
├── tokenizer.py            # BPE tokenizer (from scratch, no external deps)
├── model.py                # SmallGPT — 4-layer decoder-only transformer (~1.7 M params)
├── train.py                # End-to-end training script
├── inference.py            # Generator class + CLI
├── model_analysis.ipynb    # Deep-dive analysis notebook
└── architecture_diagram.html  # Full architecture & process-flow diagram
```

### Quick start

```bash
# 1. Train (adjust max_stories in TrainConfig for speed)
python ch0_tiny_llm/train.py

# 2. Generate text
python ch0_tiny_llm/inference.py --prompt "Once upon a time"

# 3. Analyse the model — open model_analysis.ipynb and run all cells
```

### Model config (defaults)

| Hyperparameter | Value |
|---|---|
| vocab_size (BPE) | 2 000 |
| context_len | 256 tokens |
| embed_dim | 128 |
| n_heads | 4 |
| n_layers | 4 |
| MLP hidden | 512 (4×) |
| Total params | ~1.7 M |

---
