# SmallGPT — Complete Architecture & Implementation Reference

This document is a complete technical reference for SmallGPT: a from-scratch, educational
GPT-style language model trained on the TinyStories dataset. It covers every component in
full detail — tokenization, data preparation, model architecture, training procedure, and
inference — so that the model can be fully explained from this document alone.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [File Structure](#2-file-structure)
3. [Dataset — TinyStories](#3-dataset--tinystories)
4. [BPE Tokenizer](#4-bpe-tokenizer)
5. [Data Preparation & Dataset Class](#5-data-preparation--dataset-class)
6. [Model Architecture — SmallGPT](#6-model-architecture--smallgpt)
   - 6.1 [ModelConfig — Hyperparameters](#61-modelconfig--hyperparameters)
   - 6.2 [Token Embedding](#62-token-embedding)
   - 6.3 [Positional Embedding](#63-positional-embedding)
   - 6.4 [Embedding Dropout](#64-embedding-dropout)
   - 6.5 [CausalSelfAttention](#65-causalselfAttention)
   - 6.6 [MLP (Feed-Forward Network)](#66-mlp-feed-forward-network)
   - 6.7 [TransformerBlock](#67-transformerblock)
   - 6.8 [Final LayerNorm](#68-final-layernorm)
   - 6.9 [Language Model Head & Weight Tying](#69-language-model-head--weight-tying)
   - 6.10 [Weight Initialisation](#610-weight-initialisation)
   - 6.11 [Full Forward Pass — Tensor Shape Walkthrough](#611-full-forward-pass--tensor-shape-walkthrough)
   - 6.12 [Cross-Entropy Loss Computation](#612-cross-entropy-loss-computation)
7. [Training Procedure](#7-training-procedure)
   - 7.1 [TrainConfig — All Hyperparameters](#71-trainconfig--all-hyperparameters)
   - 7.2 [AdamW Optimiser](#72-adamw-optimiser)
   - 7.3 [Learning Rate Schedule](#73-learning-rate-schedule)
   - 7.4 [Gradient Clipping](#74-gradient-clipping)
   - 7.5 [Training Loop Step-by-Step](#75-training-loop-step-by-step)
   - 7.6 [Validation & Checkpointing](#76-validation--checkpointing)
   - 7.7 [Resuming Training](#77-resuming-training)
8. [Inference — Text Generation](#8-inference--text-generation)
9. [Parameter Count Breakdown](#9-parameter-count-breakdown)
10. [Design Decisions & Rationale](#10-design-decisions--rationale)
11. [Glossary](#11-glossary)

---

## 1. Project Overview

**SmallGPT** is a decoder-only transformer language model (GPT family) built for educational
purposes. The goal is to learn to generate coherent children's stories by training on the
TinyStories dataset.

| Property | Value |
|---|---|
| Model family | GPT — decoder-only transformer |
| Training objective | Next-token prediction (causal language modelling) |
| Tokenizer | BPE (Byte Pair Encoding), trained from scratch |
| Vocabulary size | 2 000 BPE tokens |
| Context window | 256 BPE tokens |
| Model parameters | ~1.7 M |
| Dataset | TinyStories (2.1 M short children's stories) |
| Framework | PyTorch |

---

## 2. File Structure

```
ch0_tiny_llm/
├── tokenizer.py            # BPETokenizer — train / encode / decode / save / load
├── model.py                # ModelConfig, CausalSelfAttention, MLP,
│                           #   TransformerBlock, SmallGPT
├── train.py                # TrainConfig, StoryDataset, training loop,
│                           #   checkpoint helpers
├── inference.py            # Generator class, CLI
├── model_analysis.ipynb    # Jupyter notebook — deep-dive analysis
├── architecture_diagram.html  # Visual HTML diagram
├── architecture.md         # This file
└── checkpoints/
    ├── best_model.pt       # Best checkpoint by validation loss
    ├── final_model.pt      # Checkpoint at end of training
    ├── ckpt_step<N>.pt     # Periodic checkpoints every 500 steps
    └── tokenizer.json      # Saved BPE vocab + merge table
```

---

## 3. Dataset — TinyStories

**Source**: `C:\00_project_code\small_llm\01_karpathy_gpt\data\tiny_story\`

Two CSV files:
- `train.csv` — ~2.1 million short children's stories
- `validation.csv` — held-out stories for evaluation

Each CSV has a single column named `text`. Each row is one story, typically 2–5 sentences
written for children aged 3–4. The stories are short, simple, and consistent in style —
an ideal dataset for a small language model because the patterns are learnable within ~1–2 M
parameters.

**Why TinyStories?**  
A GPT-2-sized model trained on internet text needs hundreds of millions of parameters to
produce coherent output. TinyStories is designed so that small models (1 M–10 M params)
can generate grammatically correct, coherent stories — making it perfect for education.

---

## 4. BPE Tokenizer

**File**: `tokenizer.py`  
**Class**: `BPETokenizer`

### 4.1 What is BPE?

Byte Pair Encoding (Sennrich et al. 2016) is a data-compression-inspired algorithm for
building sub-word vocabularies. It starts from individual characters and iteratively merges
the most frequent adjacent pair into a new token. This continues until the target vocabulary
size is reached.

Advantages over character-level tokenization:
- Common words (`"the"`, `"little"`, `"once"`) become single tokens instead of 3–6 chars.
- The model processes ~4× more semantic content per context step.
- The same 256-token context covers ~1 000 characters vs ~256 chars.
- Used by GPT-2, GPT-3, LLaMA, and essentially every modern production LLM.

### 4.2 Vocabulary Layout

```
id = 0          → <PAD>   (special padding / null token)
id = 1 … N_chars → base characters (one per unique character in training corpus, sorted)
id = N_chars+1 … → learned merge tokens, in the order they were created
```

For a corpus with 256 unique characters and `vocab_size=2000`:
- 1 PAD token
- ~256 base character tokens
- ~1743 learned merge tokens

### 4.3 Pre-tokenisation

Before BPE training or encoding, the text is split into "pre-tokens" using the regex:

```python
_PRETOK = re.compile(r"[a-zA-Z']+|[^a-zA-Z']")
```

This splits text into:
- Runs of letters and apostrophes (e.g., `"Once"`, `"it's"`)
- Individual non-letter characters (spaces, digits, punctuation each become their own pre-token)

BPE merges are learned *within* pre-tokens only, not across word boundaries. This prevents
undesirable merges like `"e "` (end of word + space) and mirrors how GPT-2's BPE works.

### 4.4 Training Algorithm (Step-by-Step)

```
Input: list of text strings, target vocab_size

1. Pre-tokenize all texts → list of words (via _PRETOK regex)
2. Count word frequencies: Counter({word: freq})
   → only unique words need to be processed; duplicates are handled by freq weights

3. Build base vocabulary:
   - Add <PAD> at id=0
   - For each unique character in corpus (sorted): add char → new_id
   → After this step: vocab contains all base characters

4. Represent each unique word as a tuple of its character ids
   → word_splits: Dict[str, Tuple[int, ...]]

5. Merge loop — repeat (vocab_size - n_base) times:
   a. Count all adjacent (id_a, id_b) pairs across all words, weighted by word frequency
   b. Select the pair with the highest frequency (ties broken arbitrarily)
   c. Create new token: new_id = len(vocab)
                         new_tok = vocab[id_a] + vocab[id_b]
      Add to vocab dict and merges table: merges[(id_a, id_b)] = new_id
   d. Replace every occurrence of (id_a, id_b) in word_splits with new_id
   e. If no more pairs exist (stop early condition), break

6. Save vocab + merges to tokenizer.json
```

**Example merge sequence (TinyStories corpus):**

| Merge rank | Token A | Token B | New token | Notes |
|---|---|---|---|---|
| 1st | `'t'` | `'h'` | `'th'` | Most frequent English pair |
| 2nd | `'th'` | `'e'` | `'the'` | Builds on previous merge |
| 3rd | `' '` | `'t'` | `' t'` | Space-prefixed tokens (GPT-2 style) |
| later | `' l'` | `'ittle'` | `' little'` | Full word forms emerge |

### 4.5 Encoding Algorithm

```
Input: text string
Output: list of integer token ids

1. Apply _PRETOK regex → list of pre-token strings
2. For each pre-token word:
   a. Map each character → base id (unknown chars → PAD_ID=0, silently skipped)
   b. Greedy merge loop:
      - Find the adjacent pair (ids[i], ids[i+1]) with the lowest merge rank
        (lowest new_id value = highest priority = was learned earliest)
      - Apply that merge, replacing the pair with new_id
      - Repeat until no mergeable pair remains in the current word
   c. Extend result list with final ids
3. Return flat list of ids
```

The greedy lowest-rank strategy is equivalent to applying the merges in the order they were
learned, which exactly mirrors the training procedure.

### 4.6 Decoding Algorithm

```python
def decode(ids: List[int]) -> str:
    return "".join(vocab.get(i, "") for i in ids if i != PAD_ID)
```

Each id is looked up in `vocab` (id → string). The strings are concatenated. PAD tokens
are silently dropped. No special handling needed because every BPE token's string already
contains the exact characters it represents (including spaces).

### 4.7 Save / Load Format

The tokenizer is persisted as a JSON file with two keys:

```json
{
  "vocab":  { "0": "<PAD>", "1": "a", "2": "b", ... , "432": "the", ... },
  "merges": { "1,2": 257, "257,3": 300, ... }
}
```

- `vocab` keys are string-encoded integers → token string
- `merges` keys are `"id_a,id_b"` → `new_id` (JSON does not support tuple keys)

On load, keys are converted back to integers.

---

## 5. Data Preparation & Dataset Class

**File**: `train.py`

### 5.1 Loading Stories

```python
def load_stories(csv_path, max_stories) -> list[str]:
    df = pd.read_csv(csv_path, nrows=max_stories, usecols=["text"])
    df = df.dropna(subset=["text"])
    return df["text"].tolist()
```

`nrows` is used to limit how many rows pandas reads — it does not load the full 2.1 M rows
into memory.  Default `max_stories=20_000` for a reasonable training run; `1_000` for quick
experiments.

### 5.2 Encoding to a Flat Token Sequence

```python
def stories_to_token_ids(stories, tokenizer) -> list[int]:
    combined = "\n\n".join(stories)   # double newline = story boundary
    return tokenizer.encode(combined)
```

All stories are joined into a single long string, then encoded as one flat list. This is the
standard technique for language model training:
- No padding is wasted between stories.
- The model sees story boundaries as `"\n\n"` tokens naturally.
- A single large flat array is memory-efficient and fast to slice into windows.

For `max_stories=20_000`:
- ~20 M characters in combined text
- ~5 M BPE tokens (4× compression ratio)

### 5.3 Train / Validation Split

```python
split_at  = int(len(all_ids) * (1 - val_fraction))  # 0.95 default
train_ids = all_ids[:split_at]
val_ids   = all_ids[split_at:]
```

A simple sequential split at 95%/5%. The validation set is the *last* 5% of the token
stream (last ~5% of stories). No shuffling at the story level before splitting — this
is fine for language modelling since the model sees all positions independently.

### 5.4 StoryDataset — Sliding Window

```python
class StoryDataset(Dataset):
    def __init__(self, token_ids: list, context_len: int):
        self.data        = torch.tensor(token_ids, dtype=torch.long)
        self.context_len = context_len

    def __len__(self) -> int:
        return len(self.data) - self.context_len   # number of valid start positions

    def __getitem__(self, idx: int):
        chunk     = self.data[idx : idx + context_len + 1]
        input_ids = chunk[:-1]   # tokens 0 … context_len-1
        targets   = chunk[1:]    # tokens 1 … context_len   (shifted by 1)
        return input_ids, targets
```

**Key concept — next-token prediction:**  
For every position `i` in `input_ids`, the model must predict `targets[i]` = `input_ids[i+1]`.
This is causal language modelling: predict the next token given all previous tokens.

For `len(all_ids)=5_000_000` and `context_len=256`:
- Training windows: ~4.75 M
- Each window is a contiguous slice of the token stream

**DataLoader settings:**
```python
DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=(device=="cuda"))
```
- `shuffle=True` — randomizes which windows are seen in each epoch
- `num_workers=0` — safest on Windows (avoids multiprocessing spawn issues)
- `pin_memory=True` on CUDA — speeds up CPU→GPU transfer

---

## 6. Model Architecture — SmallGPT

**File**: `model.py`  
**Class**: `SmallGPT`

SmallGPT is a **decoder-only transformer** in the GPT family. It uses:
- Pre-LayerNorm (more stable than original post-norm)
- Learned positional embeddings (not sinusoidal)
- Causal self-attention (no cross-attention, no encoder)
- Weight-tied input/output embeddings
- No bias terms on Linear and attention projection layers

### 6.1 ModelConfig — Hyperparameters

```python
@dataclass
class ModelConfig:
    vocab_size:  int   = 128    # overridden to 2000 by BPE tokenizer
    context_len: int   = 256    # max sequence length
    embed_dim:   int   = 128    # hidden dimension (width of all layers)
    n_heads:     int   = 4      # number of attention heads
    n_layers:    int   = 4      # number of stacked transformer blocks
    dropout:     float = 0.1    # dropout probability
```

Derived values:
- `head_dim = embed_dim / n_heads = 128 / 4 = 32` — dimension per attention head
- `mlp_hidden = 4 × embed_dim = 512` — hidden dimension inside MLP

### 6.2 Token Embedding

```python
self.token_emb = nn.Embedding(vocab_size, embed_dim)
# → weight matrix shape: (2000, 128)
```

Maps each integer token id to a learned dense vector of size `embed_dim=128`.
- Input: `(B, T)` integer tensor (token ids, values in range `[0, vocab_size)`)
- Output: `(B, T, 128)` float tensor

The embedding lookup is simply indexing rows of the weight matrix. No computation beyond a
table lookup. The embedding dimension is the same as all hidden dimensions in the model —
there is no projection needed.

### 6.3 Positional Embedding

```python
self.pos_emb = nn.Embedding(context_len, embed_dim)
# → weight matrix shape: (256, 128)
```

Maps each position index `0, 1, 2, ..., T-1` to a learned dense vector of size 128.
This is the GPT-2 approach (learned positional embeddings), as opposed to:
- Fixed sinusoidal embeddings (original "Attention is All You Need" paper)
- Rotary embeddings / ALiBi (used in LLaMA, modern LLMs)

**Why learned?** Learned positional embeddings are simpler to implement and work well when
the context length is fixed during training. The model learns which position patterns are
meaningful directly from data.

In the forward pass:
```python
positions = torch.arange(T, device=idx.device)   # [0, 1, 2, ..., T-1]
x = self.emb_drop(self.token_emb(idx) + self.pos_emb(positions))
```

The token and position embeddings are **added element-wise**. This means the model must
learn to separate "what token is here" from "where is this token" in a shared 128-dim space.

### 6.4 Embedding Dropout

```python
self.emb_drop = nn.Dropout(config.dropout)   # p=0.1
```

Applied immediately after the token + position embedding sum. During training, each element
of the embedding vector is independently zeroed out with probability 0.1 (and the remaining
elements are scaled by `1/(1-0.1)` to preserve expected magnitude). Helps prevent
over-reliance on specific embedding dimensions.

At inference time (`model.eval()`), dropout is a no-op — all elements pass through.

### 6.5 CausalSelfAttention

**Class**: `CausalSelfAttention`

This is the core mechanism that allows tokens to communicate with each other. It is a
standard multi-head self-attention with a causal mask enforcing that each token can only
attend to itself and previous tokens (no "peeking into the future").

#### 6.5.1 Layers Inside

```python
self.c_attn  = nn.Linear(embed_dim, 3 * embed_dim, bias=False)  # QKV projection
self.c_proj  = nn.Linear(embed_dim, embed_dim, bias=False)       # output projection
self.attn_drop  = nn.Dropout(dropout)   # on attention weights
self.resid_drop = nn.Dropout(dropout)   # on output
```

A single large linear layer `c_attn` produces Q, K, and V by computing `embed_dim × 3`
outputs and splitting them — this is more efficient than three separate linear layers because
it can be computed in one matrix multiplication.

#### 6.5.2 Causal Mask

```python
self.register_buffer(
    "causal_mask",
    torch.tril(torch.ones(context_len, context_len)).view(1, 1, context_len, context_len)
)
```

A lower-triangular matrix of ones, registered as a **buffer** (not a parameter — not
updated by the optimiser, but moves to the correct device with the model).

```
position →    0  1  2  3  4
           0 [1  0  0  0  0]
           1 [1  1  0  0  0]
           2 [1  1  1  0  0]
           3 [1  1  1  1  0]
           4 [1  1  1  1  1]
```

Positions marked `0` are masked to `-inf` before softmax → become `~0` probability →
effectively invisible to the attention computation.

#### 6.5.3 Forward Pass (Step-by-Step)

```
Input x: (B, T, 128)

Step 1: QKV projection
  qkv = c_attn(x)                    → (B, T, 384)
  q, k, v = split(qkv, 128, dim=2)   → each (B, T, 128)

Step 2: Reshape for multi-head attention
  q = q.view(B, T, 4, 32).transpose(1,2)   → (B, 4, T, 32)
  k = k.view(B, T, 4, 32).transpose(1,2)   → (B, 4, T, 32)
  v = v.view(B, T, 4, 32).transpose(1,2)   → (B, 4, T, 32)

Step 3: Scaled dot-product attention scores
  scale  = 1 / sqrt(32) = 0.177
  scores = (q @ k.T) * scale               → (B, 4, T, T)
    → each scores[b, h, i, j] = similarity of query at position i
      with key at position j, for head h in batch b

Step 4: Apply causal mask
  scores = scores.masked_fill(causal_mask[:,:,:T,:T] == 0, -inf)
    → upper triangle positions become -inf

Step 5: Softmax → attention weights
  weights = softmax(scores, dim=-1)         → (B, 4, T, T)
  weights = attn_drop(weights)
    → each row sums to 1.0; upper triangle ≈ 0

Step 6: Weighted sum of values
  out = weights @ v                         → (B, 4, T, 32)

Step 7: Reassemble heads
  out = out.transpose(1,2).contiguous().view(B, T, 128)

Step 8: Output projection + residual dropout
  out = resid_drop(c_proj(out))             → (B, T, 128)
```

**Why scale by `1/sqrt(head_dim)`?**  
Without scaling, the dot products grow large as `head_dim` increases, pushing the softmax
into a saturated region where gradients vanish. Dividing by `sqrt(head_dim)` keeps the
pre-softmax scores in a reasonable range.

**Why multiple heads?**  
Each head can attend to different aspects of the sequence simultaneously (e.g., one head
might track syntactic structure, another semantic similarity). The results are concatenated
and projected back to `embed_dim`.

### 6.6 MLP (Feed-Forward Network)

**Class**: `MLP`

```python
self.fc1     = nn.Linear(embed_dim, 4 * embed_dim, bias=False)  # 128 → 512
self.gelu    = nn.GELU()
self.fc2     = nn.Linear(4 * embed_dim, embed_dim, bias=False)  # 512 → 128
self.dropout = nn.Dropout(dropout)
```

Forward:
```
x: (B, T, 128)
→ fc1:     (B, T, 512)   expand 4×
→ GELU:    (B, T, 512)   non-linear activation
→ fc2:     (B, T, 128)   project back
→ dropout: (B, T, 128)   regularization
```

**Why 4× expansion?** The 4× ratio comes from the original transformer paper and GPT-2.
It has been empirically found to work well across a wide range of model sizes.

**Why GELU instead of ReLU?**  
GELU (Gaussian Error Linear Unit) is a smooth approximation to ReLU that allows small
negative values through near zero. It has been consistently shown to work better than ReLU
in transformer models. Formula: `GELU(x) = x * Φ(x)` where `Φ` is the Gaussian CDF.

**Role of the MLP in the transformer:**  
The attention layer aggregates information *across positions* (token i sees tokens 0..i).
The MLP then processes each position *independently* (no cross-position communication),
applying a non-linear transformation. Together they form a powerful sequence modeller:
attention = "look around and collect context", MLP = "think about what you collected".

### 6.7 TransformerBlock

**Class**: `TransformerBlock`

```python
self.ln1  = nn.LayerNorm(embed_dim)
self.attn = CausalSelfAttention(config)
self.ln2  = nn.LayerNorm(embed_dim)
self.mlp  = MLP(config)
```

Forward:
```python
def forward(self, x):
    x = x + self.attn(self.ln1(x))   # Pre-LN attention + residual
    x = x + self.mlp(self.ln2(x))    # Pre-LN MLP + residual
    return x
```

**Pre-LayerNorm (Pre-LN):**  
LayerNorm is applied *before* the sub-layer (attention or MLP), not after. This is the
"Pre-LN" variant used in GPT-2 and most modern models. The original "Attention is All
You Need" paper used Post-LN (norm after the residual). Pre-LN trains more stably because
the residual path is kept clean — gradients can flow directly from output to input through
the additive residual connection without passing through a normalization.

**LayerNorm:**  
`nn.LayerNorm(embed_dim)` normalises each token vector independently (across the `embed_dim`
dimension, not across the batch or sequence). This stabilises the scale of activations
entering each sub-layer regardless of how deep the network is.

**Residual connections (`x = x + sub_layer(ln(x))`):**  
The output of the sub-layer is *added* to the input rather than replacing it. This:
- Lets gradients flow back to early layers without vanishing
- Lets the sub-layer learn *corrections* rather than the full transformation
- Allows very deep networks to be trained

The model has `n_layers=4` stacked `TransformerBlock` instances.

### 6.8 Final LayerNorm

```python
self.ln_f = nn.LayerNorm(embed_dim)
```

Applied once after all transformer blocks, before the language model head. Without this
final normalization, the output of the last block could have inconsistent scale, making
the linear projection to logits less stable.

### 6.9 Language Model Head & Weight Tying

```python
self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)  # 128 → 2000
# Weight tying:
self.lm_head.weight = self.token_emb.weight
```

The language model head is a simple linear projection from `embed_dim=128` to
`vocab_size=2000`, producing one unnormalized score (logit) per vocabulary token.

**Weight tying**: The `lm_head` weight matrix and `token_emb` weight matrix are set to
be the **same Python object** (shared memory). This means:
- The same 128-dimensional representation is used for both inputting a token and predicting
  that token as output.
- Saves `vocab_size × embed_dim = 2000 × 128 = 256,000` parameters.
- Empirically improves perplexity because the model is forced to learn a consistent
  representation: tokens that are semantically similar should be close in the embedding
  space AND be likely to appear in similar positions.

### 6.10 Weight Initialisation

```python
def _init_weights(self, module):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

All linear and embedding weights are initialized from `N(0, 0.02)`. This small standard
deviation prevents activations from exploding at the start of training.  
`std=0.02` is the value used in GPT-2 and has become a standard default for transformers.  
Biases (when present) are initialized to zero.

### 6.11 Full Forward Pass — Tensor Shape Walkthrough

```
Input:
  idx: (B=64, T=256)  — integer token ids in [0, 1999]

Step 1: Token embedding lookup
  tok_emb = token_emb(idx)         → (64, 256, 128)

Step 2: Positional embedding lookup
  positions = [0, 1, ..., 255]
  pos_emb = pos_emb(positions)     → (256, 128)  broadcast over batch

Step 3: Sum + dropout
  x = emb_drop(tok_emb + pos_emb) → (64, 256, 128)

Step 4: 4× TransformerBlock (each block identical structure, independent weights)
  x = block_0(x)                  → (64, 256, 128)
  x = block_1(x)                  → (64, 256, 128)
  x = block_2(x)                  → (64, 256, 128)
  x = block_3(x)                  → (64, 256, 128)

  Inside each block:
    ln1_out  = LayerNorm(x)        → (64, 256, 128)
    attn_out = CausalSelfAttention(ln1_out):
      qkv    = c_attn(ln1_out)     → (64, 256, 384)
      q,k,v  = split(qkv)         → each (64, 256, 128)
      q,k,v  = reshape            → each (64, 4, 256, 32)
      scores = q @ k.T * scale    → (64, 4, 256, 256)
      scores = mask + softmax     → (64, 4, 256, 256)
      out    = scores @ v         → (64, 4, 256, 32)
      out    = reshape            → (64, 256, 128)
      out    = c_proj(out)        → (64, 256, 128)
    x = x + attn_out              → (64, 256, 128)  [residual]

    ln2_out  = LayerNorm(x)        → (64, 256, 128)
    mlp_out  = MLP(ln2_out):
      h      = fc1(ln2_out)        → (64, 256, 512)
      h      = GELU(h)             → (64, 256, 512)
      out    = fc2(h)              → (64, 256, 128)
    x = x + mlp_out               → (64, 256, 128)  [residual]

Step 5: Final LayerNorm
  x = ln_f(x)                     → (64, 256, 128)

Step 6: LM Head
  logits = lm_head(x)             → (64, 256, 2000)

Output:
  logits: (64, 256, 2000)  — one score vector per token position
```

### 6.12 Cross-Entropy Loss Computation

```python
if targets is not None:
    B, T, V = logits.shape                  # (64, 256, 2000)
    loss = F.cross_entropy(
        logits.view(B * T, V),              # (16384, 2000)
        targets.view(B * T)                 # (16384,)
    )
```

`F.cross_entropy` expects `(N, C)` logits and `(N,)` target class indices. We flatten the
batch and time dimensions to get `N = B × T = 64 × 256 = 16384` individual predictions.

**Cross-entropy formula:**
```
loss = -1/N * Σ log(softmax(logits)[target_id])
     = -1/N * Σ (logits[target_id] - log(Σ exp(logits[j])))
```

**Interpretation:**  
At a perfectly random model (uniform over 2000 tokens): `loss = log(2000) ≈ 7.6`  
After training the loss should drop significantly below this (ideally 2–4 for a small model).

**Perplexity:**  
`perplexity = exp(loss)`  
Lower is better. A random model has perplexity 2000 (guessing uniformly over 2000 tokens).

---

## 7. Training Procedure

**File**: `train.py`

### 7.1 TrainConfig — All Hyperparameters

```python
class TrainConfig:
    # Data
    max_stories   = 20_000   # stories loaded (1_000 for quick test)
    val_fraction  = 0.05     # 5% held out for validation

    # Tokenizer
    bpe_vocab_size = 2000    # target BPE vocabulary size

    # Model
    context_len   = 256      # BPE tokens per training window
    embed_dim     = 128      # hidden dimension
    n_heads       = 4        # attention heads
    n_layers      = 4        # transformer blocks
    dropout       = 0.1      # dropout rate

    # Optimiser
    batch_size    = 64       # windows per gradient step
    max_epochs    = 5        # passes through the training data
    learning_rate = 3e-4     # peak AdamW learning rate
    weight_decay  = 0.1      # L2 regularization strength
    grad_clip     = 1.0      # max gradient norm

    # Logging / Saving
    eval_interval = 200      # validate every N steps
    log_interval  = 50       # print loss every N steps
    save_interval = 500      # save periodic checkpoint every N steps

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
```

### 7.2 AdamW Optimiser

```python
decay_params    = [p for n, p in model.named_parameters()
                   if p.dim() >= 2 and p.requires_grad]
no_decay_params = [p for n, p in model.named_parameters()
                   if p.dim() < 2 and p.requires_grad]

optimiser = torch.optim.AdamW(
    [
        {"params": decay_params,    "weight_decay": 0.1},
        {"params": no_decay_params, "weight_decay": 0.0},
    ],
    lr=3e-4,
)
```

**AdamW** (Loshchilov & Hutter, 2019) is Adam with decoupled weight decay:
- Standard Adam: `θ ← θ - lr * m / (sqrt(v) + ε) - lr * λ * θ`  (weight decay applied to
  the adaptive gradient, coupling the two)
- AdamW: `θ ← θ - lr * m / (sqrt(v) + ε)` then `θ ← θ - lr * λ * θ`  (decoupled)

AdamW is the standard optimiser for transformer training.

**Parameter group separation:**  
- **2D+ tensors** (weight matrices of Linear and Embedding layers): apply weight decay `0.1`
  → L2 regularization encourages smaller weights, reduces overfitting
- **1D tensors** (bias terms, LayerNorm scale/shift parameters): NO weight decay
  → Applying weight decay to biases and norm parameters can hurt training

### 7.3 Learning Rate Schedule

**Linear warm-up then cosine decay:**

```python
total_steps  = len(train_loader) * max_epochs
warmup_steps = min(500, total_steps // 10)

def lr_lambda(step):
    if step < warmup_steps:
        return step / max(warmup_steps, 1)          # 0 → 1 linearly
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.1 + 0.45 * (1.0 + cos(π * progress))  # 1 → 0.1 via cosine
```

- **Warm-up (steps 0 → 500):** LR ramps from 0 to `3e-4` linearly.
  Prevents the model from taking large gradient steps at the start when the parameter space
  is unexplored and gradients may be very large or poorly conditioned.
- **Cosine decay (step 500 → end):** LR decreases from `3e-4` to `3e-5` (10% of peak) following
  a cosine curve. The cosine shape gives a gentle initial decay (model fine-tunes first)
  followed by a steeper drop near the end (convergence).
- **Minimum LR: 10% of peak** = `3e-5`. The schedule never reaches zero to maintain some
  learning signal throughout training.

### 7.4 Gradient Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

After `loss.backward()`, before `optimiser.step()`, all parameter gradients are rescaled so
the global L2 norm does not exceed `1.0`. If `||g|| ≤ 1.0`, no change. If `||g|| > 1.0`,
all gradients are scaled by `1.0 / ||g||`.

**Why?** Transformer training can produce gradient spikes, especially early in training when
the model makes large prediction errors. Unchecked gradients can cause weight updates so
large they destabilize training permanently (NaN losses). Clipping to norm 1.0 is a standard
safety measure.

### 7.5 Training Loop Step-by-Step

For each epoch (1 to `max_epochs=5`):
  For each batch `(input_ids, targets)` from `train_loader` (batch_size=64):

```
1. Move tensors to device
   input_ids = input_ids.to(device)   → (64, 256)
   targets   = targets.to(device)     → (64, 256)

2. Forward pass
   logits, loss = model(input_ids, targets)
   → logits: (64, 256, 2000)
   → loss:   scalar (mean cross-entropy over all 64×256=16,384 positions)

3. Zero gradients from previous step
   optimiser.zero_grad()

4. Backward pass (compute gradients via chain rule through all layers)
   loss.backward()

5. Gradient clipping
   clip_grad_norm_(model.parameters(), max_norm=1.0)

6. Parameter update
   optimiser.step()

7. LR schedule step
   scheduler.step()

8. global_step += 1

9. Every log_interval=50 steps: print loss and current LR

10. Every eval_interval=200 steps:
    - Run estimate_loss() on val_loader (20 batches max for speed)
    - If val_loss < best_val_loss: save best_model.pt

11. Every save_interval=500 steps:
    - Save ckpt_step<N>.pt (periodic backup)
```

### 7.6 Validation & Checkpointing

**Validation estimate:**
```python
@torch.no_grad()
def estimate_loss(model, val_loader, device):
    model.eval()
    total_loss, n_batches = 0.0, 0
    for input_ids, targets in val_loader:
        _, loss = model(input_ids.to(device), targets.to(device))
        total_loss += loss.item()
        n_batches  += 1
        if n_batches >= 20:
            break
    model.train()
    return total_loss / max(n_batches, 1)
```

Limited to 20 batches (20 × 64 = 1280 windows) to avoid slowing down training.
`@torch.no_grad()` disables gradient computation → saves memory and speeds up inference.

**Checkpoint format (`.pt` file):**
```python
{
    "model_config":    dict of ModelConfig fields,   # to reconstruct architecture
    "model_state":     model.state_dict(),            # all learned weights
    "optim_state":     optimiser.state_dict(),        # Adam moment buffers
    "scheduler_state": scheduler.state_dict(),        # LR schedule position
    "step":            global_step,                   # total steps completed
    "loss":            loss value at save time,
    "best_val_loss":   best validation loss seen so far,
}
```

The checkpoint contains everything needed to exactly resume training or to run inference.

### 7.7 Resuming Training

```bash
# Auto-resume from the most recently modified .pt file in checkpoints/
python ch0_tiny_llm/train.py --resume

# Resume from a specific checkpoint
python ch0_tiny_llm/train.py --resume checkpoints/ckpt_step500.pt
```

Resume logic:
1. Load `model_state`, `optim_state`, `scheduler_state`, `global_step`, `best_val_loss`
2. Compute `start_epoch = global_step // len(train_loader) + 1` → skip completed epochs
3. Compute `skip_steps = global_step % len(train_loader)` → skip already-seen batches in
   the first resumed epoch
4. If checkpoint has no `scheduler_state` (older format), fast-forward LR schedule by
   stepping `global_step` times

---

## 8. Inference — Text Generation

**File**: `inference.py`  
**Class**: `Generator`

### 8.1 Loading

```python
gen = Generator(
    checkpoint_path="checkpoints/best_model.pt",
    tokenizer_path ="checkpoints/tokenizer.json",
    device="auto",   # uses CUDA if available, otherwise CPU
)
```

Internally calls `load_checkpoint()` to restore model weights and `BPETokenizer.load()` to
restore the vocabulary and merge table. `model.eval()` is set to disable dropout.

### 8.2 Generation Algorithm

```python
def generate(prompt, max_tokens=300, temperature=0.8, top_k=40) -> str:
    ids  = tokenizer.encode(prompt)              # encode prompt to BPE ids
    idx  = torch.tensor([ids], device=device)    # (1, T_prompt)

    for _ in range(max_tokens):
        idx_cond = idx[:, -context_len:]          # crop to context window
        logits, _ = model(idx_cond)               # forward pass: (1, T, 2000)
        logits = logits[:, -1, :] / temperature   # last position only: (1, 2000)

        if top_k:
            top_vals, _ = torch.topk(logits, top_k)
            logits[logits < top_vals[:, [-1]]] = -inf   # mask below top-k

        probs     = softmax(logits, dim=-1)        # (1, 2000)
        next_tok  = multinomial(probs, 1)          # sample 1 token
        idx       = cat([idx, next_tok], dim=1)    # append to sequence

    return tokenizer.decode(idx[0].tolist())
```

### 8.3 Temperature

Controls the "sharpness" of the probability distribution:
- `temperature < 1.0`: divides logits by a number < 1 → makes the distribution more peaked
  → model is more conservative and repetitive
- `temperature = 1.0`: unchanged distribution
- `temperature > 1.0`: makes the distribution flatter → more random and creative

Values used in analysis: `0.5, 0.8, 1.0, 1.2`

### 8.4 Top-k Sampling

After temperature scaling, set all logits below the k-th highest to `-inf`, then
softmax. Only the top-k tokens have any probability mass. `top_k=40` is the default.

**Why top-k?** Without filtering, the model can sometimes sample very unlikely tokens
(typos, rare chars) that derail the generation. Top-k prevents this by restricting sampling
to a "reasonable" set of next tokens.

### 8.5 CLI

```bash
# Single prompt generation
python ch0_tiny_llm/inference.py --prompt "Once upon a time" --max_tokens 300 --temperature 0.8

# Interactive REPL loop
python ch0_tiny_llm/inference.py --interactive
```

---

## 9. Parameter Count Breakdown

Total: **~1.7 M parameters**

| Component | Shape | Parameters |
|---|---|---|
| `token_emb.weight` (= `lm_head.weight`) | (2000, 128) | 256,000 |
| `pos_emb.weight` | (256, 128) | 32,768 |
| Per block × 4: | | |
| `blocks.N.attn.c_attn.weight` | (384, 128) | 49,152 |
| `blocks.N.attn.c_proj.weight` | (128, 128) | 16,384 |
| `blocks.N.mlp.fc1.weight` | (512, 128) | 65,536 |
| `blocks.N.mlp.fc2.weight` | (128, 512) | 65,536 |
| `blocks.N.ln1.{weight,bias}` | (128,) × 2 | 256 |
| `blocks.N.ln2.{weight,bias}` | (128,) × 2 | 256 |
| `ln_f.{weight,bias}` | (128,) × 2 | 256 |
| **4 blocks subtotal** | | **4 × 197,120 = 788,480** |
| **Grand total** | | **≈ 1,077,504** |

Note: `lm_head.weight` is shared with `token_emb.weight` — not counted twice. Actual count
may vary slightly depending on tokenizer vocab size at runtime.

---

## 10. Design Decisions & Rationale

| Decision | Choice | Alternative | Reason |
|---|---|---|---|
| Architecture | Decoder-only | Encoder-decoder | Simpler; all we need for generation |
| LayerNorm position | Pre-LN | Post-LN (original) | More stable training, less sensitive to LR |
| Positional encoding | Learned embeddings | Sinusoidal | GPT-2 standard; simpler code |
| Activation | GELU | ReLU | Better empirical performance in transformers |
| Weight tying | Yes | Separate matrices | Saves 256K params; consistent representations |
| Bias in Linear | No (`bias=False`) | With bias | GPT-2 style; minor effect but standard |
| Tokenizer | BPE from scratch | Character-level | 4× compression; more realistic LLM behaviour |
| Optimiser | AdamW | Adam, SGD | Standard for transformers; decoupled weight decay |
| LR schedule | Warm-up + cosine | Constant LR | Prevents early instability; smooth convergence |
| Gradient clipping | norm=1.0 | None | Prevents gradient explosions |
| Dropout | 0.1 | 0 (no dropout) | Light regularization; small model can overfit |

---

## 11. Glossary

**Attention** — mechanism that lets each token in a sequence gather weighted information from
other tokens (or in the causal case, from all previous tokens).

**BPE (Byte Pair Encoding)** — sub-word tokenization algorithm that merges frequent character
pairs iteratively.

**Causal mask** — lower-triangular mask ensuring token `i` can only attend to tokens `0..i`.

**Context window** — maximum number of tokens the model can see at once (256 BPE tokens).

**Cross-entropy loss** — negative log-likelihood of the correct next token under the model's
predicted probability distribution.

**Decoder-only transformer** — transformer variant with only a decoder (causal self-attention)
and no encoder. Used for language generation tasks.

**Embedding** — learned lookup table mapping discrete tokens (or positions) to dense vectors.

**GELU** — Gaussian Error Linear Unit activation function; smooth alternative to ReLU.

**Gradient clipping** — rescaling gradients so their global norm does not exceed a threshold.

**Head dimension** — per-head feature dimension in multi-head attention = `embed_dim / n_heads`.

**Language model head (LM head)** — final linear projection from hidden state to vocabulary
logits, used to predict the next token.

**LayerNorm** — normalization across the feature dimension (embed_dim) for each token
independently. Not across batch or sequence.

**Logits** — unnormalized scores over the vocabulary; passed through softmax to get
probabilities.

**MLP (Multi-Layer Perceptron)** — the feed-forward sub-layer in each transformer block;
processes each token position independently.

**Perplexity** — `exp(loss)`; the number of tokens the model is "equally confused between"
on average. Lower = better.

**Pre-tokenization** — splitting raw text into words/non-words before BPE merges are applied.

**Residual connection** — adding the input of a sub-layer to its output (`x = x + sub(x)`).
Enables gradient flow and helps train deep networks.

**Temperature** — scaling factor applied to logits before softmax during generation;
controls randomness.

**Top-k sampling** — restricting generation sampling to only the k most probable tokens.

**TransformerBlock** — one layer of the transformer: Pre-LN + CausalSelfAttention +
residual, then Pre-LN + MLP + residual.

**Weight tying** — sharing the weight matrix between the token embedding and the LM head.

**Weight decay** — L2 regularization term that penalizes large weights; implemented in AdamW
as a decoupled step.
