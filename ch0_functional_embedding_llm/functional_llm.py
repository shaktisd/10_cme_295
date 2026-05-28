"""
Functional Embedding LLM
========================
Instead of a standard embedding lookup table (vocab_size × embed_dim floats),
each token has a small parameter vector θ_t = [a, b, c, ω, φ, λ, μ, σ]
that GENERATES the full embedding via mathematical basis functions.

Architecture:
  Standard:   token_id → lookup(E)           # E is (V × D), V*D params
  Functional: token_id → f(θ_t, k)          # θ_t is (V × P), P << D params
              f(θ, k) = a·sin(ω·k + φ)
                       + b·cos(ω·k + μ)
                       + c·tanh(λ·(k - σ·D/2) / D)

Where k ∈ [0, D) is the dimension index — treated as a continuous variable.
"""

import math
import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Word-level Tokenizer
# ---------------------------------------------------------------------------

def build_vocab(text: str) -> tuple[dict, dict]:
    """
    Build a word-level vocabulary from raw text.

    - Lowercases everything and strips non-alphanumeric characters.
    - Adds two special tokens: <PAD>=0, <UNK>=1.
    Returns (word→id, id→word) mappings.
    """
    tokens = [re.sub(r"[^a-z0-9']", "", t) for t in text.lower().split()]
    tokens = [t for t in tokens if t]
    word2id: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for w in sorted(set(tokens)):
        word2id[w] = len(word2id)
    id2word: dict[int, str] = {v: k for k, v in word2id.items()}
    return word2id, id2word


def tokenize(text: str, word2id: dict) -> list[int]:
    """Encode a string into a list of word token ids."""
    tokens = [re.sub(r"[^a-z0-9']", "", t) for t in text.lower().split()]
    return [word2id.get(t, word2id["<UNK>"]) for t in tokens if t]


def detokenize(ids: list[int], id2word: dict) -> str:
    """Decode word token ids back to a space-joined string."""
    return " ".join(id2word.get(i, "<UNK>") for i in ids)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class FunctionalLLMConfig:
    vocab_size: int = 256          # character-level tokenizer for demo
    embed_dim: int = 64            # D: output embedding dimension
    n_func_params: int = 16        # P: learnable params per token (two oscillators + tanh + gaussian)
    n_heads: int = 4               # transformer attention heads
    n_layers: int = 3              # transformer depth
    ff_dim: int = 128              # feed-forward hidden dim
    max_seq_len: int = 128         # maximum context length
    dropout: float = 0.1


# ---------------------------------------------------------------------------
# Core: Functional Embedding Layer
# ---------------------------------------------------------------------------

class FunctionalEmbedding(nn.Module):
    """
    Replaces nn.Embedding with a mathematical function generator.

    For each token t, we store 16 learnable scalars split into 4 components:

        Oscillator 1 (low freq):   a1·sin(ω1·k̃ + φ1) + b1·cos(ω1·k̃ + μ1)
        Oscillator 2 (high freq):  a2·sin(ω2·k̃ + φ2) + b2·cos(ω2·k̃ + μ2)
        Tanh ramp:                 c · tanh(λ · (k̃ - σ))
        Gaussian bump:             d · exp(−g · (k̃ − h)²)

    θ_t = [a1, b1, ω1, φ1, μ1,   ← oscillator 1  (5 params)
            a2, b2, ω2, φ2, μ2,   ← oscillator 2  (5 params)
            c,  λ,  σ,            ← tanh ramp      (3 params)
            d,  g,  h]            ← gaussian bump  (3 params)

    WHY THIS WORKS:
    - Two independent Fourier oscillators allow each token to express a
      richer waveform (low-frequency shape + high-frequency detail).
    - tanh adds a monotone polarity/magnitude axis.
    - Gaussian bump adds a localized peak at a learned position — useful
      for encoding one dominant 'active' region in the embedding space.
    - Together these can approximate any smooth 1D function far better
      than a single-frequency pair.

    PARAMETER COUNT:
        Standard:   vocab_size × embed_dim  (e.g. 128 × 64 = 8,192)
        Functional: vocab_size × 16         (e.g. 128 × 16 = 2,048)
        → 4× compression for embed_dim=64, grows linearly with D
    """

    def __init__(self, vocab_size: int, embed_dim: int, n_params: int = 16):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.n_params = n_params  # must be 16 for the decomposition below

        # Learnable parameter table: (V, 16)
        # Each row: [a1,b1,ω1,φ1,μ1, a2,b2,ω2,φ2,μ2, c,λ,σ, d,g,h]
        self.theta = nn.Parameter(torch.empty(vocab_size, n_params))
        self._init_parameters()

        # Pre-compute normalized dimension indices k̃ ∈ [0,1) — fixed, not learned
        # Shape: (1, D) — will broadcast over batch and vocab dims
        k = torch.arange(embed_dim, dtype=torch.float32) / embed_dim
        self.register_buffer("k_norm", k.unsqueeze(0))   # (1, D)

    def _init_parameters(self):
        """
        Careful initialization matters for functional embeddings.
        We want initial embeddings to be approximately unit-normal.
        The two oscillators are seeded at different frequency ranges so
        they start capturing different scales of variation.
        """
        # --- Oscillator 1: low-frequency ---
        nn.init.uniform_(self.theta[:, 0], -0.4, 0.4)          # a1 (sin amp)
        nn.init.uniform_(self.theta[:, 1], -0.4, 0.4)          # b1 (cos amp)
        nn.init.uniform_(self.theta[:, 2],  1.0, 2*math.pi)    # ω1 (low freq)
        nn.init.uniform_(self.theta[:, 3], -math.pi, math.pi)  # φ1 (sin phase)
        nn.init.uniform_(self.theta[:, 4], -math.pi, math.pi)  # μ1 (cos phase)
        # --- Oscillator 2: high-frequency ---
        nn.init.uniform_(self.theta[:, 5], -0.4, 0.4)          # a2 (sin amp)
        nn.init.uniform_(self.theta[:, 6], -0.4, 0.4)          # b2 (cos amp)
        nn.init.uniform_(self.theta[:, 7],  2*math.pi, 8*math.pi)  # ω2 (high freq)
        nn.init.uniform_(self.theta[:, 8], -math.pi, math.pi)  # φ2 (sin phase)
        nn.init.uniform_(self.theta[:, 9], -math.pi, math.pi)  # μ2 (cos phase)
        # --- Tanh ramp ---
        nn.init.uniform_(self.theta[:, 10], -0.3, 0.3)         # c  (tanh amp)
        nn.init.uniform_(self.theta[:, 11],  0.5, 2.0)         # λ  (sharpness)
        nn.init.uniform_(self.theta[:, 12],  0.3, 0.7)         # σ  (center)
        # --- Gaussian bump ---
        nn.init.uniform_(self.theta[:, 13], -0.3, 0.3)         # d  (bump amp)
        nn.init.uniform_(self.theta[:, 14],  4.0, 16.0)        # g  (width, larger = narrower)
        nn.init.uniform_(self.theta[:, 15],  0.1, 0.9)         # h  (bump center)

    def generate_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids: (B, T) — batch of token sequences
        returns:   (B, T, D) — functional embeddings

        Step-by-step:
          1. Look up θ for each token: (B, T, 16)
          2. Unpack into 16 named scalars, each (B, T, 1)
          3. Use k̃ (1, D) and broadcast to compute (B, T, D)
          4. Sum four basis components element-wise
        """
        B, T = token_ids.shape

        # Step 1: Gather functional parameters — shape (B, T, 16)
        params = self.theta[token_ids]

        # Step 2: Unpack — each (B, T, 1) broadcasts with k_norm (1, D)
        # Oscillator 1
        a1  = params[...,  0:1]
        b1  = params[...,  1:2]
        w1  = params[...,  2:3]
        phi1= params[...,  3:4]
        mu1 = params[...,  4:5]
        # Oscillator 2
        a2  = params[...,  5:6]
        b2  = params[...,  6:7]
        w2  = params[...,  7:8]
        phi2= params[...,  8:9]
        mu2 = params[...,  9:10]
        # Tanh ramp
        c   = params[..., 10:11]
        lam = params[..., 11:12]
        sig = params[..., 12:13]
        # Gaussian bump
        d   = params[..., 13:14]
        g   = params[..., 14:15]
        h   = params[..., 15:16]

        # Step 3: normalized dimension index
        k = self.k_norm   # (1, D)

        # Step 4: evaluate four basis functions and sum
        osc1  = a1 * torch.sin(w1 * k + phi1) + b1 * torch.cos(w1 * k + mu1)
        osc2  = a2 * torch.sin(w2 * k + phi2) + b2 * torch.cos(w2 * k + mu2)
        ramp  = c  * torch.tanh(lam * (k - sig))
        bump  = d  * torch.exp(-g  * (k - h) ** 2)

        embedding = osc1 + osc2 + ramp + bump   # (B, T, D)
        return embedding

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.generate_embeddings(token_ids)

    def get_compression_ratio(self) -> float:
        """How many times smaller is this vs a standard embedding table?"""
        standard_params = self.vocab_size * self.embed_dim
        our_params = self.vocab_size * self.n_params
        return standard_params / our_params


# ---------------------------------------------------------------------------
# Position Encoding (standard sinusoidal — separate from token embeddings)
# ---------------------------------------------------------------------------

class SinusoidalPositionEncoding(nn.Module):
    """
    Classic fixed sinusoidal position encoding (Vaswani et al. 2017).
    We keep this standard so the innovation is purely in token embeddings.
    """
    def __init__(self, embed_dim: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        return x + self.pe[:, :x.size(1), :]


# ---------------------------------------------------------------------------
# Transformer Building Blocks
# ---------------------------------------------------------------------------

class MultiHeadSelfAttention(nn.Module):
    """Standard causal multi-head self-attention."""

    def __init__(self, embed_dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        B, T, D = x.shape
        H = self.n_heads

        # Project to Q, K, V
        qkv = self.qkv(x).reshape(B, T, 3, H, self.head_dim)
        q, k, v = qkv.unbind(dim=2)         # each: (B, T, H, head_dim)
        q = q.transpose(1, 2)               # (B, H, T, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale   # (B, H, T, T)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = self.dropout(F.softmax(attn, dim=-1))

        out = (attn @ v).transpose(1, 2).reshape(B, T, D)  # (B, T, D)
        return self.out(out)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: attention + feed-forward."""

    def __init__(self, cfg: FunctionalLLMConfig):
        super().__init__()
        self.attn = MultiHeadSelfAttention(cfg.embed_dim, cfg.n_heads, cfg.dropout)
        self.ff = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.ff_dim),
            nn.GELU(),
            nn.Linear(cfg.ff_dim, cfg.embed_dim),
            nn.Dropout(cfg.dropout),
        )
        self.norm1 = nn.LayerNorm(cfg.embed_dim)
        self.norm2 = nn.LayerNorm(cfg.embed_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.ff(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Full Functional LLM
# ---------------------------------------------------------------------------

class FunctionalLLM(nn.Module):
    """
    Small GPT-style LLM with Functional Embeddings.

    Data flow:
      token_ids (B, T)
        → FunctionalEmbedding        → (B, T, D)   [math functions, not lookup]
        → SinusoidalPositionEncoding → (B, T, D)   [add position signal]
        → Dropout
        → N × TransformerBlock       → (B, T, D)   [standard transformer]
        → LayerNorm
        → Linear head                → (B, T, V)   [logits over vocab]
    """

    def __init__(self, cfg: FunctionalLLMConfig):
        super().__init__()
        self.cfg = cfg

        # KEY INNOVATION: functional embedding instead of nn.Embedding
        self.embed = FunctionalEmbedding(
            vocab_size=cfg.vocab_size,
            embed_dim=cfg.embed_dim,
            n_params=cfg.n_func_params,
        )
        self.pos_enc = SinusoidalPositionEncoding(cfg.embed_dim, cfg.max_seq_len)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.embed_dim)

        # Language model head: project back to vocab
        self.lm_head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)

        # Build causal attention mask once
        mask = torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len))
        self.register_buffer("causal_mask", mask)

        print(self)
        print(f"\n{'='*55}")
        print(f"  Parameter Summary")
        print(f"{'='*55}")
        self._print_param_summary()

    def _print_param_summary(self):
        total = sum(p.numel() for p in self.parameters())
        embed_standard = self.cfg.vocab_size * self.cfg.embed_dim
        embed_ours = self.cfg.vocab_size * self.cfg.n_func_params
        print(f"  Total parameters       : {total:,}")
        print(f"  Embedding (standard)   : {embed_standard:,}  params")
        print(f"  Embedding (functional) : {embed_ours:,}  params")
        print(f"  Compression ratio      : {self.embed.get_compression_ratio():.1f}×")
        print(f"  Param savings          : {embed_standard - embed_ours:,}")
        print(f"{'='*55}\n")

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T = token_ids.shape
        assert T <= self.cfg.max_seq_len

        x = self.embed(token_ids)          # (B, T, D)  ← functional generation
        x = self.pos_enc(x)                # (B, T, D)  ← add positions
        x = self.drop(x)

        mask = self.causal_mask[:T, :T]
        for block in self.blocks:
            x = block(x, mask)

        x = self.norm(x)
        logits = self.lm_head(x)           # (B, T, V)
        return logits

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new: int = 50, temperature: float = 0.8):
        """Autoregressive generation with temperature sampling."""
        self.eval()
        ids = prompt_ids.clone()
        for _ in range(max_new):
            context = ids[:, -self.cfg.max_seq_len:]
            logits = self(context)[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, next_id], dim=1)
        return ids


# ---------------------------------------------------------------------------
# Visualisation: show what functional embeddings look like
# ---------------------------------------------------------------------------

def visualize_functional_embeddings(model: FunctionalLLM, n_tokens: int = 8):
    """
    Plot the embedding vectors for n_tokens, showing:
    1. The three component functions (sin, cos, tanh) across dimensions
    2. The final combined embedding
    3. The parameter space (θ values) as a heatmap
    4. Comparison: functional vs random standard embedding norms
    """
    model.eval()
    device = next(model.parameters()).device
    cfg = model.cfg

    token_ids = torch.arange(n_tokens, device=device).unsqueeze(0)   # (1, n_tokens)
    params = model.embed.theta[token_ids[0]]   # (n_tokens, 8)
    k = model.embed.k_norm.squeeze()            # (D,)

    fig = plt.figure(figsize=(16, 12), facecolor="#0d0d0d")
    fig.suptitle(
        "Functional Embedding Internals",
        fontsize=18, color="#e0e0e0", fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    colors = plt.cm.plasma(np.linspace(0.15, 0.95, n_tokens))

    # ── Panel 1: oscillator 1 per token ──────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#1a1a2e")
    for i in range(n_tokens):
        p = params[i].detach().cpu().numpy()
        a1, b1, w1, phi1, mu1 = p[0], p[1], p[2], p[3], p[4]
        y = a1 * np.sin(w1 * k.cpu().numpy() + phi1) + b1 * np.cos(w1 * k.cpu().numpy() + mu1)
        ax1.plot(y, color=colors[i], lw=1.4, alpha=0.85, label=f"tok {i}")
    ax1.set_title("Oscillator 1  a1·sin(ω1·k̃+φ1)+b1·cos(ω1·k̃+μ1)", color="#aaa", fontsize=8)
    ax1.tick_params(colors="#666")
    for sp in ax1.spines.values(): sp.set_color("#333")
    ax1.set_xlabel("dimension k", color="#666", fontsize=8)

    # ── Panel 2: oscillator 2 per token ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#1a1a2e")
    for i in range(n_tokens):
        p = params[i].detach().cpu().numpy()
        a2, b2, w2, phi2, mu2 = p[5], p[6], p[7], p[8], p[9]
        y = a2 * np.sin(w2 * k.cpu().numpy() + phi2) + b2 * np.cos(w2 * k.cpu().numpy() + mu2)
        ax2.plot(y, color=colors[i], lw=1.4, alpha=0.85)
    ax2.set_title("Oscillator 2  a2·sin(ω2·k̃+φ2)+b2·cos(ω2·k̃+μ2)", color="#aaa", fontsize=8)
    ax2.tick_params(colors="#666")
    for sp in ax2.spines.values(): sp.set_color("#333")
    ax2.set_xlabel("dimension k", color="#666", fontsize=8)

    # ── Panel 3: tanh ramp + gaussian bump ────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#1a1a2e")
    for i in range(n_tokens):
        p = params[i].detach().cpu().numpy()
        c, lam, sig, d, g, h = p[10], p[11], p[12], p[13], p[14], p[15]
        k_np = k.cpu().numpy()
        y = c * np.tanh(lam * (k_np - sig)) + d * np.exp(-g * (k_np - h) ** 2)
        ax3.plot(y, color=colors[i], lw=1.4, alpha=0.85)
    ax3.set_title("Tanh ramp + Gaussian bump", color="#aaa", fontsize=9)
    ax3.tick_params(colors="#666")
    for sp in ax3.spines.values(): sp.set_color("#333")
    ax3.set_xlabel("dimension k", color="#666", fontsize=8)

    # ── Panel 4: Combined embeddings ───────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, :2])
    ax4.set_facecolor("#1a1a2e")
    with torch.no_grad():
        embs = model.embed(token_ids).squeeze(0).cpu().numpy()   # (n_tokens, D)
    for i in range(n_tokens):
        ax4.plot(embs[i], color=colors[i], lw=1.5, alpha=0.9, label=f"token {i}")
    ax4.set_title("Combined Functional Embedding (sum of 3 components)", color="#aaa", fontsize=9)
    ax4.tick_params(colors="#666")
    for sp in ax4.spines.values(): sp.set_color("#333")
    ax4.set_xlabel("dimension k", color="#666", fontsize=8)
    ax4.legend(fontsize=7, ncol=4, facecolor="#111", labelcolor="#ccc", framealpha=0.5)

    # ── Panel 5: θ parameter heatmap ──────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor("#1a1a2e")
    theta_np = params.detach().cpu().numpy()
    im = ax5.imshow(theta_np, aspect="auto", cmap="RdBu_r", interpolation="nearest")
    ax5.set_title("θ parameter matrix\n(tokens × 16 params)", color="#aaa", fontsize=9)
    ax5.set_xticks(range(16))
    ax5.set_xticklabels(
        ["a1","b1","ω1","φ1","μ1","a2","b2","ω2","φ2","μ2","c","λ","σ","d","g","h"],
        color="#aaa", fontsize=7, rotation=45, ha="right",
    )
    ax5.set_ylabel("token id", color="#666", fontsize=8)
    ax5.tick_params(colors="#666")
    plt.colorbar(im, ax=ax5, fraction=0.046, pad=0.04).ax.tick_params(colors="#666", labelsize=7)

    # ── Panel 6: Cosine similarity matrix ─────────────────────────────────
    ax6 = fig.add_subplot(gs[2, :2])
    ax6.set_facecolor("#1a1a2e")
    # Normalise embeddings and compute pairwise cosine sim
    embs_t = torch.tensor(embs)
    norms = embs_t.norm(dim=1, keepdim=True).clamp(min=1e-8)
    embs_norm = embs_t / norms
    cos_sim = (embs_norm @ embs_norm.T).numpy()
    im2 = ax6.imshow(cos_sim, cmap="viridis", vmin=-1, vmax=1, interpolation="nearest")
    ax6.set_title("Cosine similarity between token embeddings", color="#aaa", fontsize=9)
    ax6.set_xlabel("token id", color="#666", fontsize=8)
    ax6.set_ylabel("token id", color="#666", fontsize=8)
    ax6.tick_params(colors="#666")
    plt.colorbar(im2, ax=ax6, fraction=0.046, pad=0.04).ax.tick_params(colors="#666", labelsize=7)

    # ── Panel 7: Embedding L2 norms ───────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.set_facecolor("#1a1a2e")
    norms_np = np.linalg.norm(embs, axis=1)
    ax7.bar(range(n_tokens), norms_np, color=colors, edgecolor="#333", linewidth=0.5)
    ax7.set_title("L2 norm per token", color="#aaa", fontsize=9)
    ax7.set_xlabel("token id", color="#666", fontsize=8)
    ax7.set_ylabel("‖emb‖₂", color="#666", fontsize=8)
    ax7.tick_params(colors="#666")
    for sp in ax7.spines.values(): sp.set_color("#333")

    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "functional_embeddings_viz.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Visualisation saved → {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Quick training demo on character-level text
# ---------------------------------------------------------------------------

def train_demo():
    """
    Trains the model for a few steps on a tiny corpus so you can see
    loss decreasing — proving the functional embeddings are differentiable
    and learnable just like standard embeddings.
    """
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # Build word-level vocabulary BEFORE creating the model (vocab_size drives model shape)
    data_path = os.path.join(os.path.dirname(__file__), "data", "sentences.txt")
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
    word2id, id2word = build_vocab(text)
    vocab_size = len(word2id)
    print(f"Loaded corpus  : {len(text):,} characters from {data_path}")
    print(f"Vocabulary size: {vocab_size:,} unique words\n")

    cfg = FunctionalLLMConfig(
        vocab_size=vocab_size,
        embed_dim=64,
        n_func_params=16,
        n_heads=4,
        n_layers=2,
        ff_dim=128,
        max_seq_len=64,
    )
    model = FunctionalLLM(cfg).to(device)

    data_ids = tokenize(text, word2id)
    print(f"Tokenized corpus: {len(data_ids):,} word tokens")
    data = torch.tensor(data_ids, dtype=torch.long, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    seq_len = 8      # word-level: 8 words covers ~1-2 sentences
    batch_size = 16
    n_steps = 100000

    losses = []
    print("Training functional-embedding LLM...\n")
    model.train()
    for step in range(n_steps):
        # Sample random starting positions
        starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
        x = torch.stack([data[s : s + seq_len] for s in starts])       # (B, T)
        y = torch.stack([data[s + 1 : s + seq_len + 1] for s in starts]) # (B, T)

        logits = model(x)                                       # (B, T, V)
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(loss.item())
        if (step + 1) % 50 == 0:
            print(f"  Step {step+1:3d}/{n_steps}  loss={loss.item():.4f}")

    # Plot training loss
    fig, ax = plt.subplots(figsize=(8, 4), facecolor="#0d0d0d")
    ax.set_facecolor("#1a1a2e")
    ax.plot(losses, color="#a78bfa", lw=1.5, alpha=0.6, label="raw")
    # Smoothed
    window = 10
    smoothed = np.convolve(losses, np.ones(window)/window, mode="valid")
    ax.plot(range(window-1, len(losses)), smoothed, color="#f59e0b", lw=2, label="smoothed")
    ax.set_title("Training Loss — Functional Embedding LLM", color="#e0e0e0", fontsize=13)
    ax.set_xlabel("step", color="#888"); ax.set_ylabel("cross-entropy", color="#888")
    ax.tick_params(colors="#666")
    for sp in ax.spines.values(): sp.set_color("#333")
    ax.legend(facecolor="#111", labelcolor="#ccc")
    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    loss_path = os.path.join(out_dir, "training_loss.png")
    plt.savefig(loss_path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    plt.close()
    print(f"\nLoss plot saved → {loss_path}")

    # Save model checkpoint
    ckpt_path = os.path.join(out_dir, "functional_llm.pt")
    torch.save(
        {
            "config": cfg,
            "model_state_dict": model.state_dict(),
            "word2id": word2id,
            "id2word": id2word,
        },
        ckpt_path,
    )
    print(f"Model checkpoint saved → {ckpt_path}")

    return model, losses


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model, losses = train_demo()
    print("\nGenerating visualisation of functional embeddings...")
    visualize_functional_embeddings(model, n_tokens=8)
    print("\nDone! Check outputs/ for both figures.")
