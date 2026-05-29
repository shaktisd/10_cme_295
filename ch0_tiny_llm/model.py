"""
model.py — Small GPT Language Model
=====================================
A clean, educational implementation of a decoder-only transformer (GPT-style).

Architecture Overview:
  Input tokens (integers)
       ↓
  Token Embedding  +  Positional Embedding
       ↓
  [TransformerBlock] × N layers
       |-- Pre-LayerNorm
       |-- Causal Self-Attention (can only look at past tokens)
       |-- Residual connection
       |-- Pre-LayerNorm
       |-- MLP (expand → GELU → project back)
       |-- Residual connection
       ↓
  Final LayerNorm
       ↓
  Linear → vocab_size  (the "language model head")
       ↓
  Logits (unnormalized scores over vocabulary)
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────
# 1. Model Configuration
# ─────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    """All hyper-parameters that define the model shape."""
    vocab_size:  int   = 128    # number of unique tokens (characters for char-level)
    context_len: int   = 256    # maximum sequence length the model can handle
    embed_dim:   int   = 128    # width of all hidden layers
    n_heads:     int   = 4      # number of attention heads (embed_dim must be divisible)
    n_layers:    int   = 4      # how many stacked transformer blocks
    dropout:     float = 0.1    # dropout probability (set 0.0 at inference)


# ─────────────────────────────────────────────────────────────
# 2. Causal Self-Attention
# ─────────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """
    Multi-head self-attention with a causal (autoregressive) mask.

    Key idea: token at position t can attend to tokens at positions 0..t only.
    This is enforced by masking out the upper triangle of the attention matrix
    with -infinity before the softmax, so those positions get ~0 weight.

    Shapes flowing through:
      input  x : (Batch, Time, embed_dim)
      Q, K, V  : (Batch, n_heads, Time, head_dim)   where head_dim = embed_dim / n_heads
      attn_w   : (Batch, n_heads, Time, Time)
      output   : (Batch, Time, embed_dim)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.embed_dim % config.n_heads == 0, \
            "embed_dim must be divisible by n_heads"

        self.n_heads  = config.n_heads
        self.head_dim = config.embed_dim // config.n_heads
        self.embed_dim = config.embed_dim

        # Single linear that computes Q, K, V all at once (3× the size)
        self.c_attn   = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=False)
        # Output projection after attention
        self.c_proj   = nn.Linear(config.embed_dim, config.embed_dim, bias=False)

        self.attn_drop  = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)

        # Causal mask: lower-triangular matrix of ones.
        # register_buffer so it moves to the right device with the model
        # but is NOT a learnable parameter.
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.context_len, config.context_len))
            .view(1, 1, config.context_len, config.context_len)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, sequence length, embed_dim

        # ── Compute Q, K, V ──────────────────────────────────
        qkv = self.c_attn(x)                      # (B, T, 3*C)
        q, k, v = qkv.split(self.embed_dim, dim=2) # each (B, T, C)

        # Reshape into (B, n_heads, T, head_dim) for parallel head computation
        def reshape(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = reshape(q), reshape(k), reshape(v)

        # ── Scaled Dot-Product Attention ──────────────────────
        # score(q, k) = (Q @ K^T) / sqrt(head_dim)
        scale  = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale  # (B, n_heads, T, T)

        # Apply causal mask: positions in the upper triangle become -inf
        # so they become 0 after softmax → the model cannot "see the future"
        scores = scores.masked_fill(
            self.causal_mask[:, :, :T, :T] == 0, float("-inf")
        )
        weights = F.softmax(scores, dim=-1)       # (B, n_heads, T, T)
        weights = self.attn_drop(weights)

        # Weighted sum of values
        out = weights @ v                          # (B, n_heads, T, head_dim)

        # ── Re-assemble heads ────────────────────────────────
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_drop(self.c_proj(out))
        return out


# ─────────────────────────────────────────────────────────────
# 3. Feed-Forward MLP
# ─────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """
    Position-wise two-layer Feed-Forward Network.

    Each token is processed independently through the same MLP.
    The hidden layer is 4× wider than embed_dim (classic GPT ratio).
    GELU activation is smoother than ReLU and works better in practice.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1     = nn.Linear(config.embed_dim, 4 * config.embed_dim, bias=False)
        self.gelu    = nn.GELU()
        self.fc2     = nn.Linear(4 * config.embed_dim, config.embed_dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.gelu(self.fc1(x))))


# ─────────────────────────────────────────────────────────────
# 4. Transformer Block
# ─────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    One decoder block = Attention sub-layer + MLP sub-layer.

    We use *Pre-LayerNorm* (norm is applied BEFORE each sub-layer),
    which is more stable to train than Post-LayerNorm (the original paper).
    Residual connections let gradients flow directly from output to input.

    x_out = x + Attention(LayerNorm(x))
    x_out = x_out + MLP(LayerNorm(x_out))
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(config.embed_dim)
        self.attn = CausalSelfAttention(config)
        self.ln2  = nn.LayerNorm(config.embed_dim)
        self.mlp  = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # attention with residual
        x = x + self.mlp(self.ln2(x))    # MLP with residual
        return x


# ─────────────────────────────────────────────────────────────
# 5. The Full Language Model
# ─────────────────────────────────────────────────────────────

class SmallGPT(nn.Module):
    """
    A small GPT-style language model that predicts the next token at every position.

    Parameters
    ----------
    config : ModelConfig
        All architectural hyper-parameters.

    Forward pass
    ------------
    idx     : (B, T)  — integer token ids
    targets : (B, T)  — same sequence shifted by one (optional, for computing loss)

    Returns logits (B, T, vocab_size) and optionally the cross-entropy loss.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # ── Embedding layers ──────────────────────────────────
        # token_emb maps each integer token id → embed_dim vector
        self.token_emb = nn.Embedding(config.vocab_size, config.embed_dim)
        # pos_emb maps each position index → embed_dim vector (learned, like GPT-2)
        self.pos_emb   = nn.Embedding(config.context_len, config.embed_dim)
        self.emb_drop  = nn.Dropout(config.dropout)

        # ── Stack of transformer blocks ───────────────────────
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        # ── Final layer norm before the prediction head ───────
        self.ln_f = nn.LayerNorm(config.embed_dim)

        # ── Language model head: embed_dim → vocab_size ───────
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        # Weight tying: the input embedding and output projection share the same
        # weight matrix. This reduces parameters and often improves perplexity
        # because the model learns a consistent token representation.
        self.lm_head.weight = self.token_emb.weight

        # Initialise weights (small std is important for stable training)
        self.apply(self._init_weights)

    # ── Weight initialisation ─────────────────────────────────
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ── Forward ───────────────────────────────────────────────
    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.shape
        assert T <= self.config.context_len, (
            f"Input length {T} exceeds model context length {self.config.context_len}"
        )

        # Positional indices: [0, 1, 2, ..., T-1]
        positions = torch.arange(T, device=idx.device)

        # Embeddings: sum of token + position representation
        x = self.emb_drop(self.token_emb(idx) + self.pos_emb(positions))

        # Pass through each transformer block
        for block in self.blocks:
            x = block(x)

        x      = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Cross-entropy loss (only computed when targets are given)
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            # Flatten batch and time dims for F.cross_entropy
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

        return logits, loss

    # ── Autoregressive generation ─────────────────────────────
    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = None,
    ) -> torch.Tensor:
        """
        Autoregressively generate `max_new_tokens` tokens.

        Parameters
        ----------
        idx           : (1, T) seed token ids
        max_new_tokens: how many new tokens to generate
        temperature   : > 1 → more random, < 1 → more focused/greedy
        top_k         : if set, only sample from the k highest-probability tokens

        Returns the full sequence (seed + generated) as a (1, T+max_new_tokens) tensor.
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to the model's maximum length
            idx_cond = idx[:, -self.config.context_len:]

            logits, _ = self(idx_cond)
            # Take the logits at the very last position only
            logits = logits[:, -1, :] / temperature  # (1, vocab_size)

            # Top-k filtering: zero out all but the top-k logits
            if top_k is not None:
                top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_vals[:, [-1]]] = float("-inf")

            probs      = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)   # (1, 1)
            idx        = torch.cat([idx, next_token], dim=1)

        return idx

    # ── Utilities ─────────────────────────────────────────────
    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_breakdown(self) -> dict:
        """Return a dict mapping module name → parameter count."""
        breakdown = {}
        for name, module in self.named_modules():
            params = sum(p.numel() for p in module.parameters(recurse=False))
            if params > 0:
                breakdown[name] = params
        return breakdown
