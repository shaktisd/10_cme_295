"""
train.py — End-to-End Training Script for SmallGPT on TinyStories
===================================================================
Run this file directly:
    python train.py

What happens step by step:
  1. Load a subset of TinyStories (CSV → list of strings)
  2. Build a character-level vocabulary (tokenizer)
  3. Encode all text into a single flat token sequence
  4. Wrap it in a PyTorch Dataset that produces (input, target) pairs
  5. Train SmallGPT with AdamW + gradient clipping
  6. Print loss every N steps; save checkpoints periodically

After training, the checkpoint + tokenizer are saved to ./checkpoints/
which the inference.py and notebook can load.
"""

import os
import sys
import time
import math

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd

# Make sure we can import our own modules regardless of where the script is run from
sys.path.insert(0, os.path.dirname(__file__))

from tokenizer import BPETokenizer
from model import SmallGPT, ModelConfig


# ─────────────────────────────────────────────────────────────
# Configuration — change these to experiment
# ─────────────────────────────────────────────────────────────

DATA_DIR  = r"C:\00_project_code\small_llm\01_karpathy_gpt\data\tiny_story"
SAVE_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")

class TrainConfig:
    # ── Data ──────────────────────────────────────────────────
    max_stories   = 1_000  # how many stories to load (reduce for faster experimentation)
    val_fraction  = 0.05    # fraction of stories held out for validation

    # ── Tokenizer ─────────────────────────────────────────────
    # BPE vocab size: 256 base + 1744 merges = 2000 total tokens.
    # Each BPE token ≈ 4 chars on average, so context_len=256 BPE tokens
    # covers roughly 1 000 characters — much better compression than char.
    bpe_vocab_size = 2000

    # ── Model ─────────────────────────────────────────────────
    context_len   = 256     # number of BPE tokens per training window
    embed_dim     = 128     # embedding / hidden dimension
    n_heads       = 4       # attention heads
    n_layers      = 4       # transformer blocks
    dropout       = 0.1     # dropout rate

    # ── Optimiser ─────────────────────────────────────────────
    batch_size    = 64
    max_epochs    = 5
    learning_rate = 3e-4
    weight_decay  = 0.1
    grad_clip     = 1.0     # clip gradient norms to this value

    # ── Logging / Saving ──────────────────────────────────────
    eval_interval = 200     # compute validation loss every N steps
    log_interval  = 50      # print training loss every N steps
    save_interval = 500     # save checkpoint every N steps

    # ── Device ────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"


cfg = TrainConfig()


# ─────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────

class StoryDataset(Dataset):
    """
    Converts a flat 1-D token array into overlapping (input, target) windows.

    Each sample is a pair:
      input  : tokens[i : i + context_len]
      target : tokens[i+1 : i + context_len + 1]   ← shifted one step to the right

    The model's job: given `input`, predict `target` at every position.
    This is the classic "next-token prediction" / language modelling objective.
    """

    def __init__(self, token_ids: list, context_len: int):
        # Convert to a tensor once so __getitem__ is fast
        self.data        = torch.tensor(token_ids, dtype=torch.long)
        self.context_len = context_len

    def __len__(self) -> int:
        # Each starting position i gives one training window
        return len(self.data) - self.context_len

    def __getitem__(self, idx: int):
        chunk  = self.data[idx : idx + self.context_len + 1]
        input_ids = chunk[:-1]   # length context_len
        targets   = chunk[1:]    # length context_len (shifted by 1)
        return input_ids, targets


# ─────────────────────────────────────────────────────────────
# Data loading helpers
# ─────────────────────────────────────────────────────────────

def load_stories(csv_path: str, max_stories: int) -> list:
    """Read the TinyStories CSV and return a list of story strings."""
    print(f"[Data] Loading up to {max_stories:,} stories from {csv_path} ...")
    df = pd.read_csv(csv_path, nrows=max_stories, usecols=["text"])
    df = df.dropna(subset=["text"])
    stories = df["text"].tolist()
    print(f"[Data] Loaded {len(stories):,} stories")
    return stories


def stories_to_token_ids(stories: list, tokenizer: BPETokenizer) -> list:
    """
    Join all stories into one long character stream, separated by newlines,
    then encode the whole thing as a flat list of integer token ids.

    A single flat sequence is the standard way to pack text for LM training —
    no padding needed and no information lost at batch boundaries.
    """
    combined = "\n\n".join(stories)   # double newline = story separator
    print(f"[Data] Total characters: {len(combined):,}")
    ids = tokenizer.encode(combined)
    print(f"[Data] Total tokens: {len(ids):,}")
    return ids


# ─────────────────────────────────────────────────────────────
# Evaluation helper
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def estimate_loss(model: SmallGPT, val_loader: DataLoader, device: str) -> float:
    """Run the model on the entire validation set and return mean loss."""
    model.eval()
    total_loss, n_batches = 0.0, 0
    for input_ids, targets in val_loader:
        input_ids = input_ids.to(device)
        targets   = targets.to(device)
        _, loss   = model(input_ids, targets)
        total_loss += loss.item()
        n_batches  += 1
        if n_batches >= 20:   # limit to 20 batches for speed
            break
    model.train()
    return total_loss / max(n_batches, 1)


# ─────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────

def train(resume_path: str = None):
    print(f"\n{'='*60}")
    print(f"  SmallGPT Training on TinyStories")
    print(f"  Device : {cfg.device}")
    print(f"{'='*60}\n")

    os.makedirs(SAVE_DIR, exist_ok=True)

    # ── Step 1: Load data ─────────────────────────────────────
    stories = load_stories(
        os.path.join(DATA_DIR, "train.csv"),
        max_stories=cfg.max_stories,
    )

    # ── Step 2: Build BPE tokenizer ──────────────────────────────
    # BPE training scans the corpus to learn which character sequences
    # are most common and merges them into sub-word tokens.
    tokenizer_path = os.path.join(SAVE_DIR, "tokenizer.json")
    tokenizer = BPETokenizer()
    tokenizer.train(stories, vocab_size=cfg.bpe_vocab_size)
    tokenizer.save(tokenizer_path)

    # ── Step 3: Encode stories ────────────────────────────────
    all_ids = stories_to_token_ids(stories, tokenizer)

    # Train / validation split
    split_at  = int(len(all_ids) * (1 - cfg.val_fraction))
    train_ids = all_ids[:split_at]
    val_ids   = all_ids[split_at:]

    # ── Step 4: Build datasets and loaders ───────────────────
    train_dataset = StoryDataset(train_ids, cfg.context_len)
    val_dataset   = StoryDataset(val_ids,   cfg.context_len)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,   # 0 is safest on Windows
        pin_memory=(cfg.device == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )

    print(f"\n[Data] Train windows: {len(train_dataset):,}")
    print(f"[Data] Val   windows: {len(val_dataset):,}")

    # ── Step 5: Build model ───────────────────────────────────
    model_config = ModelConfig(
        vocab_size  = tokenizer.vocab_size,
        context_len = cfg.context_len,
        embed_dim   = cfg.embed_dim,
        n_heads     = cfg.n_heads,
        n_layers    = cfg.n_layers,
        dropout     = cfg.dropout,
    )
    model = SmallGPT(model_config).to(cfg.device)

    n_params = model.count_parameters()
    print(f"\n[Model] Parameters  : {n_params:,}  (~{n_params/1e6:.2f}M)")
    print(f"[Model] Architecture: {cfg.n_layers} layers × "
          f"{cfg.n_heads} heads × embed_dim={cfg.embed_dim}")
    print(f"[Model] Context len : {cfg.context_len} chars\n")

    # ── Step 6: Optimiser ─────────────────────────────────────
    # AdamW is Adam with decoupled weight decay — standard for transformers
    # We separate parameters that should get weight decay (weights) from those
    # that shouldn't (biases, layer-norm params).
    decay_params    = [p for n, p in model.named_parameters()
                       if p.dim() >= 2 and p.requires_grad]
    no_decay_params = [p for n, p in model.named_parameters()
                       if p.dim() < 2 and p.requires_grad]

    optimiser = torch.optim.AdamW(
        [
            {"params": decay_params,    "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
    )

    # Cosine learning-rate schedule with linear warm-up
    total_steps    = len(train_loader) * cfg.max_epochs
    warmup_steps   = min(500, total_steps // 10)

    def lr_lambda(step: int) -> float:
        """Linear warm-up then cosine decay down to 10% of the original lr."""
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda)

    # ── Step 7: Optionally resume from checkpoint ────────────────────────────
    global_step   = 0
    best_val_loss = float("inf")
    skip_steps    = 0   # batches already seen in the resume epoch

    if resume_path:
        # "auto" → pick the most recently modified .pt file
        if resume_path == "auto":
            resume_path = find_latest_checkpoint(SAVE_DIR)
        if resume_path and os.path.isfile(resume_path):
            print(f"\n[Resume] Loading: {resume_path}")
            ckpt          = torch.load(resume_path, map_location=cfg.device)
            model.load_state_dict(ckpt["model_state"])
            optimiser.load_state_dict(ckpt["optim_state"])
            global_step   = ckpt["step"]
            best_val_loss = ckpt.get("best_val_loss", ckpt["loss"])
            skip_steps    = global_step % len(train_loader)
            if "scheduler_state" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            else:
                # Checkpoint was saved before scheduler state was tracked;
                # fast-forward the LR schedule to the correct position.
                for _ in range(global_step):
                    scheduler.step()
            print(
                f"[Resume] global_step={global_step}  "
                f"best_val_loss={best_val_loss:.4f}  "
                f"skipping {skip_steps} batches in first epoch"
            )
        else:
            print(f"[Resume] Checkpoint not found: {resume_path!r} — starting fresh")

    # Compute which epoch to start from so we don't re-run completed epochs.
    steps_per_epoch = len(train_loader)
    start_epoch     = min(global_step // steps_per_epoch + 1, cfg.max_epochs + 1)

    # ── Step 8: Training loop ─────────────────────────────────
    for epoch in range(start_epoch, cfg.max_epochs + 1):
        model.train()
        epoch_start = time.time()

        for batch_idx, (input_ids, targets) in enumerate(train_loader):
            # Skip batches we already processed before the checkpoint was saved.
            # Only relevant during the first epoch when resuming.
            if epoch == start_epoch and batch_idx < skip_steps:
                continue

            input_ids = input_ids.to(cfg.device)
            targets   = targets.to(cfg.device)

            # Forward pass: compute logits and cross-entropy loss
            logits, loss = model(input_ids, targets)

            # Backward pass
            optimiser.zero_grad()
            loss.backward()

            # Gradient clipping prevents exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            optimiser.step()
            scheduler.step()
            global_step += 1

            # ── Logging ───────────────────────────────────────
            if global_step % cfg.log_interval == 0:
                current_lr = optimiser.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch}/{cfg.max_epochs}  "
                    f"Step {global_step:>6}  "
                    f"Loss {loss.item():.4f}  "
                    f"LR {current_lr:.2e}"
                )

            # ── Validation ────────────────────────────────────
            if global_step % cfg.eval_interval == 0:
                val_loss = estimate_loss(model, val_loader, cfg.device)
                print(f"  ↳ Val loss: {val_loss:.4f}")

                # Save if this is the best model so far
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    _save_checkpoint(
                        model, model_config, optimiser, global_step, val_loss,
                        os.path.join(SAVE_DIR, "best_model.pt"),
                        scheduler=scheduler, best_val_loss=best_val_loss,
                    )
                    print(f"  ✓ Best model saved (val_loss={val_loss:.4f})")

            # ── Periodic checkpoint ───────────────────────────
            if global_step % cfg.save_interval == 0:
                _save_checkpoint(
                    model, model_config, optimiser, global_step, loss.item(),
                    os.path.join(SAVE_DIR, f"ckpt_step{global_step}.pt"),
                    scheduler=scheduler, best_val_loss=best_val_loss,
                )

        elapsed = time.time() - epoch_start
        print(f"\n[Epoch {epoch} done]  time={elapsed:.1f}s\n")

    # ── Final checkpoint ──────────────────────────────────────
    _save_checkpoint(
        model, model_config, optimiser, global_step, loss.item(),
        os.path.join(SAVE_DIR, "final_model.pt"),
        scheduler=scheduler, best_val_loss=best_val_loss,
    )
    print(f"\nTraining complete!  Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {SAVE_DIR}")


# ─────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────

def _save_checkpoint(
    model: SmallGPT,
    config: ModelConfig,
    optimiser,
    step: int,
    loss: float,
    path: str,
    scheduler=None,
    best_val_loss: float = None,
) -> None:
    """
    Save everything needed to resume training or run inference.
    The checkpoint stores:
      - model_config    : so we can re-create the architecture without hard-coding it
      - model_state     : the learned weights
      - optim_state     : AdamW moment buffers — so training resumes exactly
      - scheduler_state : LR schedule position — so LR is correct after resume
      - best_val_loss   : tracked best so far — so resume doesn't overwrite a better ckpt
      - step / loss     : metadata
    """
    payload = {
        "model_config": vars(config),    # dataclass → plain dict
        "model_state":  model.state_dict(),
        "optim_state":  optimiser.state_dict(),
        "step":         step,
        "loss":         loss,
    }
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if best_val_loss is not None:
        payload["best_val_loss"] = best_val_loss
    torch.save(payload, path)


def load_checkpoint(path: str, device: str = "cpu"):
    """
    Reload a model from a checkpoint file.

    Returns (model, step, loss) so it can be used in training resumption
    or inference.
    """
    ckpt         = torch.load(path, map_location=device)
    model_config = ModelConfig(**ckpt["model_config"])
    model        = SmallGPT(model_config).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"[Checkpoint] Loaded step={ckpt['step']}  loss={ckpt['loss']:.4f}")
    return model, ckpt["step"], ckpt["loss"]


def find_latest_checkpoint(save_dir: str) -> str | None:
    """
    Scan *save_dir* and return the path of the most recently modified .pt file,
    or None if no checkpoints exist yet.

    Used by train(resume_path="auto") so you don't have to type the exact filename.
    """
    if not os.path.isdir(save_dir):
        return None
    pts = [
        os.path.join(save_dir, f)
        for f in os.listdir(save_dir)
        if f.endswith(".pt")
    ]
    if not pts:
        return None
    return max(pts, key=os.path.getmtime)


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train SmallGPT on TinyStories")
    parser.add_argument(
        "--resume",
        nargs="?",          # --resume  (no value) → "auto";  --resume path.pt → path
        const="auto",
        default=None,
        metavar="CHECKPOINT",
        help=(
            "Resume training from a checkpoint. "
            "Omit the path to auto-pick the latest file in ./checkpoints/, "
            "or pass an explicit path: --resume checkpoints/ckpt_step500.pt"
        ),
    )
    args = parser.parse_args()
    train(resume_path=args.resume)
