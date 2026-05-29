"""
inference.py — Text Generation with SmallGPT
=============================================
Load a trained checkpoint and generate new stories.

Usage (command line):
    python inference.py --prompt "Once upon a time" --max_tokens 300

Usage (Python API):
    from inference import Generator
    gen = Generator("checkpoints/best_model.pt", "checkpoints/tokenizer.json")
    print(gen.generate("Once upon a time", max_tokens=200))
"""

import os
import sys
import argparse

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tokenizer import BPETokenizer
from model import SmallGPT, ModelConfig
from train import load_checkpoint


# ─────────────────────────────────────────────────────────────
# Generator class — the main public API
# ─────────────────────────────────────────────────────────────

class Generator:
    """
    High-level wrapper for loading a checkpoint and generating text.

    Parameters
    ----------
    checkpoint_path : path to a .pt checkpoint saved by train.py
    tokenizer_path  : path to the tokenizer.json saved by train.py
    device          : "cpu", "cuda", or "auto" (picks GPU if available)
    """

    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_path:  str,
        device: str = "auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"[Generator] Loading model from {checkpoint_path}")
        self.model, _, _ = load_checkpoint(checkpoint_path, device=device)
        self.model.eval()

        print(f"[Generator] Loading tokenizer from {tokenizer_path}")
        self.tokenizer = BPETokenizer.load(tokenizer_path)

        print(f"[Generator] Ready  (device={device})")

    # ── Core generation ───────────────────────────────────────

    def generate(
        self,
        prompt: str,
        max_tokens: int = 300,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> str:
        """
        Generate text continuing from `prompt`.

        Parameters
        ----------
        prompt      : seed text (e.g. "Once upon a time")
        max_tokens  : how many new characters to generate
        temperature : sampling temperature
                        1.0 = unchanged distribution
                        < 1  = more conservative / repetitive
                        > 1  = more random / creative
        top_k       : only sample from the top-k most likely next characters
                      (set to None for unrestricted sampling)

        Returns
        -------
        str : the full text (prompt + generated continuation)
        """
        # Encode prompt → integer ids
        seed_ids = self.tokenizer.encode(prompt)
        idx = torch.tensor([seed_ids], dtype=torch.long, device=self.device)

        # Generate
        with torch.no_grad():
            idx = self.model.generate(
                idx,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
            )

        # Decode the full sequence (prompt + new tokens)
        generated_ids = idx[0].tolist()
        return self.tokenizer.decode(generated_ids)

    # ── Interactive mode ──────────────────────────────────────

    def interactive(self):
        """Start an interactive loop where you can type prompts."""
        print("\n" + "="*60)
        print("  SmallGPT Interactive Mode")
        print("  Type a prompt and press Enter.  Ctrl+C to quit.")
        print("="*60 + "\n")

        while True:
            try:
                prompt = input("Prompt > ").strip()
                if not prompt:
                    continue
                result = self.generate(prompt)
                print("\n--- Generated ---")
                print(result)
                print("-----------------\n")
            except KeyboardInterrupt:
                print("\nBye!")
                break


# ─────────────────────────────────────────────────────────────
# Standalone script entry point
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate text with a trained SmallGPT model."
    )
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
    p.add_argument("--checkpoint",   default=os.path.join(base, "best_model.pt"),
                   help="Path to .pt checkpoint file")
    p.add_argument("--tokenizer",    default=os.path.join(base, "tokenizer.json"),
                   help="Path to tokenizer.json")
    p.add_argument("--prompt",       default="Once upon a time",
                   help="Seed text for generation")
    p.add_argument("--max_tokens",   type=int,   default=300,
                   help="Number of tokens to generate")
    p.add_argument("--temperature",  type=float, default=0.8,
                   help="Sampling temperature (0.5–1.5 is typical)")
    p.add_argument("--top_k",        type=int,   default=40,
                   help="Top-k filtering (0 = disabled)")
    p.add_argument("--interactive",  action="store_true",
                   help="Start interactive prompt loop")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    gen = Generator(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
    )

    if args.interactive:
        gen.interactive()
    else:
        top_k = args.top_k if args.top_k > 0 else None
        output = gen.generate(
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=top_k,
        )
        print("\n--- Generated Text ---")
        print(output)
        print("----------------------")
