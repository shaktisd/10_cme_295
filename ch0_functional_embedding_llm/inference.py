"""
Inference — Functional Embedding LLM
=====================================
Loads a saved checkpoint produced by functional_llm.py and generates text
from one or more prompt strings.

Usage
-----
    python inference.py                          # uses default prompts
    python inference.py --prompt "elephants"     # single custom prompt
    python inference.py --prompt "dogs" --prompt "birds fly" --max_new 80
"""

import argparse
import os
import re
import sys
import __main__
import torch

# Import model classes from the sibling module
from functional_llm import FunctionalLLM, FunctionalLLMConfig

# When functional_llm.py was run as __main__, pickle stored the config class
# under the '__main__' namespace. Expose it here so torch.load can resolve it.
__main__.FunctionalLLMConfig = FunctionalLLMConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_checkpoint(ckpt_path: str, device: str) -> tuple[FunctionalLLM, dict, dict]:
    """Reconstruct model and vocabulary from a checkpoint saved by train_demo()."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = FunctionalLLM(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    word2id: dict = ckpt["word2id"]
    id2word: dict = ckpt["id2word"]
    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"  vocab_size={cfg.vocab_size}, embed_dim={cfg.embed_dim}, "
          f"n_layers={cfg.n_layers}, max_seq_len={cfg.max_seq_len}")
    print(f"  vocabulary: {len(word2id):,} words\n")
    return model, word2id, id2word


def encode(text: str, word2id: dict) -> list[int]:
    """Word-level encoder: lowercase, strip punctuation, map to ids."""
    tokens = [re.sub(r"[^a-z0-9']", "", t) for t in text.lower().split()]
    return [word2id.get(t, word2id.get("<UNK>", 1)) for t in tokens if t]


def decode(token_ids: list[int], id2word: dict) -> str:
    """Decode word token ids back to a space-joined string."""
    return " ".join(id2word.get(i, "<UNK>") for i in token_ids)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_inference(
    ckpt_path: str,
    prompts: list[str],
    max_new: int = 100,
    temperature: float = 0.8,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    model, word2id, id2word = load_checkpoint(ckpt_path, device)

    separator = "─" * 60
    for prompt in prompts:
        print(separator)
        print(f"Prompt : {prompt!r}")

        ids = encode(prompt, word2id)
        if not ids:
            print("  (prompt produced no known tokens, skipping)")
            continue
        input_tensor = torch.tensor([ids], dtype=torch.long, device=device)  # (1, T)

        output_ids = model.generate(input_tensor, max_new=max_new, temperature=temperature)
        # Decode only the newly generated tokens
        generated = decode(output_ids[0, len(ids):].tolist(), id2word)
        full_output = decode(output_ids[0].tolist(), id2word)

        print(f"Output : {full_output}")
        print(f"New    : {generated}")

    print(separator)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on a saved FunctionalLLM checkpoint.")
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(os.path.dirname(__file__), "outputs", "functional_llm.pt"),
        help="Path to the .pt checkpoint file (default: outputs/functional_llm.pt)",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        metavar="TEXT",
        help="Prompt string; can be repeated for multiple prompts",
    )
    parser.add_argument(
        "--max_new",
        type=int,
        default=100,
        help="Number of new tokens to generate per prompt (default: 100)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (default: 0.8)",
    )
    args = parser.parse_args()

    default_prompts = [
        "elephants are",
        "dogs love",
        "the heart pumps",
        "spring brings",
    ]
    prompts = args.prompts if args.prompts else default_prompts

    run_inference(
        ckpt_path=args.checkpoint,
        prompts=prompts,
        max_new=args.max_new,
        temperature=args.temperature,
    )
