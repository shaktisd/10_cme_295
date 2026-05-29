"""
tokenizer.py — Byte Pair Encoding (BPE) Tokenizer
====================================================
Converts raw text ↔ integer token ids using BPE sub-word tokens.

What is BPE?
  BPE (Sennrich et al. 2016) starts with individual characters as the base
  vocabulary and repeatedly merges the most frequent adjacent pair of tokens
  into a new single token until the target vocabulary size is reached.

  Example walk-through on the toy string "aaabdaaabac":
    Step 0 (chars) : [a, a, a, b, d, a, a, a, b, a, c]
    Step 1 merge 'aa': [aa, a, b, d, aa, a, b, a, c]
    Step 2 merge 'aa': [aaa, b, d, aaa, b, a, c]
    ...

Why BPE over characters?
  - Common words ("the", "little", "once") become single tokens.
  - The model sees ~4× more "meaning" per context window step.
  - Vocabulary of ~2 000 covers the same text as ~100 chars.
  - Used by GPT-2, LLaMA, and essentially every modern LLM.

Vocabulary layout:
  0              → <PAD>
  1 … N_chars    → base characters (sorted by unicode, one per unique char)
  N_chars+1 …    → learned merge tokens (in the order they were created)
"""

import json
import os
import re
from collections import Counter
from typing import Dict, List, Tuple


class BPETokenizer:
    """
    BPE tokenizer trained from scratch on raw text.

    Usage:
        # Build vocab from your training data
        tokenizer = BPETokenizer()
        tokenizer.train(list_of_text_strings, vocab_size=2000)
        tokenizer.save("tokenizer.json")

        # Later, reload
        tokenizer = BPETokenizer.load("tokenizer.json")
        ids  = tokenizer.encode("Hello world!")  # → [432, 15, 231, ...]
        text = tokenizer.decode(ids)             # → "Hello world!"
    """

    PAD_TOKEN = "<PAD>"
    PAD_ID    = 0

    # Pre-tokenisation: split text into "words" (letter runs) and individual
    # non-letter tokens (spaces, digits, punctuation).
    # Merges are learned *within* each pre-token, not across word boundaries.
    # This is identical to how the original BPE paper preprocesses text.
    _PRETOK = re.compile(r"[a-zA-Z']+|[^a-zA-Z']")

    def __init__(self):
        # id → token string
        self.vocab: Dict[int, str]            = {self.PAD_ID: self.PAD_TOKEN}
        # token string → id  (inverse of vocab)
        self.vocab_inv: Dict[str, int]        = {self.PAD_TOKEN: self.PAD_ID}
        # (id_a, id_b) → new_id  (the merge table)
        self.merges: Dict[Tuple[int, int], int] = {}

    # ── Properties ───────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return self.PAD_ID

    # ── Training ─────────────────────────────────────────────

    def train(self, texts: List[str], vocab_size: int) -> "BPETokenizer":
        """
        Learn BPE merges from a list of text strings.

        Algorithm
        ---------
        1. Pre-tokenize each string into words and non-word characters.
        2. Count word frequencies so identical words are processed once.
        3. Build a base vocabulary of all unique characters (each gets an id).
        4. Represent every word as a tuple of its character ids.
        5. Repeat until vocab reaches target size:
             a. Count all adjacent (pair) frequencies weighted by word freq.
             b. Merge the most frequent pair → new token id.
             c. Replace every occurrence of the pair in every word split.

        Parameters
        ----------
        texts      : list of training strings
        vocab_size : desired vocabulary size (special + base chars + merges)
        """
        print(f"[BPETokenizer] Starting BPE training (target vocab_size={vocab_size}) ...")

        # ── Step 1 & 2: pre-tokenize and count word frequencies ──────────────
        word_freq: Counter = Counter()
        for text in texts:
            word_freq.update(self._PRETOK.findall(text))

        # ── Step 3: build base character vocabulary ───────────────────────────
        # Every unique character in the training corpus becomes a base token.
        for char in sorted({ch for word in word_freq for ch in word}):
            if char not in self.vocab_inv:
                idx = len(self.vocab)
                self.vocab[idx]     = char
                self.vocab_inv[char] = idx

        n_base   = len(self.vocab)             # size after adding base chars
        n_merges = vocab_size - n_base         # how many merge steps to run

        print(f"[BPETokenizer] Base vocab : {n_base} tokens  "
              f"({n_base - 1} chars + PAD)")
        print(f"[BPETokenizer] Merges     : {n_merges}")

        if n_merges <= 0:
            print("[BPETokenizer] vocab_size already reached, no merges needed.")
            return self

        # ── Step 4: represent each unique word as a tuple of char ids ─────────
        # word_splits[word] = current tuple of token ids for that word.
        # We only store *unique* words; duplicates are handled via word_freq.
        word_splits: Dict[str, Tuple[int, ...]] = {
            word: tuple(self.vocab_inv[ch] for ch in word)
            for word in word_freq
        }

        # ── Step 5: BPE merge loop ────────────────────────────────────────────
        for merge_idx in range(n_merges):

            # 5a. Count every adjacent pair, weighted by word frequency
            pair_freq: Counter = Counter()
            for word, ids in word_splits.items():
                freq = word_freq[word]
                for i in range(len(ids) - 1):
                    pair_freq[(ids[i], ids[i + 1])] += freq

            if not pair_freq:
                print("[BPETokenizer] No more pairs to merge — stopping early.")
                break

            # 5b. The most frequent pair becomes the new token
            best   = max(pair_freq, key=pair_freq.get)
            new_id = len(self.vocab)
            new_tok = self.vocab[best[0]] + self.vocab[best[1]]

            self.merges[best]      = new_id
            self.vocab[new_id]     = new_tok
            self.vocab_inv[new_tok] = new_id

            # 5c. Apply the merge to every word containing the pair
            updated: Dict[str, Tuple[int, ...]] = {}
            for word, ids in word_splits.items():
                if best[0] not in ids:          # fast skip
                    updated[word] = ids
                    continue
                merged, i = [], 0
                while i < len(ids):
                    if (i < len(ids) - 1
                            and ids[i] == best[0]
                            and ids[i + 1] == best[1]):
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(ids[i])
                        i += 1
                updated[word] = tuple(merged)
            word_splits = updated

            if (merge_idx + 1) % 200 == 0 or merge_idx == n_merges - 1:
                print(f"  Merge {merge_idx + 1:>5}/{n_merges}:  "
                      f"{repr(self.vocab[best[0]])} + {repr(self.vocab[best[1]])} "
                      f"→ {repr(new_tok)}  "
                      f"(freq={pair_freq[best]:,})")

        print(f"[BPETokenizer] Training complete — vocab_size={self.vocab_size}")
        return self

    # ── Encoding ─────────────────────────────────────────────

    def encode(self, text: str) -> List[int]:
        """
        Convert a string to a list of BPE token ids.

        Mirrors training exactly:
          1. Pre-tokenize into words / non-word chars.
          2. Map each character to its base id  (unknown chars → PAD, skipped).
          3. Greedily apply the highest-priority (lowest new_id) merge
             until no more merges apply.
        """
        result: List[int] = []

        for word in self._PRETOK.findall(text):
            # Start with raw character ids
            ids = [self.vocab_inv.get(ch, self.PAD_ID) for ch in word]

            # Repeatedly find the merge with the lowest rank (= new_id value)
            # and apply it.  This is equivalent to applying merges in the order
            # they were learned during training.
            while len(ids) > 1:
                best_rank, best_pos = float("inf"), -1
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i + 1])
                    if pair in self.merges and self.merges[pair] < best_rank:
                        best_rank = self.merges[pair]
                        best_pos  = i
                if best_pos < 0:
                    break   # no more merges apply to this word
                new_id = self.merges[(ids[best_pos], ids[best_pos + 1])]
                ids    = ids[:best_pos] + [new_id] + ids[best_pos + 2:]

            result.extend(ids)

        return result

    # ── Decoding ─────────────────────────────────────────────

    def decode(self, ids: List[int]) -> str:
        """
        Convert a list of BPE token ids back to a string.
        PAD tokens are silently skipped.
        """
        return "".join(self.vocab.get(i, "") for i in ids if i != self.PAD_ID)

    # ── Save / Load ───────────────────────────────────────────

    def save(self, path: str) -> None:
        """Persist vocab and merge table to a JSON file."""
        # JSON keys must be strings; tuple keys are serialized as "a,b"
        payload = {
            "vocab":  {str(k): v for k, v in self.vocab.items()},
            "merges": {f"{a},{b}": new_id
                       for (a, b), new_id in self.merges.items()},
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[BPETokenizer] Saved to {path}  (vocab_size={self.vocab_size})")

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        """Reload a tokenizer from a previously saved JSON file."""
        tok = cls()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok.vocab     = {int(k): v for k, v in data["vocab"].items()}
        tok.vocab_inv = {v: int(k) for k, v in data["vocab"].items()}
        tok.merges    = {
            (int(ab.split(",")[0]), int(ab.split(",")[1])): new_id
            for ab, new_id in data["merges"].items()
        }
        print(f"[BPETokenizer] Loaded from {path}  "
              f"(vocab_size={tok.vocab_size}, merges={len(tok.merges)})")
        return tok

    def __repr__(self) -> str:
        return (f"BPETokenizer(vocab_size={self.vocab_size}, "
                f"merges={len(self.merges)})")
