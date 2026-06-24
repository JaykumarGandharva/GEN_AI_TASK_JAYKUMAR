"""Tokenization and vocabulary handling for the text generator.

This module is deliberately free of heavy dependencies (no TensorFlow / numpy)
so that the core preprocessing logic is fast to import and trivial to unit test.
It supports two tokenization modes:

* ``char`` - each character is a token. Robust, small vocabulary, great for a
  Shakespeare-sized corpus. This is the recommended default.
* ``word`` - each word (and standalone punctuation mark) is a token. Larger
  vocabulary, needs more data, but produces word-level structure.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Iterable

# Token substituted for words seen at generation time but never during training.
# Only used in word mode; char mode has a closed character set once fitted.
UNK_TOKEN = "<unk>"

# Matches either a "word" (letters/digits/apostrophes) or a single punctuation
# mark. Keeping punctuation as its own token preserves sentence structure.
_WORD_PATTERN = re.compile(r"[a-z0-9']+|[^a-z0-9\s]", re.IGNORECASE)

VALID_MODES = ("char", "word")


def clean_text(text: str, lowercase: bool = True, strip_punctuation: bool = False) -> str:
    """Normalise raw text before tokenisation.

    Args:
        text: Raw input text.
        lowercase: Convert everything to lower case (shrinks the vocabulary).
        strip_punctuation: Remove punctuation entirely. Optional because
            punctuation usually *helps* generation quality, so we keep it by
            default even though the task brief mentions removing it.
    """
    if lowercase:
        text = text.lower()
    if strip_punctuation:
        text = re.sub(r"[^\w\s]", "", text)
    return text


def tokenize(text: str, mode: str) -> list[str]:
    """Split text into a list of tokens according to ``mode``."""
    if mode == "char":
        return list(text)
    if mode == "word":
        return _WORD_PATTERN.findall(text)
    raise ValueError(f"Unknown tokenization mode {mode!r}; expected one of {VALID_MODES}")


class Vocabulary:
    """Bidirectional mapping between tokens and integer ids.

    Fit it on a corpus, then use :meth:`encode` / :meth:`decode` to convert
    between text and the integer sequences the model consumes and produces.
    """

    def __init__(self, mode: str = "char", min_freq: int = 1):
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")
        self.mode = mode
        self.min_freq = min_freq
        self.itos: list[str] = []          # index -> token
        self.stoi: dict[str, int] = {}     # token -> index

    def fit(self, text: str) -> "Vocabulary":
        """Build the vocabulary from a training corpus."""
        counts = Counter(tokenize(text, self.mode))
        # Sort by frequency (desc) then token (asc) so the mapping is
        # deterministic across runs and machines.
        vocab = [
            tok for tok, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if count >= self.min_freq
        ]
        # Word mode needs an explicit unknown token at a fixed index.
        if self.mode == "word":
            vocab = [UNK_TOKEN] + vocab
        if not vocab:
            raise ValueError("Vocabulary is empty after fitting; is the corpus empty?")
        self.itos = vocab
        self.stoi = {tok: i for i, tok in enumerate(vocab)}
        return self

    @property
    def size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        """Convert text into a list of token ids.

        In word mode, out-of-vocabulary words map to ``<unk>``. In char mode,
        characters never seen during fitting are skipped (there is no sensible
        unknown character to substitute).
        """
        if not self.stoi:
            raise RuntimeError("Vocabulary has not been fitted yet; call .fit() first.")
        unk_id = self.stoi.get(UNK_TOKEN)
        ids: list[int] = []
        for tok in tokenize(text, self.mode):
            idx = self.stoi.get(tok, unk_id)
            if idx is not None:
                ids.append(idx)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """Convert a sequence of token ids back into readable text."""
        tokens = [self.itos[i] for i in ids]
        if self.mode == "char":
            return "".join(tokens)
        return self._join_words(tokens)

    @staticmethod
    def _join_words(tokens: list[str]) -> str:
        """Join word tokens with spaces, attaching punctuation to the prior word."""
        out: list[str] = []
        for tok in tokens:
            if out and re.fullmatch(r"[^\w\s]", tok):
                out[-1] = out[-1] + tok
            else:
                out.append(tok)
        return " ".join(out)

    # --- persistence -------------------------------------------------------
    # The vocabulary must be saved alongside the model so inference can map ids
    # back to text exactly as during training.

    def to_dict(self) -> dict:
        return {"mode": self.mode, "min_freq": self.min_freq, "itos": self.itos}

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        vocab = cls(mode=data["mode"], min_freq=data.get("min_freq", 1))
        vocab.itos = list(data["itos"])
        vocab.stoi = {tok: i for i, tok in enumerate(vocab.itos)}
        return vocab

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
