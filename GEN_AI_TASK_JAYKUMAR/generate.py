"""Autoregressive text generation from a trained model.

Includes temperature-based sampling (temperature > 0) and greedy decoding
(temperature == 0). Also usable as a standalone CLI for inference once a model
has been trained and saved.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import tensorflow as tf

from config import Config
from vocab import Vocabulary


def sample_from_probs(probs: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Pick the next token id from a probability distribution.

    Temperature controls randomness: low (-> 0) is conservative and repetitive,
    high (> 1) is diverse but less coherent. temperature == 0 is greedy argmax.
    """
    if temperature <= 0:
        return int(np.argmax(probs))
    # Re-temper in log space, guarding against log(0).
    logits = np.log(np.maximum(probs, 1e-12)) / temperature
    logits -= logits.max()  # numerical stability
    reweighted = np.exp(logits)
    reweighted /= reweighted.sum()
    return int(rng.choice(len(reweighted), p=reweighted))


def generate_text(
    model: tf.keras.Model,
    vocab: Vocabulary,
    seed: str,
    num_tokens: int,
    seq_length: int,
    temperature: float = 0.8,
    seed_rng: int | None = None,
) -> str:
    """Generate ``num_tokens`` new tokens continuing from ``seed``."""
    context = vocab.encode(seed)
    if not context:
        raise ValueError("Seed text contains no tokens known to the vocabulary.")

    rng = np.random.default_rng(seed_rng)
    generated = list(context)
    for _ in range(num_tokens):
        # Feed at most the last seq_length tokens as context.
        window = generated[-seq_length:]
        inputs = tf.constant([window], dtype=tf.int32)
        probs = model(inputs, training=False).numpy()[0]
        generated.append(sample_from_probs(probs, temperature, rng))

    return vocab.decode(generated)


def load_artifacts(model_dir: str) -> tuple[tf.keras.Model, Vocabulary, Config]:
    """Load the model, vocabulary, and config saved by ``train.py``."""
    model = tf.keras.models.load_model(os.path.join(model_dir, "model.keras"))
    vocab = Vocabulary.load(os.path.join(model_dir, "vocab.json"))
    import json
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as fh:
        config = Config.from_dict(json.load(fh))
    return model, vocab, config


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained LSTM model.")
    parser.add_argument("--model-dir", required=True, help="Directory produced by train.py")
    parser.add_argument("--seed", required=True, help="Seed text to continue from")
    parser.add_argument("--length", type=int, default=400, help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--rng-seed", type=int, default=None, help="Set for reproducible sampling")
    args = parser.parse_args()

    model, vocab, config = load_artifacts(args.model_dir)
    for i in range(args.num_samples):
        text = generate_text(
            model, vocab, args.seed, args.length, config.seq_length,
            temperature=args.temperature, seed_rng=args.rng_seed,
        )
        print(f"\n----- sample {i + 1} (temperature={args.temperature}) -----")
        print(text)


if __name__ == "__main__":
    main()
