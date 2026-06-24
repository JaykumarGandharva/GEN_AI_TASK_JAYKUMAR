"""Train the LSTM text generator.

Example:
    python train.py --data data/shakespeare.txt --mode char --epochs 30

Saves three artifacts into ``--output-dir``:
    model.keras   - the best model (lowest validation loss)
    vocab.json    - the fitted vocabulary (needed for inference)
    config.json   - the run configuration (needed for inference)
"""

from __future__ import annotations

import argparse
import json
import os

import tensorflow as tf

from config import Config
from data import build_datasets, split_text
from generate import generate_text
from model import build_model
from vocab import Vocabulary


def load_corpus(path: str, config: Config) -> str:
    """Read and normalise the raw text corpus."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    if not raw.strip():
        raise ValueError(f"Dataset is empty: {path}")
    from vocab import clean_text
    return clean_text(raw, lowercase=config.lowercase, strip_punctuation=config.strip_punctuation)


def build_callbacks(output_dir: str, monitor: str, patience: int) -> list[tf.keras.callbacks.Callback]:
    """Checkpoint the best model and stop early when it stops improving."""
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, "model.keras"),
            monitor=monitor, save_best_only=True, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor, patience=patience, restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor, factor=0.5, patience=max(1, patience // 2), verbose=1,
        ),
    ]


def save_artifacts(output_dir: str, model: tf.keras.Model, vocab: Vocabulary, config: Config) -> None:
    os.makedirs(output_dir, exist_ok=True)
    # ModelCheckpoint already saved the best model; persist it again only if the
    # checkpoint file is missing (e.g. training ran for zero useful epochs).
    model_path = os.path.join(output_dir, "model.keras")
    if not os.path.exists(model_path):
        model.save(model_path)
    vocab.save(os.path.join(output_dir, "vocab.json"))
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(config.to_dict(), fh, indent=2)


def parse_args() -> argparse.Namespace:
    defaults = Config()
    parser = argparse.ArgumentParser(description="Train an LSTM text generator.")
    parser.add_argument("--data", required=True, help="Path to a .txt corpus")
    parser.add_argument("--output-dir", default="artifacts")

    parser.add_argument("--mode", choices=["char", "word"], default=defaults.mode)
    parser.add_argument("--seq-length", type=int, default=defaults.seq_length)
    parser.add_argument("--step", type=int, default=defaults.step)
    parser.add_argument("--min-freq", type=int, default=defaults.min_freq)
    parser.add_argument("--no-lowercase", dest="lowercase", action="store_false")
    parser.add_argument("--strip-punctuation", action="store_true")
    parser.add_argument("--val-fraction", type=float, default=defaults.val_fraction)

    parser.add_argument("--embedding-dim", type=int, default=defaults.embedding_dim)
    parser.add_argument("--lstm-units", type=int, default=defaults.lstm_units)
    parser.add_argument("--num-lstm-layers", type=int, default=defaults.num_lstm_layers)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)

    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.set_defaults(lowercase=defaults.lowercase)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config(
        mode=args.mode, seq_length=args.seq_length, step=args.step,
        min_freq=args.min_freq, lowercase=args.lowercase,
        strip_punctuation=args.strip_punctuation, val_fraction=args.val_fraction,
        embedding_dim=args.embedding_dim, lstm_units=args.lstm_units,
        num_lstm_layers=args.num_lstm_layers, dropout=args.dropout,
        batch_size=args.batch_size, epochs=args.epochs, learning_rate=args.lr,
        patience=args.patience, seed=args.seed,
    )

    # Reproducibility: seeds Python, NumPy, and TensorFlow in one call.
    tf.keras.utils.set_random_seed(config.seed)

    text = load_corpus(args.data, config)
    train_text, val_text = split_text(text, config.val_fraction)

    # Fit the vocabulary on the training split only (no validation leakage).
    vocab = Vocabulary(mode=config.mode, min_freq=config.min_freq).fit(train_text)
    print(f"Corpus: {len(text):,} chars | vocab size: {vocab.size:,} | mode: {config.mode}")

    train_ds, val_ds = build_datasets(train_text, val_text, vocab, config)

    model = build_model(vocab.size, config)
    model.summary()

    monitor = "val_loss" if val_ds is not None else "loss"
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.epochs,
        callbacks=build_callbacks(args.output_dir, monitor, config.patience),
    )

    save_artifacts(args.output_dir, model, vocab, config)
    print(f"\nSaved model, vocab and config to '{args.output_dir}/'.")

    # Quick qualitative check across temperatures right after training.
    seed_text = train_text[: config.seq_length]
    print("\n===== sample generations =====")
    for temperature in (0.2, 0.5, 1.0):
        sample = generate_text(
            model, vocab, seed_text, num_tokens=200,
            seq_length=config.seq_length, temperature=temperature, seed_rng=config.seed,
        )
        print(f"\n--- temperature {temperature} ---\n{sample}")


if __name__ == "__main__":
    main()
