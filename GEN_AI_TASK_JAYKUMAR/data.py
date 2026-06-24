"""Builds ``tf.data`` pipelines of (context, next_token) training pairs.

The model is trained "many-to-one": given ``seq_length`` tokens of context it
predicts the single next token. We use ``tf.data`` windowing instead of
materialising every sliding window in memory, which matters because a 1 MB
corpus expands to hundreds of MB of overlapping windows at stride 1.
"""

from __future__ import annotations

import tensorflow as tf

from config import Config
from vocab import Vocabulary

SHUFFLE_BUFFER = 10_000


def split_text(text: str, val_fraction: float) -> tuple[str, str]:
    """Split a corpus into (train, validation) by taking the tail as validation.

    We split *before* fitting the vocabulary and never shuffle across the
    boundary, so validation tokens cannot leak into training.
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    n_val = int(len(text) * val_fraction)
    if n_val == 0:
        return text, ""
    return text[:-n_val], text[-n_val:]


def _windowed_dataset(
    token_ids: list[int],
    seq_length: int,
    step: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> tf.data.Dataset:
    """Turn a flat id sequence into batches of (input[:-1], target=input[-1])."""
    ids = tf.constant(token_ids, dtype=tf.int32)
    ds = tf.data.Dataset.from_tensor_slices(ids)
    # +1 so each window holds the context plus the token to predict.
    ds = ds.window(seq_length + 1, shift=step, drop_remainder=True)
    ds = ds.flat_map(lambda window: window.batch(seq_length + 1))
    ds = ds.map(lambda w: (w[:-1], w[-1]), num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(SHUFFLE_BUFFER, seed=seed)
    return ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)


def build_datasets(
    train_text: str,
    val_text: str,
    vocab: Vocabulary,
    config: Config,
) -> tuple[tf.data.Dataset, tf.data.Dataset | None]:
    """Build train and (optional) validation datasets from already-split text."""
    train_ids = vocab.encode(train_text)
    if len(train_ids) <= config.seq_length:
        raise ValueError(
            f"Training corpus too short: {len(train_ids)} tokens for "
            f"seq_length={config.seq_length}. Use a larger corpus or shorter sequences."
        )

    train_ds = _windowed_dataset(
        train_ids, config.seq_length, config.step, config.batch_size,
        shuffle=True, seed=config.seed,
    )

    val_ds = None
    val_ids = vocab.encode(val_text) if val_text else []
    if len(val_ids) > config.seq_length:
        val_ds = _windowed_dataset(
            val_ids, config.seq_length, config.step, config.batch_size,
            shuffle=False, seed=config.seed,
        )
    return train_ds, val_ds
