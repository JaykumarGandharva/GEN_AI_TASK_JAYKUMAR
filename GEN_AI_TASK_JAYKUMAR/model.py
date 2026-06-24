"""LSTM language-model architecture.

Embedding -> (stacked) LSTM -> Dense(softmax over the vocabulary).

The input length is left unspecified (``shape=(None,)``) so the same trained
model accepts the fixed-length windows used in training *and* the variable
-length context used during autoregressive generation, without padding.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

from config import Config


def build_model(vocab_size: int, config: Config) -> tf.keras.Model:
    """Construct and compile the text-generation model."""
    model = models.Sequential(name="lstm_text_generator")
    model.add(layers.Input(shape=(None,), dtype="int32"))
    model.add(layers.Embedding(input_dim=vocab_size, output_dim=config.embedding_dim))

    for layer_idx in range(config.num_lstm_layers):
        # All but the last LSTM must return full sequences so they can stack.
        is_last = layer_idx == config.num_lstm_layers - 1
        model.add(layers.LSTM(config.lstm_units, return_sequences=not is_last))
        model.add(layers.Dropout(config.dropout))

    # Softmax over the vocabulary, as specified in the task brief. We use the
    # *sparse* categorical crossentropy below so labels can stay integers
    # (cheaper than one-hot); the loss itself is identical.
    model.add(layers.Dense(vocab_size, activation="softmax"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(config.learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model
