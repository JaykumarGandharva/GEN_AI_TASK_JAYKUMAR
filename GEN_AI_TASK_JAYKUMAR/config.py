"""Central configuration for the LSTM text generator.

Keeping every hyperparameter in one dataclass makes runs reproducible and easy
to serialise next to the trained model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # --- data / preprocessing ---
    mode: str = "char"              # "char" or "word"
    seq_length: int = 100           # tokens of context fed to the model
    step: int = 3                   # stride between successive training windows
    min_freq: int = 1               # drop tokens rarer than this (word mode)
    lowercase: bool = True
    strip_punctuation: bool = False
    val_fraction: float = 0.1       # tail fraction of the corpus held out

    # --- model architecture ---
    embedding_dim: int = 64
    lstm_units: int = 256
    num_lstm_layers: int = 2
    dropout: float = 0.2

    # --- training ---
    batch_size: int = 128
    epochs: int = 50
    learning_rate: float = 1e-3
    patience: int = 5               # early-stopping patience (epochs)
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        # Ignore unknown keys so old configs stay loadable as the schema grows.
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})
