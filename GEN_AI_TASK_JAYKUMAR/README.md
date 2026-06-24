# LSTM Text Generation

A small, production-minded LSTM language model that learns from a body of text
(e.g. Shakespeare) and generates new text from a seed prompt. It supports both
character-level and word-level modelling, temperature-controlled sampling, early
stopping, checkpointing, and clean separation of data / model / training / inference.

## Project layout

```
lstm_text_generation/
├── config.py        # all hyperparameters in one dataclass
├── vocab.py         # tokenization + vocabulary (no TF dependency; unit-tested)
├── data.py          # tf.data pipeline of (context, next_token) pairs
├── model.py         # Embedding -> stacked LSTM -> Dense(softmax)
├── train.py         # training CLI (early stopping, checkpoints, sample output)
├── generate.py      # inference CLI (temperature sampling)
├── tests/test_vocab.py
├── requirements.txt
└── README.md
```

Concerns are separated so each piece can be tested and reused independently:
preprocessing has no TensorFlow dependency, the model is a pure architecture
function, and training/inference are thin CLIs over those building blocks.

## Setup

```bash
pip install -r requirements.txt
```

## Dataset

Any plain `.txt` file works. Two convenient public-domain options:

* **tinyshakespeare** (~1 MB, the recommended starting point):
  `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`
* **Shakespeare's complete works** via Project Gutenberg (eBook #100):
  `https://www.gutenberg.org/files/100/100-0.txt`

Download one, e.g.:

```bash
mkdir -p data
curl -L -o data/shakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

## Usage

### Train

```bash
# Character-level (recommended default)
python train.py --data data/shakespeare.txt --mode char --epochs 30

# Word-level (larger vocabulary; rare words below the threshold become <unk>)
python train.py --data data/shakespeare.txt --mode word --min-freq 3 --epochs 40
```

Training writes three artifacts to `--output-dir` (default `artifacts/`):
`model.keras`, `vocab.json`, and `config.json`. The vocabulary and config are
saved so inference reproduces the exact token mapping and context length.

### Generate

```bash
python generate.py --model-dir artifacts \
  --seed "to be, or not to be" \
  --length 500 --temperature 0.7 --num-samples 3
```

`--temperature` controls the trade-off between coherence and diversity
(see below). Use `--rng-seed` for reproducible sampling.

### Run the tests

```bash
python -m pytest tests/          # or: python tests/test_vocab.py
```

## How it works

The model is trained **many-to-one**: given `seq_length` tokens of context it
predicts the single next token (matching the task brief). Generation is
autoregressive — predict a token, append it, slide the context window, repeat.

Architecture: `Embedding → N × (LSTM + Dropout) → Dense(softmax)`. Input length
is left unspecified so the same weights serve both fixed-length training windows
and the growing context used during generation, with no padding required.

### Temperature sampling

Greedy decoding (always taking the most likely token) produces repetitive,
degenerate text. Instead we sample from the predicted distribution after
rescaling it by a *temperature* `T`:

* `T → 0`  : conservative, near-greedy, repetitive but "safe".
* `T ≈ 0.7`: a good balance for Shakespeare-style output.
* `T > 1`  : more surprising and creative, but more typos / nonsense.

## Key design decisions

* **`tf.data` windowing instead of a giant NumPy array.** At stride 1 a 1 MB
  corpus expands to hundreds of MB of overlapping windows. Windowing streams
  them lazily, so memory stays flat and training scales to larger corpora.
* **Sparse categorical crossentropy with integer labels.** Mathematically
  identical to categorical crossentropy on one-hot labels, but avoids
  materialising one-hot targets — important when the word-level vocabulary is
  large.
* **Vocabulary fit on the training split only.** Validation tokens never leak
  into the vocabulary, so validation loss is an honest estimate.
* **Character mode as the default.** With a Shakespeare-sized corpus a small
  closed character set learns spelling and structure quickly and rarely
  produces unknown tokens; word mode needs more data and an `<unk>` fallback.
* **Punctuation kept by default.** The brief mentions stripping punctuation, but
  it carries real structure for generation, so it is preserved unless
  `--strip-punctuation` is passed.

## Expected output progression (illustrative)

These snippets illustrate the *typical* quality of a character-level model on
tinyshakespeare at the default settings — they show what to expect from a run,
not the output of any single fixed run (results vary with seed/hardware):

* **Epoch 1** — character soup: `taeo  shtr ne  oae tn rs...`
* **Epoch ~10** — real words and rough line breaks: `the world the wis and the strong...`
* **Epoch ~30** — Shakespeare-flavoured structure with speaker names and meter:
  short, grammatical lines that read like (nonsensical) period dialogue.

Run `train.py` and it prints fresh samples at temperatures 0.2 / 0.5 / 1.0 after
training; `generate.py` produces them on demand from a saved model.

## Evaluation

* **Quantitative:** validation loss / perplexity (`perplexity = exp(loss)`),
  tracked per epoch; early stopping selects the best checkpoint.
* **Qualitative:** sample generations across temperatures for coherence,
  spelling, and structure — the ultimately decisive signal for a generator.

## Bonus: experiments to try

All are single CLI flags, so sweeping them is easy:

* Depth: `--num-lstm-layers 1` vs `3` (deeper = more capacity, slower, can overfit).
* Capacity: `--lstm-units 128` vs `512`.
* Context: `--seq-length 50` vs `200` (longer context = more coherence, more memory).
* Mode: `--mode char` vs `--mode word`.

Compare validation loss and sample quality across runs.

## Limitations & possible improvements

* **Generation speed.** Each step is a separate forward pass. A stateful
  single-step model (carrying the LSTM state forward) would avoid recomputing
  the full window every token.
* **Architecture.** LSTMs are a fine fit for this task, but a small Transformer
  would model long-range dependencies better.
* **Tokenization.** Word mode is whitespace/punctuation based; subword
  tokenization (BPE) would cut the vocabulary and handle rare words gracefully.
* **Decoding.** Only temperature sampling is implemented; top-k / nucleus
  (top-p) sampling typically improve coherence further.
```
