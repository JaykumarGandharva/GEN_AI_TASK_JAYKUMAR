"""Tests for the tokenization / vocabulary logic.

These intentionally avoid TensorFlow so the core preprocessing can be verified
in any environment. Run with `pytest` or directly: `python tests/test_vocab.py`.
"""

import os
import sys

# Allow running both as `pytest` from the repo root and directly.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vocab import UNK_TOKEN, Vocabulary, clean_text, tokenize  # noqa: E402


def test_clean_text_lowercases_and_optionally_strips_punctuation():
    assert clean_text("Hello, World!") == "hello, world!"
    assert clean_text("Hello, World!", strip_punctuation=True) == "hello world"
    assert clean_text("Hello", lowercase=False) == "Hello"


def test_char_tokenize_roundtrip():
    text = "abc abc"
    vocab = Vocabulary(mode="char").fit(text)
    assert vocab.decode(vocab.encode(text)) == text


def test_word_tokenize_separates_punctuation():
    assert tokenize("hi, there!", mode="word") == ["hi", ",", "there", "!"]


def test_char_vocab_is_deterministic():
    # Same corpus must always yield the same id mapping.
    v1 = Vocabulary(mode="char").fit("the cat sat")
    v2 = Vocabulary(mode="char").fit("the cat sat")
    assert v1.itos == v2.itos


def test_word_mode_uses_unk_for_unseen_words():
    vocab = Vocabulary(mode="word").fit("the quick brown fox")
    ids = vocab.encode("the lazy dog")
    decoded = vocab.decode(ids)
    assert UNK_TOKEN in decoded            # "lazy" and "dog" were never seen
    assert decoded.startswith("the")


def test_min_freq_drops_rare_words():
    # "rare" appears once; with min_freq=2 it should be excluded from the vocab.
    vocab = Vocabulary(mode="word", min_freq=2).fit("common common common rare")
    assert "common" in vocab.stoi
    assert "rare" not in vocab.stoi


def test_char_mode_skips_unseen_characters():
    vocab = Vocabulary(mode="char").fit("abc")
    # "z" was never seen and is silently dropped (no sensible unknown char).
    assert vocab.decode(vocab.encode("az")) == "a"


def test_save_and_load_roundtrip(tmp_path=None):
    import tempfile
    vocab = Vocabulary(mode="word", min_freq=2).fit("a a b b c")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "vocab.json")
        vocab.save(path)
        restored = Vocabulary.load(path)
    assert restored.itos == vocab.itos
    assert restored.mode == vocab.mode


def test_empty_corpus_raises():
    try:
        Vocabulary(mode="char").fit("")
    except ValueError:
        return
    raise AssertionError("Expected ValueError for an empty corpus")


def _run_all():
    """Minimal runner so the file works without pytest installed."""
    tests = [fn for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001 - report-and-continue for a test runner
            failures += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    return failures


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
