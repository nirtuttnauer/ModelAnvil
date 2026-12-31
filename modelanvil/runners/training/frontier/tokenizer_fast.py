"""Train a full-width byte-level BPE vocabulary from local UTF-8 text.

The Rust trainer consumes lines incrementally. Its vocabulary and pair statistics
still scale with the diversity of the tokenizer training sample.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from modelanvil.runners.training.frontier.tokenizer_bpe import SPECIALS

RESERVED = ["<pad>", "<bos>", "<eos>", "<unk>"]


class FastBPE:
    """A native tokenizer.json, bound to the corpus by its exact file digest."""

    def __init__(self, encoded: bytes):
        self._encoded = encoded
        self.digest = hashlib.sha256(encoded).hexdigest()
        self.engine = Tokenizer.from_str(encoded.decode("utf-8"))
        self.vocab_size = self.engine.get_vocab_size()
        if (not isinstance(self.engine.model, models.BPE)
                or [self.engine.token_to_id(token) for token in RESERVED] != list(SPECIALS.values())
                or self.engine.truncation or self.engine.padding):
            raise ValueError("Expected a frontier byte-level BPE tokenizer without padding or truncation.")
        # Raw text such as '<eos>' must not inject a document boundary.
        self.engine.encode_special_tokens = True

    def encode(self, text: str) -> list[int]:
        return self.engine.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.engine.decode(ids, skip_special_tokens=True)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_bytes(self._encoded)
        temporary.replace(path)
        return path

    def summary(self) -> dict:
        return {"kind": "byte-level-bpe-v1", "vocab_size": self.vocab_size,
                "special_tokens": SPECIALS, "digest": self.digest}


def train_fast_bpe(path: Path, *, vocab_size: int, min_frequency: int) -> FastBPE:
    if type(vocab_size) is not int or not 260 <= vocab_size <= 2_000_000:
        raise ValueError("vocab_size must be between 260 and 2,000,000.")
    if type(min_frequency) is not int or min_frequency < 1:
        raise ValueError("min_frequency must be positive.")
    engine = Tokenizer(models.BPE(unk_token=RESERVED[3]))
    engine.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    engine.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=min_frequency, show_progress=False,
        special_tokens=RESERVED, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    engine.train([str(path)], trainer)
    actual = engine.get_vocab_size()
    if actual != vocab_size:
        raise ValueError(f"Text provided only {actual} of {vocab_size} requested tokens. "
                         "Use a larger and more diverse sample or lower the vocabulary target.")
    return FastBPE(engine.to_str().encode("utf-8"))


def load_corpus_tokenizer(path: Path, *, expected: dict | None = None):
    from modelanvil.runners.training.frontier.tokenizer_bpe import load_tokenizer

    encoded = path.read_bytes()
    document = json.loads(encoded)
    if not isinstance(document, dict):
        raise ValueError("Expected a tokenizer JSON object.")
    if document.get("kind") == "bpe-v1":
        tokenizer = load_tokenizer(document)
    else:
        try:
            tokenizer = FastBPE(encoded)
        except Exception as exc:
            raise ValueError("Invalid byte-level BPE tokenizer file.") from exc
    if expected is not None and (expected["digest"] != tokenizer.digest or expected["vocab_size"] != tokenizer.vocab_size):
        raise ValueError("Tokenizer digest or vocabulary does not match the corpus.")
    return tokenizer
