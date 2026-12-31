"""Bounded byte-level BPE tokenizer training and versioned tokenizer artifacts.

Starts from the same 260-token byte vocabulary as the platform's byte-v1 tokenizer
(ids 0-3 specials, 4-259 raw bytes) and learns merge rules up to a requested
vocabulary size. The saved JSON artifact carries the token bytes, ordered merges,
training-text digest and a canonical SHA-256 digest; encode applies merges in rank
order and decode rebuilds the exact UTF-8 text.

Bounded reference implementation: plain-text input up to 1 MiB, vocabulary 260 to
4096 tokens, deterministic greedy most-frequent-pair merging with a minimum
frequency. It is not a replacement for a production tokenizer library at frontier
vocabulary scale, and the platform does not yet publish the artifact as a
database-registered TokenizerVersion.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA = "modelanvil.frontier-bpe-tokenizer.v1"
SPECIALS = {"pad_token": 0, "bos_token": 1, "eos_token": 2, "unk_token": 3}
BASE_BYTES = 256
FIRST_MERGE_ID = 4 + BASE_BYTES
MIN_VOCAB = FIRST_MERGE_ID
MAX_VOCAB = 4096
MAX_TEXT_BYTES = 1024 * 1024
_PIECE = re.compile(r"\S+|\s+")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def tokenizer_digest(artifact: dict[str, Any]) -> str:
    body = {key: value for key, value in artifact.items() if key != "digest"}
    return hashlib.sha256(_canonical(body)).hexdigest()


def _pretokenize(text: str) -> list[str]:
    pieces = _PIECE.findall(text)
    if "".join(pieces) != text:  # safety: pre-tokenization must never drop or reorder text
        raise ValueError("Pre-tokenization changed the input text.")
    return pieces


class BPETokenizer:
    def __init__(self, artifact: dict[str, Any]) -> None:
        self.artifact = artifact
        self.vocab_size = artifact["vocab_size"]
        self.vocabulary_hex = artifact["vocabulary_hex"]
        self.merges = [tuple(pair) for pair in artifact["merges"]]
        self.digest = artifact["digest"]
        self._ranks = {pair: (rank, FIRST_MERGE_ID + rank) for rank, pair in enumerate(self.merges)}
        self._bytes = [bytes.fromhex(item) for item in self.vocabulary_hex]

    @property
    def kind(self) -> str:
        return "bpe-v1"

    def _encode_piece(self, piece: str) -> list[int]:
        ids = [4 + byte for byte in piece.encode("utf-8")]
        while len(ids) > 1:
            best_rank, best_index, best_token = None, -1, -1
            for index in range(len(ids) - 1):
                found = self._ranks.get((ids[index], ids[index + 1]))
                if found is not None and (best_rank is None or found[0] < best_rank):
                    best_rank, best_index, best_token = found[0], index, found[1]
            if best_rank is None:
                break
            ids[best_index:best_index + 2] = [best_token]
        return ids

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise ValueError("text must be a string.")
        ids: list[int] = []
        for piece in _pretokenize(text):
            ids.extend(self._encode_piece(piece))
        if add_special_tokens:
            return [SPECIALS["bos_token"], *ids, SPECIALS["eos_token"]]
        return ids

    def decode(self, ids: list[int]) -> str:
        if not isinstance(ids, (list, tuple)) or any(type(item) is not int or not 0 <= item < self.vocab_size for item in ids):
            raise ValueError(f"ids must be integers from 0 to {self.vocab_size - 1}.")
        raw = b"".join(self._bytes[item] for item in ids if item >= 4)
        return raw.decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.artifact))

    def serialize(self) -> bytes:
        return json.dumps(self.artifact, sort_keys=True, indent=2).encode("utf-8")

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(self.serialize())
        temporary.replace(target)
        return target


def load_tokenizer(source: str | Path | dict[str, Any]) -> BPETokenizer:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ValueError(f"Tokenizer file not found: {path}")
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise ValueError("Tokenizer file is not valid JSON.") from None
    else:
        artifact = source
    if not isinstance(artifact, dict) or artifact.get("schema_version") != SCHEMA or artifact.get("kind") != "bpe-v1":
        raise ValueError("Not a frontier BPE tokenizer artifact.")
    if artifact.get("digest") != tokenizer_digest(artifact):
        raise ValueError("Tokenizer digest mismatch; the file was changed or corrupted.")
    vocab = artifact.get("vocab_size")
    if type(vocab) is not int or not MIN_VOCAB <= vocab <= MAX_VOCAB:
        raise ValueError("Tokenizer vocab_size is out of range.")
    vocabulary = artifact.get("vocabulary_hex")
    merges = artifact.get("merges")
    if not isinstance(vocabulary, list) or len(vocabulary) != vocab or not isinstance(merges, list) or len(merges) != vocab - MIN_VOCAB:
        raise ValueError("Tokenizer vocabulary or merge table is inconsistent with vocab_size.")
    for index, value in enumerate(vocabulary):
        if not isinstance(value, str):
            raise ValueError("Tokenizer vocabulary entries must be hexadecimal strings.")
        try:
            raw = bytes.fromhex(value)
        except ValueError:
            raise ValueError("Tokenizer vocabulary has an invalid hexadecimal entry.") from None
        expected = b"" if index < 4 else bytes([index - 4]) if index < FIRST_MERGE_ID else None
        if expected is not None and raw != expected:
            raise ValueError("Tokenizer base vocabulary does not match byte-v1.")
    for rank, pair in enumerate(merges):
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(item) is not int for item in pair)):
            raise ValueError("Tokenizer merges must be pairs of token ids.")
        left, right = pair
        limit = FIRST_MERGE_ID + rank
        if not (0 <= left < limit and 0 <= right < limit) or left < 4 or right < 4:
            raise ValueError("Tokenizer merge refers to a token that does not exist yet.")
        if bytes.fromhex(vocabulary[left]) + bytes.fromhex(vocabulary[right]) != bytes.fromhex(vocabulary[limit]):
            raise ValueError("Tokenizer merge bytes do not match the vocabulary.")
    return BPETokenizer(artifact)


def train_bpe(text: str, *, vocab_size: int = 512, min_frequency: int = 2) -> BPETokenizer:
    """Train deterministic byte-level BPE merges on plain text and return a versioned tokenizer."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Training text must be a non-empty string.")
    raw = text.encode("utf-8")
    if len(raw) > MAX_TEXT_BYTES:
        raise ValueError(f"Training text is {len(raw)} bytes; the bounded BPE trainer accepts at most {MAX_TEXT_BYTES} bytes.")
    if type(vocab_size) is not int or not MIN_VOCAB <= vocab_size <= MAX_VOCAB:
        raise ValueError(f"vocab_size must be an integer from {MIN_VOCAB} to {MAX_VOCAB}.")
    if type(min_frequency) is not int or not 2 <= min_frequency <= 1_000_000:
        raise ValueError("min_frequency must be an integer from 2 to 1,000,000.")
    counts = Counter(_pretokenize(text))
    sequences = [[4 + byte for byte in piece.encode("utf-8")] for piece in counts]
    frequencies = [counts[piece] for piece in counts]
    vocabulary = [b""] * 4 + [bytes([byte]) for byte in range(BASE_BYTES)]
    merges: list[list[int]] = []
    for _ in range(FIRST_MERGE_ID, vocab_size):
        pairs: Counter[tuple[int, int]] = Counter()
        for tokens, frequency in zip(sequences, frequencies, strict=True):
            for left, right in zip(tokens, tokens[1:], strict=False):
                pairs[(left, right)] += frequency
        if not pairs:
            break
        best_pair, best_count = min(pairs.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
        if best_count < min_frequency:
            break
        merged_id = FIRST_MERGE_ID + len(merges)
        merges.append([best_pair[0], best_pair[1]])
        vocabulary.append(vocabulary[best_pair[0]] + vocabulary[best_pair[1]])
        for index, tokens in enumerate(sequences):
            if len(tokens) < 2:
                continue
            output: list[int] = []
            position = 0
            while position < len(tokens):
                if position + 1 < len(tokens) and tokens[position] == best_pair[0] and tokens[position + 1] == best_pair[1]:
                    output.append(merged_id)
                    position += 2
                else:
                    output.append(tokens[position])
                    position += 1
            sequences[index] = output
    artifact: dict[str, Any] = {
        "schema_version": SCHEMA, "kind": "bpe-v1", "vocab_size": len(vocabulary),
        "special_tokens": dict(SPECIALS), "base_byte_tokens": BASE_BYTES,
        "vocabulary_hex": [value.hex() for value in vocabulary], "merges": merges,
        "trained_on_bytes": len(raw), "trained_on_sha256": hashlib.sha256(raw).hexdigest(),
        "min_frequency": min_frequency, "max_vocab_size_requested": vocab_size,
    }
    artifact["digest"] = tokenizer_digest(artifact)
    return BPETokenizer(artifact)


def tokenizer_summary(tokenizer: BPETokenizer) -> dict[str, Any]:
    return {"kind": "bpe-v1", "vocab_size": tokenizer.vocab_size, "merges": len(tokenizer.merges),
            "digest": tokenizer.digest, "trained_on_bytes": tokenizer.artifact["trained_on_bytes"],
            "trained_on_sha256": tokenizer.artifact["trained_on_sha256"]}


__all__ = [
    "BPETokenizer", "FIRST_MERGE_ID", "MAX_TEXT_BYTES", "MAX_VOCAB", "MIN_VOCAB", "SCHEMA", "SPECIALS",
    "load_tokenizer", "tokenizer_digest", "tokenizer_summary", "train_bpe",
]
