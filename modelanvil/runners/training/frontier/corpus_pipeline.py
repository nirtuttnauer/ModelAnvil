"""Streaming bounded corpus mixture pipeline: quality filters, dedup, weighted sources and shards.

Reads JSONL document records (one object per line with a string ``text`` field) from
weighted sources, applies deterministic quality filters and duplicate removal, encodes
kept documents with the byte or BPE tokenizer plus a document separator, assigns
documents deterministically to train or validation, and streams the token ids directly
into checksummed ``uint16``/``uint32`` shards and a digest-protected manifest compatible
with :mod:`corpus_shards`.

Exact hashes and MinHash-LSH signatures are kept in a temporary SQLite index,
so the process does not retain a Python object per document. The index requires
scratch disk proportional to the number of unique documents. This is a single
writer and the manifest still has one entry per shard.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from modelanvil.runners.training.frontier.corpus_shards import (
    BYTE_TOKENIZER,
    SCHEMA,
    SPLITS,
    _dtype_for,
    byte_token_ids,
    manifest_digest,
)

PIPELINE_KIND = "streamed-mixture-v1"
MAX_SOURCES = 32
MAX_RECORD_BYTES = 2 * 1024 * 1024
DEFAULT_QUALITY = {
    "min_chars": 20,
    "max_chars": 100_000,
    "min_words": 3,
    "max_control_ratio": 0.01,
    "max_duplicate_line_ratio": 0.5,
    "max_word_repetition_ratio": 0.5,
}
DEFAULT_SHINGLE_SIZE = 3
DEFAULT_PERMUTATIONS = 32
DEFAULT_BAND_SIZE = 4
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def _finite_number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}.")
    return float(value)


def _whole(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


def validate_quality(quality: dict[str, Any] | None) -> dict[str, Any]:
    """Merge and validate quality-filter thresholds."""
    if quality is None:
        return dict(DEFAULT_QUALITY)
    if not isinstance(quality, dict):
        raise ValueError("quality must be an object.")
    unknown = set(quality) - set(DEFAULT_QUALITY)
    if unknown:
        raise ValueError(f"Unknown quality fields: {', '.join(sorted(unknown))}.")
    merged = {**DEFAULT_QUALITY, **quality}
    min_chars = _whole(merged["min_chars"], "quality.min_chars", 1, 1_000_000)
    max_chars = _whole(merged["max_chars"], "quality.max_chars", 1, 1_000_000)
    if min_chars > max_chars:
        raise ValueError("quality.min_chars must not exceed quality.max_chars.")
    return {
        "min_chars": min_chars,
        "max_chars": max_chars,
        "min_words": _whole(merged["min_words"], "quality.min_words", 0, 1_000_000),
        "max_control_ratio": _finite_number(merged["max_control_ratio"], "quality.max_control_ratio", 0.0, 1.0),
        "max_duplicate_line_ratio": _finite_number(merged["max_duplicate_line_ratio"], "quality.max_duplicate_line_ratio", 0.0, 1.0),
        "max_word_repetition_ratio": _finite_number(merged["max_word_repetition_ratio"], "quality.max_word_repetition_ratio", 0.0, 1.0),
    }


def normalize_document(text: str) -> str:
    """Collapse all whitespace so exact-duplicate detection ignores formatting differences."""
    return " ".join(text.split())


def quality_rejection(text: str, normalized: str, quality: dict[str, Any]) -> str | None:
    """Return the first failed quality rule name, or None when the document passes."""
    if not normalized:
        return "empty"
    if len(normalized) < quality["min_chars"]:
        return "too_short"
    if len(normalized) > quality["max_chars"]:
        return "too_long"
    words = normalized.split()
    if len(words) < quality["min_words"]:
        return "too_few_words"
    control = sum(1 for char in text if (unicodedata.category(char) == "Cc" and char not in "\t\n\r") or char == "\ufffd")
    if control / max(1, len(text)) > quality["max_control_ratio"]:
        return "control_characters"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 4:
        duplicate_ratio = 1.0 - len(set(lines)) / len(lines)
        if duplicate_ratio > quality["max_duplicate_line_ratio"]:
            return "duplicate_lines"
    if len(words) >= 8:
        counts: dict[str, int] = {}
        for word in words:
            lowered = word.lower()
            counts[lowered] = counts.get(lowered, 0) + 1
        if max(counts.values()) / len(words) > quality["max_word_repetition_ratio"]:
            return "repeated_word"
    return None


class MinHashDeduplicator:
    """Deterministic near-duplicate detector: word-shingle MinHash signatures with banded LSH."""

    def __init__(self, threshold: float = 0.8, *, shingle_size: int = DEFAULT_SHINGLE_SIZE,
                 permutations: int = DEFAULT_PERMUTATIONS, band_size: int = DEFAULT_BAND_SIZE,
                 seed: int = 0) -> None:
        self.threshold = _finite_number(threshold, "near_dup_threshold", 0.5, 1.0)
        if permutations % band_size:
            raise ValueError("permutations must be divisible by band_size.")
        self.shingle_size, self.permutations, self.band_size = shingle_size, permutations, band_size
        rng = np.random.default_rng([seed, 0xD00D])
        self._a = (rng.integers(1, 2 ** 62, size=permutations, dtype=np.uint64) * np.uint64(2) + np.uint64(1)).astype(np.uint64)
        self._b = rng.integers(0, 2 ** 62, size=permutations, dtype=np.uint64)
        # An empty database name creates a private, automatically removed
        # file. The page cache may spill to disk even inside a transaction.
        self.index = sqlite3.connect("")
        self.index.executescript("""
            PRAGMA cache_size = -32768;
            CREATE TABLE exact (digest BLOB PRIMARY KEY) WITHOUT ROWID;
            CREATE TABLE signatures (id INTEGER PRIMARY KEY, words INTEGER, signature BLOB);
            CREATE TABLE bands (key BLOB, id INTEGER, PRIMARY KEY (key, id)) WITHOUT ROWID;
        """)

    def close(self) -> None:
        self.index.close()

    def keep(self, normalized: str, *, near: bool) -> str | None:
        digest = hashlib.sha256(normalized.encode("utf-8")).digest()
        if self.index.execute("SELECT 1 FROM exact WHERE digest = ?", (digest,)).fetchone():
            return "exact_duplicates"
        if near and self.duplicate_of(normalized):
            return "near_duplicates"
        self.index.execute("INSERT INTO exact VALUES (?)", (digest,))
        return None

    def _shingles(self, normalized: str) -> list[str]:
        words = normalized.lower().split()
        if len(words) < self.shingle_size:
            return list({word for word in words})
        return list({" ".join(words[index:index + self.shingle_size])
                     for index in range(len(words) - self.shingle_size + 1)})

    def signature(self, normalized: str) -> tuple[np.ndarray, int]:
        shingles = self._shingles(normalized)
        if not shingles:
            return np.zeros(self.permutations, dtype=np.uint64), 0
        bases = np.fromiter(
            (int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big") for shingle in shingles),
            dtype=np.uint64, count=len(shingles))
        with np.errstate(over="ignore"):
            values = bases[:, None] * self._a[None, :] + self._b[None, :]
        return values.min(axis=0).astype(np.uint64), len(normalized.split())

    def duplicate_of(self, normalized: str) -> bool:
        """Return True when a kept document is estimated at or above the Jaccard threshold."""
        signature, words = self.signature(normalized)
        keys = [offset.to_bytes(4, "big") + signature[offset:offset + self.band_size].tobytes()
                for offset in range(0, self.permutations, self.band_size)]
        # Stream matches from the covering index. A common shingle band
        # must not turn into an unbounded in-memory candidate set.
        for key in keys:
            candidates = self.index.execute(
                "SELECT words, signature FROM bands JOIN signatures USING(id) WHERE key = ?", (key,))
            for other_words, other in candidates:
                if other_words and min(words, other_words) / max(words, other_words) < self.threshold:
                    continue
                similarity = np.count_nonzero(np.frombuffer(other, dtype=np.uint64) == signature) / self.permutations
                if similarity >= self.threshold:
                    return True
        identity = self.index.execute("INSERT INTO signatures(words, signature) VALUES (?, ?)",
                                      (words, signature.tobytes())).lastrowid
        self.index.executemany("INSERT INTO bands VALUES (?, ?)", ((key, identity) for key in keys))
        return False


def _iter_documents(path: Path, name: str) -> Iterator[tuple[int, str]]:
    try:
        stream = path.open("r", encoding="utf-8")
    except OSError:
        raise ValueError(f"Source file could not be opened: {name}") from None
    with stream:
        line_number = 0
        while True:
            raw_line = stream.readline(MAX_RECORD_BYTES + 1)
            if not raw_line:
                break
            line_number += 1
            if len(raw_line) > MAX_RECORD_BYTES or len(raw_line.encode("utf-8", errors="replace")) > MAX_RECORD_BYTES:
                raise ValueError(f"{name} line {line_number}: record exceeds the {MAX_RECORD_BYTES}-byte line limit.")
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except ValueError:
                raise ValueError(f"{name} line {line_number}: invalid JSON record.") from None
            if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                raise ValueError(f"{name} line {line_number}: each record must be an object with a string 'text' field.")
            yield line_number, record["text"]


class _StreamingShards:
    """Incrementally write token ids into little-endian shard files split by train/validation."""

    def __init__(self, output: Path, vocab_size: int, shard_tokens: int) -> None:
        self.output = output
        self.dtype, self.numpy_dtype, self.token_bytes = _dtype_for(vocab_size)
        self.shard_tokens = shard_tokens
        self.output.mkdir(parents=True, exist_ok=True)
        # Only replace a shard we generate. An output directory can also
        # contain unrelated binary data, including the source corpus.
        self.shards: list[dict[str, Any]] = []
        self.pending: dict[str, bytearray] = {split: bytearray() for split in SPLITS}
        self.tokens: dict[str, int] = {split: 0 for split in SPLITS}
        self.shard_count: dict[str, int] = {split: 0 for split in SPLITS}
        self.limit = shard_tokens * self.token_bytes

    def _flush_file(self, split: str, raw: bytes) -> None:
        filename = f"{split}-{self.shard_count[split]:05d}.bin"
        path = self.output / filename
        path.write_bytes(raw)
        self.shards.append({"split": split, "path": filename, "tokens": len(raw) // self.token_bytes,
                            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        self.shard_count[split] += 1

    def append(self, split: str, token_ids: list[int]) -> None:
        raw = np.asarray(token_ids, dtype=self.numpy_dtype).tobytes()
        pending = self.pending[split]
        pending.extend(raw)
        while len(pending) >= self.limit:
            chunk = bytes(pending[:self.limit])
            del pending[:self.limit]
            self._flush_file(split, chunk)
        self.tokens[split] += len(token_ids)

    def finish(self) -> None:
        for split in SPLITS:
            if self.pending[split]:
                self._flush_file(split, bytes(self.pending[split]))
                self.pending[split].clear()


def _resolve_tokenizer(tokenizer: Any, tokenizer_file: str | None) -> tuple[Any, dict[str, Any], int, int]:
    if tokenizer is None or tokenizer == "byte":
        summary = dict(BYTE_TOKENIZER)
        return None, summary, BYTE_TOKENIZER["vocab_size"], BYTE_TOKENIZER["eos_id"]
    from modelanvil.runners.training.frontier.tokenizer_bpe import BPETokenizer, tokenizer_summary
    from modelanvil.runners.training.frontier.tokenizer_fast import FastBPE
    if isinstance(tokenizer, FastBPE):
        summary = tokenizer.summary()
    elif isinstance(tokenizer, BPETokenizer):
        summary = tokenizer_summary(tokenizer)
    else:
        raise ValueError("tokenizer must be 'byte' or a trained BPE tokenizer.")
    if tokenizer_file is not None:
        if not isinstance(tokenizer_file, str) or "/" in tokenizer_file or "\\" in tokenizer_file or tokenizer_file.startswith("."):
            raise ValueError("tokenizer_file must be a plain filename.")
        summary["file"] = tokenizer_file
    return tokenizer, summary, tokenizer.vocab_size, BYTE_TOKENIZER["eos_id"]


def prepare_corpus_mixture(sources: list[dict[str, Any]], output_dir: str | Path, *, name: str = "corpus",
                           shard_tokens: int = 65_536, validation_fraction: float = 0.1, seed: int = 0,
                           quality: dict[str, Any] | None = None, near_dup_threshold: float = 0.8,
                           tokenizer: Any = None, tokenizer_file: str | None = None) -> dict[str, Any]:
    """Stream weighted JSONL sources through quality/dedup filters into token shards and a manifest."""
    if not isinstance(name, str) or not 1 <= len(name) <= 120 or any(char in name for char in "/\\") or name.startswith("."):
        raise ValueError("name must be a safe 1-120 character file stem.")
    shard_tokens = _whole(shard_tokens, "shard_tokens", 16, 1_000_000_000)
    validation_fraction = _finite_number(validation_fraction, "validation_fraction", 0.01, 0.5)
    seed = _whole(seed, "seed", 0, 2 ** 31 - 1)
    if isinstance(near_dup_threshold, bool) or not isinstance(near_dup_threshold, (int, float)) or not math.isfinite(near_dup_threshold):
        raise ValueError("near_dup_threshold must be a number from 0 or 0.5 to 1.0.")
    threshold = float(near_dup_threshold)
    if threshold != 0.0 and not 0.5 <= threshold <= 1.0:
        raise ValueError("near_dup_threshold must be 0 (disabled) or from 0.5 to 1.0.")
    quality_config = validate_quality(quality)
    if not isinstance(sources, list) or not 1 <= len(sources) <= MAX_SOURCES:
        raise ValueError(f"sources must be a list of 1-{MAX_SOURCES} weighted JSONL sources.")
    validated: list[dict[str, Any]] = []
    names: set[str] = set()
    for entry in sources:
        if not isinstance(entry, dict) or set(entry) - {"name", "weight", "path"} or not {"name", "weight", "path"} <= set(entry):
            raise ValueError("Each source must be an object with name, weight and path.")
        source_name = entry["name"]
        if not isinstance(source_name, str) or not _NAME.match(source_name) or source_name in names:
            raise ValueError("Source names must be unique safe 1-80 character identifiers.")
        weight = _finite_number(entry["weight"], "source weight", 1e-9, 1e9)
        path = Path(entry["path"])
        if not path.is_file():
            raise ValueError(f"Source file not found: {source_name}")
        names.add(source_name)
        validated.append({"name": source_name, "weight": weight, "path": path})
    tokenizer_object, tokenizer_info, vocab_size, separator_id = _resolve_tokenizer(tokenizer, tokenizer_file)
    validation_stride = max(2, int(round(1.0 / validation_fraction)))
    output = Path(output_dir)
    shards = _StreamingShards(output, vocab_size, shard_tokens)
    stream_iterators = [_iter_documents(source["path"], source["name"]) for source in validated]
    exhausted: set[int] = set()
    stats = [{"name": source["name"], "weight": source["weight"], "seen": 0, "kept": 0,
              "quality_rejected": 0, "exact_duplicates": 0, "near_duplicates": 0, "chars": 0, "tokens": 0}
             for source in validated]
    quality_rejections: dict[str, int] = {}
    total_seen = kept_documents = 0
    split_documents = {split: 0 for split in SPLITS}
    weights = [source["weight"] for source in validated]
    current = [0.0] * len(validated)

    def next_scheduled_index() -> int | None:
        active = [index for index in range(len(validated)) if index not in exhausted]
        if not active:
            return None
        for index in active:
            current[index] += weights[index]
        total = sum(weights[index] for index in active)
        chosen = max(active, key=lambda index: (current[index], -index))
        for index in active:
            current[index] -= total if index == chosen else 0.0
        return chosen

    deduplicator = MinHashDeduplicator(threshold or 1.0, seed=seed)
    try:
        while True:
            index = next_scheduled_index()
            if index is None:
                break
            iterator = stream_iterators[index]
            accepted: str | None = None
            while accepted is None:
                try:
                    _line_number, text = next(iterator)
                except StopIteration:
                    exhausted.add(index)
                    break
                stats[index]["seen"] += 1
                total_seen += 1
                normalized = normalize_document(text)
                reason = quality_rejection(text, normalized, quality_config)
                if reason is not None:
                    stats[index]["quality_rejected"] += 1
                    quality_rejections[reason] = quality_rejections.get(reason, 0) + 1
                    continue
                duplicate = deduplicator.keep(normalized, near=threshold > 0)
                if duplicate:
                    stats[index][duplicate] += 1
                    continue
                accepted = normalized
                token_ids = byte_token_ids(text) if tokenizer_object is None else tokenizer_object.encode(text)
                token_ids.append(separator_id)
                kept_documents += 1
                stats[index]["kept"] += 1
                stats[index]["chars"] += len(normalized)
                stats[index]["tokens"] += len(token_ids)
                split = "validation" if kept_documents % validation_stride == 0 else "train"
                split_documents[split] += 1
                shards.append(split, token_ids)
    finally:
        deduplicator.close()
        for iterator in stream_iterators:
            iterator.close()
    shards.finish()
    if shards.tokens["train"] < 16 or shards.tokens["validation"] < 16:
        raise ValueError("The mixture needs at least 16 train tokens and 16 validation tokens; add kept documents or lower validation_fraction.")
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA, "name": name, "vocab_size": vocab_size, "dtype": shards.dtype,
        "token_bytes": shards.token_bytes, "total_tokens": shards.tokens["train"] + shards.tokens["validation"],
        "train_tokens": shards.tokens["train"], "validation_tokens": shards.tokens["validation"],
        "train_shards": shards.shard_count["train"], "validation_shards": shards.shard_count["validation"],
        "shards": shards.shards, "validation_fraction": validation_fraction, "shard_tokens": shard_tokens,
        "tokenizer": tokenizer_info,
        "pipeline": {
            "kind": PIPELINE_KIND, "quality": quality_config, "seed": seed,
            "exact_dedup": True, "near_dup_threshold": threshold,
            "near_dup_permutations": DEFAULT_PERMUTATIONS, "near_dup_band_size": DEFAULT_BAND_SIZE,
            "shingle_size": DEFAULT_SHINGLE_SIZE, "separator_id": separator_id,
            "validation_stride": validation_stride, "total_documents_seen": total_seen,
            "kept_documents": kept_documents, "split_documents": split_documents,
            "quality_rejections": quality_rejections, "sources": stats,
            "weights": {source["name"]: source["weight"] for source in validated},
            "streaming": "single-process streamed shards with a temporary SQLite deduplication index",
        },
    }
    if tokenizer_object is not None and tokenizer_file:
        tokenizer_object.save(output / tokenizer_file)
    manifest["manifest_digest"] = manifest_digest(manifest)
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    temporary.replace(output / "manifest.json")
    return manifest


__all__ = [
    "DEFAULT_BAND_SIZE", "DEFAULT_PERMUTATIONS", "DEFAULT_QUALITY", "DEFAULT_SHINGLE_SIZE",
    "MAX_RECORD_BYTES", "MAX_SOURCES", "MinHashDeduplicator", "PIPELINE_KIND",
    "normalize_document", "prepare_corpus_mixture", "quality_rejection", "validate_quality",
]
