"""Tokenized, content-checked corpus shards for distributed pretraining.

A corpus is plain little-endian ``uint16``/``uint32`` token files split into train
and held-out validation shards, plus a ``manifest.json`` with token counts, SHA-256
checksums and a manifest digest. The reader memory-maps shards and serves
deterministic training windows by global sample index, so every data-parallel rank
and every resumed run reads the same tokens for the same step.

Pure Python + NumPy; no Django and no torch.
"""
from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA = "modelanvil.frontier-corpus.v1"
BYTE_TOKENIZER = {"kind": "byte-v1", "vocab_size": 260, "pad_id": 0, "bos_id": 1, "eos_id": 2, "unk_id": 3}
SPLITS = ("train", "validation")


def byte_token_ids(text: str) -> list[int]:
    """Byte-level ids 4..259, matching the platform's byte-v1 tokenizer without special tokens."""
    if not isinstance(text, str):
        raise ValueError("text must be a string.")
    return [4 + byte for byte in text.encode("utf-8")]


def manifest_digest(manifest: dict[str, Any]) -> str:
    body = {key: value for key, value in manifest.items() if key != "manifest_digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _dtype_for(vocab_size: int) -> tuple[str, str, int]:
    if type(vocab_size) is not int or not 2 <= vocab_size <= 2_000_000:
        raise ValueError("vocab_size must be an integer from 2 to 2,000,000.")
    if vocab_size <= 65_536:
        return "uint16", "<u2", 2
    return "uint32", "<u4", 4


def write_corpus_shards(token_ids: Iterable[int], output_dir: str | Path, *, name: str = "corpus",
                        vocab_size: int = 260, shard_tokens: int = 65_536,
                        validation_fraction: float = 0.1, tokenizer: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write token shards and a manifest. Returns the saved manifest."""
    output = Path(output_dir)
    if not isinstance(name, str) or not 1 <= len(name) <= 120 or any(c in name for c in "/\\") or name.startswith("."):
        raise ValueError("name must be a safe 1-120 character file stem.")
    if type(shard_tokens) is not int or not 16 <= shard_tokens <= 1_000_000_000:
        raise ValueError("shard_tokens must be an integer from 16 to 1,000,000,000.")
    if isinstance(validation_fraction, bool) or not isinstance(validation_fraction, (int, float)) or not 0.01 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be a number from 0.01 to 0.5.")
    dtype, numpy_dtype, token_bytes = _dtype_for(vocab_size)
    try:
        raw_tokens = list(token_ids)
    except TypeError:
        raise ValueError("token_ids must be an iterable of integers.") from None
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in raw_tokens):
        raise ValueError("token_ids must contain only integers (booleans are not tokens).")
    ids = np.asarray(raw_tokens, dtype=np.int64)
    if ids.ndim != 1 or ids.size < 16:
        raise ValueError("The corpus needs at least 16 tokens.")
    if ids.min() < 0 or ids.max() >= vocab_size:
        raise ValueError(f"Token ids must be in [0, {vocab_size}).")
    validation_count = max(1, int(round(ids.size * validation_fraction)))
    validation_count = min(validation_count, ids.size - 4)
    train, validation = ids[:-validation_count], ids[-validation_count:]
    output.mkdir(parents=True, exist_ok=True)
    shards = []
    for split, values in (("train", train), ("validation", validation)):
        for index, start in enumerate(range(0, values.size, shard_tokens)):
            chunk = values[start:start + shard_tokens].astype(numpy_dtype)
            filename = f"{split}-{index:05d}.bin"
            path = output / filename
            raw = chunk.tobytes()
            path.write_bytes(raw)
            shards.append({"split": split, "path": filename, "tokens": int(chunk.size),
                           "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA, "name": name, "vocab_size": vocab_size, "dtype": dtype,
        "token_bytes": token_bytes, "total_tokens": int(ids.size), "train_tokens": int(train.size),
        "validation_tokens": int(validation.size), "train_shards": sum(1 for s in shards if s["split"] == "train"),
        "validation_shards": sum(1 for s in shards if s["split"] == "validation"),
        "shards": shards, "validation_fraction": float(validation_fraction), "shard_tokens": shard_tokens,
        "tokenizer": dict(tokenizer or BYTE_TOKENIZER),
    }
    manifest["manifest_digest"] = manifest_digest(manifest)
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    temporary.replace(output / "manifest.json")
    return manifest


def load_manifest(manifest_path: str | Path, *, verify_shards: bool = True,
                  rank: int = 0, world: int = 1) -> dict[str, Any]:
    """Check the manifest everywhere and divide file verification across a shared filesystem."""
    if not 0 <= rank < world:
        raise ValueError("Invalid shard verification rank.")
    path = Path(manifest_path)
    if not path.is_file():
        raise ValueError(f"Corpus manifest not found: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise ValueError("Corpus manifest is not valid JSON.") from None
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA:
        raise ValueError("Not a frontier corpus manifest.")
    if manifest.get("manifest_digest") != manifest_digest(manifest):
        raise ValueError("Corpus manifest digest mismatch; the manifest was changed or corrupted.")
    dtype, _, token_bytes = _dtype_for(manifest.get("vocab_size"))
    if manifest.get("dtype") != dtype or manifest.get("token_bytes") != token_bytes:
        raise ValueError("Corpus manifest token dtype does not match its vocabulary size.")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("Corpus manifest has no shards.")
    totals = {split: 0 for split in SPLITS}
    root = path.parent
    for index, entry in enumerate(shards):
        if (not isinstance(entry, dict) or entry.get("split") not in SPLITS or not isinstance(entry.get("path"), str)
                or "/" in entry["path"] or "\\" in entry["path"] or entry["path"].startswith(".")
                or type(entry.get("tokens")) is not int or entry["tokens"] <= 0):
            raise ValueError("Corpus manifest has an invalid shard entry.")
        target = root / entry["path"]
        expected_bytes = entry["tokens"] * token_bytes
        if entry.get("bytes") != expected_bytes:
            raise ValueError(f"Corpus shard size mismatch: {entry['path']}")
        if index % world == rank:
            if not target.is_file():
                raise ValueError(f"Corpus shard is missing: {entry['path']}")
            if target.stat().st_size != expected_bytes:
                raise ValueError(f"Corpus shard size mismatch: {entry['path']}")
            if verify_shards:
                with target.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != entry.get("sha256"):
                    raise ValueError(f"Corpus shard checksum mismatch: {entry['path']}")
        totals[entry["split"]] += entry["tokens"]
    if totals["train"] != manifest.get("train_tokens") or totals["validation"] != manifest.get("validation_tokens"):
        raise ValueError("Corpus manifest token counts do not match its shards.")
    if totals["train"] <= 0 or totals["validation"] <= 0:
        raise ValueError("Corpus needs both train and validation tokens.")
    return manifest


def _mix(seed: int, index: int) -> int:
    with np.errstate(over="ignore"):
        value = (np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(index + 1) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        value ^= value >> np.uint64(30)
        value = (value * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        value ^= value >> np.uint64(27)
    return int(value)


class ShardedCorpus:
    """Memory-mapped, checksummed token shards with deterministic windows per sample index."""

    def __init__(self, manifest_path: str | Path, *, verify_shards: bool = True,
                 rank: int = 0, world: int = 1) -> None:
        self.manifest_path = Path(manifest_path)
        self.manifest = load_manifest(self.manifest_path, verify_shards=verify_shards, rank=rank, world=world)
        self.vocab_size = self.manifest["vocab_size"]
        self.dtype = np.dtype("<u2" if self.manifest["token_bytes"] == 2 else "<u4")
        self._mapped: OrderedDict[str, np.memmap] = OrderedDict()
        self._shards = {split: [] for split in SPLITS}
        self._offsets = {split: [0] for split in SPLITS}
        for entry in self.manifest["shards"]:
            self._shards[entry["split"]].append(entry)
            offsets = self._offsets[entry["split"]]
            offsets.append(offsets[-1] + entry["tokens"])
        self.train_tokens = self.manifest["train_tokens"]
        self.validation_tokens = self.manifest["validation_tokens"]

    def _map(self, entry: dict) -> np.memmap:
        # A large dataset can exceed the process file descriptor limit.
        name = entry["path"]
        array = self._mapped.pop(name, None)
        if array is None:
            array = np.memmap(self.manifest_path.parent / name, dtype=self.dtype, mode="r")
        if array.size != entry["tokens"]:
            raise ValueError(f"Corpus shard token count changed: {name}")
        self._mapped[name] = array
        if len(self._mapped) > 8:
            self._mapped.popitem(last=False)
        return array

    def _count(self, split: str) -> int:
        if split not in SPLITS:
            raise ValueError("split must be 'train' or 'validation'.")
        return self.train_tokens if split == "train" else self.validation_tokens

    def window(self, split: str, start: int, length: int) -> np.ndarray:
        """Read ``length`` tokens starting at ``start`` in the concatenated split shards."""
        if type(length) is not int or length < 2:
            raise ValueError("length must be an integer of at least 2.")
        if type(start) is not int or start < 0 or start + length > self._count(split):
            raise ValueError("Window is outside the split's token range.")
        chunks: list[np.ndarray] = []
        remaining, position = length, start
        shards, offsets = self._shards[split], self._offsets[split]
        index = bisect_right(offsets, position) - 1
        while remaining > 0:
            array = self._map(shards[index])
            local = position - offsets[index]
            take = min(remaining, int(array.size) - local)
            chunks.append(np.asarray(array[local:local + take], dtype=np.int64))
            position += take
            remaining -= take
            index += 1
        result = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        return result

    def training_window(self, sample_index: int, sequence: int, seed: int) -> np.ndarray:
        """Permute packed sequences without a corpus-sized table or a per-rank cursor.

        A stride coprime to the count visits every complete window exactly once
        per epoch. Neighbouring windows share one boundary token, never a target.
        Shift the packing origin within the short remainder on subsequent passes.
        """
        if type(sequence) is not int or not 1 <= sequence < self.train_tokens:
            raise ValueError("Sequence length exceeds the training split.")
        if type(sample_index) is not int or sample_index < 0:
            raise ValueError("sample_index must be a non-negative integer.")
        count, remainder = divmod(self.train_tokens - 1, sequence)
        epoch, position = divmod(sample_index, count)
        stride = _mix(seed, 3 * epoch) % count
        while math.gcd(stride, count) != 1:
            stride += 1
        index = (_mix(seed, 3 * epoch + 1) + position * stride) % count
        origin = _mix(seed, 3 * epoch + 2) % (remainder + 1) if epoch else 0
        return self.window("train", origin + index * sequence, sequence + 1)

    def sample_window(self, split: str, sample_index: int, length: int, seed: int = 0) -> np.ndarray:
        """Deterministic window for a global sample index; the same (split, index, length, seed) always gives the same tokens."""
        if type(sample_index) is not int or sample_index < 0:
            raise ValueError("sample_index must be a non-negative integer.")
        total = self._count(split)
        if length > total:
            raise ValueError("Window length exceeds the split's token count.")
        start = _mix(seed, sample_index) % (total - length + 1)
        return self.window(split, start, length)

    def validation_starts(self, count: int, length: int) -> list[int]:
        """Evenly spaced deterministic validation window starts across the validation shards."""
        if type(count) is not int or not 1 <= count <= 10_000:
            raise ValueError("count must be an integer from 1 to 10,000.")
        total = self.validation_tokens
        if length > total:
            raise ValueError("Validation window length exceeds the validation token count.")
        span = total - length
        if count == 1:
            return [0]
        return [round(i * span / (count - 1)) for i in range(count)]

    def summary(self) -> dict[str, Any]:
        return {key: self.manifest[key] for key in ("schema_version", "name", "vocab_size", "dtype", "total_tokens",
                                                    "train_tokens", "validation_tokens", "manifest_digest")}


__all__ = [
    "BYTE_TOKENIZER", "SCHEMA", "SPLITS", "ShardedCorpus", "byte_token_ids", "load_manifest",
    "manifest_digest", "write_corpus_shards",
]
