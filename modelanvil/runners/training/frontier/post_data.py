"""Chat formatting and an on-disk index for instruction and preference data.

Each role starts with BOS and a role label. EOS ends the content. Tokenize
segments separately so a BPE merge can never cross a supervision boundary.
Control IDs are emitted exclusively by the formatter.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path

from modelanvil.runners.alignment.preference_groups import source_group
from modelanvil.runners.training.frontier.corpus_shards import BYTE_TOKENIZER, byte_token_ids
from modelanvil.runners.training.frontier.tokenizer_fast import load_corpus_tokenizer

CHAT_TEMPLATE = "modelanvil.frontier-chat.v1"
BOS, EOS = BYTE_TOKENIZER["bos_id"], BYTE_TOKENIZER["eos_id"]
IGNORE = -100
MAX_LINE = 4 * 1024 * 1024
SPLITS = ("sft", "preferences", "evaluation")


def checkpoint_tokenizer(folder: Path, meta: dict):
    if meta["tokenizer"] == BYTE_TOKENIZER:
        if meta["model_config"]["vocab"] != BYTE_TOKENIZER["vocab_size"]:
            raise ValueError("Byte tokenizer vocabulary mismatch.")
        return None
    tokenizer = load_corpus_tokenizer(folder / meta["generation"] / "tokenizer.json", expected=meta["tokenizer"])
    if tokenizer.vocab_size != meta["model_config"]["vocab"]:
        raise ValueError("Checkpoint and tokenizer vocabulary mismatch.")
    return tokenizer


def _encode(tokenizer, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Each message needs nonempty text.")
    ids = tokenizer.encode(text) if tokenizer else byte_token_ids(text)
    if not ids or min(ids) < 4:
        raise ValueError("Message content cannot encode to a control token.")
    return ids


def _history(tokenizer, messages, *, answered):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty messages list.")
    ids, spans, prompts = [], [], []
    expected = "user"
    for i, turn in enumerate(messages):
        if not isinstance(turn, dict) or set(turn) != {"role", "content"}:
            raise ValueError("Each message needs role and content.")
        role, text = turn["role"], turn["content"]
        if i == 0 and role == "system":
            pass
        elif role == expected:
            expected = "assistant" if role == "user" else "user"
        else:
            raise ValueError("Use an optional system turn, then alternate user and assistant.")
        ids.extend([BOS, *_encode(tokenizer, role + "\n")])
        start = len(ids)
        ids.extend(_encode(tokenizer, text))
        ids.append(EOS)
        if role == "assistant":
            spans.append((start, len(ids)))
        if role == "user":
            prompts.append(text)
    last = "assistant" if answered else "user"
    if not prompts or messages[-1]["role"] != last:
        raise ValueError(f"Conversation must end with a {last} turn.")
    if not answered:
        ids.extend([BOS, *_encode(tokenizer, "assistant\n")])
    return ids, spans, prompts


def chat_prompt(tokenizer, messages):
    return _history(tokenizer, messages, answered=False)[0]


def _messages(row, *, answered):
    if "messages" in row:
        if any(k in row for k in ("prompt", "response", "instruction", "output", "system")):
            raise ValueError("Use messages or a prompt, not both.")
        return row["messages"]
    if "prompt" in row and "instruction" in row or "response" in row and "output" in row:
        raise ValueError("Duplicate prompt or response fields.")
    messages = []
    if "system" in row:
        messages.append({"role": "system", "content": row["system"]})
    messages.append({"role": "user", "content": row.get("prompt", row.get("instruction"))})
    if answered:
        messages.append({"role": "assistant", "content": row.get("response", row.get("output"))})
    return messages


def encode_example(row, tokenizer, *, split: str, max_length: int):
    """Return sequences, supervised spans and split-leakage keys. Spans include EOS."""
    if not isinstance(row, dict) or split not in SPLITS:
        raise ValueError("Expected an instruction or preference object.")
    sft = split == "sft"
    messages = _messages(row, answered=sft)
    ids, spans, prompts = _history(tokenizer, messages, answered=sft)
    if sft:
        sequences = [(ids, spans)]
    else:
        sequences = []
        for key in ("chosen", "rejected"):
            answer = _encode(tokenizer, row.get(key))
            sequence = [*ids, *answer, EOS]
            sequences.append((sequence, [(len(ids), len(sequence))]))
        if sequences[0][0] == sequences[1][0] or row["chosen"].strip() == row["rejected"].strip():
            raise ValueError("Chosen and rejected responses must be distinct.")
    if max(len(item[0]) - 1 for item in sequences) > max_length:
        raise ValueError(f"Sequence exceeds {max_length} model inputs. Split the conversation or increase max_length.")
    category = row.get("category", "general")
    if not isinstance(category, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", category):
        raise ValueError("category must be a short identifier.")
    # A held-out question must not have appeared in any training conversation.
    keys = {"p:" + " ".join(unicodedata.normalize("NFKC", prompt).casefold().split()) for prompt in prompts}
    group = source_group(row)
    if group is not None:
        keys.add("g:" + group)
    return {"sequences": sequences, "category": category}, keys


def _read_rows(path):
    if path.suffix == ".json":
        # ModelAnvil's reviewed preference export is a small JSON envelope.
        if path.stat().st_size > 16 * MAX_LINE:
            raise ValueError("Use JSONL for preference data larger than 64 MiB.")
        data = json.loads(path.read_bytes())
        if (not isinstance(data, dict) or data.get("schema_version") != "modelanvil.preference-pairs.v1"
                or not isinstance(data.get("pairs"), list)):
            raise ValueError("Expected a modelanvil.preference-pairs.v1 export.")
        yield from data["pairs"]
        return
    with path.open("rb") as stream:
        while line := stream.readline(MAX_LINE + 1):
            if len(line) > MAX_LINE:
                raise ValueError("JSONL rows must be at most 4 MiB.")
            if line.strip():
                yield json.loads(line)


def index_data(folder: Path, target: Path, tokenizer, max_length: int) -> dict:
    """Tokenize once on rank zero. No training or validation rows are stored in checkpoint metadata."""
    counts, categories, digest = {}, set(), hashlib.sha256()
    with closing(sqlite3.connect(target)) as db:
        db.executescript("""
            CREATE TABLE rows (split TEXT, id INTEGER, data BLOB, PRIMARY KEY(split, id)) WITHOUT ROWID;
            CREATE TABLE training (key BLOB PRIMARY KEY) WITHOUT ROWID;
        """)
        for split in SPLITS:
            paths = [folder / f"{split}.jsonl"]
            if split != "sft":
                paths.append(folder / f"{split}.json")
            matches = [p for p in paths if p.is_file()]
            if len(matches) != 1:
                raise ValueError(f"Provide exactly one {split} dataset ({' or '.join(p.name for p in paths)}).")
            path = matches[0]
            count = 0
            digest.update(split.encode())
            try:
                for raw in _read_rows(path):
                    data, keys = encode_example(raw, tokenizer, split=split, max_length=max_length)
                    for key in keys:
                        fingerprint = hashlib.sha256(key.encode()).digest()
                        if split == "evaluation":
                            if db.execute("SELECT 1 FROM training WHERE key=?", (fingerprint,)).fetchone():
                                raise ValueError("Held-out prompt or source group overlaps training data.")
                        else:
                            db.execute("INSERT OR IGNORE INTO training VALUES (?)", (fingerprint,))
                    if split == "evaluation":
                        categories.add(data["category"])
                    digest.update(json.dumps(raw, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())
                    digest.update(b"\n")
                    db.execute("INSERT INTO rows VALUES (?, ?, ?)", (split, count, json.dumps(data).encode()))
                    count += 1
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path.name} row {count + 1}: {exc}") from exc
            if not count:
                raise ValueError(f"{path.name} is empty.")
            counts[split] = count
        db.commit()
    return {"digest": digest.hexdigest(), "counts": counts, "categories": sorted(categories)}


def read_row(db, split: str, index: int):
    return json.loads(db.execute("SELECT data FROM rows WHERE split=? AND id=?", (split, index)).fetchone()[0])


def shifted(sequence):
    """A target at position j must be scored against the logit at j-1."""
    ids, spans = sequence
    labels = [IGNORE] * (len(ids) - 1)
    for start, end in spans:
        labels[start - 1:end - 1] = ids[start:end]
    return ids[:-1], labels
