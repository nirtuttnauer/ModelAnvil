"""Tokenized sharded corpus: manifests, checksums, memory-mapped windows and rank-safe sampling."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.corpus_shards import (
    BYTE_TOKENIZER,
    SCHEMA,
    ShardedCorpus,
    byte_token_ids,
    load_manifest,
    manifest_digest,
    write_corpus_shards,
)

ROOT = Path(__file__).resolve().parents[4]


def small_tokens(count=1000, vocab=260):
    return [(index * 7 + 3) % vocab for index in range(count)]


class CorpusShardTests(SimpleTestCase):
    def test_byte_tokenizer_matches_the_pilot_compatibility(self):
        self.assertEqual(byte_token_ids("ab"), [101, 102])
        self.assertEqual(BYTE_TOKENIZER["vocab_size"], 260)
        self.assertTrue(all(4 <= token < 260 for token in byte_token_ids("hello\n")))

    def test_writes_deterministic_checksummed_train_and_validation_shards(self):
        with TemporaryDirectory() as folder:
            first = write_corpus_shards(small_tokens(1000), folder, name="demo", vocab_size=260, shard_tokens=128,
                                        validation_fraction=0.15)
            second = write_corpus_shards(small_tokens(1000), folder, name="demo", vocab_size=260, shard_tokens=128,
                                         validation_fraction=0.15)
            self.assertEqual(first, second)
            self.assertEqual(first["schema_version"], SCHEMA)
            self.assertEqual(first["dtype"], "uint16")
            self.assertEqual(first["total_tokens"], 1000)
            self.assertEqual(first["validation_tokens"], 150)
            self.assertEqual(first["train_tokens"], 850)
            self.assertEqual(first["train_shards"], -(-850 // 128))
            self.assertEqual(first["validation_shards"], -(-150 // 128))
            self.assertEqual(first["manifest_digest"], manifest_digest(first))
            on_disk = json.loads((Path(folder) / "manifest.json").read_text())
            self.assertEqual(on_disk, first)
            self.assertEqual(load_manifest(Path(folder) / "manifest.json"), first)
            for shard in first["shards"]:
                raw = (Path(folder) / shard["path"]).read_bytes()
                self.assertEqual(len(raw), shard["tokens"] * 2)
                self.assertEqual((Path(folder) / shard["path"]).stat().st_size, shard["bytes"])

    def test_uint32_shards_for_large_vocabularies(self):
        with TemporaryDirectory() as folder:
            manifest = write_corpus_shards([0, 70000, 100000, 3] * 10, folder, vocab_size=131072, shard_tokens=16)
            self.assertEqual((manifest["dtype"], manifest["token_bytes"]), ("uint32", 4))
            corpus = ShardedCorpus(Path(folder) / "manifest.json")
            window = corpus.window("train", 0, 6)
            self.assertEqual(window.tolist(), [0, 70000, 100000, 3, 0, 70000])

    def test_memory_mapped_windows_cross_shard_boundaries_and_sample_deterministically(self):
        tokens = small_tokens(1000)
        with TemporaryDirectory() as folder:
            write_corpus_shards(tokens, folder, shard_tokens=64, validation_fraction=0.1)
            corpus = ShardedCorpus(Path(folder) / "manifest.json")
            self.assertEqual(corpus.train_tokens, 900)
            self.assertEqual(corpus.validation_tokens, 100)
            boundary = corpus.window("train", 60, 10)
            self.assertEqual(boundary.tolist(), tokens[60:70])
            longest = corpus.window("train", 0, 900)
            self.assertEqual(longest.tolist(), tokens[:900])
            self.assertEqual(corpus.window("validation", 0, 100).tolist(), tokens[900:])
            first = corpus.sample_window("train", 123, 33, seed=7)
            second = corpus.sample_window("train", 123, 33, seed=7)
            other = corpus.sample_window("train", 124, 33, seed=7)
            self.assertTrue(np.array_equal(first, second))
            self.assertFalse(np.array_equal(first, other))
            self.assertNotEqual(corpus.sample_window("train", 123, 33, seed=8).tolist(), first.tolist())
            self.assertTrue(set(first.tolist()) <= set(tokens))
            starts = corpus.validation_starts(4, 10)
            self.assertEqual(len(starts), 4)
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1], 90)
            self.assertEqual(starts, sorted(starts))
            self.assertEqual(corpus.validation_starts(4, 10), starts)
            with self.assertRaises(ValueError):
                corpus.window("train", 895, 10)
            with self.assertRaises(ValueError):
                corpus.sample_window("validation", 0, 101)
            with self.assertRaises(ValueError):
                corpus.window("test", 0, 2)
            with self.assertRaises(ValueError):
                corpus.sample_window("train", -1, 4)

    def test_tampering_with_manifest_or_shards_is_refused(self):
        with TemporaryDirectory() as folder:
            write_corpus_shards(small_tokens(500), folder, shard_tokens=64)
            path = Path(folder) / "manifest.json"
            manifest = path.read_text()
            path.write_text(manifest.replace('"name": "corpus"', '"name": "other"'))
            with self.assertRaisesRegex(ValueError, "digest"):
                load_manifest(path)
            path.write_text(manifest)
            shard = Path(folder) / "train-00000.bin"
            data = bytearray(shard.read_bytes())
            data[0] ^= 0xFF
            shard.write_bytes(bytes(data))
            with self.assertRaisesRegex(ValueError, "checksum"):
                ShardedCorpus(path, verify_shards=True)
            # Format/size checks still catch structural changes even without checksum verification.
            shard.write_bytes(bytes(data[:-2]))
            with self.assertRaisesRegex(ValueError, "size"):
                ShardedCorpus(path, verify_shards=False)

    def test_builders_refuse_bad_tokens_vocab_and_sizes(self):
        with TemporaryDirectory() as folder:
            for tokens, options in (
                ([0, 1, 2], {}),
                (list(range(50)), {"vocab_size": 10}),
                ([True] * 50, {}),
                (list(range(50)), {"shard_tokens": 4}),
                (list(range(50)), {"validation_fraction": 0.9}),
                (list(range(50)), {"name": "../escape"}),
            ):
                with self.subTest(options=options, tokens=tokens[:3]):
                    with self.assertRaises(ValueError):
                        write_corpus_shards(tokens, folder, **{"validation_fraction": 0.1, **options})

    def test_build_cli_writes_byte_tokenized_shards(self):
        with TemporaryDirectory() as folder:
            text_file = Path(folder) / "corpus.txt"
            text_file.write_text("the quick brown fox jumps over the lazy dog.\n" * 20, encoding="utf-8")
            out = Path(folder) / "shards"
            completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_frontier_corpus.py"),
                                        "--text-file", str(text_file), "--output-dir", str(out), "--shard-tokens", "128",
                                        "--validation-fraction", "0.2", "--name", "cli-demo"],
                                       capture_output=True, text=True, timeout=60)
            self.assertEqual(completed.returncode, 0, completed.stderr[-1000:])
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["name"], "cli-demo")
            self.assertEqual(summary["vocab_size"], 260)
            self.assertGreater(summary["validation_tokens"], 0)
            corpus = ShardedCorpus(out / "manifest.json")
            self.assertEqual(corpus.summary()["name"], "cli-demo")
