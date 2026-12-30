"""Bounded byte-level BPE tokenizer training, artifact integrity and corpus integration."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.corpus_shards import ShardedCorpus, byte_token_ids, load_manifest
from modelanvil.runners.training.frontier.tokenizer_bpe import (
    FIRST_MERGE_ID,
    MAX_TEXT_BYTES,
    MAX_VOCAB,
    MIN_VOCAB,
    SCHEMA,
    load_tokenizer,
    tokenizer_digest,
    tokenizer_summary,
    train_bpe,
)

ROOT = Path(__file__).resolve().parents[4]
TEXT = ("the quick brown fox jumps over the lazy dog. " * 30 + "שלום עולם! café naïve 日本語テスト\n" * 10
        + "12345\tspaces   and\nnewlines\n") * 3


class BpeTrainingTests(SimpleTestCase):
    def test_training_is_deterministic_grows_the_vocabulary_and_compresses_text(self):
        first = train_bpe(TEXT, vocab_size=320, min_frequency=2)
        second = train_bpe(TEXT, vocab_size=320, min_frequency=2)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(tokenizer_digest(first.to_dict()), first.digest)
        self.assertEqual(first.vocab_size, 320)
        self.assertEqual(len(first.merges), 320 - FIRST_MERGE_ID)
        self.assertEqual(first.artifact["schema_version"], SCHEMA)
        self.assertEqual(first.artifact["trained_on_bytes"], len(TEXT.encode("utf-8")))
        tokens = first.encode(TEXT)
        self.assertTrue(all(0 <= token < 320 for token in tokens))
        self.assertGreaterEqual(first.vocab_size, len(set(tokens)))
        byte_count = len(byte_token_ids(TEXT))
        self.assertLess(len(tokens), byte_count * 0.75, (len(tokens), byte_count))
        summary = tokenizer_summary(first)
        self.assertEqual((summary["kind"], summary["vocab_size"], summary["merges"]), ("bpe-v1", 320, len(first.merges)))
        self.assertEqual(summary["digest"], first.digest)

    def test_round_trip_is_exact_for_unicode_whitespace_and_special_tokens(self):
        tokenizer = train_bpe(TEXT, vocab_size=330)
        for sample in ("hello world", "שלום עולם", "café naïve 日本語テスト", "  leading   spaces\n\ttab\n", "a", ""):
            with self.subTest(sample=sample):
                ids = tokenizer.encode(sample)
                self.assertEqual(tokenizer.decode(ids), sample)
                self.assertTrue(all(0 <= token < tokenizer.vocab_size for token in ids))
        with_specials = tokenizer.encode("hello", add_special_tokens=True)
        self.assertEqual(with_specials[0], 1)
        self.assertEqual(with_specials[-1], 2)
        self.assertEqual(tokenizer.decode(with_specials), "hello")
        self.assertEqual(tokenizer.decode([0, 1, 2, 3]), "")

    def test_training_stops_early_when_no_pair_meets_the_frequency_floor(self):
        tokenizer = train_bpe("ab cd ef gh ij kl mn op qr st", vocab_size=400, min_frequency=2)
        self.assertEqual(tokenizer.vocab_size, FIRST_MERGE_ID)
        self.assertEqual(tokenizer.merges, [])
        self.assertEqual(tokenizer.decode(tokenizer.encode("ab cd")), "ab cd")
        frequent = train_bpe("aaaa aaaa aaaa", vocab_size=300, min_frequency=3)
        self.assertGreater(len(frequent.merges), 0)
        self.assertEqual(frequent.decode(frequent.encode("aaaa aaaa aaaa")), "aaaa aaaa aaaa")

    def test_artifact_integrity_and_tampering_are_checked(self):
        tokenizer = train_bpe(TEXT, vocab_size=300)
        with TemporaryDirectory() as folder:
            path = tokenizer.save(Path(folder) / "tokenizer.json")
            loaded = load_tokenizer(path)
            self.assertEqual(loaded.digest, tokenizer.digest)
            self.assertEqual(loaded.encode(TEXT), tokenizer.encode(TEXT))
            artifact = json.loads(path.read_text())
            tampered = json.loads(json.dumps(artifact))
            tampered["vocabulary_hex"][FIRST_MERGE_ID] = "ff"
            with self.assertRaisesRegex(ValueError, "digest"):
                load_tokenizer(tampered)
            broken = json.loads(json.dumps(artifact))
            broken["digest"] = tokenizer_digest(broken)
            broken["merges"][0] = [4, 4] if broken["merges"][0] != [4, 4] else [5, 5]
            broken["digest"] = tokenizer_digest(broken)
            with self.assertRaisesRegex(ValueError, "merge bytes|vocabulary"):
                load_tokenizer(broken)
            with self.assertRaises(ValueError):
                load_tokenizer(Path(folder) / "missing.json")
            path.write_text("{broken")
            with self.assertRaises(ValueError):
                load_tokenizer(path)
        for bad in ({"schema_version": "other"}, {"schema_version": SCHEMA, "kind": "bpe-v1", "digest": "x"}):
            with self.assertRaises(ValueError):
                load_tokenizer(bad)

    def test_training_refuses_bad_inputs_and_limits(self):
        for args, kwargs in (
            ("", {}), ("   ", {}), ("hello world " * 10, {"vocab_size": MIN_VOCAB - 1}),
            ("hello world " * 10, {"vocab_size": MAX_VOCAB + 1}), ("hello world " * 10, {"vocab_size": True}),
            ("hello world " * 10, {"min_frequency": 1}), ("hello world " * 10, {"min_frequency": 1.5}),
            ("x" * (MAX_TEXT_BYTES + 1), {}),
        ):
            with self.subTest(args=args[:20], kwargs=kwargs):
                with self.assertRaises(ValueError):
                    train_bpe(args, **kwargs)

    def test_tokenizer_cli_builds_a_tokenizer_and_tokenized_bpe_corpus(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            text_file = work / "corpus.txt"
            text_file.write_text(TEXT, encoding="utf-8")
            output = work / "tokenizer.json"
            corpus_dir = work / "corpus"
            completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_frontier_tokenizer.py"),
                                        "--text-file", str(text_file), "--output", str(output), "--vocab-size", "300",
                                        "--corpus-output", str(corpus_dir), "--shard-tokens", "128",
                                        "--validation-fraction", "0.2"], capture_output=True, text=True, timeout=120)
            self.assertEqual(completed.returncode, 0, completed.stderr[-1500:])
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["tokenizer"]["vocab_size"], 300)
            self.assertGreater(summary["bytes_per_token"], 1.0)
            self.assertEqual(summary["corpus"]["vocab_size"], 300)
            self.assertEqual(summary["corpus"]["dtype"], "uint16")
            tokenizer = load_tokenizer(output)
            corpora = load_manifest(corpus_dir / "manifest.json")
            self.assertEqual(corpora["tokenizer"]["kind"], "bpe-v1")
            self.assertEqual(corpora["tokenizer"]["digest"], tokenizer.digest)
            self.assertEqual(corpora["tokenizer"]["file"], "tokenizer.json")
            self.assertEqual(load_tokenizer(corpus_dir / "tokenizer.json").digest, tokenizer.digest)
            corpus = ShardedCorpus(corpus_dir / "manifest.json")
            window = corpus.sample_window("train", 3, 25, seed=1)
            self.assertTrue(all(0 <= int(token) < 300 for token in window))
            self.assertGreater(len(set(window.tolist())), 3)

    def test_corpus_builder_supports_byte_and_bpe_modes_and_refuses_mismatched_vocab(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            text_file = work / "corpus.txt"
            text_file.write_text(TEXT, encoding="utf-8")
            bpe_out = work / "bpe"
            completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_frontier_corpus.py"),
                                        "--text-file", str(text_file), "--output-dir", str(bpe_out),
                                        "--tokenizer", "bpe", "--vocab-size", "280", "--shard-tokens", "128"],
                                       capture_output=True, text=True, timeout=120)
            self.assertEqual(completed.returncode, 0, completed.stderr[-1500:])
            manifest = load_manifest(bpe_out / "manifest.json")
            self.assertEqual(manifest["vocab_size"], 280)
            self.assertEqual(manifest["tokenizer"]["kind"], "bpe-v1")
            self.assertTrue((bpe_out / "tokenizer.json").is_file())
            byte_out = work / "byte"
            completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_frontier_corpus.py"),
                                        "--text-file", str(text_file), "--output-dir", str(byte_out),
                                        "--tokenizer", "byte"], capture_output=True, text=True, timeout=120)
            self.assertEqual(completed.returncode, 0, completed.stderr[-1500:])
            self.assertEqual(load_manifest(byte_out / "manifest.json")["tokenizer"]["kind"], "byte-v1")
            bad = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_frontier_corpus.py"),
                                  "--text-file", str(text_file), "--output-dir", str(work / "bad"),
                                  "--tokenizer", "byte", "--vocab-size", "300"], capture_output=True, text=True, timeout=60)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("260", bad.stderr)
