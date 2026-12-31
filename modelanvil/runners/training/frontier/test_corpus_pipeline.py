"""Streamed corpus mixture pipeline: dedup, quality filters, weighted sources, shards, tokenizer modes, CLI."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.corpus_pipeline import (
    DEFAULT_QUALITY,
    MAX_RECORD_BYTES,
    MinHashDeduplicator,
    prepare_corpus_mixture,
    validate_quality,
)
from modelanvil.runners.training.frontier.corpus_shards import ShardedCorpus, load_manifest
from modelanvil.runners.training.frontier.tokenizer_bpe import load_tokenizer, train_bpe

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "prepare_frontier_corpus.py"


def make_doc(tag, words=12):
    return " ".join(f"{tag}token{index}" for index in range(words))


def write_jsonl(path, texts):
    Path(path).write_text("\n".join(json.dumps({"text": text}) for text in texts) + "\n", encoding="utf-8")
    return Path(path)


class CorpusPipelineTests(SimpleTestCase):
    def test_quality_filters_exact_and_near_duplicates_and_streamed_manifest(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            base_long = make_doc("nearbase", 60)
            words = base_long.split()
            words[30] = "nearbasechangedword"
            near_duplicate = " ".join(words)
            source_a_docs = [
                make_doc("alpha", 14), make_doc("alpha", 14), make_doc("bravo", 12),
                make_doc("charlie", 12), make_doc("delta", 12), make_doc("echo", 12),
                make_doc("foxtrot", 12), make_doc("golf", 12), base_long, near_duplicate,
                "tiny", make_doc("controls", 12) + " " + "\x00" * 8,
                ("this is a repeated boilerplate line with enough words for filters\n" * 6),
                "echo " * 30,
            ]
            source_b_docs = [make_doc("alpha", 14), make_doc("hotel", 12), make_doc("india", 12),
                             make_doc("juliet", 12), make_doc("kilo", 12), make_doc("lima", 12)]
            source_a = write_jsonl(root / "a.jsonl", source_a_docs)
            source_b = write_jsonl(root / "b.jsonl", source_b_docs)
            stale = root / "out" / "stale.bin"
            stale.parent.mkdir()
            stale.write_bytes(b"old")
            manifest = prepare_corpus_mixture(
                [{"name": "web", "weight": 2, "path": source_a}, {"name": "books", "weight": 1, "path": source_b}],
                root / "out", name="demo", shard_tokens=64, validation_fraction=0.25, seed=0,
                quality=DEFAULT_QUALITY, near_dup_threshold=0.8)
            self.assertEqual(stale.read_bytes(), b"old")
            loaded = load_manifest(root / "out" / "manifest.json", verify_shards=True)
            self.assertEqual(loaded["manifest_digest"], manifest["manifest_digest"])
            pipeline = loaded["pipeline"]
            self.assertEqual(pipeline["kind"], "streamed-mixture-v1")
            self.assertEqual(pipeline["weights"], {"web": 2.0, "books": 1.0})
            self.assertEqual(pipeline["validation_stride"], 4)
            self.assertEqual(pipeline["near_dup_threshold"], 0.8)
            self.assertEqual(pipeline["separator_id"], 2)
            self.assertTrue(pipeline["exact_dedup"])
            by_name = {row["name"]: row for row in pipeline["sources"]}
            self.assertEqual(by_name["web"]["exact_duplicates"], 1)
            self.assertEqual(by_name["books"]["exact_duplicates"], 1)
            self.assertEqual(by_name["web"]["near_duplicates"], 1)
            self.assertEqual(pipeline["quality_rejections"].get("too_short"), 1)
            self.assertEqual(pipeline["quality_rejections"].get("control_characters"), 1)
            self.assertEqual(pipeline["quality_rejections"].get("duplicate_lines"), 1)
            self.assertEqual(pipeline["quality_rejections"].get("repeated_word"), 1)
            self.assertEqual(by_name["web"]["quality_rejected"], 4)
            self.assertEqual(by_name["books"]["quality_rejected"], 0)
            for row in pipeline["sources"]:
                self.assertEqual(row["seen"], row["kept"] + row["quality_rejected"] + row["exact_duplicates"]
                                 + row["near_duplicates"])
            self.assertEqual(pipeline["kept_documents"], sum(row["kept"] for row in pipeline["sources"]))
            self.assertEqual(sum(pipeline["split_documents"].values()), pipeline["kept_documents"])
            self.assertGreater(pipeline["split_documents"]["train"], 0)
            self.assertGreater(pipeline["split_documents"]["validation"], 0)
            self.assertEqual(sum(row["tokens"] for row in pipeline["sources"]), loaded["total_tokens"])
            # Every kept document contributes its token count plus one separator token.
            self.assertEqual(loaded["total_tokens"], sum(row["tokens"] for row in pipeline["sources"]))
            self.assertEqual(loaded["train_tokens"] + loaded["validation_tokens"], loaded["total_tokens"])
            for shard in loaded["shards"]:
                self.assertLessEqual(shard["tokens"], 64)
                self.assertTrue((root / "out" / shard["path"]).is_file())
            corpus = ShardedCorpus(root / "out" / "manifest.json")
            window = corpus.sample_window("train", 3, 17, seed=5)
            self.assertEqual(len(window), 17)
            self.assertTrue(((window >= 0) & (window < 260)).all())
            self.assertEqual(loaded["tokenizer"]["kind"], "byte-v1")

    def test_bpe_tokenizer_mode_and_shard_tamper_detection(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            corpus_text = " ".join(make_doc(f"bpe{index}", 8) for index in range(16))
            tokenizer = train_bpe(corpus_text * 2, vocab_size=280, min_frequency=2)
            docs = [make_doc(f"bpedoc{index}", 8) for index in range(8)]
            source = write_jsonl(root / "docs.jsonl", docs)
            manifest = prepare_corpus_mixture(
                [{"name": "docs", "weight": 1, "path": source}], root / "out", name="bpe-mixture",
                shard_tokens=32, validation_fraction=0.25, seed=2, near_dup_threshold=0,
                quality={"min_chars": 10, "max_chars": 1000, "min_words": 2},
                tokenizer=tokenizer, tokenizer_file="tokenizer.json")
            self.assertEqual(manifest["tokenizer"]["kind"], "bpe-v1")
            self.assertEqual(manifest["tokenizer"]["vocab_size"], 280)
            self.assertEqual(manifest["tokenizer"]["digest"], tokenizer.digest)
            self.assertEqual(manifest["tokenizer"]["file"], "tokenizer.json")
            self.assertEqual(manifest["vocab_size"], 280)
            self.assertEqual(manifest["pipeline"]["near_dup_threshold"], 0.0)
            loaded = load_manifest(root / "out" / "manifest.json")
            self.assertEqual(loaded["manifest_digest"], manifest["manifest_digest"])
            corpus = ShardedCorpus(root / "out" / "manifest.json")
            window = corpus.sample_window("validation", 0, 12, seed=4)
            self.assertEqual(len(window), 12)
            self.assertTrue(((window >= 0) & (window < 280)).all())
            shard_path = root / "out" / loaded["shards"][0]["path"]
            data = bytearray(shard_path.read_bytes())
            data[0] ^= 0xFF
            shard_path.write_bytes(bytes(data))
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_manifest(root / "out" / "manifest.json", verify_shards=True)

    def test_weighted_mixture_is_deterministic_proportional_and_handles_exhaustion(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source_a = write_jsonl(root / "a.jsonl", [make_doc(f"aa{index}", 10) for index in range(30)])
            source_b = write_jsonl(root / "b.jsonl", [make_doc(f"bb{index}", 10) for index in range(10)])
            first = prepare_corpus_mixture(
                [{"name": "a", "weight": 3, "path": source_a}, {"name": "b", "weight": 1, "path": source_b}],
                root / "one", shard_tokens=48, validation_fraction=0.25, seed=7, near_dup_threshold=0)
            second = prepare_corpus_mixture(
                [{"name": "a", "weight": 3, "path": source_a}, {"name": "b", "weight": 1, "path": source_b}],
                root / "two", shard_tokens=48, validation_fraction=0.25, seed=7, near_dup_threshold=0)
            self.assertEqual(first["manifest_digest"], second["manifest_digest"])
            self.assertEqual([shard["sha256"] for shard in first["shards"]],
                             [shard["sha256"] for shard in second["shards"]])
            stats = {row["name"]: row for row in first["pipeline"]["sources"]}
            # Both sources are consumed until exhausted; scheduling keeps the 3:1 kept-document ratio while both are active.
            self.assertEqual(stats["a"]["kept"], 30)
            self.assertEqual(stats["b"]["kept"], 10)
            self.assertGreater(stats["a"]["tokens"], 3 * stats["b"]["tokens"])
            exhausted = prepare_corpus_mixture(
                [{"name": "small", "weight": 5, "path": write_jsonl(root / "small.jsonl", [make_doc("s1", 8), make_doc("s2", 8)])},
                 {"name": "big", "weight": 1, "path": source_b}],
                root / "three", shard_tokens=32, validation_fraction=0.5, seed=0, near_dup_threshold=0)
            counts = {row["name"]: row["kept"] for row in exhausted["pipeline"]["sources"]}
            self.assertEqual(counts, {"small": 2, "big": 10})
            duplicates = MinHashDeduplicator(0.8, seed=0)
            self.addCleanup(duplicates.close)
            base = make_doc("minhash", 40)
            self.assertFalse(duplicates.duplicate_of(base))
            self.assertTrue(duplicates.duplicate_of(" ".join(base.split())))
            changed = base.split()
            changed[10] = "minhashchangedtoken"
            self.assertTrue(duplicates.duplicate_of(" ".join(changed)))
            self.assertFalse(duplicates.duplicate_of(make_doc("completelydifferent", 40)))

    def test_invalid_sources_quality_limits_and_insufficient_splits_are_refused(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            good = write_jsonl(root / "good.jsonl", [make_doc(f"good{index}", 10) for index in range(6)])
            invalid_json = root / "bad.jsonl"
            invalid_json.write_text("{not json}\n")
            missing_text = root / "missing.jsonl"
            missing_text.write_text(json.dumps({"body": "text"}) + "\n")
            huge = root / "huge.jsonl"
            huge.write_text(json.dumps({"text": "x" * (MAX_RECORD_BYTES + 10)}) + "\n")
            self.assertGreater(len(validate_quality({"min_chars": 5})), 0)
            for quality in ({"unknown": 1}, {"min_chars": 0}, {"min_chars": 50, "max_chars": 10},
                            {"min_words": True}, {"max_control_ratio": 2}, {"max_word_repetition_ratio": -1}):
                with self.subTest(quality=quality):
                    with self.assertRaises(ValueError):
                        validate_quality(quality)
            bad_sources = [
                [], [{"name": "a", "weight": 1, "path": root / "missing.jsonl"}],
                [{"name": "a", "weight": 1, "path": good}, {"name": "a", "weight": 1, "path": good}],
                [{"name": "bad name", "weight": 1, "path": good}], [{"name": "a", "weight": 0, "path": good}],
                [{"name": "a", "weight": -1, "path": good}], [{"name": "a", "weight": True, "path": good}],
                [{"name": "a", "weight": float("nan"), "path": good}],
                [{"name": "a", "weight": 1, "path": good, "extra": 1}],
                [{"name": "a", "weight": 1, "path": root / "nope.jsonl"}],
                [{"name": f"s{index}", "weight": 1, "path": good} for index in range(33)],
            ]
            for sources in bad_sources:
                with self.subTest(sources=str(sources)[:70]):
                    with self.assertRaises(ValueError):
                        prepare_corpus_mixture(sources, root / "bad-out")
            for path in (invalid_json, missing_text, huge):
                with self.subTest(path=path.name):
                    with self.assertRaises(ValueError):
                        prepare_corpus_mixture([{"name": "x", "weight": 1, "path": path}], root / "bad-out")
            for kwargs in ({"validation_fraction": 0.0}, {"validation_fraction": 0.6}, {"shard_tokens": 15},
                           {"seed": -1}, {"near_dup_threshold": 0.2}, {"near_dup_threshold": 1.5},
                           {"name": "bad/name"}, {"tokenizer": "bpe"}):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        prepare_corpus_mixture([{"name": "a", "weight": 1, "path": good}], root / "bad-out", **kwargs)
            only_one = write_jsonl(root / "one.jsonl", [make_doc("onlyone", 12)])
            with self.assertRaisesRegex(ValueError, "at least 16 train tokens"):
                prepare_corpus_mixture([{"name": "a", "weight": 1, "path": only_one}], root / "bad-out",
                                       validation_fraction=0.5)

    def test_cli_builds_byte_and_bpe_mixtures_and_rejects_bad_inputs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source_a = write_jsonl(root / "a.jsonl", [make_doc(f"cli-a{index}", 12) for index in range(8)])
            source_b = write_jsonl(root / "b.jsonl", [make_doc(f"cli-b{index}", 12) for index in range(4)])
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--source", f"web=2={source_a}", "--source", f"books=1={source_b}",
                 "--output-dir", str(root / "byte-out"), "--shard-tokens", "48", "--validation-fraction", "0.25",
                 "--near-dup-threshold", "0", "--seed", "3"], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
            self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["tokenizer"]["kind"], "byte-v1")
            self.assertEqual(summary["pipeline"]["weights"], {"web": 2.0, "books": 1.0})
            manifest = load_manifest(root / "byte-out" / "manifest.json")
            self.assertEqual(manifest["total_tokens"], summary["total_tokens"])
            corpus = ShardedCorpus(root / "byte-out" / "manifest.json")
            self.assertEqual(len(corpus.sample_window("train", 0, 16)), 16)
            bpe_text = " ".join(make_doc(f"cli-bpe{index}", 8) for index in range(20))
            tokenizer = train_bpe(bpe_text * 2, vocab_size=272, min_frequency=2)
            tokenizer_path = tokenizer.save(root / "trained-tokenizer.json")
            bpe_out = root / "bpe-out"
            bpe_completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--source", f"web=1={source_a}", "--output-dir", str(bpe_out),
                 "--tokenizer-file", str(tokenizer_path), "--shard-tokens", "32", "--validation-fraction", "0.25",
                 "--near-dup-threshold", "0"], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
            self.assertEqual(bpe_completed.returncode, 0, bpe_completed.stderr[-2000:])
            bpe_manifest = load_manifest(bpe_out / "manifest.json")
            self.assertEqual(bpe_manifest["tokenizer"]["kind"], "bpe-v1")
            self.assertEqual(bpe_manifest["tokenizer"]["vocab_size"], 272)
            self.assertEqual(bpe_manifest["tokenizer"]["digest"], tokenizer.digest)
            self.assertEqual(bpe_manifest["tokenizer"]["file"], "tokenizer.json")
            self.assertEqual(load_tokenizer(bpe_out / "tokenizer.json").digest, tokenizer.digest)
            self.assertEqual(ShardedCorpus(bpe_out / "manifest.json").vocab_size, 272)
            bad_source = write_jsonl(root / "bad.jsonl", ["ok"])
            bad_file = root / "broken.jsonl"
            bad_file.write_text("not json\n")
            for args in (["--source", f"x=1={bad_file}", "--output-dir", str(root / "bad1")],
                         ["--source", f"x=1={root / 'missing.jsonl'}", "--output-dir", str(root / "bad2")],
                         ["--source", "badformat", "--output-dir", str(root / "bad3")]):
                failed = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True,
                                        timeout=60, cwd=str(ROOT))
                self.assertNotEqual(failed.returncode, 0)
            self.assertTrue(bad_source.is_file())
