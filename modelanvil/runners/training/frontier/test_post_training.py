"""Instruction-tuning, preference-alignment and chat-format tests."""
import itertools
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import skipUnless

from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.planner import POST_DEFAULTS, normalize_post_training, plan_training
from modelanvil.runners.training.frontier.post_data import (
    BOS, CHAT_TEMPLATE, EOS, IGNORE, chat_prompt, encode_example, index_data, read_row, shifted,
)

try:
    import torch
    from safetensors.torch import load_file
    HAVE_RUNTIME = True
except ImportError:  # the lightweight backend environment has no torch
    torch = None
    load_file = None
    HAVE_RUNTIME = False

ROOT = Path(__file__).resolve().parents[4]
CLUSTER = {"accelerator": "h200-sxm-141", "nodes": 1, "gpus_per_node": 2, "runtime": "kubernetes"}
PROMPTS = (
    ("What did {subject} find?", "A little house.", "A wooden box.", "reading"),
    ("What was inside {subject}'s house?", "A wooden box.", "A little house.", "reading"),
    ("What is {subject}'s name?", "I don't know.", "It is Sam.", "unknown"),
)


def instruction_rows(*, sft_animals=("fox", "squirrel"), pref_animals=("badger",), eval_animals=("wolf",),
                     colors=("blue", "red")):
    splits = {"sft": sft_animals, "preferences": pref_animals, "evaluation": eval_animals}
    for split, animals in splits.items():
        rows = []
        for color, animal in itertools.product(colors, animals):
            subject = f"the {color} {animal}"
            for template, chosen, rejected, category in PROMPTS:
                row = {"prompt": template.format(subject=subject), "category": category, "source_group_id": animal}
                if split == "sft":
                    row["response"] = chosen
                else:
                    row.update(chosen=chosen, rejected=rejected)
                rows.append(row)
        yield split, rows


def write_data(folder: Path, **kwargs) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for split, rows in instruction_rows(**kwargs):
        with (folder / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
    return folder


def free_port() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


class PostDataTests(SimpleTestCase):
    def test_chat_format_masks_only_assistant_turns_and_appends_the_answer_header(self):
        messages = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Name?"},
            {"role": "assistant", "content": "Sam."},
            {"role": "user", "content": "Where?"},
            {"role": "assistant", "content": "Home."},
        ]
        row = {"messages": messages, "category": "chat", "source_group_id": "group-1"}
        data, keys = encode_example(row, None, split="sft", max_length=512)
        ids, spans = data["sequences"][0]
        self.assertEqual(data["category"], "chat")
        self.assertEqual(keys, {"p:name?", "p:where?", "g:group-1"})
        self.assertEqual(ids.count(BOS), 5)
        self.assertEqual(ids.count(EOS), 5)
        self.assertEqual(len(spans), 2)
        self.assertEqual(ids[:spans[0][0]], chat_prompt(None, messages[:2]))
        self.assertEqual(ids[:spans[1][0]], chat_prompt(None, messages[:4]))
        inputs, labels = shifted((ids, spans))
        self.assertEqual(len(inputs), len(ids) - 1)
        supervised = [i for i, label in enumerate(labels) if label != IGNORE]
        self.assertEqual(supervised, list(range(spans[0][0] - 1, spans[0][1] - 1))
                         + list(range(spans[1][0] - 1, spans[1][1] - 1)))
        self.assertEqual(labels[spans[1][0] - 1:], ids[spans[1][0]:])
        self.assertEqual(ids[spans[1][1] - 1], EOS)

    def test_prompt_and_instruction_aliases_match_and_conflicts_are_refused(self):
        alias = {"instruction": "Do it.", "output": "Done.", "system": "Short."}
        canonical = {"system": "Short.", "prompt": "Do it.", "response": "Done."}
        first = encode_example(alias, None, split="sft", max_length=512)
        second = encode_example(canonical, None, split="sft", max_length=512)
        self.assertEqual(first, second)
        invalid = [
            {"messages": [{"role": "user", "content": "Hi"}], "prompt": "Hi"},
            {"prompt": "Hi", "instruction": "Hi"},
            {"prompt": "Hi", "response": "There", "output": "There"},
            {"prompt": "Hi", "response": "There", "messages": [{"role": "user", "content": "Hi"}]},
            {"messages": [{"role": "user", "content": "Hi"}, {"role": "user", "content": "Again"}]},
            {"messages": [{"role": "user", "content": "Hi"}]},
            {"messages": [{"role": "assistant", "content": "Hi"}]},
            {"prompt": "Hi", "response": "   "},
            {"prompt": "Hi", "response": "There", "category": "not valid!"},
        ]
        for row in invalid:
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    encode_example(row, None, split="sft", max_length=512)

    def test_preference_rows_require_distinct_answers_and_share_the_prompt_prefix(self):
        row = {"messages": [{"role": "user", "content": "Hi"}], "chosen": "Yes.", "rejected": "No.",
               "source_group_id": "hello"}
        data, keys = encode_example(row, None, split="preferences", max_length=512)
        chosen, rejected = data["sequences"]
        self.assertEqual(keys, {"p:hi", "g:hello"})
        start = chosen[1][0][0]
        self.assertEqual(chosen[0][:start], rejected[0][:start])
        self.assertEqual(chosen[0][:start], chat_prompt(None, [{"role": "user", "content": "Hi"}]))
        self.assertEqual((chosen[1][0][1], chosen[0][-1]), (len(chosen[0]), EOS))
        self.assertEqual((rejected[1][0][1], rejected[0][-1]), (len(rejected[0]), EOS))
        self.assertNotEqual(chosen[0][start:], rejected[0][start:])
        for bad in (
            {"messages": [{"role": "user", "content": "Hi"}], "chosen": "Yes.", "rejected": " Yes. "},
            {"messages": [{"role": "user", "content": "Hi"}], "chosen": "Yes."},
            {"messages": [{"role": "user", "content": "Hi"}], "chosen": "Yes.", "rejected": None},
            {"messages": [{"role": "user", "content": "Hi"}], "chosen": "Yes.", "rejected": "No.",
             "source_group_id": ""},
        ):
            with self.subTest(row=bad):
                with self.assertRaises(ValueError):
                    encode_example(bad, None, split="preferences", max_length=512)

    def test_index_data_builds_a_read_only_index_with_leakage_and_schema_checks(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir = write_data(root / "data")
            first = index_data(data_dir, root / "first.db", None, 256)
            second = index_data(data_dir, root / "second.db", None, 256)
            self.assertEqual(first, second)
            self.assertEqual(first["counts"], {"sft": 12, "preferences": 6, "evaluation": 6})
            self.assertEqual(first["categories"], ["reading", "unknown"])
            self.assertRegex(first["digest"], r"^[0-9a-f]{64}$")

            import sqlite3
            with sqlite3.connect(root / "first.db") as db:
                row = read_row(db, "sft", 0)
                self.assertEqual(row["category"], "reading")
                self.assertEqual(len(row["sequences"]), 1)
                self.assertEqual(read_row(db, "preferences", 0)["sequences"][0][0][-1], EOS)

            changed = write_data(root / "changed")
            path = changed / "sft.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["response"] = "A different answer."
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertNotEqual(index_data(changed, root / "changed.db", None, 256)["digest"], first["digest"])

            leaked = write_data(root / "leaked")
            rows = [json.loads(line) for line in (leaked / "evaluation.jsonl").read_text().splitlines()]
            rows[0]["prompt"] = "  WHAT DID the blue fox FIND?  "
            rows[0]["source_group_id"] = "unrelated"
            (leaked / "evaluation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, r"evaluation\.jsonl row 1: Held-out prompt"):
                index_data(leaked, root / "leaked.db", None, 256)

            grouped = write_data(root / "grouped")
            rows = [json.loads(line) for line in (grouped / "evaluation.jsonl").read_text().splitlines()]
            rows[0]["source_group_id"] = "fox"
            (grouped / "evaluation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "source group"):
                index_data(grouped, root / "grouped.db", None, 256)

            long = write_data(root / "long")
            rows = [json.loads(line) for line in (long / "sft.jsonl").read_text().splitlines()]
            rows[1]["response"] = "long " * 80
            (long / "sft.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, r"sft\.jsonl row 2: Sequence exceeds"):
                index_data(long, root / "long.db", None, 64)

            malformed = write_data(root / "malformed")
            with (malformed / "sft.jsonl").open("a") as stream:
                stream.write("not json\n")
            with self.assertRaisesRegex(ValueError, r"sft\.jsonl row 13:"):
                index_data(malformed, root / "malformed.db", None, 256)

            empty = root / "empty"
            empty.mkdir()
            (empty / "sft.jsonl").write_text("")
            for split in ("preferences", "evaluation"):
                (empty / f"{split}.jsonl").write_text((data_dir / f"{split}.jsonl").read_text())
            with self.assertRaisesRegex(ValueError, "sft.jsonl is empty"):
                index_data(empty, root / "empty.db", None, 256)

    def test_preference_export_json_is_accepted_and_split_files_are_unambiguous(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir = write_data(root / "data")
            for split in ("preferences", "evaluation"):
                rows = [json.loads(line) for line in (data_dir / f"{split}.jsonl").read_text().splitlines()]
                (data_dir / f"{split}.jsonl").unlink()
                (data_dir / f"{split}.json").write_text(json.dumps({
                    "schema_version": "modelanvil.preference-pairs.v1",
                    "pairs": [{**row, "metadata": {"source_group_id": row["source_group_id"]}} for row in rows],
                }))
            summary = index_data(data_dir, root / "rows.db", None, 256)
            self.assertEqual(summary["counts"], {"sft": 12, "preferences": 6, "evaluation": 6})

            (data_dir / "preferences.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "Provide exactly one preferences dataset"):
                index_data(data_dir, root / "bad.db", None, 256)
            (data_dir / "preferences.jsonl").unlink()
            (data_dir / "preferences.json").write_text(json.dumps({"schema_version": "wrong", "pairs": []}))
            with self.assertRaisesRegex(ValueError, "modelanvil.preference-pairs.v1"):
                index_data(data_dir, root / "wrong.db", None, 256)

            other = write_data(root / "other")
            (other / "sft.jsonl").rename(other / "sft.json")
            with self.assertRaisesRegex(ValueError, "Provide exactly one sft dataset"):
                index_data(other, root / "other.db", None, 256)

    def test_post_training_settings_are_normalized_in_plans(self):
        self.assertEqual(normalize_post_training({}), POST_DEFAULTS)
        custom = {"sft_epochs": 3, "dpo_epochs": 2, "sft_learning_rate": 1e-4, "dpo_learning_rate": 5e-6,
                  "beta": 0.2, "batch_size": 4}
        self.assertEqual(normalize_post_training(custom), {**custom, "sft_learning_rate": 1e-4,
                                                           "dpo_learning_rate": 5e-6, "beta": 0.2})
        plan = plan_training("pilot", {"tokens": 10_000_000, "post_training": custom}, CLUSTER)
        self.assertEqual(plan["training"]["post_training"], normalize_post_training(custom))
        for bad in ({"unknown": 1}, {"sft_epochs": 0}, {"sft_epochs": True}, {"dpo_epochs": 1001},
                    {"sft_learning_rate": 0}, {"dpo_learning_rate": 2.0}, {"beta": 0}, {"batch_size": 1.5},
                    {"batch_size": 4097}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalize_post_training(bad)


@skipUnless(HAVE_RUNTIME, "requires requirements.gpu.txt")
class PostTrainingRuntimeTests(SimpleTestCase):
    maxDiff = None

    def launch(self, script, *args, expect=0):
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": free_port(),
               "NODE_RANK": "0", "FRONTIER_DEVICE": "cpu"}
        completed = subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--nproc-per-node=2",
             "--node-rank=0", "--master-addr=127.0.0.1", f"--master-port={env['MASTER_PORT']}",
             script, *map(str, args)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(completed.returncode, expect, completed.stderr[-4000:])
        if expect == 0:
            return json.loads(completed.stdout[completed.stdout.index("{"):])
        return completed

    def test_sft_dpo_resume_evaluation_and_chat_generation(self):
        from modelanvil.runners.training.frontier.corpus_shards import byte_token_ids, write_corpus_shards
        from modelanvil.runners.training.frontier.shard_checkpoint import read_metadata

        with TemporaryDirectory() as folder:
            root = Path(folder)
            text = ("the quick brown fox jumps over the lazy dog. a blue fox found a little house.\n" * 20)
            write_corpus_shards(byte_token_ids(text), root / "corpus", shard_tokens=256, validation_fraction=0.15)
            config = {"schema_version": "modelanvil.frontier-architecture.v1", "attention": "gqa",
                      "num_hidden_layers": 2, "hidden_size": 32, "num_attention_heads": 4,
                      "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 64, "vocab_size": 260,
                      "max_position_embeddings": 128, "tie_word_embeddings": True, "ffn_activation": "swiglu"}
            model_path = root / "model.json"
            model_path.write_text(json.dumps(config))
            pretrain = root / "pretrain"
            self.launch("scripts/frontier_distributed_pretrain.py", "--device", "cpu", "--model-config", model_path,
                        "--corpus-manifest", root / "corpus" / "manifest.json", "--output-dir", pretrain,
                        "--steps", "2", "--sequence-length", "16", "--micro-batch-size", "2", "--strategy", "fsdp2",
                        "--precision", "fp32", "--learning-rate", "0.001", "--checkpoint-every", "2",
                        "--eval-every", "0")
            self.assertEqual(read_metadata(pretrain / "checkpoint")["step"], 2)
            data = write_data(root / "instructions")
            settings = ["--batch-size", "2", "--sft-epochs", "2", "--dpo-epochs", "2", "--sft-learning-rate", "0.003",
                        "--dpo-learning-rate", "0.0001", "--beta", "0.1", "--eval-generate-tokens", "4"]
            full = root / "full"
            report = self.launch("scripts/posttrain_frontier.py", "--device", "cpu",
                                 "--checkpoint", pretrain / "checkpoint", "--data", data, "--output-dir", full,
                                 "--checkpoint-every", "10", *settings)
            self.assertTrue(report["complete"])
            self.assertEqual(report["world_size"], 2)
            self.assertEqual(report["device"], "cpu")
            self.assertEqual(report["chat_template"], CHAT_TEMPLATE)
            self.assertEqual(report["data"]["counts"], {"sft": 12, "preferences": 6, "evaluation": 6})
            self.assertEqual(report["stages"]["sft"]["step"], 6)
            self.assertEqual(report["stages"]["dpo"]["step"], 4)
            self.assertEqual(report["stages"]["sft"]["recipe"]["parent_digest"], report["stages"]["pretrain"]["digest"])
            self.assertEqual(report["stages"]["dpo"]["recipe"]["parent_digest"],
                             report["stages"]["sft"]["digest"])
            self.assertEqual(report["stages"]["dpo"]["recipe"]["reference_digest"],
                             report["stages"]["sft"]["digest"])
            for stage in ("pretrain", "sft", "dpo"):
                evaluation = report["stages"][stage]["evaluation"]
                self.assertEqual(evaluation["overall"]["pairs"], 6)
                self.assertIn("exact_match_rate", evaluation["overall"])
                self.assertEqual(set(evaluation["categories"]), {"reading", "unknown"})
                self.assertEqual(sum(row["pairs"] for row in evaluation["categories"].values()), 6)
            self.assertEqual(json.loads((full / "report.json").read_text()), report)
            self.assertEqual(len((full / "sft" / "history.jsonl").read_text().splitlines()), 6)
            self.assertEqual(len((full / "dpo" / "history.jsonl").read_text().splitlines()), 4)
            self.assertEqual(read_metadata(full / "dpo" / "checkpoint")["recipe"]["stage"], "dpo")

            refused = self.launch("scripts/posttrain_frontier.py", "--device", "cpu",
                                  "--checkpoint", pretrain / "checkpoint", "--data", data, "--output-dir", full,
                                  *settings, expect=1)
            self.assertIn("Use --resume", refused.stderr)

            part = root / "part"
            partial = self.launch("scripts/posttrain_frontier.py", "--device", "cpu",
                                  "--checkpoint", pretrain / "checkpoint", "--data", data, "--output-dir", part,
                                  "--stop-after", "4", "--checkpoint-every", "10", *settings)
            self.assertFalse(partial["complete"])
            self.assertFalse(partial["stages"]["sft"]["complete"])
            self.assertEqual(partial["stages"]["sft"]["step"], 4)
            self.assertNotIn("dpo", partial["stages"])
            middle = self.launch("scripts/posttrain_frontier.py", "--device", "cpu", "--resume",
                                 "--checkpoint", pretrain / "checkpoint", "--data", data, "--output-dir", part,
                                 "--stop-after", "7", "--checkpoint-every", "10", *settings)
            self.assertFalse(middle["complete"])
            self.assertTrue(middle["stages"]["sft"]["complete"])
            self.assertEqual(middle["stages"]["sft"]["step"], 6)
            self.assertEqual(middle["stages"]["dpo"]["step"], 1)
            self.assertFalse(middle["stages"]["dpo"]["complete"])
            resumed = self.launch("scripts/posttrain_frontier.py", "--device", "cpu", "--resume",
                                  "--checkpoint", pretrain / "checkpoint", "--data", data, "--output-dir", part,
                                  "--checkpoint-every", "10", *settings)
            self.assertTrue(resumed["complete"])
            self.assertEqual(resumed["stages"]["dpo"]["step"], 4)

            for stage in ("sft", "dpo"):
                for kind in ("weights", "adam"):
                    for rank in range(2):
                        before = load_file(full / stage / "checkpoint" / read_metadata(
                            full / stage / "checkpoint")["generation"] / f"{kind}-{rank}.safetensors")
                        after = load_file(part / stage / "checkpoint" / read_metadata(
                            part / stage / "checkpoint")["generation"] / f"{kind}-{rank}.safetensors")
                        self.assertEqual(before.keys(), after.keys())
                        for name in before:
                            self.assertTrue(torch.equal(before[name], after[name]), f"{stage} {kind} {rank} {name}")
            self.assertEqual(resumed["stages"]["dpo"]["evaluation"], report["stages"]["dpo"]["evaluation"])

            history = root / "history.json"
            history.write_text(json.dumps([{"role": "user", "content": "Hi"},
                                           {"role": "assistant", "content": "Hello."}]))
            chat = self.launch("scripts/generate_frontier.py", "--device", "cpu",
                               "--checkpoint", full / "dpo" / "checkpoint", "--prompt", "What did the blue wolf find?",
                               "--max-new-tokens", "8", "--system", "Be brief.", "--history-file", history)
            self.assertEqual(chat["mode"], "chat")
            self.assertEqual(chat["stage"], "dpo")
            self.assertEqual(chat["checkpoint_digest"], report["stages"]["dpo"]["digest"])
            self.assertIn(chat["finish_reason"], ("eos", "length"))
            self.assertEqual(chat["step"], 4)
            raw = self.launch("scripts/generate_frontier.py", "--device", "cpu", "--raw",
                              "--checkpoint", full / "dpo" / "checkpoint", "--prompt", "The blue fox",
                              "--max-new-tokens", "2")
            self.assertEqual(raw["mode"], "raw")
            self.assertEqual(raw["stage"], "dpo")
