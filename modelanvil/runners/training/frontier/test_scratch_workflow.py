"""Exercise the actual script downloaded from a plan, including restart and inference."""
import json
import os
import shutil
import socket
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import skipUnless
from unittest.mock import patch

from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.corpus_shards import ShardedCorpus, write_corpus_shards
from modelanvil.runners.training.frontier.manifests import launch_bundle
from modelanvil.runners.training.frontier.planner import plan_training
from modelanvil.runners.training.frontier.tokenizer_fast import load_corpus_tokenizer, train_fast_bpe

ROOT = Path(__file__).resolve().parents[4]
CLUSTER = {"accelerator": "h200-sxm-141", "nodes": 1, "gpus_per_node": 2, "runtime": "kubernetes"}
TINY = dict(layers=2, hidden=32, heads=4, kv_heads=2, head_dim=8, intermediate=0, vocab=280, context=512,
            experts=16, active_experts=2, expert_intermediate=24, tied=True)
TEXT = "The quick brown fox jumps over the lazy dog. Here is a multilingual story. שלום 🦊\n" * 30


class WorkflowTests(SimpleTestCase):
    def test_supported_plans_include_script_and_unsupported_plans_remain_templates(self):
        plan = plan_training("frontier", {}, {**CLUSTER, "nodes": 128, "gpus_per_node": 8})
        bundle = launch_bundle(plan)
        self.assertEqual(bundle["scratch"]["entrypoint"], "pretrain.sh")
        script = bundle["files"]["pretrain.sh"]
        for fragment in ("scripts/demo_frontier_scratch.py", "--strategy fsdp2", "--world-size 1024", "--vocab-size 131072", "--activation-checkpointing",
                         "--steps 1788140", "--nnodes=128", "--nproc-per-node=8", "--checkpoint-retention 3",
                         "scripts/posttrain_frontier.py", "--sft-epochs 2", "--dpo-epochs 1",
                         "--sft-learning-rate 2e-05", "--dpo-learning-rate 1e-06", "--beta 0.1", "--batch-size 1"):
            self.assertIn(fragment, script)
        self.assertFalse(plan["execution"]["frontier_execution_ready"])
        for model, training in [("frontier", {}), ("pilot", {"precision": "fp8"}), ("pilot", {"zero_stage": 2}),
                                ("pilot", {"parallel": {"tensor": 2}}), ("image-frontier", {})]:
            with self.subTest(model=model, training=training):
                bundle = launch_bundle(plan_training(model, training, CLUSTER))
                self.assertNotIn("pretrain.sh", bundle["files"])
                self.assertTrue(bundle["scratch"]["reasons"])

    def test_cpu_demo_uses_a_separate_two_worker_plan_and_preserves_existing_output(self):
        from scripts.demo_frontier_scratch import prepare_demo

        with TemporaryDirectory() as folder:
            root = Path(folder) / "tiny demo"
            path = prepare_demo(root)
            script = path.read_text()
            self.assertIn("--world-size 2", script)
            self.assertIn("--steps 500", script)
            self.assertIn("--vocab-size 384", script)
            for fragment in ("scripts/posttrain_frontier.py", "--sft-epochs 8", "--dpo-epochs 1",
                             "--sft-learning-rate 0.003", "--dpo-learning-rate 5e-05", "--batch-size 8"):
                self.assertIn(fragment, script)
            sample = set((root / "sample.txt").read_text().splitlines())
            documents = {json.loads(line)["text"] for line in (root / "documents.jsonl").read_text().splitlines()}
            self.assertTrue(sample and documents and sample.isdisjoint(documents))
            counts = {name: len((root / "instructions" / f"{name}.jsonl").read_text().splitlines())
                      for name in ("sft", "preferences", "evaluation")}
            self.assertEqual(counts, {"sft": 120, "preferences": 72, "evaluation": 48})
            with self.assertRaises(FileExistsError):
                prepare_demo(root)
            self.assertEqual(path.read_text(), script)

    def test_fast_bpe_requires_exact_size_and_preserves_text_and_special_token_boundaries(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample"
            path.write_text(TEXT)
            tokenizer = train_fast_bpe(path, vocab_size=280, min_frequency=2)
            artifact = tokenizer.save(path.with_suffix(".json"))
            loaded = load_corpus_tokenizer(artifact, expected=tokenizer.summary())
            text = "  שלום <eos> 🦊\n  "
            ids = loaded.encode(text)
            self.assertTrue(all(4 <= token < 280 for token in ids))
            self.assertEqual(loaded.decode(ids), text)
            with self.assertRaisesRegex(ValueError, "only"):
                train_fast_bpe(path, vocab_size=131_072, min_frequency=2)
            with self.assertRaisesRegex(ValueError, "digest"):
                load_corpus_tokenizer(artifact, expected={**tokenizer.summary(), "digest": "other"})

    def test_full_epoch_visits_each_packed_target_once_across_workers(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            unrelated = root / "unrelated.bin"
            unrelated.write_bytes(b"keep")
            write_corpus_shards(range(220), root, shard_tokens=16, validation_fraction=0.1)
            self.assertEqual(unrelated.read_bytes(), b"keep")
            reader = ShardedCorpus(root / "manifest.json")
            sequence = 8
            count = (reader.train_tokens - 1) // sequence
            self.assertEqual(count, 24)
            for epoch in (0, 1, 1234567):
                targets = []
                for rank in range(4):
                    for position in range(rank, count, 4):
                        sample = epoch * count + position
                        window = reader.training_window(sample, sequence, 7)
                        targets.extend(window[1:].tolist())
                self.assertEqual(len(set(targets)), count * sequence)
                self.assertTrue(0 < min(targets) <= max(targets) < reader.train_tokens)
                self.assertEqual(sorted(targets), list(range(min(targets), min(targets) + count * sequence)))
            restored = ShardedCorpus(root / "manifest.json")
            self.assertEqual(restored.training_window(sample, sequence, 7).tolist(), window.tolist())
            self.assertEqual(len(reader.training_window(2000, reader.train_tokens - 1, 7)), reader.train_tokens)

    def test_corpus_maps_only_recent_shards_and_partitions_verification(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ids = list(range(200)) * 4
            manifest = write_corpus_shards(ids, root, shard_tokens=16)
            corpus = ShardedCorpus(root / "manifest.json", rank=0, world=2)
            self.assertEqual(len(corpus._mapped), 0)
            self.assertEqual(corpus.window("train", 4, 500).tolist(), ids[4:504])
            self.assertEqual(len(corpus._mapped), 8)
            damaged = root / manifest["shards"][1]["path"]
            damaged.write_bytes(bytes(damaged.stat().st_size))
            ShardedCorpus(root / "manifest.json", rank=0, world=2)
            with self.assertRaisesRegex(ValueError, "checksum"):
                ShardedCorpus(root / "manifest.json", rank=1, world=2)


@skipUnless(find_spec("torch") and find_spec("safetensors"), "requires requirements.gpu.txt")
class ShardedModelTests(SimpleTestCase):
    def test_cuda_binding_uses_local_rank_before_initializing_nccl(self):
        from modelanvil.runners.training.frontier.distributed import resolve_device
        with (patch.dict(os.environ, {"LOCAL_RANK": "3"}), patch("torch.cuda.is_available", return_value=True),
              patch("torch.cuda.device_count", return_value=4), patch("torch.cuda.set_device") as bind):
            device = resolve_device("auto", rank=19)
            self.assertEqual(str(device), "cuda:3")
            bind.assert_called_once_with(device)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                resolve_device("cuda:4")
            self.assertEqual(str(resolve_device("cpu")), "cpu")

    def test_meta_graph_matches_trillion_parameter_plan_without_allocating_weights(self):
        from modelanvil.runners.training.frontier.full_shard import model_skeleton
        from modelanvil.runners.training.frontier.runtime_config import normalize_model_config
        plan = plan_training("frontier", {}, {**CLUSTER, "nodes": 128, "gpus_per_node": 8})
        graph = model_skeleton(normalize_model_config(plan["model"]["architecture_config"]))
        self.assertTrue(all(p.is_meta for p in graph.parameters()))
        self.assertGreater(graph.parameter_count(), 10**12)
        self.assertEqual(graph.parameter_count(), plan["model"]["breakdown"]["total"])
        self.assertEqual(len(graph.layers[0].moe.expert_groups), 32)

    def test_grouped_sparse_routing_matches_reference_even_with_empty_groups(self):
        from copy import deepcopy

        import torch
        from modelanvil.runners.training.frontier.distributed import ExpertGroup, GPT, normalize_model_config

        config = normalize_model_config({**TINY, "shared_intermediate": 16})
        reference = GPT(config)
        grouped = deepcopy(reference)
        for layer in grouped.layers:
            moe = layer.moe
            moe.expert_groups = torch.nn.ModuleList(ExpertGroup(moe.expert[i:i + 2]) for i in range(0, 16, 2))
            del moe.expert
        rows = torch.tensor([[5, 10, 12]])
        expected, aux = reference(rows)
        actual, grouped_aux = grouped(rows)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(grouped_aux, aux)
        (expected.square().mean() + aux).backward()
        (actual.square().mean() + grouped_aux).backward()
        for name, parameter in reference.named_parameters():
            if ".moe.expert." in name:
                prefix, suffix = name.split(".moe.expert.")
                index, part = suffix.split(".", 1)
                group, offset = divmod(int(index), 2)
                name = f"{prefix}.moe.expert_groups.{group}.{offset}.{part}"
            expected_grad = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
            torch.testing.assert_close(grouped.get_parameter(name).grad, expected_grad)

    def test_chunked_loss_and_checkpointed_gradients_match_full_projection(self):
        import torch

        from modelanvil.runners.training.frontier.distributed import GPT, normalize_model_config
        config = normalize_model_config({**TINY, "experts": 1, "intermediate": 64})
        model = GPT(config)
        rows = torch.arange(42).reshape(2, 21)
        logits, _ = model(rows)
        reference = torch.nn.functional.cross_entropy(logits.flatten(0, 1), rows.flatten())
        reference.backward()
        gradients = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()
        model.activation_checkpointing = True
        with patch("modelanvil.runners.training.frontier.distributed.LOSS_CHUNK_TOKENS", 8):
            loss, _ = model(rows, rows)
            loss.backward()
        torch.testing.assert_close(loss, reference)
        for parameter, expected in zip(model.parameters(), gradients, strict=True):
            torch.testing.assert_close(parameter.grad, expected)

    @skipUnless(shutil.which("bash"), "requires bash")
    def test_two_process_script_prepares_trains_resumes_and_generates(self):
        import torch
        from safetensors.torch import load_file

        with TemporaryDirectory() as folder:
            root = Path(folder)
            plan = plan_training(TINY, {"tokens": 2048, "sequence_length": 128, "gradient_accumulation_steps": 2,
                                        "checkpoint_every_steps": 1, "checkpoint_retention": 2}, CLUSTER)
            script = root / "scratch model.sh"
            script.write_text(launch_bundle(plan)["files"]["pretrain.sh"])
            sample, docs = root / "sample.txt", root / "documents.jsonl"
            sample.write_text(TEXT)
            docs.write_text("".join(json.dumps({"text": " ".join(f"word{i}x{j}" for j in range(30))}) + "\n"
                                     for i in range(60)))
            corpus = root / "token shards"

            def run(*args, error=None):
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = str(sock.getsockname()[1])
                env = {**os.environ, "PYTHON": sys.executable, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port,
                       "OMP_NUM_THREADS": "1", "FRONTIER_DEVICE": "cpu", "NODE_RANK": "0"}
                result = subprocess.run(["bash", script, *args], cwd=ROOT, env=env, text=True,
                                        capture_output=True, timeout=180)
                if error:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr[-4000:])
                    if args[0] in ("generate", "posttrain"):
                        lines = result.stdout.splitlines()
                        start = next(i for i, line in enumerate(lines) if line.startswith("{"))
                        return json.loads("\n".join(lines[start:]))
                    return None

            run("prepare", sample, docs, corpus)
            manifest = corpus / "manifest.json"
            full, split = root / "full", root / "split"
            common = ["--eval-batches", "1", "--learning-rate", "0.005"]
            run("train", manifest, full, *common)
            run("train", manifest, split, *common, "--stop-after", "2")
            run("train", manifest, split, *common, error="existing checkpoint")
            run("train", manifest, split, *common, "--resume", split / "checkpoint")
            metrics = json.loads((split / "metrics.json").read_text())
            self.assertTrue(metrics["resumed"] and metrics["complete"] and metrics["activation_checkpointing"])
            self.assertEqual(metrics["parameter_count"], plan["compute"]["parameters_total"])
            self.assertEqual(metrics["local_parameter_count"] * 2, metrics["parameter_count"])
            self.assertEqual(metrics["tokens_processed"], plan["compute"]["tokens_processed"])
            self.assertEqual(metrics["start_step"], 2)
            self.assertEqual(metrics["segment_tokens"], metrics["tokens_processed"] // 2)
            self.assertAlmostEqual(metrics["tokens_per_second"] * metrics["duration_seconds"], metrics["segment_tokens"], delta=1)
            self.assertIsNone(metrics["peak_cuda_allocated_bytes"])
            self.assertFalse((split / "model.pt").exists())

            def current(directory):
                folder = directory / "checkpoint"
                self.assertEqual(len(list(folder.glob("step-*"))), 2)
                return folder / json.loads((folder / "metadata.json").read_text())["generation"]

            expected, resumed = current(full), current(split)
            for name in ("weights-0", "weights-1", "adam-0", "adam-1"):
                before, after = (load_file(path / f"{name}.safetensors") for path in (expected, resumed))
                self.assertEqual(before.keys(), after.keys())
                for key in before:
                    self.assertTrue(torch.equal(before[key], after[key]), key)
            shutil.rmtree(corpus)
            generated = run("generate", split / "checkpoint", "the fox", "--max-new-tokens", "4")
            self.assertEqual(generated["checkpoint_digest"], metrics["checkpoint"]["digest"])
            self.assertLessEqual(len(generated["token_ids"]), 4)
            (resumed / "weights-0.safetensors").write_bytes(b"broken")
            run("generate", split / "checkpoint", "fox", error="checksum mismatch")

            instructions = root / "instructions"
            instructions.mkdir()
            sft = [{"prompt": f"what did the {color} {animal} find?", "response": "a little house.",
                    "category": "reading", "source_group_id": animal}
                   for color, animal in (("blue", "fox"), ("red", "squirrel")) for _ in range(2)]
            preferences = [{"prompt": f"what did the {color} {animal} find?", "chosen": "a little house.",
                            "rejected": "a wooden box.", "category": "reading", "source_group_id": animal}
                           for color, animal in (("blue", "fox"), ("red", "squirrel"))]
            evaluation = [{"prompt": f"what did the {color} {animal} find?", "chosen": "a little house.",
                           "rejected": "a wooden box.", "category": "reading", "source_group_id": animal}
                          for color, animal in (("blue", "wolf"), ("red", "hedgehog"))]
            for name, rows in (("sft", sft), ("preferences", preferences), ("evaluation", evaluation)):
                (instructions / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            post = root / "post"
            report = run("posttrain", full / "checkpoint", instructions, post, "--sft-epochs", "1",
                         "--dpo-epochs", "1", "--batch-size", "2", "--sft-learning-rate", "0.003",
                         "--dpo-learning-rate", "0.0001", "--eval-generate-tokens", "4")
            self.assertTrue(report["complete"])
            self.assertEqual(report["stages"]["sft"]["step"], 1)
            self.assertEqual(report["stages"]["dpo"]["step"], 1)
            self.assertEqual(report["stages"]["dpo"]["evaluation"]["overall"]["pairs"], 2)
            chat = run("generate", post / "dpo" / "checkpoint", "what did the blue wolf find?",
                       "--max-new-tokens", "4")
            self.assertEqual(chat["mode"], "chat")
            self.assertEqual(chat["stage"], "dpo")
            self.assertEqual(chat["checkpoint_digest"], report["stages"]["dpo"]["digest"])
            self.assertIn(chat["finish_reason"], ("eos", "length"))
