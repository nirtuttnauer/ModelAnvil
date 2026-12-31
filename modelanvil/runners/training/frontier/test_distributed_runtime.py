"""Real multi-process from-scratch pretraining runtime tests (require PyTorch; skipped without it)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.corpus_shards import byte_token_ids, write_corpus_shards
from modelanvil.runners.training.frontier.spec import ModelSpec, training_config

try:
    import torch
    TORCH = True
except ImportError:  # the default lightweight backend venv has no torch; run these under requirements.gpu.txt
    torch = None
    TORCH = False

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "frontier_distributed_pretrain.py"
TEXT = ("the quick brown fox jumps over the lazy dog.\n" * 60 + "pack my box with five dozen liquor jugs.\n" * 30) * 2
DENSE = {"schema_version": "modelanvil.frontier-architecture.v1", "attention": "gqa", "num_hidden_layers": 2,
         "hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
         "intermediate_size": 64, "vocab_size": 260, "max_position_embeddings": 64, "tie_word_embeddings": True,
         "ffn_activation": "swiglu"}


def setup_files(folder: Path, *, moe: bool = False, untied: bool = False, layers: int | None = None,
                shared: bool = False):
    corpus_dir = folder / "corpus"
    write_corpus_shards(byte_token_ids(TEXT), corpus_dir, shard_tokens=256, validation_fraction=0.15, name="dist-demo")
    if moe:
        config = training_config(ModelSpec(name="tiny-moe", layers=4, hidden=32, heads=4, kv_heads=2, head_dim=8,
                                           intermediate=64, vocab=260, context=512, experts=4, active_experts=1,
                                           expert_intermediate=24, shared_intermediate=24 if shared else 0,
                                           first_dense_layers=1, tied=True))
    else:
        config = dict(DENSE)
        if untied:
            config["tie_word_embeddings"] = False
        if layers is not None:
            config["num_hidden_layers"] = layers
    model_path = folder / "model-config.json"
    model_path.write_text(json.dumps(config))
    return model_path, corpus_dir / "manifest.json"


if TORCH:
    from modelanvil.runners.training.frontier.distributed import (
        GPT,
        RUNTIME_ID,
        model_config_digest,
        normalize_model_config,
    )

    class DistributedConfigTests(SimpleTestCase):
        def test_architecture_documents_normalise_for_dense_moe_and_model_specs(self):
            dense = normalize_model_config(DENSE)
            self.assertEqual((dense["layers"], dense["hidden"], dense["vocab"], dense["moe"]), (2, 32, 260, None))
            self.assertTrue(dense["tied"])
            from_spec = normalize_model_config(ModelSpec(layers=2, hidden=32, heads=4, kv_heads=2, head_dim=8,
                                                         intermediate=64, vocab=260, context=64, tied=True).__dict__)
            self.assertEqual(from_spec, dense)
            moe = normalize_model_config(training_config(ModelSpec(
                layers=4, hidden=32, heads=4, kv_heads=2, head_dim=8, intermediate=64, vocab=260, context=512,
                experts=4, active_experts=1, expert_intermediate=24, first_dense_layers=1, tied=True)))
            self.assertEqual(moe["moe"]["experts"], 4)
            self.assertEqual((moe["moe"]["moe_layers"], moe["moe"]["dense_layers"]), (3, 1))
            self.assertEqual(model_config_digest(dense), model_config_digest(from_spec))

        def test_unsupported_patterns_and_bad_shapes_are_refused_loudly(self):
            cases = [
                {**DENSE, "attention": "mla"}, {**DENSE, "mla": {"kv_lora_rank": 64}},
                {**DENSE, "linear_attention": {"kind": "mamba2"}}, {**DENSE, "sliding_window": 128, "local_attention_layers": 1},
                {**DENSE, "attention_pattern": "gl"}, {**DENSE, "mtp_modules": 1}, {**DENSE, "encoder_parameters": 5},
                {**DENSE, "attention_bias": True}, {**DENSE, "ffn_activation": "gelu"}, {**DENSE, "head_dim": 7},
                {**DENSE, "num_key_value_heads": 3}, {**DENSE, "num_hidden_layers": 0}, {**DENSE, "vocab_size": 2},
                {**DENSE, "tie_word_embeddings": "yes"}, {**DENSE, "qk_norm": 1}, "not-an-object",
                {**DENSE, "moe": {"num_experts": 1, "num_experts_per_token": 1, "expert_intermediate_size": 16}},
                {**DENSE, "moe": {"num_experts": 4, "num_experts_per_token": 2, "expert_intermediate_size": 16,
                                  "first_dense_layers": 2, "moe_layer_frequency": 1}, "intermediate_size": 64},
            ]
            for value in cases:
                with self.subTest(value=str(value)[:80]):
                    with self.assertRaises(ValueError):
                        normalize_model_config(value)

        def test_model_forward_and_moe_forward_produce_finite_logits(self):
            torch.manual_seed(0)
            config = normalize_model_config(DENSE)
            model = GPT(config)
            tokens = torch.tensor([[4, 5, 6, 7], [8, 9, 10, 11]])
            logits, auxiliary = model(tokens)
            self.assertEqual(tuple(logits.shape), (2, 4, 260))
            self.assertTrue(torch.isfinite(logits).all())
            self.assertEqual(float(auxiliary), 0.0)
            moe_config = normalize_model_config(training_config(ModelSpec(
                layers=4, hidden=32, heads=4, kv_heads=2, head_dim=8, intermediate=64, vocab=260, context=512,
                experts=4, active_experts=1, expert_intermediate=24, first_dense_layers=1, tied=True)))
            moe = GPT(moe_config)
            logits, auxiliary = moe(tokens)
            self.assertEqual(tuple(logits.shape), (2, 4, 260))
            self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(auxiliary))
            self.assertGreaterEqual(float(auxiliary), 0.0)
            self.assertGreater(sum(parameter.numel() for parameter in moe.parameters()),
                               sum(parameter.numel() for parameter in model.parameters()))

    class DistributedRunTests(SimpleTestCase):
        maxDiff = None

        def run_script(self, model_path, manifest, output, extra, expect=0, world="2"):
            completed = subprocess.run([sys.executable, str(SCRIPT), "--launcher", "spawn", "--world-size", str(world),
                                        "--model-config", str(model_path), "--corpus-manifest", str(manifest),
                                        "--output-dir", str(output), "--sequence-length", "16", "--micro-batch-size", "2",
                                        "--eval-every", "3", "--seed", "9", *extra],
                                       capture_output=True, text=True, timeout=300, cwd=str(ROOT))
            self.assertEqual(completed.returncode, expect, completed.stderr[-3000:])
            if expect == 0:
                return json.loads(completed.stdout[completed.stdout.index("{"):])
            return completed

        def test_ddp_and_fsdp_two_process_runs_train_from_scratch_on_shards(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work)
                results = {}
                for strategy in ("ddp", "fsdp"):
                    summary = self.run_script(model_path, manifest, work / strategy,
                                              ["--steps", "6", "--strategy", strategy, "--checkpoint-every", "3"])
                    results[strategy] = summary
                    self.assertEqual(summary["runtime"], RUNTIME_ID)
                    self.assertEqual(summary["world_size"], 2)
                    self.assertEqual(summary["strategy"], strategy)
                    self.assertEqual(summary["execution"]["status"], "executed_distributed_cpu")
                    self.assertEqual(summary["steps"], summary["ran_to_step"])
                    self.assertTrue(summary["complete"])
                    self.assertEqual(summary["tokens_processed"], summary["samples_seen"] * 16)
                    self.assertLess(summary["final_train_loss"], summary["initial_train_loss"] - 0.5)
                    self.assertLess(summary["final_validation_loss"], summary["initial_validation_loss"] - 0.3)
                    self.assertEqual(summary["checkpoint"]["step"], 6)
                    self.assertTrue(len(summary["checkpoint"]["digest"]) == 64)
                    checkpoint = work / strategy / "checkpoint"
                    metadata = json.loads((checkpoint / "metadata.json").read_text())
                    self.assertEqual(metadata["step"], 6)
                    self.assertEqual(metadata["strategy"], strategy)
                    self.assertEqual(metadata["world_size"], 2)
                    self.assertEqual(metadata["digest"], summary["checkpoint"]["digest"])
                    self.assertEqual(len(metadata["shards"]), 1 if strategy == "ddp" else 2)
                    for shard in metadata["shards"]:
                        self.assertTrue((checkpoint / shard["file"]).is_file())
                    self.assertTrue((work / strategy / "model.pt").is_file())
                    self.assertTrue((work / strategy / "metrics.json").is_file())
                self.assertAlmostEqual(results["ddp"]["final_train_loss"], results["fsdp"]["final_train_loss"], delta=1e-3)
                self.assertAlmostEqual(results["ddp"]["final_validation_loss"], results["fsdp"]["final_validation_loss"], delta=1e-3)
                self.assertEqual(results["fsdp"]["checkpoint"]["shards"], 2)
                self.assertEqual(results["ddp"]["checkpoint"]["shards"], 1)

        def test_fsdp_sharded_checkpoint_resume_is_bit_exact_and_tamper_evident(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work)
                full = self.run_script(model_path, manifest, work / "full",
                                       ["--steps", "8", "--strategy", "fsdp", "--checkpoint-every", "4"])
                part = self.run_script(model_path, manifest, work / "part",
                                       ["--steps", "8", "--stop-after", "4", "--strategy", "fsdp", "--checkpoint-every", "4"])
                self.assertFalse(part["complete"])
                self.assertEqual(part["checkpoint"]["step"], 4)
                resumed = self.run_script(model_path, manifest, work / "resumed",
                                          ["--steps", "8", "--strategy", "fsdp", "--checkpoint-every", "8",
                                           "--resume", str(work / "part" / "checkpoint")])
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["start_step"], 4)
                self.assertEqual(resumed["complete"], True)
                self.assertEqual(resumed["final_train_loss"], full["final_train_loss"])
                self.assertEqual(resumed["final_validation_loss"], full["final_validation_loss"])
                self.assertEqual(resumed["checkpoint"]["digest"], full["checkpoint"]["digest"])
                metadata = json.loads((work / "resumed" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual(metadata["digest"], full["checkpoint"]["digest"])
                # A changed shard is refused on resume.
                tampered = work / "tampered"
                shutil.copytree(work / "part" / "checkpoint", tampered)
                shard = tampered / "rank-0.pt"
                data = bytearray(shard.read_bytes())
                data[len(data) // 2] ^= 0xFF
                shard.write_bytes(bytes(data))
                failed = self.run_script(model_path, manifest, work / "bad",
                                         ["--steps", "8", "--strategy", "fsdp", "--resume", str(tampered)], expect=1)
                self.assertIn("checksum", failed.stderr.lower())

        def test_moe_model_trains_distributed_in_all_strategies(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work, moe=True)
                for strategy, extra in (("ddp", []), ("fsdp", []), ("tensor", ["--tp-size", "2"]),
                                        ("context", ["--cp-size", "2"])):
                    summary = self.run_script(model_path, manifest, work / strategy,
                                              ["--steps", "4", "--strategy", strategy, "--checkpoint-every", "4", *extra])
                    self.assertEqual(summary["model_config"]["moe"]["experts"], 4)
                    self.assertEqual(summary["parameter_count"], 55072)
                    self.assertLess(summary["final_train_loss"], summary["initial_train_loss"] - 0.3)
                    self.assertEqual(summary["checkpoint"]["step"], 4)
                    self.assertTrue(summary["execution"]["status"].startswith("executed_distributed"))

        def test_tensor_parallel_matches_single_process_and_combines_with_data_parallel(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work)
                single = self.run_script(model_path, manifest, work / "single",
                                         ["--steps", "4", "--strategy", "ddp"], expect=0, world=1)
                tp = self.run_script(model_path, manifest, work / "tp",
                                     ["--steps", "4", "--strategy", "tensor", "--tp-size", "2", "--checkpoint-every", "4"])
                self.assertEqual((single["world_size"], single["tp_size"], single["dp_size"]), (1, 1, 1))
                self.assertEqual((tp["world_size"], tp["tp_size"], tp["dp_size"]), (2, 2, 1))
                self.assertEqual(tp["parameter_count"], single["parameter_count"])
                self.assertEqual(tp["tokens_processed"], 128)
                self.assertAlmostEqual(tp["initial_train_loss"], single["initial_train_loss"], delta=1e-5)
                self.assertAlmostEqual(tp["final_train_loss"], single["final_train_loss"], delta=5e-3)
                self.assertAlmostEqual(tp["final_validation_loss"], single["final_validation_loss"], delta=5e-3)
                self.assertLess(tp["final_train_loss"], tp["initial_train_loss"] - 0.5)
                self.assertEqual(tp["checkpoint"]["shards"], 2)
                metadata = json.loads((work / "tp" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((metadata["strategy"], metadata["tp_size"], metadata["dp_size"]), ("tensor", 2, 1))
                self.assertEqual(len(metadata["shards"]), 2)
                hybrid = self.run_script(model_path, manifest, work / "hybrid",
                                         ["--steps", "3", "--strategy", "tensor", "--tp-size", "2", "--checkpoint-every", "3"],
                                         expect=0, world="4")
                self.assertEqual((hybrid["world_size"], hybrid["tp_size"], hybrid["dp_size"]), (4, 2, 2))
                self.assertEqual(hybrid["parameter_count"], single["parameter_count"])
                self.assertEqual(hybrid["global_batch_samples"], 4)
                self.assertEqual(hybrid["tokens_processed"], 3 * 4 * 16)
                self.assertLess(hybrid["final_train_loss"], hybrid["initial_train_loss"])
                self.assertEqual(hybrid["checkpoint"]["shards"], 4)
                hybrid_meta = json.loads((work / "hybrid" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((hybrid_meta["tp_size"], hybrid_meta["dp_size"], len(hybrid_meta["shards"])), (2, 2, 4))

        def test_tensor_parallel_checkpoint_resume_is_bit_exact_and_checks_tp_size(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work)
                full = self.run_script(model_path, manifest, work / "full",
                                       ["--steps", "4", "--strategy", "tensor", "--tp-size", "2",
                                        "--eval-every", "0", "--seed", "3", "--checkpoint-every", "4"])
                part = self.run_script(model_path, manifest, work / "part",
                                       ["--steps", "4", "--stop-after", "2", "--strategy", "tensor", "--tp-size", "2",
                                        "--eval-every", "0", "--seed", "3", "--checkpoint-every", "2"])
                self.assertFalse(part["complete"])
                resumed = self.run_script(model_path, manifest, work / "resumed",
                                          ["--steps", "4", "--strategy", "tensor", "--tp-size", "2",
                                           "--eval-every", "0", "--seed", "3", "--checkpoint-every", "4",
                                           "--resume", str(work / "part" / "checkpoint")])
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["start_step"], 2)
                self.assertEqual(resumed["final_train_loss"], full["final_train_loss"])
                self.assertEqual(resumed["final_validation_loss"], full["final_validation_loss"])
                self.assertEqual(resumed["checkpoint"]["digest"], full["checkpoint"]["digest"])
                wide = work / "wide-config.json"
                wide.write_text(json.dumps({**DENSE, "num_key_value_heads": 4}))
                self.run_script(wide, manifest, work / "wide",
                                ["--steps", "1", "--strategy", "tensor", "--tp-size", "2", "--eval-every", "0",
                                 "--checkpoint-every", "1"], expect=0, world="4")
                mismatch = self.run_script(wide, manifest, work / "mismatch",
                                           ["--steps", "2", "--strategy", "tensor", "--tp-size", "4",
                                            "--resume", str(work / "wide" / "checkpoint")], expect=1, world="4")
                self.assertIn("tensor-parallel size does not match", mismatch.stderr)

        def test_context_parallel_matches_single_process_and_combines_with_data_parallel(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work)
                single = self.run_script(model_path, manifest, work / "single",
                                         ["--steps", "4", "--strategy", "ddp"], expect=0, world=1)
                cp = self.run_script(model_path, manifest, work / "cp",
                                     ["--steps", "4", "--strategy", "context", "--cp-size", "2", "--checkpoint-every", "4"])
                self.assertEqual((cp["world_size"], cp["cp_size"], cp["dp_size"], cp["tp_size"]), (2, 2, 1, 1))
                self.assertEqual(cp["parameter_count"], single["parameter_count"])
                self.assertEqual(cp["tokens_processed"], 128)
                self.assertAlmostEqual(cp["initial_train_loss"], single["initial_train_loss"], delta=1e-5)
                self.assertAlmostEqual(cp["final_train_loss"], single["final_train_loss"], delta=5e-3)
                self.assertAlmostEqual(cp["final_validation_loss"], single["final_validation_loss"], delta=5e-3)
                self.assertLess(cp["final_train_loss"], cp["initial_train_loss"] - 0.5)
                self.assertEqual(cp["checkpoint"]["shards"], 1)
                metadata = json.loads((work / "cp" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((metadata["strategy"], metadata["cp_size"], metadata["dp_size"]), ("context", 2, 1))
                self.assertEqual(len(metadata["shards"]), 1)
                hybrid = self.run_script(model_path, manifest, work / "hybrid",
                                         ["--steps", "3", "--strategy", "context", "--cp-size", "2", "--checkpoint-every", "3"],
                                         expect=0, world="4")
                self.assertEqual((hybrid["world_size"], hybrid["cp_size"], hybrid["dp_size"]), (4, 2, 2))
                self.assertEqual(hybrid["parameter_count"], single["parameter_count"])
                self.assertEqual(hybrid["global_batch_samples"], 4)
                self.assertEqual(hybrid["tokens_processed"], 3 * 4 * 16)
                self.assertLess(hybrid["final_train_loss"], hybrid["initial_train_loss"])
                self.assertEqual(hybrid["checkpoint"]["shards"], 1)
                hybrid_meta = json.loads((work / "hybrid" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((hybrid_meta["strategy"], hybrid_meta["cp_size"], hybrid_meta["dp_size"],
                                  len(hybrid_meta["shards"])), ("context", 2, 2, 1))

        def test_context_parallel_resume_is_bit_exact_and_checks_cp_size(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work)
                full = self.run_script(model_path, manifest, work / "full",
                                       ["--steps", "4", "--strategy", "context", "--cp-size", "2",
                                        "--eval-every", "0", "--seed", "3", "--checkpoint-every", "4"])
                part = self.run_script(model_path, manifest, work / "part",
                                       ["--steps", "4", "--stop-after", "2", "--strategy", "context", "--cp-size", "2",
                                        "--eval-every", "0", "--seed", "3", "--checkpoint-every", "2"])
                self.assertFalse(part["complete"])
                resumed = self.run_script(model_path, manifest, work / "resumed",
                                          ["--steps", "4", "--strategy", "context", "--cp-size", "2",
                                           "--eval-every", "0", "--seed", "3", "--checkpoint-every", "4",
                                           "--resume", str(work / "part" / "checkpoint")])
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["start_step"], 2)
                self.assertEqual(resumed["final_train_loss"], full["final_train_loss"])
                self.assertEqual(resumed["final_validation_loss"], full["final_validation_loss"])
                self.assertEqual(resumed["checkpoint"]["digest"], full["checkpoint"]["digest"])
                self.run_script(model_path, manifest, work / "cp2",
                                ["--steps", "1", "--strategy", "context", "--cp-size", "2",
                                 "--eval-every", "0", "--checkpoint-every", "1"], expect=0, world="4")
                mismatch = self.run_script(model_path, manifest, work / "cp4",
                                           ["--steps", "2", "--strategy", "context", "--cp-size", "4",
                                            "--eval-every", "0", "--resume", str(work / "cp2" / "checkpoint")],
                                           expect=1, world="4")
                self.assertIn("context-parallel size does not match", mismatch.stderr)

        def test_pipeline_parallel_matches_single_process_and_combines_with_data_parallel(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work, untied=True)
                single = self.run_script(model_path, manifest, work / "single",
                                         ["--steps", "4", "--strategy", "ddp", "--gradient-accumulation-steps", "2"],
                                         expect=0, world=1)
                pipe = self.run_script(model_path, manifest, work / "pipe",
                                       ["--steps", "4", "--strategy", "pipeline", "--pp-size", "2",
                                        "--gradient-accumulation-steps", "2", "--checkpoint-every", "4"])
                self.assertEqual((pipe["world_size"], pipe["pp_size"], pipe["dp_size"], pipe["tp_size"]), (2, 2, 1, 1))
                self.assertEqual(pipe["parameter_count"], single["parameter_count"])
                self.assertEqual(pipe["tokens_processed"], 256)
                self.assertAlmostEqual(pipe["final_train_loss"], single["final_train_loss"], delta=5e-3)
                self.assertAlmostEqual(pipe["final_validation_loss"], single["final_validation_loss"], delta=5e-3)
                self.assertLess(pipe["final_train_loss"], pipe["initial_train_loss"] - 0.5)
                self.assertEqual(pipe["checkpoint"]["shards"], 2)
                self.assertTrue(pipe["execution"]["status"].startswith("executed_distributed"))
                metadata = json.loads((work / "pipe" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((metadata["strategy"], metadata["pp_size"], metadata["dp_size"]), ("pipeline", 2, 1))
                self.assertEqual(len(metadata["shards"]), 2)
                self.assertTrue((work / "pipe" / "model-rank-0.pt").is_file())
                self.assertTrue((work / "pipe" / "model-rank-1.pt").is_file())
                self.assertFalse((work / "pipe" / "model.pt").exists())
                hybrid = self.run_script(model_path, manifest, work / "hybrid",
                                         ["--steps", "3", "--strategy", "pipeline", "--pp-size", "2",
                                          "--gradient-accumulation-steps", "2", "--checkpoint-every", "3"],
                                         expect=0, world="4")
                self.assertEqual((hybrid["world_size"], hybrid["pp_size"], hybrid["dp_size"]), (4, 2, 2))
                self.assertEqual(hybrid["parameter_count"], single["parameter_count"])
                self.assertEqual(hybrid["global_batch_samples"], 8)
                self.assertEqual(hybrid["tokens_processed"], 3 * 8 * 16)
                self.assertLess(hybrid["final_train_loss"], hybrid["initial_train_loss"])
                self.assertEqual(hybrid["checkpoint"]["shards"], 4)
                hybrid_meta = json.loads((work / "hybrid" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((hybrid_meta["strategy"], hybrid_meta["pp_size"], hybrid_meta["dp_size"],
                                  len(hybrid_meta["shards"])), ("pipeline", 2, 2, 4))
                for rank in range(4):
                    self.assertTrue((work / "hybrid" / f"model-rank-{rank}.pt").is_file())

        def test_pipeline_checkpoint_resume_is_bit_exact_and_checks_pp_size(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work, untied=True)
                full = self.run_script(model_path, manifest, work / "full",
                                       ["--steps", "4", "--strategy", "pipeline", "--pp-size", "2",
                                        "--gradient-accumulation-steps", "2", "--eval-every", "0",
                                        "--seed", "3", "--checkpoint-every", "4"])
                part = self.run_script(model_path, manifest, work / "part",
                                       ["--steps", "4", "--stop-after", "2", "--strategy", "pipeline", "--pp-size", "2",
                                        "--gradient-accumulation-steps", "2", "--eval-every", "0",
                                        "--seed", "3", "--checkpoint-every", "2"])
                self.assertFalse(part["complete"])
                resumed = self.run_script(model_path, manifest, work / "resumed",
                                          ["--steps", "4", "--strategy", "pipeline", "--pp-size", "2",
                                           "--gradient-accumulation-steps", "2", "--eval-every", "0",
                                           "--seed", "3", "--checkpoint-every", "4",
                                           "--resume", str(work / "part" / "checkpoint")])
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["start_step"], 2)
                self.assertEqual(resumed["final_train_loss"], full["final_train_loss"])
                self.assertEqual(resumed["final_validation_loss"], full["final_validation_loss"])
                self.assertEqual(resumed["checkpoint"]["digest"], full["checkpoint"]["digest"])
                wide = work / "wide-config.json"
                wide.write_text(json.dumps({**DENSE, "tie_word_embeddings": False, "num_hidden_layers": 4}))
                self.run_script(wide, manifest, work / "pp2",
                                ["--steps", "1", "--strategy", "pipeline", "--pp-size", "2",
                                 "--eval-every", "0", "--checkpoint-every", "1"], expect=0, world="4")
                mismatch = self.run_script(wide, manifest, work / "pp4",
                                           ["--steps", "2", "--strategy", "pipeline", "--pp-size", "4",
                                            "--eval-every", "0", "--resume", str(work / "pp2" / "checkpoint")],
                                           expect=1, world="4")
                self.assertIn("pipeline-parallel size does not match", mismatch.stderr)

        def test_expert_parallel_matches_single_process_and_combines_with_data_parallel(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                moe_path, manifest = setup_files(work, moe=True)
                single = self.run_script(moe_path, manifest, work / "single",
                                         ["--steps", "4", "--strategy", "ddp"], expect=0, world=1)
                expert = self.run_script(moe_path, manifest, work / "expert",
                                         ["--steps", "4", "--strategy", "expert", "--ep-size", "2",
                                          "--checkpoint-every", "4"])
                self.assertEqual((expert["world_size"], expert["ep_size"], expert["dp_size"], expert["tp_size"]),
                                 (2, 2, 1, 1))
                self.assertEqual(expert["parameter_count"], single["parameter_count"])
                self.assertEqual(expert["tokens_processed"], 128)
                self.assertEqual(expert["initial_train_loss"], single["initial_train_loss"])
                self.assertAlmostEqual(expert["final_train_loss"], single["final_train_loss"], delta=5e-4)
                self.assertAlmostEqual(expert["final_validation_loss"], single["final_validation_loss"], delta=5e-4)
                self.assertLess(expert["final_train_loss"], expert["initial_train_loss"] - 0.5)
                self.assertEqual(expert["checkpoint"]["shards"], 2)
                self.assertTrue(expert["execution"]["status"].startswith("executed_distributed"))
                metadata = json.loads((work / "expert" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((metadata["strategy"], metadata["ep_size"], metadata["dp_size"]), ("expert", 2, 1))
                self.assertEqual(len(metadata["shards"]), 2)
                hybrid = self.run_script(moe_path, manifest, work / "hybrid",
                                         ["--steps", "3", "--strategy", "expert", "--ep-size", "2",
                                          "--gradient-accumulation-steps", "2", "--checkpoint-every", "3"],
                                         expect=0, world="4")
                self.assertEqual((hybrid["world_size"], hybrid["ep_size"], hybrid["dp_size"]), (4, 2, 2))
                self.assertEqual(hybrid["parameter_count"], single["parameter_count"])
                self.assertEqual(hybrid["global_batch_samples"], 8)
                self.assertEqual(hybrid["tokens_processed"], 3 * 8 * 16)
                self.assertLess(hybrid["final_train_loss"], hybrid["initial_train_loss"])
                self.assertEqual(hybrid["checkpoint"]["shards"], 4)
                hybrid_meta = json.loads((work / "hybrid" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((hybrid_meta["strategy"], hybrid_meta["ep_size"], hybrid_meta["dp_size"],
                                  len(hybrid_meta["shards"])), ("expert", 2, 2, 4))
                shared_path, _ = setup_files(work / "shared", moe=True, shared=True)
                shared_single = self.run_script(shared_path, manifest, work / "shared-single",
                                                ["--steps", "4", "--strategy", "ddp"], expect=0, world=1)
                shared_expert = self.run_script(shared_path, manifest, work / "shared-expert",
                                                ["--steps", "4", "--strategy", "expert", "--ep-size", "2"])
                self.assertEqual(shared_expert["parameter_count"], shared_single["parameter_count"])
                self.assertEqual(shared_expert["parameter_count"], 61_984)
                self.assertAlmostEqual(shared_expert["final_train_loss"], shared_single["final_train_loss"], delta=5e-4)
                self.assertAlmostEqual(shared_expert["final_validation_loss"], shared_single["final_validation_loss"],
                                       delta=5e-4)

        def test_expert_parallel_checkpoint_resume_is_bit_exact_and_checks_ep_size(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work, moe=True)
                full = self.run_script(model_path, manifest, work / "full",
                                       ["--steps", "4", "--strategy", "expert", "--ep-size", "2",
                                        "--eval-every", "0", "--seed", "3", "--checkpoint-every", "4"])
                part = self.run_script(model_path, manifest, work / "part",
                                       ["--steps", "4", "--stop-after", "2", "--strategy", "expert", "--ep-size", "2",
                                        "--eval-every", "0", "--seed", "3", "--checkpoint-every", "2"])
                self.assertFalse(part["complete"])
                resumed = self.run_script(model_path, manifest, work / "resumed",
                                          ["--steps", "4", "--strategy", "expert", "--ep-size", "2",
                                           "--eval-every", "0", "--seed", "3", "--checkpoint-every", "4",
                                           "--resume", str(work / "part" / "checkpoint")])
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["start_step"], 2)
                self.assertEqual(resumed["final_train_loss"], full["final_train_loss"])
                self.assertEqual(resumed["final_validation_loss"], full["final_validation_loss"])
                full_payload = torch.load(work / "full" / "checkpoint" / "rank-0.pt", map_location="cpu", weights_only=True)
                resumed_payload = torch.load(work / "resumed" / "checkpoint" / "rank-0.pt", map_location="cpu",
                                             weights_only=True)
                self.assertEqual(full_payload["model"].keys(), resumed_payload["model"].keys())
                for name, tensor in full_payload["model"].items():
                    self.assertTrue(torch.equal(tensor, resumed_payload["model"][name]), name)
                self.run_script(model_path, manifest, work / "ep2",
                                ["--steps", "1", "--strategy", "expert", "--ep-size", "2",
                                 "--eval-every", "0", "--checkpoint-every", "1"], expect=0, world="4")
                mismatch = self.run_script(model_path, manifest, work / "ep4",
                                           ["--steps", "2", "--strategy", "expert", "--ep-size", "4",
                                            "--eval-every", "0", "--resume", str(work / "ep2" / "checkpoint")],
                                           expect=1, world="4")
                self.assertIn("expert-parallel size does not match", mismatch.stderr)

        def test_pipeline_parallel_tied_and_moe_models_match_single_process(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                tied_path, manifest = setup_files(work)
                tied_single = self.run_script(tied_path, manifest, work / "tied-single",
                                              ["--steps", "4", "--strategy", "ddp", "--gradient-accumulation-steps", "2",
                                               "--eval-every", "4"], expect=0, world=1)
                tied_pipe = self.run_script(tied_path, manifest, work / "tied-pipe",
                                            ["--steps", "4", "--strategy", "pipeline", "--pp-size", "2",
                                             "--gradient-accumulation-steps", "2", "--eval-every", "4",
                                             "--checkpoint-every", "4"])
                self.assertEqual(tied_pipe["parameter_count"], tied_single["parameter_count"])
                self.assertEqual(tied_pipe["parameter_count"], 26_912)
                self.assertAlmostEqual(tied_pipe["final_train_loss"], tied_single["final_train_loss"], delta=5e-3)
                self.assertAlmostEqual(tied_pipe["final_validation_loss"], tied_single["final_validation_loss"], delta=5e-3)
                self.assertEqual(tied_pipe["checkpoint"]["shards"], 2)
                moe_path, _ = setup_files(work / "moe", moe=True)
                moe_single = self.run_script(moe_path, manifest, work / "moe-single",
                                             ["--steps", "4", "--strategy", "ddp", "--gradient-accumulation-steps", "2",
                                              "--eval-every", "4"], expect=0, world=1)
                moe_pipe = self.run_script(moe_path, manifest, work / "moe-pipe",
                                           ["--steps", "4", "--strategy", "pipeline", "--pp-size", "2",
                                            "--gradient-accumulation-steps", "2", "--eval-every", "4",
                                            "--checkpoint-every", "4"])
                self.assertEqual(moe_pipe["parameter_count"], moe_single["parameter_count"])
                self.assertEqual(moe_pipe["parameter_count"], 55_072)
                self.assertAlmostEqual(moe_pipe["final_train_loss"], moe_single["final_train_loss"], delta=5e-3)
                self.assertAlmostEqual(moe_pipe["final_validation_loss"], moe_single["final_validation_loss"], delta=5e-3)
                self.assertLess(moe_pipe["final_train_loss"], moe_pipe["initial_train_loss"] - 0.3)
                self.assertEqual(moe_pipe["checkpoint"]["shards"], 2)

        def test_expert_tensor_combination_matches_single_process_and_resumes(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work, moe=True, shared=True)
                single = self.run_script(model_path, manifest, work / "single",
                                         ["--steps", "4", "--strategy", "ddp", "--gradient-accumulation-steps", "2",
                                          "--eval-every", "4", "--seed", "9"], expect=0, world=1)
                common = ["--steps", "4", "--strategy", "expert", "--ep-size", "2", "--tp-size", "2",
                          "--gradient-accumulation-steps", "2", "--eval-every", "4", "--seed", "9",
                          "--checkpoint-every", "4"]
                combo = self.run_script(model_path, manifest, work / "combo", common, expect=0, world="4")
                self.assertEqual((combo["world_size"], combo["ep_size"], combo["tp_size"], combo["dp_size"]),
                                 (4, 2, 2, 1))
                self.assertEqual(combo["parameter_count"], single["parameter_count"])
                self.assertEqual(combo["parameter_count"], 61_984)
                self.assertAlmostEqual(combo["final_train_loss"], single["final_train_loss"], delta=5e-3)
                self.assertAlmostEqual(combo["final_validation_loss"], single["final_validation_loss"], delta=5e-3)
                self.assertEqual(combo["checkpoint"]["shards"], 4)
                metadata = json.loads((work / "combo" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((metadata["strategy"], metadata["ep_size"], metadata["tp_size"],
                                  metadata["dp_size"], len(metadata["shards"])), ("expert", 2, 2, 1, 4))
                for rank in range(4):
                    self.assertTrue((work / "combo" / "checkpoint" / f"rank-{rank}.pt").is_file())
                part = self.run_script(model_path, manifest, work / "part",
                                       ["--steps", "4", "--stop-after", "2", "--strategy", "expert", "--ep-size", "2",
                                        "--tp-size", "2", "--gradient-accumulation-steps", "2", "--eval-every", "0",
                                        "--seed", "9", "--checkpoint-every", "2"], expect=0, world="4")
                self.assertFalse(part["complete"])
                resumed = self.run_script(model_path, manifest, work / "resumed",
                                          ["--steps", "4", "--strategy", "expert", "--ep-size", "2", "--tp-size", "2",
                                           "--gradient-accumulation-steps", "2", "--eval-every", "0", "--seed", "9",
                                           "--checkpoint-every", "4", "--resume", str(work / "part" / "checkpoint")],
                                          expect=0, world="4")
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["start_step"], 2)
                self.assertTrue(resumed["complete"])
                self.assertEqual(resumed["final_train_loss"], combo["final_train_loss"])
                self.assertEqual(resumed["final_validation_loss"], combo["final_validation_loss"])
                self.assertEqual(resumed["checkpoint"]["shards"], 4)
                bad_world = self.run_script(model_path, manifest, work / "bad-world",
                                            ["--steps", "1", "--strategy", "expert", "--ep-size", "2",
                                             "--tp-size", "2"], expect=1, world="3")
                self.assertIn("divisible by ep_size * tp_size", bad_world.stderr)

        def test_context_tensor_combination_matches_single_process_and_resumes(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work)
                single = self.run_script(model_path, manifest, work / "single",
                                         ["--steps", "4", "--strategy", "ddp", "--gradient-accumulation-steps", "2",
                                          "--eval-every", "4", "--seed", "9"], expect=0, world=1)
                common = ["--steps", "4", "--strategy", "context", "--cp-size", "2", "--tp-size", "2",
                          "--gradient-accumulation-steps", "2", "--eval-every", "4", "--seed", "9",
                          "--checkpoint-every", "4"]
                combo = self.run_script(model_path, manifest, work / "combo", common, expect=0, world="4")
                self.assertEqual((combo["world_size"], combo["tp_size"], combo["cp_size"], combo["dp_size"]),
                                 (4, 2, 2, 1))
                self.assertEqual(combo["parameter_count"], single["parameter_count"])
                self.assertEqual(combo["parameter_count"], 26_912)
                self.assertAlmostEqual(combo["final_train_loss"], single["final_train_loss"], delta=5e-3)
                self.assertAlmostEqual(combo["final_validation_loss"], single["final_validation_loss"], delta=5e-3)
                self.assertEqual(combo["checkpoint"]["shards"], 4)
                metadata = json.loads((work / "combo" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((metadata["strategy"], metadata["tp_size"], metadata["cp_size"],
                                  metadata["dp_size"], len(metadata["shards"])), ("context", 2, 2, 1, 4))
                for rank in range(4):
                    self.assertTrue((work / "combo" / "checkpoint" / f"rank-{rank}.pt").is_file())
                part = self.run_script(model_path, manifest, work / "part",
                                       ["--steps", "4", "--stop-after", "2", "--strategy", "context",
                                        "--cp-size", "2", "--tp-size", "2", "--gradient-accumulation-steps", "2",
                                        "--eval-every", "0", "--seed", "9", "--checkpoint-every", "2"],
                                       expect=0, world="4")
                self.assertFalse(part["complete"])
                resumed = self.run_script(model_path, manifest, work / "resumed",
                                          ["--steps", "4", "--strategy", "context", "--cp-size", "2",
                                           "--tp-size", "2", "--gradient-accumulation-steps", "2",
                                           "--eval-every", "0", "--seed", "9", "--checkpoint-every", "4",
                                           "--resume", str(work / "part" / "checkpoint")], expect=0, world="4")
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["start_step"], 2)
                self.assertTrue(resumed["complete"])
                self.assertEqual(resumed["final_train_loss"], combo["final_train_loss"])
                self.assertEqual(resumed["final_validation_loss"], combo["final_validation_loss"])
                self.assertEqual(resumed["checkpoint"]["shards"], 4)
                moe_path, _ = setup_files(work / "moe", moe=True)
                moe_single = self.run_script(moe_path, manifest, work / "moe-single",
                                             ["--steps", "4", "--strategy", "ddp", "--gradient-accumulation-steps", "2",
                                              "--eval-every", "4", "--seed", "9"], expect=0, world=1)
                moe_combo = self.run_script(moe_path, manifest, work / "moe-combo",
                                            ["--steps", "4", "--strategy", "context", "--cp-size", "2",
                                             "--tp-size", "2", "--gradient-accumulation-steps", "2",
                                             "--eval-every", "4", "--seed", "9", "--checkpoint-every", "4"],
                                            expect=0, world="4")
                self.assertEqual(moe_combo["parameter_count"], moe_single["parameter_count"])
                self.assertEqual(moe_combo["parameter_count"], 55_072)
                self.assertAlmostEqual(moe_combo["final_train_loss"], moe_single["final_train_loss"], delta=1e-2)
                self.assertAlmostEqual(moe_combo["final_validation_loss"], moe_single["final_validation_loss"], delta=1e-2)
                self.assertEqual(moe_combo["checkpoint"]["shards"], 4)
                bad_world = self.run_script(model_path, manifest, work / "bad-world",
                                            ["--steps", "1", "--strategy", "context", "--cp-size", "2",
                                             "--tp-size", "2"], expect=1, world="3")
                self.assertIn("divisible by cp_size * tp_size", bad_world.stderr)

        def test_tensor_pipeline_combination_matches_single_process_gpipe_and_1f1b(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work)
                single = self.run_script(model_path, manifest, work / "single",
                                         ["--steps", "4", "--strategy", "ddp", "--gradient-accumulation-steps", "2",
                                          "--eval-every", "4", "--seed", "9"], expect=0, world=1)
                common = ["--steps", "4", "--strategy", "pipeline", "--pp-size", "2", "--tp-size", "2",
                          "--gradient-accumulation-steps", "2", "--eval-every", "4", "--seed", "9",
                          "--checkpoint-every", "4"]
                gpipe = self.run_script(model_path, manifest, work / "gpipe",
                                        [*common, "--pipeline-schedule", "gpipe"], expect=0, world="4")
                one = self.run_script(model_path, manifest, work / "one",
                                      [*common, "--pipeline-schedule", "1f1b"], expect=0, world="4")
                for result in (gpipe, one):
                    self.assertEqual((result["world_size"], result["tp_size"], result["pp_size"], result["dp_size"]),
                                     (4, 2, 2, 1))
                    self.assertEqual(result["parameter_count"], single["parameter_count"])
                    self.assertEqual(result["parameter_count"], 26_912)
                    self.assertAlmostEqual(result["final_train_loss"], single["final_train_loss"], delta=5e-3)
                    self.assertAlmostEqual(result["final_validation_loss"], single["final_validation_loss"], delta=5e-3)
                    self.assertEqual(result["checkpoint"]["shards"], 4)
                self.assertEqual(one["final_train_loss"], gpipe["final_train_loss"])
                self.assertEqual(one["checkpoint"]["digest"], gpipe["checkpoint"]["digest"])
                metadata = json.loads((work / "gpipe" / "checkpoint" / "metadata.json").read_text())
                self.assertEqual((metadata["strategy"], metadata["tp_size"], metadata["pp_size"], metadata["dp_size"],
                                  len(metadata["shards"])), ("pipeline", 2, 2, 1, 4))
                for rank in range(4):
                    self.assertTrue((work / "gpipe" / f"model-rank-{rank}.pt").is_file())
                moe_path, _ = setup_files(work / "moe", moe=True)
                moe_single = self.run_script(moe_path, manifest, work / "moe-single",
                                             ["--steps", "2", "--strategy", "ddp", "--gradient-accumulation-steps", "2",
                                              "--eval-every", "2", "--seed", "5"], expect=0, world=1)
                moe_combo = self.run_script(moe_path, manifest, work / "moe-combo",
                                            ["--steps", "2", "--strategy", "pipeline", "--pp-size", "2", "--tp-size", "2",
                                             "--gradient-accumulation-steps", "2", "--eval-every", "2", "--seed", "5",
                                             "--checkpoint-every", "2"], expect=0, world="4")
                self.assertEqual(moe_combo["parameter_count"], moe_single["parameter_count"])
                self.assertEqual(moe_combo["parameter_count"], 55_072)
                self.assertAlmostEqual(moe_combo["final_train_loss"], moe_single["final_train_loss"], delta=1e-3)
                self.assertAlmostEqual(moe_combo["final_validation_loss"], moe_single["final_validation_loss"], delta=1e-3)
                self.assertEqual(moe_combo["checkpoint"]["shards"], 4)
                bad_world = self.run_script(model_path, manifest, work / "bad-world",
                                            ["--steps", "1", "--strategy", "pipeline", "--pp-size", "2",
                                             "--tp-size", "2"], expect=1, world="3")
                self.assertIn("divisible by pp_size * tp_size", bad_world.stderr)

        def test_pipeline_1f1b_schedule_matches_gpipe_for_dense_pp3_and_tied_moe(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work, untied=True)
                common = ["--steps", "4", "--strategy", "pipeline", "--pp-size", "2",
                          "--gradient-accumulation-steps", "4", "--eval-every", "4", "--seed", "9",
                          "--checkpoint-every", "4"]
                gpipe = self.run_script(model_path, manifest, work / "gpipe",
                                        [*common, "--pipeline-schedule", "gpipe"])
                one = self.run_script(model_path, manifest, work / "one",
                                      [*common, "--pipeline-schedule", "1f1b"])
                self.assertEqual((gpipe["pipeline_schedule"], one["pipeline_schedule"]), ("gpipe", "1f1b"))
                self.assertEqual(one["final_train_loss"], gpipe["final_train_loss"])
                self.assertEqual(one["final_validation_loss"], gpipe["final_validation_loss"])
                self.assertEqual(one["checkpoint"]["digest"], gpipe["checkpoint"]["digest"])
                self.assertEqual(one["tokens_processed"], 4 * 8 * 16)
                layers3 = work / "layers3.json"
                layers3.write_text(json.dumps({**DENSE, "tie_word_embeddings": False, "num_hidden_layers": 3}))
                pp3_common = ["--steps", "2", "--strategy", "pipeline", "--pp-size", "3",
                              "--gradient-accumulation-steps", "5", "--eval-every", "2", "--seed", "5",
                              "--checkpoint-every", "2"]
                pp3_gpipe = self.run_script(layers3, manifest, work / "pp3-gpipe",
                                            [*pp3_common, "--pipeline-schedule", "gpipe"], expect=0, world="3")
                pp3_one = self.run_script(layers3, manifest, work / "pp3-one",
                                          [*pp3_common, "--pipeline-schedule", "1f1b"], expect=0, world="3")
                self.assertEqual(pp3_one["final_train_loss"], pp3_gpipe["final_train_loss"])
                self.assertEqual(pp3_one["final_validation_loss"], pp3_gpipe["final_validation_loss"])
                self.assertEqual(pp3_one["checkpoint"]["digest"], pp3_gpipe["checkpoint"]["digest"])
                moe_path, _ = setup_files(work / "moe", moe=True)
                moe_common = ["--steps", "3", "--strategy", "pipeline", "--pp-size", "2",
                              "--gradient-accumulation-steps", "2", "--eval-every", "3", "--seed", "5",
                              "--checkpoint-every", "3"]
                moe_gpipe = self.run_script(moe_path, manifest, work / "moe-gpipe",
                                            [*moe_common, "--pipeline-schedule", "gpipe"])
                moe_one = self.run_script(moe_path, manifest, work / "moe-one",
                                          [*moe_common, "--pipeline-schedule", "1f1b"])
                self.assertEqual(moe_one["parameter_count"], moe_gpipe["parameter_count"])
                self.assertEqual(moe_one["final_train_loss"], moe_gpipe["final_train_loss"])
                self.assertEqual(moe_one["final_validation_loss"], moe_gpipe["final_validation_loss"])
                self.assertEqual(moe_one["checkpoint"]["digest"], moe_gpipe["checkpoint"]["digest"])

        def test_checkpoint_resharding_round_trip_and_cross_world_resume(self):
            from modelanvil.runners.training.frontier.checkpoint_reshard import reshard_checkpoint
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work)
                full = self.run_script(model_path, manifest, work / "full",
                                       ["--steps", "4", "--strategy", "fsdp", "--eval-every", "0",
                                        "--seed", "3", "--checkpoint-every", "4"])
                part = self.run_script(model_path, manifest, work / "part",
                                       ["--steps", "4", "--stop-after", "2", "--strategy", "fsdp",
                                        "--eval-every", "0", "--seed", "3", "--checkpoint-every", "2"])
                self.assertFalse(part["complete"])
                summary = reshard_checkpoint(work / "part" / "checkpoint", work / "w4", world_size=4)
                self.assertEqual((summary["strategy"], summary["source_world_size"], summary["target_world_size"]),
                                 ("fsdp", 2, 4))
                self.assertEqual(summary["step"], 2)
                self.assertEqual(summary["total_numel"], 26_912)
                self.assertEqual(len(summary["shards"]), 4)
                reshard_meta = json.loads((work / "w4" / "metadata.json").read_text())
                self.assertEqual((reshard_meta["world_size"], reshard_meta["dp_size"], reshard_meta["shard_size"]),
                                 (4, 4, 6_728))
                self.assertEqual(len(reshard_meta["shards"]), 4)
                cross = self.run_script(model_path, manifest, work / "cross",
                                        ["--steps", "4", "--strategy", "fsdp", "--eval-every", "0",
                                         "--seed", "3", "--checkpoint-every", "1",
                                         "--resume", str(work / "w4")], expect=0, world="4")
                self.assertTrue(cross["resumed"])
                self.assertEqual(cross["start_step"], 2)
                self.assertTrue(cross["complete"])
                self.assertEqual((cross["world_size"], cross["dp_size"]), (4, 4))
                self.assertEqual(cross["checkpoint"]["step"], 4)
                self.assertEqual(cross["checkpoint"]["shards"], 4)
                reshard_checkpoint(work / "w4", work / "w2", world_size=2)
                resumed = self.run_script(model_path, manifest, work / "resumed",
                                          ["--steps", "4", "--strategy", "fsdp", "--eval-every", "0",
                                           "--seed", "3", "--checkpoint-every", "4",
                                           "--resume", str(work / "w2")])
                self.assertEqual(resumed["final_train_loss"], full["final_train_loss"])
                self.assertEqual(resumed["final_validation_loss"], full["final_validation_loss"])
                for rank in (0, 1):
                    left = torch.load(work / "full" / "checkpoint" / f"rank-{rank}.pt",
                                      map_location="cpu", weights_only=True)
                    right = torch.load(work / "resumed" / "checkpoint" / f"rank-{rank}.pt",
                                       map_location="cpu", weights_only=True)
                    self.assertTrue(torch.equal(left["shard"], right["shard"]))
                    for key in ("exp_avg", "exp_avg_sq", "step"):
                        self.assertTrue(torch.equal(left["optimizer"]["state"][0][key],
                                                    right["optimizer"]["state"][0][key]), key)
                ddp_full = self.run_script(model_path, manifest, work / "ddp-full",
                                           ["--steps", "4", "--strategy", "ddp", "--eval-every", "0",
                                            "--seed", "3", "--checkpoint-every", "4"])
                ddp_part = self.run_script(model_path, manifest, work / "ddp-part",
                                           ["--steps", "4", "--stop-after", "2", "--strategy", "ddp",
                                            "--eval-every", "0", "--seed", "3", "--checkpoint-every", "2"])
                self.assertFalse(ddp_part["complete"])
                ddp_summary = reshard_checkpoint(work / "ddp-part" / "checkpoint", work / "ddp-w4", world_size=4)
                self.assertEqual((ddp_summary["strategy"], ddp_summary["target_world_size"]), ("ddp", 4))
                self.assertEqual(json.loads((work / "ddp-w4" / "metadata.json").read_text())["world_size"], 4)
                reshard_checkpoint(work / "ddp-w4", work / "ddp-w2", world_size=2)
                ddp_resumed = self.run_script(model_path, manifest, work / "ddp-resumed",
                                              ["--steps", "4", "--strategy", "ddp", "--eval-every", "0",
                                               "--seed", "3", "--checkpoint-every", "4",
                                               "--resume", str(work / "ddp-w2")])
                self.assertEqual(ddp_resumed["final_train_loss"], ddp_full["final_train_loss"])
                self.assertEqual(ddp_resumed["final_validation_loss"], ddp_full["final_validation_loss"])
                left = torch.load(work / "ddp-full" / "checkpoint" / "rank-0.pt",
                                  map_location="cpu", weights_only=True)
                right = torch.load(work / "ddp-resumed" / "checkpoint" / "rank-0.pt",
                                   map_location="cpu", weights_only=True)
                for name, tensor in left["model"].items():
                    self.assertTrue(torch.equal(tensor, right["model"][name]), name)
                cli = subprocess.run([sys.executable, str(ROOT / "scripts" / "reshard_checkpoint.py"),
                                      "--checkpoint", str(work / "part" / "checkpoint"),
                                      "--output", str(work / "cli-w4"), "--world-size", "4"],
                                     capture_output=True, text=True, timeout=120, cwd=str(ROOT))
                self.assertEqual(cli.returncode, 0, cli.stderr[-2000:])
                self.assertEqual(json.loads(cli.stdout)["target_world_size"], 4)
                self.assertTrue((work / "cli-w4" / "rank-3.pt").is_file())
                bad_cli = subprocess.run([sys.executable, str(ROOT / "scripts" / "reshard_checkpoint.py"),
                                          "--checkpoint", str(work / "part" / "checkpoint"),
                                          "--output", str(work / "bad-world"), "--world-size", "0"],
                                         capture_output=True, text=True, timeout=60, cwd=str(ROOT))
                self.assertNotEqual(bad_cli.returncode, 0)
                with self.assertRaisesRegex(ValueError, "must differ"):
                    reshard_checkpoint(work / "w4", work / "w4", world_size=2)
                tampered = work / "tampered"
                shutil.copytree(work / "part" / "checkpoint", tampered)
                target = tampered / "rank-0.pt"
                data = bytearray(target.read_bytes())
                data[len(data) // 2] ^= 0xFF
                target.write_bytes(bytes(data))
                with self.assertRaisesRegex(ValueError, "checksum"):
                    reshard_checkpoint(tampered, work / "bad-out", world_size=4)
                self.run_script(model_path, manifest, work / "context",
                                ["--steps", "1", "--strategy", "context", "--cp-size", "2",
                                 "--eval-every", "0", "--checkpoint-every", "1"])
                with self.assertRaisesRegex(ValueError, "ddp, fsdp, tensor, pipeline"):
                    reshard_checkpoint(work / "context" / "checkpoint", work / "context-out", world_size=4)
                for bad_world in (0, 4097, True):
                    with self.assertRaises(ValueError):
                        reshard_checkpoint(work / "part" / "checkpoint", work / "bad", world_size=bad_world)

        def test_tensor_parallel_checkpoint_resharding_round_trip_and_cross_world_resume(self):
            from modelanvil.runners.training.frontier.checkpoint_reshard import reshard_checkpoint
            with TemporaryDirectory() as folder:
                work = Path(folder)
                _, manifest = setup_files(work)
                wide = work / "wide.json"
                wide.write_text(json.dumps({**DENSE, "num_key_value_heads": 4}))
                full = self.run_script(wide, manifest, work / "full",
                                       ["--steps", "4", "--strategy", "tensor", "--tp-size", "2",
                                        "--eval-every", "0", "--seed", "3", "--checkpoint-every", "4"])
                part = self.run_script(wide, manifest, work / "part",
                                       ["--steps", "4", "--stop-after", "2", "--strategy", "tensor",
                                        "--tp-size", "2", "--eval-every", "0", "--seed", "3",
                                        "--checkpoint-every", "2"])
                self.assertFalse(part["complete"])
                summary = reshard_checkpoint(work / "part" / "checkpoint", work / "tp4", world_size=4,
                                             tp_size=4)
                self.assertEqual((summary["strategy"], summary["source_tp_size"], summary["target_tp_size"],
                                  summary["source_world_size"], summary["target_world_size"]),
                                 ("tensor", 2, 4, 2, 4))
                self.assertEqual(len(summary["shards"]), 4)
                metadata = json.loads((work / "tp4" / "metadata.json").read_text())
                self.assertEqual((metadata["strategy"], metadata["world_size"], metadata["tp_size"],
                                  metadata["dp_size"], len(metadata["shards"])), ("tensor", 4, 4, 1, 4))
                cross = self.run_script(wide, manifest, work / "cross",
                                        ["--steps", "3", "--strategy", "tensor", "--tp-size", "4",
                                         "--eval-every", "0", "--seed", "3", "--checkpoint-every", "1",
                                         "--resume", str(work / "tp4")], expect=0, world="4")
                self.assertTrue(cross["resumed"])
                self.assertEqual(cross["start_step"], 2)
                self.assertTrue(cross["complete"])
                self.assertEqual((cross["world_size"], cross["tp_size"], cross["dp_size"]), (4, 4, 1))
                self.assertEqual(cross["checkpoint"]["shards"], 4)
                back = reshard_checkpoint(work / "tp4", work / "tp2-back", world_size=2, tp_size=2)
                self.assertEqual((back["target_tp_size"], back["target_world_size"]), (2, 2))
                self.assertEqual(len(back["shards"]), 2)
                resumed = self.run_script(wide, manifest, work / "resumed",
                                          ["--steps", "4", "--strategy", "tensor", "--tp-size", "2",
                                           "--eval-every", "0", "--seed", "3", "--checkpoint-every", "4",
                                           "--resume", str(work / "tp2-back")])
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["start_step"], 2)
                self.assertEqual(resumed["final_train_loss"], full["final_train_loss"])
                self.assertEqual(resumed["final_validation_loss"], full["final_validation_loss"])
                for rank in (0, 1):
                    left = torch.load(work / "full" / "checkpoint" / f"rank-{rank}.pt",
                                      map_location="cpu", weights_only=True)
                    right = torch.load(work / "resumed" / "checkpoint" / f"rank-{rank}.pt",
                                       map_location="cpu", weights_only=True)
                    for name, tensor in left["model"].items():
                        self.assertTrue(torch.equal(tensor, right["model"][name]), f"rank {rank} {name}")
                    for index, state in left["optimizer"]["state"].items():
                        for key, value in state.items():
                            other = right["optimizer"]["state"][index][key]
                            if torch.is_tensor(value):
                                self.assertTrue(torch.equal(value, other), f"rank {rank} opt {index} {key}")
                            else:
                                self.assertEqual(value, other)
                cli = subprocess.run([sys.executable, str(ROOT / "scripts" / "reshard_checkpoint.py"),
                                      "--checkpoint", str(work / "part" / "checkpoint"),
                                      "--output", str(work / "cli-tp4"), "--world-size", "4", "--tp-size", "4"],
                                     capture_output=True, text=True, timeout=120, cwd=str(ROOT))
                self.assertEqual(cli.returncode, 0, cli.stderr[-2000:])
                self.assertEqual(json.loads(cli.stdout)["target_tp_size"], 4)
                self.assertTrue((work / "cli-tp4" / "rank-3.pt").is_file())
                with self.assertRaisesRegex(ValueError, "divisible by tp_size"):
                    reshard_checkpoint(work / "part" / "checkpoint", work / "bad-tp", world_size=4, tp_size=3)
                with self.assertRaisesRegex(ValueError, "tp_size must be an integer from 2"):
                    reshard_checkpoint(work / "part" / "checkpoint", work / "bad-tp2", world_size=2, tp_size=1)
                with self.assertRaisesRegex(ValueError, "divide both attention heads"):
                    reshard_checkpoint(work / "part" / "checkpoint", work / "bad-heads", world_size=6, tp_size=3)

        def test_pipeline_checkpoint_resharding_round_trip_and_cross_world_resume(self):
            from modelanvil.runners.training.frontier.checkpoint_reshard import reshard_checkpoint
            with TemporaryDirectory() as folder:
                work = Path(folder)
                _, manifest = setup_files(work)
                model = work / "three-layers.json"
                model.write_text(json.dumps({**DENSE, "tie_word_embeddings": False, "num_hidden_layers": 3}))
                common = ["--strategy", "pipeline", "--gradient-accumulation-steps", "2", "--eval-every", "0",
                          "--seed", "3"]
                full = self.run_script(model, manifest, work / "full",
                                       ["--steps", "4", "--pp-size", "2", "--checkpoint-every", "4", *common])
                part = self.run_script(model, manifest, work / "part",
                                       ["--steps", "4", "--stop-after", "2", "--pp-size", "2",
                                        "--checkpoint-every", "2", *common])
                self.assertFalse(part["complete"])
                summary = reshard_checkpoint(work / "part" / "checkpoint", work / "pp3", world_size=3, pp_size=3)
                self.assertEqual((summary["strategy"], summary["source_pp_size"], summary["target_pp_size"],
                                  summary["source_world_size"], summary["target_world_size"]),
                                 ("pipeline", 2, 3, 2, 3))
                self.assertEqual(len(summary["shards"]), 3)
                metadata = json.loads((work / "pp3" / "metadata.json").read_text())
                self.assertEqual((metadata["strategy"], metadata["world_size"], metadata["pp_size"],
                                  metadata["dp_size"], len(metadata["shards"])), ("pipeline", 3, 3, 1, 3))
                cross = self.run_script(model, manifest, work / "cross",
                                        ["--steps", "4", "--pp-size", "3", "--checkpoint-every", "1",
                                         "--resume", str(work / "pp3"), *common], expect=0, world="3")
                self.assertTrue(cross["resumed"])
                self.assertEqual(cross["start_step"], 2)
                self.assertTrue(cross["complete"])
                self.assertEqual((cross["world_size"], cross["pp_size"], cross["dp_size"]), (3, 3, 1))
                self.assertEqual(cross["checkpoint"]["shards"], 3)
                self.assertAlmostEqual(cross["final_train_loss"], full["final_train_loss"], delta=5e-3)
                self.assertAlmostEqual(cross["final_validation_loss"], full["final_validation_loss"], delta=5e-3)
                back = reshard_checkpoint(work / "pp3", work / "pp2-back", world_size=2, pp_size=2)
                self.assertEqual((back["target_pp_size"], back["target_world_size"]), (2, 2))
                self.assertEqual(len(back["shards"]), 2)
                resumed = self.run_script(model, manifest, work / "resumed",
                                          ["--steps", "4", "--pp-size", "2", "--checkpoint-every", "4",
                                           "--resume", str(work / "pp2-back"), *common])
                self.assertEqual(resumed["start_step"], 2)
                self.assertEqual(resumed["final_train_loss"], full["final_train_loss"])
                self.assertEqual(resumed["final_validation_loss"], full["final_validation_loss"])
                for rank in (0, 1):
                    left = torch.load(work / "full" / "checkpoint" / f"rank-{rank}.pt",
                                      map_location="cpu", weights_only=True)
                    right = torch.load(work / "resumed" / "checkpoint" / f"rank-{rank}.pt",
                                       map_location="cpu", weights_only=True)
                    for name, tensor in left["model"].items():
                        self.assertTrue(torch.equal(tensor, right["model"][name]), f"rank {rank} {name}")
                    self.assertEqual(left["optimizer"]["state"].keys(), right["optimizer"]["state"].keys())
                    for index, state in left["optimizer"]["state"].items():
                        for key, value in state.items():
                            other = right["optimizer"]["state"][index][key]
                            if torch.is_tensor(value):
                                self.assertTrue(torch.equal(value, other), f"rank {rank} opt {index} {key}")
                            else:
                                self.assertEqual(value, other)
                cli = subprocess.run([sys.executable, str(ROOT / "scripts" / "reshard_checkpoint.py"),
                                      "--checkpoint", str(work / "part" / "checkpoint"),
                                      "--output", str(work / "cli-pp3"), "--world-size", "3", "--pp-size", "3"],
                                     capture_output=True, text=True, timeout=120, cwd=str(ROOT))
                self.assertEqual(cli.returncode, 0, cli.stderr[-2000:])
                self.assertEqual(json.loads(cli.stdout)["target_pp_size"], 3)
                self.assertTrue((work / "cli-pp3" / "rank-2.pt").is_file())
                with self.assertRaisesRegex(ValueError, "divisible by pp_size"):
                    reshard_checkpoint(work / "part" / "checkpoint", work / "bad-pp", world_size=4, pp_size=3)
                with self.assertRaisesRegex(ValueError, "at least as many layers"):
                    reshard_checkpoint(work / "part" / "checkpoint", work / "bad-pp2", world_size=5, pp_size=5)
                with self.assertRaisesRegex(ValueError, "pp_size must be an integer from 2"):
                    reshard_checkpoint(work / "part" / "checkpoint", work / "bad-pp3", world_size=2, pp_size=1)

        def test_invalid_runtime_requests_fail_clearly(self):
            with TemporaryDirectory() as folder:
                work = Path(folder)
                model_path, manifest = setup_files(work)
                bad_strategy = self.run_script(model_path, manifest, work / "bad-strategy",
                                               ["--steps", "1", "--strategy", "quantum"], expect=2)
                self.assertIn("invalid choice", bad_strategy.stderr)
                bad_steps = self.run_script(model_path, manifest, work / "bad-steps", ["--steps", "0"], expect=1)
                self.assertIn("steps must be an integer", bad_steps.stderr)
                bad_resume = self.run_script(model_path, manifest, work / "no-ckpt",
                                             ["--steps", "2", "--resume", str(work / "missing")], expect=1)
                self.assertIn("Checkpoint", bad_resume.stderr)
                tensor_no_tp = self.run_script(model_path, manifest, work / "no-tp",
                                               ["--steps", "1", "--strategy", "tensor"], expect=1)
                self.assertIn("tp_size of at least 2", tensor_no_tp.stderr)
                tensor_bad_tp = self.run_script(model_path, manifest, work / "bad-tp",
                                                ["--steps", "1", "--strategy", "tensor", "--tp-size", "2"],
                                                expect=1, world="3")
                self.assertIn("divisible by tp_size", tensor_bad_tp.stderr)
                ddp_with_tp = self.run_script(model_path, manifest, work / "ddp-tp",
                                              ["--steps", "1", "--strategy", "ddp", "--tp-size", "2"], expect=1)
                self.assertIn("only supported with the tensor, context, expert or pipeline strategies", ddp_with_tp.stderr)
                context_no_cp = self.run_script(model_path, manifest, work / "no-cp",
                                                ["--steps", "1", "--strategy", "context"], expect=1)
                self.assertIn("cp_size of at least 2", context_no_cp.stderr)
                context_bad_world = self.run_script(model_path, manifest, work / "bad-cp-world",
                                                    ["--steps", "1", "--strategy", "context", "--cp-size", "2"],
                                                    expect=1, world="3")
                self.assertIn("divisible by cp_size", context_bad_world.stderr)
                context_bad_seq = self.run_script(model_path, manifest, work / "bad-cp-seq",
                                                  ["--steps", "1", "--strategy", "context", "--cp-size", "2",
                                                   "--sequence-length", "15"], expect=1)
                self.assertIn("sequence_length must be divisible by cp_size", context_bad_seq.stderr)
                tp_with_cp = self.run_script(model_path, manifest, work / "tp-cp",
                                             ["--steps", "1", "--strategy", "tensor", "--tp-size", "2",
                                              "--cp-size", "2"], expect=1)
                self.assertIn("cp_size is only supported with the context strategy", tp_with_cp.stderr)
                pipeline_no_pp = self.run_script(model_path, manifest, work / "no-pp",
                                                 ["--steps", "1", "--strategy", "pipeline"], expect=1)
                self.assertIn("pp_size of at least 2", pipeline_no_pp.stderr)
                untied_path, _ = setup_files(work / "untied", untied=True, layers=2)
                pipeline_bad_world = self.run_script(untied_path, manifest, work / "bad-pp-world",
                                                     ["--steps", "1", "--strategy", "pipeline", "--pp-size", "2"],
                                                     expect=1, world="3")
                self.assertIn("divisible by pp_size", pipeline_bad_world.stderr)
                pipeline_stages = self.run_script(untied_path, manifest, work / "pp-stages",
                                                  ["--steps", "1", "--strategy", "pipeline", "--pp-size", "4"],
                                                  expect=1, world="4")
                self.assertIn("at least as many layers as stages", pipeline_stages.stderr)
                moe_path, _ = setup_files(work / "moe", moe=True)
                expert_no_ep = self.run_script(moe_path, manifest, work / "no-ep",
                                               ["--steps", "1", "--strategy", "expert"], expect=1)
                self.assertIn("ep_size of at least 2", expert_no_ep.stderr)
                expert_dense = self.run_script(model_path, manifest, work / "dense-ep",
                                               ["--steps", "1", "--strategy", "expert", "--ep-size", "2"], expect=1)
                self.assertIn("needs a MoE model", expert_dense.stderr)
                expert_bad_world = self.run_script(moe_path, manifest, work / "bad-ep-world",
                                                   ["--steps", "1", "--strategy", "expert", "--ep-size", "2"],
                                                   expect=1, world="3")
                self.assertIn("divisible by ep_size", expert_bad_world.stderr)
                expert_bad_experts = self.run_script(moe_path, manifest, work / "bad-ep-experts",
                                                     ["--steps", "1", "--strategy", "expert", "--ep-size", "3"],
                                                     expect=1, world="3")
                self.assertIn("number of experts must be divisible by ep_size", expert_bad_experts.stderr.lower())
                expert_with_ddp = self.run_script(moe_path, manifest, work / "ddp-ep",
                                                  ["--steps", "1", "--strategy", "ddp", "--ep-size", "2"], expect=1)
                self.assertIn("ep_size is only supported with the expert strategy", expert_with_ddp.stderr)
                schedule_on_ddp = self.run_script(model_path, manifest, work / "ddp-1f1b",
                                                  ["--steps", "1", "--strategy", "ddp", "--pipeline-schedule", "1f1b"],
                                                  expect=1)
                self.assertIn("only supported with the pipeline strategy", schedule_on_ddp.stderr)
                bad_schedule = self.run_script(model_path, manifest, work / "bad-schedule",
                                               ["--steps", "1", "--strategy", "pipeline", "--pp-size", "2",
                                                "--pipeline-schedule", "magic"], expect=2)
                self.assertIn("invalid choice", bad_schedule.stderr)
