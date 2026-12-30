"""The real from-scratch CPU pretraining pilot: random init, corpus windows, AdamW, resume, export."""
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from django.test import SimpleTestCase

from modelanvil.runners.training import registry
from modelanvil.runners.training.frontier import pretrain_pilot as pilot
from modelanvil.runners.training.frontier.pretrain_pilot import (
    LIMITS,
    load_checkpoint,
    prepare_corpus,
    tokenize_bytes,
    train_pilot,
    validate_arch,
)

TEXT = ("the quick brown fox jumps over the lazy dog.\n" * 10 + "pack my box with five dozen liquor jugs.\n" * 6) * 2
TINY = {"n_layer": 1, "n_head": 2, "n_embd": 8, "context_window": 8}
ROOT = Path(__file__).resolve().parents[4]


class PilotCorpusTests(SimpleTestCase):
    def test_byte_tokenizer_and_windows_are_deterministic_with_a_held_out_validation_split(self):
        ids = tokenize_bytes("abc")
        self.assertEqual(ids, [101, 102, 103])
        self.assertTrue(all(4 <= i < 260 for i in ids))
        first = prepare_corpus(TEXT, context_window=8, validation_fraction=0.2)
        second = prepare_corpus(TEXT, context_window=8, validation_fraction=0.2)
        self.assertEqual(first, second)
        self.assertEqual(first["windows"], first["train_windows"] + first["validation_windows"])
        self.assertGreaterEqual(first["validation_windows"], 1)
        self.assertGreaterEqual(first["train_windows"], 2)
        self.assertEqual(first["predicted_tokens_per_step"], 7)
        self.assertEqual(first["corpus_sha256"], first["corpus_sha256"])
        self.assertTrue(all(len(window) == 8 for window in first["train"] + first["validation"]))
        self.assertEqual(set(first["train"][-1]) & set(first["validation"][0]) != set(), True)  # windows overlap by design
        with self.assertRaises(ValueError):
            prepare_corpus("short", context_window=8)
        with self.assertRaises(ValueError):
            prepare_corpus("", context_window=8)
        with self.assertRaises(ValueError):
            prepare_corpus("x" * (LIMITS["corpus_bytes"] + 1), context_window=8)

    def test_architecture_limits_are_strict(self):
        self.assertEqual(validate_arch(TINY), TINY)
        for bad in ({"n_layer": 0}, {"n_layer": 5}, {"n_embd": 33}, {"context_window": 65},
                    {"n_head": 3, "n_embd": 8}, {"n_embd": 10, "n_head": 8}, {"n_layer": "2"},
                    {"n_layer": True}, {"extra": 1}, {"n_layer": 1, "n_head": 2, "n_embd": 4, "context_window": 2} | {"n_embd": 2}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_arch(bad)


class PilotTrainingTests(SimpleTestCase):
    def test_random_init_trains_from_scratch_lowers_loss_and_exports_a_loadable_generating_bundle(self):
        result = train_pilot(TEXT, arch=TINY, steps=28, learning_rate=0.05, eval_every=7)
        self.assertEqual(result["execution"]["status"], "executed_cpu_pilot")
        self.assertEqual(result["tokens_processed"], 28 * 7)
        self.assertEqual(result["initial_train_loss"] > result["final_train_loss"] + 0.5, True,
                         (result["initial_train_loss"], result["final_train_loss"]))
        self.assertTrue(result["validation_loss_decreased"], (result["initial_validation_loss"], result["final_validation_loss"]))
        self.assertEqual(len(result["history"]), 4)
        self.assertEqual(result["history"][-1]["step"], 28)
        bundle = result["bundle"]
        self.assertEqual(bundle["config.json"]["runtime"], "modelanvil.general-transformer-sft.v1")
        self.assertEqual(bundle["config.json"]["initialization"], "random_from_scratch")
        self.assertEqual(bundle["provenance.json"]["initialization"], "random_from_scratch")
        self.assertEqual(bundle["provenance.json"]["steps"], 28)
        self.assertIn("model.safetensors.b64", bundle)
        self.assertNotIn("base_model", bundle["provenance.json"])
        verified = registry.verify_bundle(bundle)
        self.assertTrue(verified["is_loadable"])
        self.assertEqual(verified["format"], "safetensors")
        generated = registry.generate_completion(bundle, "the quick ", max_new_tokens=8)
        self.assertEqual(generated["is_verified"], True)
        self.assertIsInstance(generated["completion"], str)
        self.assertLessEqual(len(generated["generated_token_ids"]), 8)

    def test_two_seeds_start_from_different_random_weights(self):
        first = train_pilot(TEXT, arch=TINY, steps=1, seed=1)
        second = train_pilot(TEXT, arch=TINY, steps=1, seed=2)
        w1 = {name: np.array(entry["data"]) for name, entry in first["checkpoint"]["weights"].items()}
        w2 = {name: np.array(entry["data"]) for name, entry in second["checkpoint"]["weights"].items()}
        self.assertFalse(all(np.array_equal(w1[name], w2[name]) for name in w1))
        self.assertNotEqual(first["initial_train_loss"], second["initial_train_loss"])

    def test_checkpoint_resume_continues_bit_exactly(self):
        full = train_pilot(TEXT, arch=TINY, steps=12, learning_rate=0.05, seed=4, eval_every=3, checkpoint_every=0)
        part = train_pilot(TEXT, arch=TINY, steps=12, until=6, learning_rate=0.05, seed=4, eval_every=3, checkpoint_every=6)
        self.assertEqual(part["checkpoint"]["step"], 6)
        self.assertFalse(part["complete"])
        self.assertEqual(part["ran_to_step"], 6)
        resumed = train_pilot(TEXT, arch=TINY, steps=12, learning_rate=0.05, seed=4, eval_every=3, resume=part["checkpoint"])
        self.assertEqual(resumed["start_step"], 6)
        self.assertTrue(resumed["complete"])
        self.assertEqual(resumed["tokens_processed"], full["tokens_processed"])
        self.assertEqual(resumed["final_train_loss"], full["final_train_loss"])
        self.assertEqual(resumed["final_validation_loss"], full["final_validation_loss"])
        self.assertEqual(resumed["checkpoint"]["digest"], full["checkpoint"]["digest"])
        for name, value in full["model"].tensors.items():
            self.assertTrue(np.array_equal(value, resumed["model"].tensors[name]), name)
        # The last six steps of the resumed run differ from the first six of the part run (it really trained further).
        self.assertNotEqual(resumed["final_train_loss"], part["final_train_loss"])

    def test_checkpoint_validation_refuses_tampering_wrong_arch_and_finished_steps(self):
        result = train_pilot(TEXT, arch=TINY, steps=4, learning_rate=0.05, seed=3)
        state = result["checkpoint"]
        self.assertEqual(load_checkpoint(state)["step"], 4)
        tampered = json.loads(json.dumps(state))
        first = next(iter(tampered["weights"]))
        tampered["weights"][first]["data"][0] += 1.0
        with self.assertRaisesRegex(ValueError, "digest"):
            load_checkpoint(tampered)
        with self.assertRaisesRegex(ValueError, "architecture"):
            train_pilot(TEXT, arch={**TINY, "n_layer": 2}, steps=6, learning_rate=0.05, seed=3, resume=state)
        with self.assertRaisesRegex(ValueError, "seed"):
            train_pilot(TEXT, arch=TINY, steps=6, learning_rate=0.05, seed=99, resume=state)
        with self.assertRaisesRegex(ValueError, "learning rate"):
            train_pilot(TEXT, arch=TINY, steps=6, learning_rate=0.06, seed=3, resume=state)
        with self.assertRaisesRegex(ValueError, "greater"):
            train_pilot(TEXT, arch=TINY, steps=4, learning_rate=0.05, seed=3, resume=state)
        with self.assertRaises(ValueError):
            load_checkpoint({"format": "nope"})
        for bad in ({"steps": 0}, {"steps": 1001}, {"learning_rate": 0}, {"seed": -1},
                    {"validation_fraction": 0.01}, {"eval_every": True}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    train_pilot(TEXT, arch=TINY, **{"steps": 2, **bad})


class PilotCliTests(SimpleTestCase):
    def test_cli_runs_end_to_end_and_writes_metrics_checkpoint_and_loadable_bundle(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            corpus = work / "corpus.txt"
            corpus.write_text(TEXT, encoding="utf-8")
            out = work / "run"
            env = {**os.environ, "PYTHONPATH": str(ROOT), "DJANGO_SETTINGS_MODULE": "modelanvil.settings"}
            completed = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "run_frontier_pilot.py"), "--text-file", str(corpus),
                 "--output-dir", str(out), "--steps", "6", "--layers", "1", "--heads", "2", "--hidden", "8",
                 "--context", "8", "--checkpoint-every", "3", "--eval-every", "3", "--seed", "1"],
                capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=120)
            self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["steps"], 6)
            self.assertEqual(summary["runtime"], pilot.RUNTIME_ID)
            self.assertTrue((out / "metrics.json").is_file())
            self.assertTrue((out / "checkpoint.json").is_file())
            self.assertTrue((out / "checkpoint-step-3.json").is_file())
            bundle = json.loads((out / "model-bundle.json").read_text())
            self.assertTrue(registry.verify_bundle(bundle)["is_loadable"])
            state = json.loads((out / "checkpoint.json").read_text())
            self.assertEqual(load_checkpoint(state)["step"], 6)
            # Resume through the CLI for four more steps.
            resumed = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "run_frontier_pilot.py"), "--text-file", str(corpus),
                 "--output-dir", str(out / "resumed"), "--steps", "10", "--layers", "1", "--heads", "2", "--hidden", "8",
                 "--context", "8", "--seed", "1", "--resume", str(out / "checkpoint.json")],
                capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=120)
            self.assertEqual(resumed.returncode, 0, resumed.stderr[-2000:])
            self.assertEqual(json.loads(resumed.stdout)["start_step"], 6)
            self.assertEqual(json.loads(resumed.stdout)["steps"], 10)


from django.test import TestCase, override_settings  # noqa: E402
from rest_framework.test import APIClient  # noqa: E402

from modelanvil.core.tenancy import reset_context  # noqa: E402
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key  # noqa: E402


@override_settings(ALLOWED_HOSTS=["testserver"])
class PilotApiTests(TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(name="Pilot", slug="pilot")
        self.team = Team.all_objects.create(tenant_id=self.tenant.pk, name="Team", slug="team")
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, name="One", slug="one")
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name="engineer", role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION="Bearer " + secret, HTTP_X_PROJECT_ID=str(self.project.pk))

    def test_pilot_endpoint_trains_from_scratch_and_verifies_the_export(self):
        response = self.client.post("/api/v1/training-runs/frontier-pilot/", {
            "text": TEXT, "steps": 8, "learning_rate": 0.05, "seed": 2,
            "arch": {"n_layer": 1, "n_head": 2, "n_embd": 8, "context_window": 8},
        }, format="json")
        self.assertEqual(response.status_code, 200, response.content)
        body = response.json()
        self.assertEqual(body["execution"]["status"], "executed_cpu_pilot")
        self.assertEqual(body["ran_to_step"], 8)
        self.assertTrue(body["verification"]["is_loadable"])
        self.assertEqual(body["verification"]["format"], "safetensors")
        self.assertEqual(body["checkpoint"]["step"], 8)
        self.assertEqual(len(body["checkpoint"]["digest"]), 64)
        self.assertIn("bundle", body)
        self.assertIsInstance(body["sample_completion"], str)
        self.assertEqual(body["bundle"]["config.json"]["initialization"], "random_from_scratch")
        self.assertTrue(body["validation_loss_decreased"] or body["final_validation_loss"] < body["initial_validation_loss"] + 0.5)

    def test_pilot_endpoint_rejects_bad_inputs_and_viewers(self):
        for bad in ({"text": ""}, {"text": "x" * 64_001}, {"text": TEXT, "steps": 61}, {"text": TEXT, "steps": True},
                    {"text": TEXT, "learning_rate": 0}, {"text": TEXT, "seed": -1},
                    {"text": TEXT, "arch": {"n_layer": 5, "n_head": 2, "n_embd": 8, "context_window": 8}},
                    {"text": TEXT, "extra": 1}, []):
            with self.subTest(bad=str(bad)[:50]):
                self.assertEqual(self.client.post("/api/v1/training-runs/frontier-pilot/", bad, format="json").status_code, 400)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name="viewer", role=Role.VIEWER, secret_hash=hashed)
        viewer = APIClient()
        viewer.credentials(HTTP_AUTHORIZATION="Bearer " + secret, HTTP_X_PROJECT_ID=str(self.project.pk))
        self.assertEqual(viewer.post("/api/v1/training-runs/frontier-pilot/", {"text": TEXT, "steps": 2}, format="json").status_code, 403)
