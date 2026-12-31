"""Bounded from-scratch CPU rectified-flow image media pilot: gradients, training, checkpoints, samples, CLI, API."""
import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from django.test import SimpleTestCase, TestCase
from rest_framework.test import APIClient

from modelanvil.runners.training.frontier import media_pilot as pilot
from modelanvil.runners.training.frontier.media_pilot import (
    FlowMLP,
    RUNTIME_ID,
    load_checkpoint,
    parse_ppm,
    sample_images,
    train_media_pilot,
    validate_arch,
)

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "run_frontier_media_pilot.py"
ARCH = {"image_size": 8, "hidden": 8, "depth": 2}


def gradient_images(size=8, count=6):
    colors = [((255, 0, 0), (0, 0, 255)), ((0, 255, 0), (255, 255, 0)), ((255, 0, 255), (0, 255, 255)),
              ((255, 128, 0), (0, 0, 0)), ((0, 0, 0), (255, 255, 255)), ((255, 255, 255), (255, 0, 0))]
    fraction = np.linspace(0.0, 1.0, size)[None, :, None]
    images = []
    for first, second in colors[:count]:
        image = (1.0 - fraction) * np.array(first) + fraction * np.array(second)
        images.append(np.rint(image).astype(np.uint8) * np.ones((size, 1, 1), dtype=np.uint8))
    return images


class MediaPilotTests(SimpleTestCase):
    def test_ppm_round_trip_preserves_binary_bytes_and_refuses_bad_images(self):
        image = gradient_images(4, 2)[0].copy()
        image[0, 0] = [10, 32, 13]  # whitespace byte values must not be eaten as header separators
        raw = pilot.encode_ppm(image)
        self.assertTrue(raw.startswith(b"P6\n4 4\n255\n"))
        self.assertTrue(np.array_equal(parse_ppm(raw), image))
        commented = b"P6\n# tiny comment\n4 4\n255\n" + image.tobytes()
        self.assertTrue(np.array_equal(parse_ppm(commented), image))
        pixels = image.tobytes()
        bad = [b"P3\n4 4\n255\n", b"P6\n4 4\n255\n" + pixels[:-1], b"P6\n4 4\n254\n" + pixels,
               b"P6\n4 5\n255\n" + pixels, b"P6\n3 3\n255\n" + b"\x00" * 27,
               b"P6\n17 17\n255\n" + b"\x00" * (17 * 17 * 3), b"P6\n4 4\n255\n" + b"\x00" * (4 * 4 * 3 + 1),
               b"P6\n4 4\n255\n" + b"\x00" * 8000, b"not a ppm"]
        for case in bad:
            with self.subTest(case=case[:20]):
                with self.assertRaises(ValueError):
                    parse_ppm(case)
        with self.assertRaises(ValueError):
            pilot.encode_ppm(image.astype(np.float32))

    def test_flow_mlp_gradients_match_finite_differences(self):
        model = FlowMLP({"image_size": 4, "hidden": 8, "depth": 2}, seed=7)
        images = np.stack(gradient_images(4, 2))
        prepared = pilot.prepare_images(images, image_size=4, validation_fraction=0.5)
        x0 = prepared["train"].repeat(2, axis=0)
        rng = np.random.default_rng([11, 2])
        eps = rng.standard_normal(x0.shape)
        t = np.array([0.15, 0.85])
        loss, gradients = model.loss_and_gradients(x0, eps, t)
        self.assertTrue(np.isfinite(loss) and loss > 0)
        for name, gradient in gradients.items():
            tensor = model.tensors[name]
            flat_index = tensor.size // 2
            position = np.unravel_index(flat_index, tensor.shape)
            original = tensor[position]
            epsilon = 1e-6
            tensor[position] = original + epsilon
            plus, _ = model.loss_and_gradients(x0, eps, t)
            tensor[position] = original - epsilon
            minus, _ = model.loss_and_gradients(x0, eps, t)
            tensor[position] = original
            numeric = (plus - minus) / (2 * epsilon)
            with self.subTest(name=name):
                self.assertAlmostEqual(float(gradient[position]), numeric, delta=1e-6)

    def test_training_reduces_loss_is_deterministic_and_resumes_bit_exactly(self):
        images = gradient_images()
        first = train_media_pilot(images, arch=ARCH, steps=30, learning_rate=0.01, seed=3, batch_size=2,
                                  eval_every=15, checkpoint_every=10)
        second = train_media_pilot(images, arch=ARCH, steps=30, learning_rate=0.01, seed=3, batch_size=2,
                                   eval_every=15, checkpoint_every=10)
        self.assertEqual(first["runtime"], RUNTIME_ID)
        self.assertEqual(first["execution"]["status"], "executed_cpu_media_pilot")
        self.assertEqual(first["family"], "image")
        self.assertEqual(first["arch"], ARCH)
        self.assertTrue(first["train_loss_decreased"])
        self.assertLess(first["final_train_loss"], first["initial_train_loss"] - 0.05)
        self.assertGreater(first["final_validation_loss"], 0)
        self.assertEqual(first["validation_loss_decreased"],
                         first["final_validation_loss"] < first["initial_validation_loss"])
        self.assertEqual(first["images"]["count"], 6)
        self.assertEqual((first["images"]["train"], first["images"]["validation"]), (5, 1))
        self.assertEqual(first["samples_seen"], 60)
        self.assertEqual(first["checkpoint"]["step"], 30)
        self.assertEqual(len(first["checkpoint"]["digest"]), 64)
        self.assertEqual(len(first["history"]), 2)
        self.assertEqual(len(first["samples"]), 1)
        sample = first["samples"][0]
        self.assertEqual((sample["width"], sample["height"], sample["format"]), (8, 8, "ppm-p6"))
        raw = base64.b64decode(sample["ppm_base64"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), sample["sha256"])
        decoded = parse_ppm(raw)
        self.assertEqual(decoded.shape, (8, 8, 3))
        self.assertEqual(int(decoded.min()), sample["pixel_min"])
        self.assertEqual(int(decoded.max()), sample["pixel_max"])
        self.assertEqual(second["final_train_loss"], first["final_train_loss"])
        self.assertEqual(second["checkpoint"]["digest"], first["checkpoint"]["digest"])
        self.assertEqual(second["samples"][0]["sha256"], sample["sha256"])
        other_seed = train_media_pilot(images, arch=ARCH, steps=30, learning_rate=0.01, seed=4, batch_size=2,
                                       eval_every=0)
        self.assertNotEqual(other_seed["initial_train_loss"], first["initial_train_loss"])
        self.assertNotEqual(other_seed["checkpoint"]["digest"], first["checkpoint"]["digest"])
        full = first
        part = train_media_pilot(images, arch=ARCH, steps=30, until=15, learning_rate=0.01, seed=3, batch_size=2,
                                 eval_every=0, checkpoint_every=15)
        self.assertFalse(part["complete"])
        self.assertEqual(part["ran_to_step"], 15)
        resumed = train_media_pilot(images, arch=ARCH, steps=30, learning_rate=0.01, seed=3, batch_size=2,
                                    eval_every=0, checkpoint_every=10, resume=part["checkpoint"])
        self.assertEqual(resumed["start_step"], 15)
        self.assertTrue(resumed["complete"])
        self.assertEqual(resumed["final_train_loss"], full["final_train_loss"])
        self.assertEqual(resumed["final_validation_loss"], full["final_validation_loss"])
        self.assertEqual(resumed["checkpoint"]["digest"], full["checkpoint"]["digest"])
        self.assertEqual(resumed["samples"][0]["sha256"], sample["sha256"])

    def test_checkpoint_tamper_and_mismatch_are_refused(self):
        images = gradient_images()
        result = train_media_pilot(images, arch=ARCH, steps=4, learning_rate=0.01, seed=5, batch_size=2,
                                   eval_every=0, checkpoint_every=4)
        valid = result["checkpoint"]
        tampered = json.loads(json.dumps(valid))
        tampered["weights"]["W0"][0][0] += 0.1
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            load_checkpoint(tampered)
        for bad_state in ({"format": "other"}, {**valid, "family": "video"}, {**valid, "arch": "bad"}):
            with self.assertRaises(ValueError):
                load_checkpoint(bad_state)
        mismatches = [
            (images, {"seed": 6}, "seed"),
            (list(reversed(images)), {"seed": 5}, "dataset digest"),
            (images, {"seed": 5, "arch": {**ARCH, "hidden": 16}}, "architecture"),
            (images, {"seed": 5, "learning_rate": 0.02}, "learning_rate"),
            (images, {"seed": 5, "batch_size": 4}, "batch_size"),
            (images, {"seed": 5, "until": 4}, "target step"),
        ]
        for data, overrides, message in mismatches:
            with self.subTest(message=message):
                kwargs = {"arch": ARCH, "steps": 8, "learning_rate": 0.01, "seed": 5, "batch_size": 2,
                          "eval_every": 0, "resume": valid, **overrides}
                with self.assertRaisesRegex(ValueError, message):
                    train_media_pilot(data, **kwargs)
        with self.assertRaises(ValueError):
            load_checkpoint({**valid, "digest": "0" * 64})

    def test_sampling_is_deterministic_bounded_and_validates_requests(self):
        model = FlowMLP(ARCH, seed=1)
        first = sample_images(model, count=2, steps=6, seed=9)
        second = sample_images(model, count=2, steps=6, seed=9)
        other = sample_images(model, count=2, steps=6, seed=10)
        self.assertEqual(len(first), 2)
        for left, right in zip(first, second, strict=True):
            self.assertEqual(left.dtype, np.uint8)
            self.assertEqual(left.shape, (8, 8, 3))
            self.assertTrue(np.array_equal(left, right))
            self.assertGreaterEqual(int(left.min()), 0)
            self.assertLessEqual(int(left.max()), 255)
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(first, other, strict=True)))
        for kwargs in ({"count": 0}, {"count": 5}, {"steps": 1}, {"steps": 33}, {"seed": -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    sample_images(model, **kwargs)

    def test_invalid_architectures_and_datasets_are_refused(self):
        for arch in ({"image_size": 3}, {"image_size": 17}, {"hidden": 7}, {"hidden": 65}, {"depth": 0},
                     {"depth": 3}, {"unknown": 1}, "bad", {"image_size": True}, {"hidden": 8.5}):
            with self.subTest(arch=arch):
                with self.assertRaises(ValueError):
                    validate_arch(arch)
        images = gradient_images()
        with self.assertRaises(ValueError):
            pilot.prepare_images(images[:1], image_size=8)
        with self.assertRaises(ValueError):
            pilot.prepare_images(images * 6, image_size=8)
        with self.assertRaises(ValueError):
            pilot.prepare_images(list(reversed(images)), image_size=4)
        with self.assertRaises(ValueError):
            pilot.prepare_images([image.astype(np.float64) for image in images], image_size=8)
        with self.assertRaises(ValueError):
            pilot.prepare_images([image.astype(np.int32) + 300 for image in images], image_size=8)
        with self.assertRaises(ValueError):
            pilot.prepare_images(images, image_size=8, validation_fraction=0.9)
        for kwargs in ({"steps": 0}, {"steps": 201}, {"steps": True}, {"until": 0}, {"learning_rate": 0},
                       {"weight_decay": -1}, {"max_grad_norm": 0}, {"seed": -1}, {"batch_size": 9},
                       {"sample_count": 5}, {"sample_steps": 1}, {"eval_every": 100}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    train_media_pilot(images, arch=ARCH, steps=kwargs.get("steps", 2),
                                      **{key: value for key, value in kwargs.items() if key != "steps"})

    def test_cli_trains_writes_checkpoint_and_parsable_ppm_samples_and_resumes(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            images_dir = work / "images"
            images_dir.mkdir()
            for index, image in enumerate(gradient_images()):
                (images_dir / f"img-{index}.ppm").write_bytes(pilot.encode_ppm(image))
            output = work / "run"
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--images-dir", str(images_dir), "--output-dir", str(output),
                 "--steps", "8", "--hidden", "8", "--depth", "2", "--batch-size", "2", "--seed", "2",
                 "--eval-every", "4", "--checkpoint-every", "4", "--samples", "2"],
                capture_output=True, text=True, timeout=120, cwd=str(ROOT))
            self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["runtime"], RUNTIME_ID)
            self.assertEqual(summary["ran_to_step"], 8)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["checkpoint"]["step"], 8)
            self.assertEqual(len(summary["samples"]), 2)
            for name in ("metrics.json", "checkpoint.json", "checkpoint-step-4.json", "checkpoint-step-8.json",
                         "sample-0.ppm", "sample-1.ppm"):
                self.assertTrue((output / name).is_file(), name)
            for sample in summary["samples"]:
                parsed = parse_ppm((output / f"sample-{sample['index']}.ppm").read_bytes())
                self.assertEqual(parsed.shape, (8, 8, 3))
                self.assertEqual(hashlib.sha256((output / f"sample-{sample['index']}.ppm").read_bytes()).hexdigest(),
                                 sample["sha256"])
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["checkpoint"], summary["checkpoint"])
            resumed = subprocess.run(
                [sys.executable, str(SCRIPT), "--images-dir", str(images_dir), "--output-dir", str(work / "resumed"),
                 "--steps", "12", "--hidden", "8", "--depth", "2", "--batch-size", "2", "--seed", "2",
                 "--eval-every", "4", "--checkpoint-every", "4", "--resume", str(output / "checkpoint.json")],
                capture_output=True, text=True, timeout=120, cwd=str(ROOT))
            self.assertEqual(resumed.returncode, 0, resumed.stderr[-2000:])
            resumed_body = json.loads(resumed.stdout)
            self.assertEqual(resumed_body["start_step"], 8)
            self.assertTrue(resumed_body["complete"])
            self.assertEqual(resumed_body["checkpoint"]["step"], 12)
            bad_dir = work / "bad"
            bad_dir.mkdir()
            (bad_dir / "bad.ppm").write_text("not an image")
            failed = subprocess.run(
                [sys.executable, str(SCRIPT), "--images-dir", str(bad_dir), "--output-dir", str(work / "bad-run")],
                capture_output=True, text=True, timeout=60, cwd=str(ROOT))
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("PPM", failed.stderr)


class MediaPilotApiTests(TestCase):
    def setUp(self):
        from modelanvil.core.tenancy import reset_context
        from modelanvil.identity.models import Project, Role, Team, Tenant
        reset_context()
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(name="Media pilot", slug="media-pilot")
        self.team = Team.all_objects.create(tenant_id=self.tenant.pk, name="Team", slug="team")
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, name="One", slug="one")
        self.engineer = self.client_for(Role.ENGINEER, "engineer")
        self.viewer = self.client_for(Role.VIEWER, "viewer")

    def client_for(self, role, name):
        from modelanvil.identity.models import ApiKey, generate_api_key
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name=name, role=role, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION="Bearer " + secret, HTTP_X_PROJECT_ID=str(self.project.pk))
        return client

    def payload(self, **overrides):
        images = [base64.b64encode(pilot.encode_ppm(image)).decode("ascii") for image in gradient_images()]
        return {"images": images, "steps": 12, "arch": {"hidden": 8, "depth": 2}, "learning_rate": 0.01,
                "seed": 4, "batch_size": 2, "samples": 2, **overrides}

    def test_media_pilot_endpoint_trains_from_scratch_and_returns_verified_samples(self):
        response = self.engineer.post("/api/v1/training-runs/frontier-media-pilot/", self.payload(), format="json")
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response["Cache-Control"], "no-store")
        body = response.json()
        self.assertEqual(body["runtime"], RUNTIME_ID)
        self.assertEqual(body["family"], "image")
        self.assertEqual(body["arch"], {"image_size": 8, "hidden": 8, "depth": 2})
        self.assertEqual(body["execution"]["status"], "executed_cpu_media_pilot")
        self.assertTrue(body["complete"])
        self.assertEqual(body["ran_to_step"], 12)
        self.assertEqual(body["images"]["count"], 6)
        self.assertEqual((body["images"]["train"], body["images"]["validation"]), (5, 1))
        self.assertEqual(body["checkpoint"]["step"], 12)
        self.assertEqual(len(body["checkpoint"]["digest"]), 64)
        self.assertEqual(len(body["samples"]), 2)
        self.assertLess(body["final_train_loss"], body["initial_train_loss"])
        self.assertEqual(len(body["history"]), 2)
        for sample in body["samples"]:
            raw = base64.b64decode(sample["ppm_base64"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), sample["sha256"])
            self.assertEqual(parse_ppm(raw).shape, (8, 8, 3))
            self.assertEqual((sample["width"], sample["height"], sample["format"]), (8, 8, "ppm-p6"))

    def test_media_pilot_endpoint_rejects_bad_inputs_and_viewers(self):
        valid = self.payload()
        small = base64.b64encode(pilot.encode_ppm(gradient_images(4, 2)[0])).decode("ascii")
        bad_cases = [
            [], {"images": valid["images"][:1]}, {"images": "not-a-list"}, {"images": [small] * 33},
            {"images": ["!!!not-base64!!!", *valid["images"][1:]]},
            {"images": [base64.b64encode(b"P3\n4 4\n255\n").decode("ascii"), *valid["images"][1:]]},
            {"images": [small, *valid["images"][1:]]},
            {**valid, "steps": 0}, {**valid, "steps": 61}, {**valid, "steps": True},
            {**valid, "learning_rate": 0}, {**valid, "seed": -1}, {**valid, "batch_size": 9},
            {**valid, "samples": 5}, {**valid, "arch": {"hidden": 8, "unknown": 1}},
            {**valid, "arch": {"depth": 3}}, {**valid, "extra": 1},
        ]
        for bad in bad_cases:
            with self.subTest(bad=str(bad)[:80]):
                self.assertEqual(
                    self.engineer.post("/api/v1/training-runs/frontier-media-pilot/", bad, format="json").status_code,
                    400)
        self.assertEqual(self.viewer.post("/api/v1/training-runs/frontier-media-pilot/", valid, format="json").status_code,
                         403)
        self.assertIn(APIClient().post("/api/v1/training-runs/frontier-media-pilot/", valid, format="json").status_code,
                      (401, 403))
