"""Bounded from-scratch CPU rectified-flow video pilot: frame stacks, gradients, training, checkpoints, CLI, API."""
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

from modelanvil.runners.training.frontier import video_pilot as pilot
from modelanvil.runners.training.frontier.media_pilot import encode_ppm, parse_ppm
from modelanvil.runners.training.frontier.video_pilot import (
    RUNTIME_ID,
    VideoFlowMLP,
    load_checkpoint,
    sample_clips,
    train_video_pilot,
    validate_arch,
)

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "run_frontier_video_pilot.py"
ARCH = {"frames": 4, "image_size": 4, "hidden": 16, "depth": 2}


def synth_clips(count=6, frames=4, size=4):
    clips = np.zeros((count, frames, size, size, 3), dtype=np.uint8)
    for clip in range(count):
        for frame in range(frames):
            for y in range(size):
                for x in range(size):
                    clips[clip, frame, y, x] = [
                        (40 * clip + 30 * frame + x * 20) % 256,
                        (50 * clip + y * 25 + frame * 15) % 256,
                        (60 * clip + x * 10 + frame * 30) % 256,
                    ]
    return clips


class VideoPilotTests(SimpleTestCase):
    def test_prepare_clips_splits_and_refuses_bad_shapes(self):
        clips = synth_clips()
        prepared = pilot.prepare_clips(clips, frames=4, image_size=4, validation_fraction=0.25)
        self.assertEqual((prepared["count"], prepared["train_count"], prepared["validation_count"]), (6, 4, 2))
        self.assertEqual((prepared["frames"], prepared["image_size"], prepared["pixels"]), (4, 4, 192))
        self.assertEqual(prepared["train"].shape, (4, 192))
        self.assertTrue(np.array_equal(prepared["train"][0], clips[0].reshape(-1).astype(np.float64) / 127.5 - 1.0))
        bad_cases = [
            lambda: pilot.prepare_clips(clips[:1], frames=4, image_size=4),
            lambda: pilot.prepare_clips(np.concatenate([clips] * 3)[:17], frames=4, image_size=4),
            lambda: pilot.prepare_clips(clips.astype(np.float64), frames=4, image_size=4),
            lambda: pilot.prepare_clips(clips.astype(np.int32) + 400, frames=4, image_size=4),
            lambda: pilot.prepare_clips(clips[:, :3], frames=4, image_size=4),
            lambda: pilot.prepare_clips(clips[..., :2], frames=4, image_size=4),
            lambda: pilot.prepare_clips(clips.transpose(0, 1, 3, 4, 2), frames=4, image_size=4),
            lambda: pilot.prepare_clips(clips, frames=4, image_size=4, validation_fraction=0.9),
        ]
        for index, action in enumerate(bad_cases):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    action()

    def test_video_flow_mlp_gradients_match_finite_differences(self):
        model = VideoFlowMLP({"frames": 2, "image_size": 4, "hidden": 8, "depth": 2}, seed=7)
        clips = synth_clips(count=2, frames=2, size=4)
        prepared = pilot.prepare_clips(clips, frames=2, image_size=4, validation_fraction=0.5)
        x0 = prepared["train"].repeat(2, axis=0)
        rng = np.random.default_rng([11, 2])
        eps = rng.standard_normal(x0.shape)
        t = np.array([0.15, 0.85])
        loss, gradients = model.loss_and_gradients(x0, eps, t)
        self.assertTrue(np.isfinite(loss) and loss > 0)
        for name, gradient in gradients.items():
            tensor = model.tensors[name]
            position = np.unravel_index(tensor.size // 2, tensor.shape)
            original = tensor[position]
            offset = 1e-6
            tensor[position] = original + offset
            plus, _ = model.loss_and_gradients(x0, eps, t)
            tensor[position] = original - offset
            minus, _ = model.loss_and_gradients(x0, eps, t)
            tensor[position] = original
            numeric = (plus - minus) / (2 * offset)
            with self.subTest(name=name):
                self.assertAlmostEqual(float(gradient[position]), numeric, delta=1e-6)

    def test_training_reduces_loss_is_deterministic_and_resumes_bit_exactly(self):
        clips = synth_clips()
        first = train_video_pilot(clips, arch=ARCH, steps=40, learning_rate=0.01, seed=3, batch_size=2,
                                  eval_every=20, checkpoint_every=10)
        second = train_video_pilot(clips, arch=ARCH, steps=40, learning_rate=0.01, seed=3, batch_size=2,
                                   eval_every=20, checkpoint_every=10)
        self.assertEqual(first["runtime"], RUNTIME_ID)
        self.assertEqual(first["execution"]["status"], "executed_cpu_video_pilot")
        self.assertEqual(first["family"], "video")
        self.assertEqual(first["arch"], ARCH)
        self.assertEqual(first["clips"]["count"], 6)
        self.assertEqual((first["clips"]["train"], first["clips"]["validation"]), (5, 1))
        self.assertEqual((first["clips"]["frames"], first["clips"]["image_size"]), (4, 4))
        self.assertTrue(first["train_loss_decreased"])
        self.assertLess(first["final_train_loss"], first["initial_train_loss"] - 0.02)
        self.assertEqual(first["validation_loss_decreased"],
                         first["final_validation_loss"] < first["initial_validation_loss"])
        self.assertEqual(first["samples_seen"], 80)
        self.assertEqual(first["checkpoint"]["step"], 40)
        self.assertEqual(len(first["checkpoint"]["digest"]), 64)
        self.assertEqual(len(first["history"]), 2)
        self.assertEqual(len(first["samples"]), 1)
        sample = first["samples"][0]
        self.assertEqual(sample["frame_count"], 4)
        combined = hashlib.sha256()
        for index, frame in enumerate(sample["frames"]):
            self.assertEqual((frame["index"], frame["format"], frame["width"], frame["height"]), (index, "ppm-p6", 4, 4))
            raw = base64.b64decode(frame["ppm_base64"])
            combined.update(raw)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), frame["sha256"])
            parsed = parse_ppm(raw)
            self.assertEqual(parsed.shape, (4, 4, 3))
            self.assertEqual(int(parsed.min()), frame["pixel_min"])
            self.assertEqual(int(parsed.max()), frame["pixel_max"])
        self.assertEqual(combined.hexdigest(), sample["sha256"])
        self.assertEqual(second["final_train_loss"], first["final_train_loss"])
        self.assertEqual(second["checkpoint"]["digest"], first["checkpoint"]["digest"])
        self.assertEqual(second["samples"][0]["sha256"], sample["sha256"])
        other = train_video_pilot(clips, arch=ARCH, steps=40, learning_rate=0.01, seed=4, batch_size=2, eval_every=0)
        self.assertNotEqual(other["initial_train_loss"], first["initial_train_loss"])
        self.assertNotEqual(other["checkpoint"]["digest"], first["checkpoint"]["digest"])
        part = train_video_pilot(clips, arch=ARCH, steps=40, until=20, learning_rate=0.01, seed=3, batch_size=2,
                                 eval_every=0, checkpoint_every=20)
        self.assertFalse(part["complete"])
        self.assertEqual(part["ran_to_step"], 20)
        resumed = train_video_pilot(clips, arch=ARCH, steps=40, learning_rate=0.01, seed=3, batch_size=2,
                                    eval_every=0, checkpoint_every=10, resume=part["checkpoint"])
        self.assertEqual(resumed["start_step"], 20)
        self.assertTrue(resumed["complete"])
        self.assertEqual(resumed["final_train_loss"], first["final_train_loss"])
        self.assertEqual(resumed["final_validation_loss"], first["final_validation_loss"])
        self.assertEqual(resumed["checkpoint"]["digest"], first["checkpoint"]["digest"])
        self.assertEqual(resumed["samples"][0]["sha256"], sample["sha256"])

    def test_checkpoint_tamper_and_mismatch_are_refused(self):
        clips = synth_clips()
        result = train_video_pilot(clips, arch=ARCH, steps=4, learning_rate=0.01, seed=5, batch_size=2,
                                   eval_every=0, checkpoint_every=4)
        valid = result["checkpoint"]
        tampered = json.loads(json.dumps(valid))
        tampered["weights"]["W0"][0][0] += 0.1
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            load_checkpoint(tampered)
        for bad_state in ({"format": "other"}, {**valid, "family": "image"}, {**valid, "arch": "bad"},
                          {**valid, "step": -1}):
            with self.assertRaises(ValueError):
                load_checkpoint(bad_state)
        mismatches = [
            (clips, {"seed": 6}, "seed"),
            (clips[::-1].copy(), {"seed": 5}, "dataset digest"),
            (clips, {"seed": 5, "arch": {**ARCH, "hidden": 24}}, "architecture"),
            (clips, {"seed": 5, "learning_rate": 0.02}, "learning_rate"),
            (clips, {"seed": 5, "batch_size": 4}, "batch_size"),
            (clips, {"seed": 5, "until": 4}, "target step"),
        ]
        for data, overrides, message in mismatches:
            with self.subTest(message=message):
                kwargs = {"arch": ARCH, "steps": 8, "learning_rate": 0.01, "seed": 5, "batch_size": 2,
                          "eval_every": 0, "resume": valid, **overrides}
                with self.assertRaisesRegex(ValueError, message):
                    train_video_pilot(data, **kwargs)
        with self.assertRaises(ValueError):
            load_checkpoint({**valid, "digest": "0" * 64})

    def test_sampling_is_deterministic_bounded_and_validates_requests(self):
        model = VideoFlowMLP({"frames": 2, "image_size": 4, "hidden": 8, "depth": 1}, seed=1)
        first = sample_clips(model, count=2, steps=6, seed=9)
        second = sample_clips(model, count=2, steps=6, seed=9)
        other = sample_clips(model, count=2, steps=6, seed=10)
        self.assertEqual(len(first), 2)
        for left, right in zip(first, second, strict=True):
            self.assertEqual(left.dtype, np.uint8)
            self.assertEqual(left.shape, (2, 4, 4, 3))
            self.assertTrue(np.array_equal(left, right))
            for frame in left:
                self.assertEqual(parse_ppm(encode_ppm(frame)).shape, (4, 4, 3))
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(first, other, strict=True)))
        for kwargs in ({"count": 0}, {"count": 5}, {"steps": 1}, {"steps": 33}, {"seed": -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    sample_clips(model, **kwargs)

    def test_invalid_architectures_clips_and_training_arguments_are_refused(self):
        for arch in ({"frames": 1}, {"frames": 9}, {"image_size": 3}, {"image_size": 9}, {"hidden": 7},
                     {"hidden": 65}, {"depth": 0}, {"depth": 3}, {"unknown": 1}, "bad", {"frames": True}):
            with self.subTest(arch=arch):
                with self.assertRaises(ValueError):
                    validate_arch(arch)
        clips = synth_clips()
        for kwargs in ({"steps": 0}, {"steps": 201}, {"steps": True}, {"until": 0}, {"learning_rate": 0},
                       {"weight_decay": -1}, {"max_grad_norm": 0}, {"seed": -1}, {"batch_size": 9},
                       {"sample_count": 5}, {"sample_steps": 1}, {"eval_every": 100}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    train_video_pilot(clips, arch=ARCH, steps=kwargs.get("steps", 2),
                                      **{key: value for key, value in kwargs.items() if key != "steps"})

    def test_cli_trains_writes_checkpoint_and_parsable_frame_samples_and_resumes(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            clips_dir = work / "clips"
            for clip_index, clip in enumerate(synth_clips()):
                clip_dir = clips_dir / f"clip-{clip_index:02d}"
                clip_dir.mkdir(parents=True)
                for frame_index, frame in enumerate(clip):
                    (clip_dir / f"frame-{frame_index:02d}.ppm").write_bytes(encode_ppm(frame))
            output = work / "run"
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--clips-dir", str(clips_dir), "--output-dir", str(output),
                 "--steps", "12", "--hidden", "8", "--depth", "2", "--batch-size", "2", "--seed", "2",
                 "--eval-every", "6", "--checkpoint-every", "6", "--samples", "2"],
                capture_output=True, text=True, timeout=120, cwd=str(ROOT))
            self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["runtime"], RUNTIME_ID)
            self.assertEqual(summary["ran_to_step"], 12)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["checkpoint"]["step"], 12)
            self.assertEqual(len(summary["samples"]), 2)
            for name in ("metrics.json", "checkpoint.json", "checkpoint-step-6.json", "checkpoint-step-12.json",
                         "sample-0-frame-0.ppm", "sample-0-frame-3.ppm", "sample-1-frame-0.ppm",
                         "sample-1-frame-3.ppm"):
                self.assertTrue((output / name).is_file(), name)
            for sample in summary["samples"]:
                self.assertEqual(sample["frame_count"], 4)
                for frame in sample["frames"]:
                    raw = (output / f"sample-{sample['index']}-frame-{frame['index']}.ppm").read_bytes()
                    self.assertEqual(parse_ppm(raw).shape, (4, 4, 3))
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), frame["sha256"])
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["checkpoint"], summary["checkpoint"])
            resumed = subprocess.run(
                [sys.executable, str(SCRIPT), "--clips-dir", str(clips_dir), "--output-dir", str(work / "resumed"),
                 "--steps", "16", "--hidden", "8", "--depth", "2", "--batch-size", "2", "--seed", "2",
                 "--eval-every", "6", "--checkpoint-every", "6", "--resume", str(output / "checkpoint.json")],
                capture_output=True, text=True, timeout=120, cwd=str(ROOT))
            self.assertEqual(resumed.returncode, 0, resumed.stderr[-2000:])
            resumed_body = json.loads(resumed.stdout)
            self.assertEqual(resumed_body["start_step"], 12)
            self.assertTrue(resumed_body["complete"])
            self.assertEqual(resumed_body["checkpoint"]["step"], 16)
            bad_dir = work / "bad"
            (bad_dir / "clip-0").mkdir(parents=True)
            (bad_dir / "clip-0" / "frame-0.ppm").write_text("not an image")
            failed = subprocess.run(
                [sys.executable, str(SCRIPT), "--clips-dir", str(bad_dir), "--output-dir", str(work / "bad-run")],
                capture_output=True, text=True, timeout=60, cwd=str(ROOT))
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("PPM", failed.stderr)


class VideoPilotApiTests(TestCase):
    def setUp(self):
        from modelanvil.core.tenancy import reset_context
        from modelanvil.identity.models import Project, Role, Team, Tenant
        reset_context()
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(name="Video pilot", slug="video-pilot")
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
        clips = [[base64.b64encode(encode_ppm(frame)).decode("ascii") for frame in clip] for clip in synth_clips()]
        return {"clips": clips, "steps": 24, "arch": {"hidden": 8, "depth": 2}, "learning_rate": 0.01,
                "seed": 4, "batch_size": 2, "samples": 2, **overrides}

    def test_video_pilot_endpoint_trains_from_scratch_and_returns_verified_frame_samples(self):
        response = self.engineer.post("/api/v1/training-runs/frontier-video-pilot/", self.payload(), format="json")
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response["Cache-Control"], "no-store")
        body = response.json()
        self.assertEqual(body["runtime"], RUNTIME_ID)
        self.assertEqual(body["family"], "video")
        self.assertEqual(body["arch"], {"frames": 4, "image_size": 4, "hidden": 8, "depth": 2})
        self.assertEqual(body["execution"]["status"], "executed_cpu_video_pilot")
        self.assertTrue(body["complete"])
        self.assertEqual(body["ran_to_step"], 24)
        self.assertEqual(body["clips"]["count"], 6)
        self.assertEqual((body["clips"]["train"], body["clips"]["validation"]), (5, 1))
        self.assertEqual((body["clips"]["frames"], body["clips"]["image_size"]), (4, 4))
        self.assertEqual(body["checkpoint"]["step"], 24)
        self.assertEqual(len(body["checkpoint"]["digest"]), 64)
        self.assertEqual(len(body["samples"]), 2)
        self.assertLess(body["final_train_loss"], body["initial_train_loss"])
        self.assertEqual(len(body["history"]), 2)
        for sample in body["samples"]:
            self.assertEqual(sample["frame_count"], 4)
            digest = hashlib.sha256()
            for frame in sample["frames"]:
                raw = base64.b64decode(frame["ppm_base64"])
                digest.update(raw)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), frame["sha256"])
                self.assertEqual(parse_ppm(raw).shape, (4, 4, 3))
                self.assertEqual((frame["format"], frame["width"], frame["height"]), ("ppm-p6", 4, 4))
            self.assertEqual(digest.hexdigest(), sample["sha256"])

    def test_video_pilot_endpoint_rejects_bad_inputs_and_viewers(self):
        valid = self.payload()
        small_frame = base64.b64encode(encode_ppm(synth_clips(1, 2, 4)[0][0])).decode("ascii")
        big_frame = base64.b64encode(encode_ppm(np.zeros((5, 5, 3), dtype=np.uint8))).decode("ascii")
        bad_cases = [
            [], {"clips": valid["clips"][:1]}, {"clips": "not-a-list"},
            {"clips": [valid["clips"][0]] * 17},
            {"clips": [[small_frame]] + valid["clips"][1:]},
            {"clips": [[small_frame] * 9] + valid["clips"][1:]},
            {"clips": [[small_frame] * 3] + valid["clips"][1:]},
            {"clips": [["!!!not-base64!!!", *valid["clips"][0][1:]]] + valid["clips"][1:]},
            {"clips": [[base64.b64encode(b"not a ppm").decode("ascii"), *valid["clips"][0][1:]]] + valid["clips"][1:]},
            {"clips": [[big_frame, *valid["clips"][0][1:]]] + valid["clips"][1:]},
            {**valid, "steps": 0}, {**valid, "steps": 61}, {**valid, "steps": True},
            {**valid, "learning_rate": 0}, {**valid, "seed": -1}, {**valid, "batch_size": 9},
            {**valid, "samples": 5}, {**valid, "arch": {"hidden": 8, "unknown": 1}},
            {**valid, "arch": {"depth": 3}}, {**valid, "extra": 1},
        ]
        for bad in bad_cases:
            with self.subTest(bad=str(bad)[:80]):
                self.assertEqual(
                    self.engineer.post("/api/v1/training-runs/frontier-video-pilot/", bad, format="json").status_code,
                    400)
        self.assertEqual(self.viewer.post("/api/v1/training-runs/frontier-video-pilot/", valid, format="json").status_code,
                         403)
        self.assertIn(APIClient().post("/api/v1/training-runs/frontier-video-pilot/", valid, format="json").status_code,
                      (401, 403))
