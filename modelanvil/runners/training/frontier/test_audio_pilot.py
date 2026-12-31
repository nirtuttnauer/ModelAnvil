"""Bounded from-scratch CPU rectified-flow audio/music waveform pilot: WAV, gradients, training, checkpoints, CLI, API."""
import base64
import hashlib
import io
import json
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from django.test import SimpleTestCase, TestCase
from rest_framework.test import APIClient

from modelanvil.runners.training.frontier import audio_pilot as pilot
from modelanvil.runners.training.frontier.audio_pilot import (
    RUNTIME_ID,
    WaveFlowMLP,
    encode_wav,
    load_checkpoint,
    parse_wav,
    sample_clips,
    train_audio_pilot,
    validate_arch,
)

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "run_frontier_audio_pilot.py"
SAMPLE_RATE = 8000
ARCH = {"samples": 128, "hidden": 16, "depth": 2}


def synth_clips(count=8, samples=128, rate=SAMPLE_RATE):
    t = np.arange(samples) / rate
    frequencies = (220, 277, 330, 392, 440, 523, 659, 784, 880, 988)
    clips = []
    for index in range(count):
        frequency = frequencies[index % len(frequencies)]
        wave_data = 0.6 * np.sin(2 * np.pi * frequency * t + index * 0.3) + 0.15 * np.sin(2 * np.pi * frequency * 2 * t)
        clips.append(np.rint(np.clip(wave_data, -1, 1) * 32767).astype(np.int16))
    return np.stack(clips)


class AudioPilotTests(SimpleTestCase):
    def test_wav_round_trip_preserves_pcm_samples_and_refuses_bad_clips(self):
        samples = np.array([-32768, -1, 0, 1, 32767, 1234, -4321] * 20, dtype=np.int16)
        raw = encode_wav(samples, SAMPLE_RATE)
        decoded, rate = parse_wav(raw)
        self.assertEqual(rate, SAMPLE_RATE)
        self.assertTrue(np.array_equal(decoded, samples))
        self.assertEqual(decoded.dtype, np.int16)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as stream:
            stream.setnchannels(2)
            stream.setsampwidth(2)
            stream.setframerate(SAMPLE_RATE)
            stream.writeframes(np.zeros(256, dtype="<i2").tobytes())
        stereo = buffer.getvalue()
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(1)
            stream.setframerate(SAMPLE_RATE)
            stream.writeframes(b"\x80" * 128)
        eight_bit = buffer.getvalue()
        short = encode_wav(np.zeros(32, dtype=np.int16), SAMPLE_RATE)
        long = encode_wav(np.zeros(600, dtype=np.int16), SAMPLE_RATE)
        rate_buffer = io.BytesIO()
        with wave.open(rate_buffer, "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(1000)
            stream.writeframes(np.zeros(128, dtype="<i2").tobytes())
        low_rate = rate_buffer.getvalue()
        bad = [b"", b"not a wav", stereo, eight_bit, short, long, low_rate, b"RIFF" + b"\x00" * 9000]
        for case in bad:
            with self.subTest(case=case[:12]):
                with self.assertRaises(ValueError):
                    parse_wav(case)
        for samples_bad, rate_bad in ((samples.astype(np.float32), SAMPLE_RATE),
                                      (np.array([40000], dtype=np.int32), SAMPLE_RATE),
                                      (np.array([], dtype=np.int16), SAMPLE_RATE),
                                      (samples, 1000)):
            with self.subTest(rate=rate_bad):
                with self.assertRaises(ValueError):
                    encode_wav(samples_bad, rate_bad)

    def test_wave_flow_mlp_gradients_match_finite_differences(self):
        model = WaveFlowMLP({"samples": 64, "hidden": 8, "depth": 2}, seed=7)
        prepared = pilot.prepare_clips(synth_clips(2, 64), samples=64, sample_rate=SAMPLE_RATE, validation_fraction=0.5)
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
        clips = synth_clips()
        first = train_audio_pilot(clips, SAMPLE_RATE, arch=ARCH, steps=40, learning_rate=0.01, seed=3,
                                  batch_size=2, eval_every=20, checkpoint_every=10)
        second = train_audio_pilot(clips, SAMPLE_RATE, arch=ARCH, steps=40, learning_rate=0.01, seed=3,
                                   batch_size=2, eval_every=20, checkpoint_every=10)
        self.assertEqual(first["runtime"], RUNTIME_ID)
        self.assertEqual(first["execution"]["status"], "executed_cpu_audio_pilot")
        self.assertEqual(first["family"], "music")
        self.assertEqual(first["arch"], ARCH)
        self.assertEqual(first["sample_rate"], SAMPLE_RATE)
        self.assertTrue(first["train_loss_decreased"])
        self.assertLess(first["final_train_loss"], first["initial_train_loss"] - 0.02)
        self.assertTrue(first["validation_loss_decreased"])
        self.assertEqual(first["clips"]["count"], 8)
        self.assertEqual((first["clips"]["train"], first["clips"]["validation"]), (6, 2))
        self.assertEqual(first["clips"]["samples"], 128)
        self.assertEqual(first["samples_seen"], 80)
        self.assertEqual(first["checkpoint"]["step"], 40)
        self.assertEqual(len(first["checkpoint"]["digest"]), 64)
        self.assertEqual(len(first["history"]), 2)
        self.assertEqual(len(first["samples"]), 1)
        sample = first["samples"][0]
        self.assertEqual((sample["format"], sample["sample_rate"], sample["samples"]), ("wav-pcm16-mono", SAMPLE_RATE, 128))
        raw = base64.b64decode(sample["wav_base64"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), sample["sha256"])
        pcm, rate = parse_wav(raw)
        self.assertEqual((pcm.shape, rate), ((128,), SAMPLE_RATE))
        self.assertGreaterEqual(int(pcm.min()), -32768)
        self.assertLessEqual(int(pcm.max()), 32767)
        self.assertEqual(int(np.abs(pcm.astype(np.int32)).max()), sample["peak"])
        self.assertEqual(second["final_train_loss"], first["final_train_loss"])
        self.assertEqual(second["checkpoint"]["digest"], first["checkpoint"]["digest"])
        self.assertEqual(second["samples"][0]["sha256"], sample["sha256"])
        other_seed = train_audio_pilot(clips, SAMPLE_RATE, arch=ARCH, steps=40, learning_rate=0.01, seed=4,
                                       batch_size=2, eval_every=0)
        self.assertNotEqual(other_seed["initial_train_loss"], first["initial_train_loss"])
        self.assertNotEqual(other_seed["checkpoint"]["digest"], first["checkpoint"]["digest"])
        part = train_audio_pilot(clips, SAMPLE_RATE, arch=ARCH, steps=40, until=20, learning_rate=0.01, seed=3,
                                 batch_size=2, eval_every=0, checkpoint_every=20)
        self.assertFalse(part["complete"])
        self.assertEqual(part["ran_to_step"], 20)
        resumed = train_audio_pilot(clips, SAMPLE_RATE, arch=ARCH, steps=40, learning_rate=0.01, seed=3,
                                    batch_size=2, eval_every=0, checkpoint_every=10, resume=part["checkpoint"])
        self.assertEqual(resumed["start_step"], 20)
        self.assertTrue(resumed["complete"])
        self.assertEqual(resumed["final_train_loss"], first["final_train_loss"])
        self.assertEqual(resumed["final_validation_loss"], first["final_validation_loss"])
        self.assertEqual(resumed["checkpoint"]["digest"], first["checkpoint"]["digest"])
        self.assertEqual(resumed["samples"][0]["sha256"], sample["sha256"])

    def test_checkpoint_tamper_and_mismatch_are_refused(self):
        clips = synth_clips()
        result = train_audio_pilot(clips, SAMPLE_RATE, arch=ARCH, steps=4, learning_rate=0.01, seed=5,
                                   batch_size=2, eval_every=0, checkpoint_every=4)
        valid = result["checkpoint"]
        tampered = json.loads(json.dumps(valid))
        tampered["weights"]["W0"][0][0] += 0.1
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            load_checkpoint(tampered)
        for bad_state in ({"format": "other"}, {**valid, "family": "image"}, {**valid, "arch": "bad"},
                          {**valid, "sample_rate": 10}):
            with self.assertRaises(ValueError):
                load_checkpoint(bad_state)
        mismatches = [
            (clips, SAMPLE_RATE, {"seed": 6}, "seed"),
            (synth_clips(count=8, samples=128, rate=16000), 16000, {"seed": 5}, "sample_rate"),
            (clips[::-1].copy(), SAMPLE_RATE, {"seed": 5}, "dataset digest"),
            (clips, SAMPLE_RATE, {"seed": 5, "arch": {**ARCH, "hidden": 24}}, "architecture"),
            (clips, SAMPLE_RATE, {"seed": 5, "learning_rate": 0.02}, "learning_rate"),
            (clips, SAMPLE_RATE, {"seed": 5, "batch_size": 4}, "batch_size"),
            (clips, SAMPLE_RATE, {"seed": 5, "until": 4}, "target step"),
        ]
        for data, rate, overrides, message in mismatches:
            with self.subTest(message=message):
                kwargs = {"arch": ARCH, "steps": 8, "learning_rate": 0.01, "seed": 5, "batch_size": 2,
                          "eval_every": 0, "resume": valid, **overrides}
                with self.assertRaisesRegex(ValueError, message):
                    train_audio_pilot(data, rate, **kwargs)
        with self.assertRaises(ValueError):
            load_checkpoint({**valid, "digest": "0" * 64})

    def test_sampling_is_deterministic_bounded_and_validates_requests(self):
        model = WaveFlowMLP({"samples": 64, "hidden": 8, "depth": 1}, seed=1)
        first = sample_clips(model, count=2, steps=6, seed=9)
        second = sample_clips(model, count=2, steps=6, seed=9)
        other = sample_clips(model, count=2, steps=6, seed=10)
        self.assertEqual(len(first), 2)
        for left, right in zip(first, second, strict=True):
            self.assertEqual(left.dtype, np.int16)
            self.assertEqual(left.shape, (64,))
            self.assertTrue(np.array_equal(left, right))
            parse_wav(encode_wav(left, SAMPLE_RATE))
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(first, other, strict=True)))
        for kwargs in ({"count": 0}, {"count": 5}, {"steps": 1}, {"steps": 33}, {"seed": -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    sample_clips(model, **kwargs)

    def test_invalid_architectures_clips_and_training_arguments_are_refused(self):
        for arch in ({"samples": 32}, {"samples": 513}, {"hidden": 7}, {"hidden": 65}, {"depth": 0},
                     {"depth": 3}, {"unknown": 1}, "bad", {"samples": True}, {"hidden": 8.5}):
            with self.subTest(arch=arch):
                with self.assertRaises(ValueError):
                    validate_arch(arch)
        clips = synth_clips()
        with self.assertRaises(ValueError):
            pilot.prepare_clips(clips[:1], samples=128, sample_rate=SAMPLE_RATE)
        with self.assertRaises(ValueError):
            pilot.prepare_clips(np.stack([clips[0]] * 33), samples=128, sample_rate=SAMPLE_RATE)
        with self.assertRaises(ValueError):
            pilot.prepare_clips(clips.astype(np.float64), samples=128, sample_rate=SAMPLE_RATE)
        with self.assertRaises(ValueError):
            pilot.prepare_clips(clips.astype(np.int32) + 40000, samples=128, sample_rate=SAMPLE_RATE)
        with self.assertRaises(ValueError):
            pilot.prepare_clips(clips[:, :64], samples=128, sample_rate=SAMPLE_RATE)
        with self.assertRaises(ValueError):
            pilot.prepare_clips(clips, samples=128, sample_rate=100)
        with self.assertRaises(ValueError):
            pilot.prepare_clips(clips, samples=128, sample_rate=SAMPLE_RATE, validation_fraction=0.9)
        with self.assertRaises(ValueError):
            pilot.prepare_clips(clips.reshape(-1), samples=128, sample_rate=SAMPLE_RATE)
        for kwargs in ({"steps": 0}, {"steps": 201}, {"steps": True}, {"until": 0}, {"learning_rate": 0},
                       {"weight_decay": -1}, {"max_grad_norm": 0}, {"seed": -1}, {"batch_size": 9},
                       {"sample_count": 5}, {"sample_steps": 1}, {"eval_every": 100}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    train_audio_pilot(clips, SAMPLE_RATE, arch=ARCH, steps=kwargs.get("steps", 2),
                                      **{key: value for key, value in kwargs.items() if key != "steps"})

    def test_cli_trains_writes_checkpoint_and_parsable_wav_samples_and_resumes(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            clips_dir = work / "clips"
            clips_dir.mkdir()
            for index, pcm in enumerate(synth_clips()):
                (clips_dir / f"clip-{index}.wav").write_bytes(encode_wav(pcm, SAMPLE_RATE))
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
                         "sample-0.wav", "sample-1.wav"):
                self.assertTrue((output / name).is_file(), name)
            for sample in summary["samples"]:
                raw = (output / f"sample-{sample['index']}.wav").read_bytes()
                pcm, rate = parse_wav(raw)
                self.assertEqual((pcm.shape, rate), ((128,), SAMPLE_RATE))
                self.assertEqual(hashlib.sha256(raw).hexdigest(), sample["sha256"])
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
            bad_dir.mkdir()
            (bad_dir / "bad.wav").write_text("not audio")
            failed = subprocess.run(
                [sys.executable, str(SCRIPT), "--clips-dir", str(bad_dir), "--output-dir", str(work / "bad-run")],
                capture_output=True, text=True, timeout=60, cwd=str(ROOT))
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("WAV", failed.stderr)


class AudioPilotApiTests(TestCase):
    def setUp(self):
        from modelanvil.core.tenancy import reset_context
        from modelanvil.identity.models import Project, Role, Team, Tenant
        reset_context()
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(name="Audio pilot", slug="audio-pilot")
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
        clips = [base64.b64encode(encode_wav(pcm, SAMPLE_RATE)).decode("ascii") for pcm in synth_clips()]
        return {"clips": clips, "steps": 24, "arch": {"hidden": 8, "depth": 2}, "learning_rate": 0.01,
                "seed": 4, "batch_size": 2, "samples": 2, **overrides}

    def test_audio_pilot_endpoint_trains_from_scratch_and_returns_verified_wav_samples(self):
        response = self.engineer.post("/api/v1/training-runs/frontier-audio-pilot/", self.payload(), format="json")
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response["Cache-Control"], "no-store")
        body = response.json()
        self.assertEqual(body["runtime"], RUNTIME_ID)
        self.assertEqual(body["family"], "music")
        self.assertEqual(body["arch"], {"samples": 128, "hidden": 8, "depth": 2})
        self.assertEqual(body["sample_rate"], SAMPLE_RATE)
        self.assertEqual(body["execution"]["status"], "executed_cpu_audio_pilot")
        self.assertTrue(body["complete"])
        self.assertEqual(body["ran_to_step"], 24)
        self.assertEqual(body["clips"]["count"], 8)
        self.assertEqual((body["clips"]["train"], body["clips"]["validation"]), (6, 2))
        self.assertEqual(body["checkpoint"]["step"], 24)
        self.assertEqual(len(body["checkpoint"]["digest"]), 64)
        self.assertEqual(len(body["samples"]), 2)
        self.assertLess(body["final_train_loss"], body["initial_train_loss"])
        self.assertEqual(len(body["history"]), 2)
        for sample in body["samples"]:
            raw = base64.b64decode(sample["wav_base64"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), sample["sha256"])
            pcm, rate = parse_wav(raw)
            self.assertEqual((pcm.shape, rate, sample["samples"], sample["sample_rate"]),
                             ((128,), SAMPLE_RATE, 128, SAMPLE_RATE))
            self.assertEqual(sample["format"], "wav-pcm16-mono")
            self.assertEqual(int(np.abs(pcm.astype(np.int32)).max()), sample["peak"])

    def test_audio_pilot_endpoint_rejects_bad_inputs_and_viewers(self):
        valid = self.payload()
        short = base64.b64encode(encode_wav(synth_clips(1, 64)[0], SAMPLE_RATE)).decode("ascii")
        other_rate = base64.b64encode(encode_wav(synth_clips(1, 128, 16000)[0], 16000)).decode("ascii")
        bad_cases = [
            [], {"clips": valid["clips"][:1]}, {"clips": "not-a-list"}, {"clips": [valid["clips"][0]] * 33},
            {"clips": ["!!!not-base64!!!", *valid["clips"][1:]]},
            {"clips": [base64.b64encode(b"not a wav").decode("ascii"), *valid["clips"][1:]]},
            {"clips": [short, *valid["clips"][1:]]}, {"clips": [other_rate, *valid["clips"][1:]]},
            {**valid, "steps": 0}, {**valid, "steps": 61}, {**valid, "steps": True},
            {**valid, "learning_rate": 0}, {**valid, "seed": -1}, {**valid, "batch_size": 9},
            {**valid, "samples": 5}, {**valid, "arch": {"hidden": 8, "unknown": 1}},
            {**valid, "arch": {"depth": 3}}, {**valid, "extra": 1},
        ]
        for bad in bad_cases:
            with self.subTest(bad=str(bad)[:80]):
                self.assertEqual(
                    self.engineer.post("/api/v1/training-runs/frontier-audio-pilot/", bad, format="json").status_code,
                    400)
        self.assertEqual(self.viewer.post("/api/v1/training-runs/frontier-audio-pilot/", valid, format="json").status_code,
                         403)
        self.assertIn(APIClient().post("/api/v1/training-runs/frontier-audio-pilot/", valid, format="json").status_code,
                      (401, 403))
