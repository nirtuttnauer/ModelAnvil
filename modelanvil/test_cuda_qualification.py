"""CUDA preflight and evidence validation, without CUDA hardware (#288)."""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from django.test import SimpleTestCase

from modelanvil import cuda_qualification as cq

FAKE_A100 = {
    "available": True, "device_count": 1, "device_index": 0,
    "device_name": "NVIDIA A100-SXM4-80GB", "cuda_version": "12.6",
    "torch_version": "2.13.0+cu126",
}


def _report(**changes):
    report = {
        "schema": cq.EVIDENCE_SCHEMA,
        "device": "cuda:0",
        "gpu_sku": "NVIDIA A100-SXM4-80GB",
        "cuda_version": "12.6",
        "torch_version": "2.13.0+cu126",
        "driver_version": "560.35.03",
        "contract_digest": "a" * 64,
        "build_digest": "b" * 64,
        "steps": [{"step": step, "loss": 1.0 / step, "elapsed_seconds": 0.5, "checkpoint_sha256": f"{step:064x}"}
                  for step in (1, 2, 3)],
        "recovery_identical": True,
        "usage_settled_steps": 3,
        "candidate_sha256": "c" * 64,
    }
    report.update(changes)
    return report


class CudaEnvironmentTests(SimpleTestCase):
    def test_a_cuda_host_is_normalized(self):
        self.assertEqual(cq.environment_problems(FAKE_A100), [])
        self.assertEqual(cq.environment(FAKE_A100), {
            "device": "cuda:0", "gpu_sku": "NVIDIA A100-SXM4-80GB", "cuda_version": "12.6",
            "torch_version": "2.13.0+cu126", "driver_version": "unknown", "device_count": 1,
        })

    def test_a_cpu_only_host_gets_an_actionable_refusal(self):
        for info, expected in (
            ({"available": False, "device_count": 0}, "CUDA is unavailable"),
            ({**FAKE_A100, "device_count": 0}, "no devices"),
            ({**FAKE_A100, "cuda_version": None}, "no CUDA version"),
            ({**FAKE_A100, "device_name": "  "}, "no name"),
        ):
            with self.subTest(expected=expected), self.assertRaisesRegex(cq.CudaUnavailable, expected):
                cq.environment(info)
        with self.assertRaisesRegex(cq.CudaUnavailable, "outside"):
            cq.environment({**FAKE_A100, "device_index": 4})

    def test_probe_reads_only_the_identity_fields(self):
        fake = SimpleNamespace(
            __version__="2.13.0+cu126",
            cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                 get_device_name=lambda index: "NVIDIA A100-SXM4-80GB"),
            version=SimpleNamespace(cuda="12.6"),
        )
        self.assertEqual(cq.probe(fake), FAKE_A100)


class CudaEvidenceTests(SimpleTestCase):
    def test_a_complete_report_passes(self):
        self.assertEqual(cq.evidence_problems(_report()), [])

    def test_each_missing_measurement_is_named(self):
        cases = {
            "schema": {"schema": "other"},
            "device": {"device": "mps:0"},
            "gpu_sku": {"gpu_sku": ""},
            "cuda_version": {"cuda_version": ""},
            "contract_digest": {"contract_digest": "short"},
            "at least": {"steps": []},
            "recovery": {"recovery_identical": False},
            "settled": {"usage_settled_steps": 2},
            "candidate": {"candidate_sha256": None},
        }
        for expected, changes in cases.items():
            with self.subTest(expected=expected):
                problems = cq.evidence_problems(_report(**changes))
                self.assertTrue(any(expected in problem for problem in problems), problems)
        bad_step = _report(steps=[
            {"step": 1, "loss": float("nan"), "elapsed_seconds": 0, "checkpoint_sha256": "x"},
            {"step": 1, "loss": 1.0, "elapsed_seconds": 1.0, "checkpoint_sha256": "d" * 64},
            {"step": 3, "loss": 0.5, "elapsed_seconds": 1.0, "checkpoint_sha256": "e" * 64},
        ])
        joined = " ".join(cq.evidence_problems(bad_step))
        for expected in ("finite measured loss", "positive measured duration", "checkpoint hash", "duplicated"):
            self.assertIn(expected, joined)

    def test_the_pilot_report_is_shaped_into_evidence(self):
        pilot = {
            "run_id": "run-1", "scope": "pilot",
            "metrics": [{"step": 1, "loss": 0.9, "engine_wall_seconds": 0.4},
                        {"step": 2, "loss": 0.8, "engine_wall_seconds": 0.5},
                        {"step": 3, "loss": 0.7, "engine_wall_seconds": 0.6}],
            "checkpoints": [{"step": step, "weights_sha256": f"{step:064x}"} for step in (1, 2, 3)],
            "budget": [{"reserved": "3.000000", "settled": "3.000000"}],
        }
        report = cq.evidence_from_pilot(pilot, hardware=cq.environment(FAKE_A100),
                                        contract_digest="a" * 64, build_digest="b" * 64,
                                        recovery_identical=True)
        self.assertEqual(cq.evidence_problems(report), [])
        self.assertEqual(report["candidate_sha256"], f"{3:064x}")

    def test_registration_replaces_the_cuda_row_and_rejects_unknown_areas(self):
        manifest = {"readme_rows": [{"area": cq.CAPABILITY_AREA, "level": "configuration_only", "evidence": []},
                                    {"area": "Other", "level": "configuration_only", "evidence": []}]}
        entry = cq.capability_entry(_report(), "verification/cuda/cuda-qualification.json")
        merged = cq.merge_capability(copy.deepcopy(manifest), entry)
        self.assertEqual(merged["readme_rows"][0], entry)
        self.assertEqual(merged["readme_rows"][1], manifest["readme_rows"][1])
        with self.assertRaisesRegex(ValueError, "No capability row"):
            cq.merge_capability(manifest, {**entry, "area": "Unknown"})

    def test_evidence_file_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = cq.write_evidence(Path(tmp), _report())
            second = cq.write_evidence(Path(tmp), _report())
            self.assertEqual(first, second)
            self.assertEqual(json.loads(first.read_text())["schema"], cq.EVIDENCE_SCHEMA)
