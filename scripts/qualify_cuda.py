#!/usr/bin/env python3
"""One-command first CUDA training qualification (#288).

Run on an NVIDIA host with the pinned GPU environment installed::

    python scripts/qualify_cuda.py --model-dir /path/to/smollm2-135m --output /new/directory
    python scripts/qualify_cuda.py ... --register   # also update the capability registry + README

The command refuses a non-CUDA host with the exact reason, runs the existing
bounded qualification (``scripts/qualify_hf_gpu.py``), validates the recorded
evidence, and writes ``cuda-qualification.json`` plus ``report.md``. It never
fabricates a GPU result.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modelanvil import cuda_qualification as cq  # noqa: E402

CAPABILITIES = ROOT / "docs" / "engineering" / "supported-capabilities.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Verified pinned SmolLM2 snapshot.")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the pilot and evidence.")
    parser.add_argument("--recipe", choices=["full_sft", "lora_adapter"], default="full_sft")
    parser.add_argument("--register", action="store_true",
                        help="Merge the measured row into supported-capabilities.json and regenerate the README.")
    args = parser.parse_args(argv)

    try:
        import torch
    except ImportError:
        print("CUDA qualification needs the pinned GPU environment (torch is not importable).", file=sys.stderr)
        return 2
    try:
        hardware = cq.environment(cq.probe(torch))
    except cq.CudaUnavailable as error:
        print(f"CUDA qualification cannot run here: {error}", file=sys.stderr)
        return 2

    args.output = args.output.resolve()
    if args.output.exists() and any(args.output.iterdir()):
        print("Choose a new or empty output directory.", file=sys.stderr)
        return 2
    args.output.mkdir(parents=True, exist_ok=True)
    pilot_dir = args.output / "pilot"
    command = [sys.executable, str(ROOT / "scripts" / "qualify_hf_gpu.py"),
               "--model-dir", str(args.model_dir.resolve()), "--device", hardware["device"],
               "--recipe", args.recipe, "--output", str(pilot_dir)]
    print("+ " + " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode:
        return completed.returncode

    pilot = json.loads((pilot_dir / "task13-gpu-pilot.json").read_text())
    recovery_path = pilot_dir / "task13-gpu-recovery.json"
    recovery = json.loads(recovery_path.read_text()) if recovery_path.is_file() else {}
    from modelanvil.runners.training import hf_runtime
    report = cq.evidence_from_pilot(
        pilot, hardware=hardware, contract_digest=hf_runtime.CONTRACT_DIGEST,
        build_digest=hf_runtime.build_digest(),
        recovery_identical=(recovery.get("recovery") or {}).get("exactly_matches_uninterrupted"),
    )
    problems = cq.evidence_problems(report)
    if problems:
        print("The CUDA pilot did not produce registerable evidence:", file=sys.stderr)
        for problem in problems:
            print(f"- {problem}", file=sys.stderr)
        return 1

    path = cq.write_evidence(args.output, report)
    (args.output / "report.md").write_text(
        f"# First CUDA training qualification\n\n"
        f"- Device: `{report['device']}` ({report['gpu_sku']})\n"
        f"- CUDA {report['cuda_version']}, PyTorch {report['torch_version']}, driver {report['driver_version']}\n"
        f"- Steps: {len(report['steps'])}, recovery identical: {report['recovery_identical']}, "
        f"settled steps: {report['usage_settled_steps']}\n"
        f"- Candidate weights SHA-256: `{report['candidate_sha256']}`\n"
        f"- Contract `{report['contract_digest']}`, build `{report['build_digest']}`\n\n"
        f"Scope: {report.get('scope') or 'bounded local CUDA pilot'}. Other vendors and production remain unqualified.\n")
    if args.register:
        manifest = json.loads(CAPABILITIES.read_text())
        cq.merge_capability(manifest, cq.capability_entry(
            report, str(path.relative_to(ROOT / "docs" / "engineering"))))
        CAPABILITIES.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "capability_labels.py"), "--write-readme"],
                       cwd=ROOT, check=True)
    print(f"Recorded CUDA qualification evidence at {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
