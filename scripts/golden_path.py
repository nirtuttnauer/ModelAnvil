#!/usr/bin/env python3
"""Clone a pinned SHA, run the documented install, and train SmolLM2-135M on CPU.

The install commands are the fenced block marked in docs/engineering/developer-guide.md. No Hub token is
read or sent. A failed download, or a file that does not match the pinned
checksum, exits non-zero before any training step. After those steps, the
native export is loaded in separate processes by scripts/verify_cpu_export.py
and scripts/hf_candidate_infer.py. Each process must return tokens. The base
snapshot stays pinned by digest. This checks that the path runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

MAX_STEPS = 10
DEFAULT_STEPS = 3
REMOTE = "https://github.com/nirtuttnauer/ModelAnvil.git"
INSTALL_START = "<!-- golden-path-install:start -->"
INSTALL_END = "<!-- golden-path-install:end -->"
TRAIN_START = "<!-- golden-path-train:start -->"
TRAIN_END = "<!-- golden-path-train:end -->"
GUIDE = "docs/engineering/developer-guide.md"
_SHA = re.compile(r"[0-9a-f]{40}")
_FENCE = re.compile(r"```sh\n(.*?)```", re.DOTALL)


def fenced_commands(text: str, start: str, end: str) -> list[str]:
    begin = text.find(start)
    stop = text.find(end, begin + len(start) if begin >= 0 else 0)
    if begin < 0 or stop < 0:
        raise ValueError("The developer guide is missing the documented golden-path commands.")
    match = _FENCE.search(text[begin + len(start) : stop])
    if match is None:
        raise ValueError("The golden-path block has no shell fence.")
    commands = [line.strip() for line in match.group(1).splitlines() if line.strip() and not line.strip().startswith("#")]
    if not commands:
        raise ValueError("The golden-path block is empty.")
    return commands


def install_commands(text: str) -> list[str]:
    return fenced_commands(text, INSTALL_START, INSTALL_END)


def train_command(text: str, steps: int) -> str:
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"Golden path trains 1–{MAX_STEPS} CPU steps.")
    commands = fenced_commands(text, TRAIN_START, TRAIN_END)
    if len(commands) != 1 or "--steps" not in commands[0]:
        raise ValueError("The training block must be one command with --steps.")
    updated, count = re.subn(r"--steps\s+\d+", f"--steps {steps}", commands[0], count=1)
    if count != 1 or f"--steps {steps}" not in updated:
        raise ValueError("Could not set the documented training step count.")
    return updated


def verify_snapshot(directory: Path, hashes: dict[str, str], limits: dict) -> None:
    """Fail closed when a pinned file is missing, the wrong size, or retampered."""
    for name, expected in hashes.items():
        path = directory / name
        maximum = limits["weight_bytes"] if name.endswith(".safetensors") else limits["aux_bytes"]
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ValueError(f"{name}: pinned file is missing after download") from exc
        if not 1 <= size <= maximum:
            raise ValueError(f"{name}: pinned file is outside its verified size limit")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name}: pinned SmolLM2 checksum changed; refusing to train")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _independent_env() -> dict[str, str]:
    """Offline child environment. Hub tokens and the parent import path stay out."""
    env = os.environ.copy()
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN", "PYTHONPATH"):
        env.pop(name, None)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = "1"
    return env


def _run_independent(command: list[str]) -> dict:
    script = Path(command[2]).name if len(command) > 2 and command[1] == "-I" else Path(command[0]).name
    print(f"loading exported candidate with {script}", flush=True)
    completed = subprocess.run(command, stdout=subprocess.PIPE, text=True, env=_independent_env())
    if completed.returncode != 0:
        raise RuntimeError(f"{script} exited {completed.returncode}")
    payload = None
    for line in reversed(completed.stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{"):
            payload = json.loads(stripped)
            break
    if not isinstance(payload, dict):
        raise RuntimeError(f"{script} did not return a JSON object")
    tokens = payload.get("generated_token_ids")
    if not isinstance(tokens, list) or not tokens or any(type(item) is not int for item in tokens):
        raise RuntimeError(f"{script} did not return tokens")
    return payload


def infer_exported_candidate(archive: Path) -> dict:
    """Load one exported candidate twice, each time in its own process."""
    root = Path(__file__).resolve().parents[1]
    digest = _file_sha256(archive)
    python = sys.executable
    verified = _run_independent([
        python, "-I", str(root / "scripts" / "verify_cpu_export.py"),
        "--archive", str(archive),
        "--sha256", digest,
    ])
    with tempfile.TemporaryDirectory(prefix="modelanvil-golden-candidate-") as temp:
        import zipfile

        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(temp)
        loaded = _run_independent([
            python, "-I", str(root / "scripts" / "hf_candidate_infer.py"),
            temp,
            "--device", "cpu",
            "--precision", "fp32",
            "--prompt", "A telescope collects",
            "--max-new-tokens", "8",
        ])
    if loaded.get("consumer_imported_modelanvil_or_django") is not False:
        raise RuntimeError("hf_candidate_infer.py imported ModelAnvil or Django")
    print(
        "independent inference returned "
        f"{len(verified['generated_token_ids'])} tokens from verify_cpu_export.py and "
        f"{len(loaded['generated_token_ids'])} tokens from hf_candidate_infer.py",
        flush=True,
    )
    return {
        "verify_cpu_export": verified["generated_token_ids"],
        "hf_candidate_infer": loaded["generated_token_ids"],
    }


def _write_native_export(client, headers: dict, run_id, destination: Path) -> None:
    response = client.get(f"/api/v1/training-runs/{run_id}/download/?export_format=native", **headers)
    if response.status_code != 200:
        detail = getattr(response, "content", b"")[:500]
        raise RuntimeError(f"native export failed: {response.status_code} {detail!r}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    chunks = response.streaming_content if getattr(response, "streaming", False) else [response.content]
    total = 0
    with destination.open("wb") as stream:
        for chunk in chunks:
            if isinstance(chunk, str):
                chunk = chunk.encode()
            total += len(chunk)
            stream.write(chunk)
    if total < 1:
        raise RuntimeError("native export was empty")


def _download_missing(directory: Path, names: list[str], source: dict) -> None:
    from huggingface_hub import hf_hub_download
    from modelanvil.core.privacy import acquisition_scope, install_hub_guard, require_destination

    with acquisition_scope(None, None, public_provisioning=True):
        require_destination("https://huggingface.co")
        install_hub_guard()
        for name in names:
            hf_hub_download(
                source["repo_id"],
                name,
                revision=source["revision"],
                local_dir=str(directory),
                token=False,
            )


def acquire_pinned_base(directory: Path) -> Path:
    from modelanvil.runners.training.hf_runtime import FILE_HASHES, LIMITS, SOURCE

    directory.mkdir(parents=True, exist_ok=True)
    missing = [name for name in FILE_HASHES if not (directory / name).is_file()]
    if missing:
        _download_missing(directory, missing, SOURCE)
    verify_snapshot(directory, FILE_HASHES, LIMITS)
    return directory


def prepare_and_train(directory: Path, steps: int) -> int:
    acquire_pinned_base(directory)
    return run_steps(directory, steps)


def _samples(path: Path) -> None:
    import json
    import uuid

    texts = [
        "ModelAnvil verifies training inputs and saves durable checkpoints.",
        "A telescope collects light from distant stars to study the universe.",
        "Ocean waves move energy across water while tides follow gravitational forces.",
        "A recipe combines measured ingredients before the bread is baked.",
        "Trees absorb sunlight and grow leaves through photosynthesis.",
        "A compiler translates source code into instructions for a computer.",
        "Rainwater flows into streams and eventually reaches the sea.",
        "A bicycle uses two wheels and pedals to move along a road.",
        "An orchestra plays music with strings, wind instruments and percussion.",
        "A library organizes books so that readers can find useful information.",
        "The baker kneads dough early so that fresh bread is ready by morning.",
        "Mix flour, eggs and milk, then rest the pancake batter for ten minutes.",
        "Simmer the soup slowly and add salt only at the end.",
        "Roast the vegetables with olive oil until their edges turn brown.",
        "Jupiter is the largest planet and has dozens of moons.",
        "A comet grows a bright tail when it comes close to the sun.",
        "Astronomers measure the distance of stars by their small shift in the sky.",
        "A solar eclipse happens when the moon hides the sun.",
        "The violin and the cello share the melody in the second movement.",
        "A drummer keeps the beat so that the band stays together.",
        "The choir practices every Tuesday evening in the old hall.",
        "The pianist repeats the difficult passage slowly before the concert.",
        "A test fails when the function returns the wrong value.",
        "The program reads a file and counts the words on each line.",
        "A database index makes looking up a record much faster.",
        "The server answers every request with a status code.",
    ]
    rows = []
    for index, text in enumerate(texts):
        rows.append({
            "schema_version": "1.0",
            "sample_id": str(uuid.uuid4()),
            "source_group_id": str(index),
            "blocks": [{"block_id": "text", "type": "text", "text": text}],
            "provenance": {
                "source_snapshot_ref": "golden-path-synthetic-fixture",
                "source_record_key": str(index),
                "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
            },
        })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def run_steps(directory: Path, steps: int) -> int:
    """Train the bounded CPU LoRA profile. Caller has already verified the snapshot."""
    import io
    import json
    import uuid

    from django.core.management import call_command
    from rest_framework.test import APIClient

    from modelanvil.core.tenancy import set_active_tenant
    from modelanvil.identity.management.commands.bootstrap_dev import DEV_API_KEY
    from modelanvil.identity.models import Project, Tenant
    from modelanvil.jobs.executor import execute_claim
    from modelanvil.jobs.models import JobAttempt, Worker, claim_job
    from modelanvil.runners.models import TrainingInsight, TrainingRun
    from modelanvil.runners.training import example_map, inside
    from modelanvil.runners.training.executor import training_worker_executor

    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"Golden path trains 1–{MAX_STEPS} CPU steps.")
    tenant = Tenant.objects.get(slug="default")
    set_active_tenant(tenant.pk)
    project = Project.objects.get(tenant_id=tenant.pk, slug="primary-llm")
    samples = directory.parent / f"golden-path-samples-{uuid.uuid4().hex}.jsonl"
    _samples(samples)
    name = f"golden-cpu-{uuid.uuid4().hex[:8]}"
    output = io.StringIO()
    call_command(
        "setup_gpu_training",
        tenant_id=tenant.pk,
        project_id=project.pk,
        name=name,
        model_dir=directory,
        samples=samples,
        device="cpu",
        recipe="lora_adapter",
        steps=steps,
        stdout=output,
    )
    installed = json.loads(output.getvalue())
    client = APIClient()
    client.credentials(HTTP_AUTHORIZATION=f"Bearer {DEV_API_KEY}")
    headers = {"HTTP_X_PROJECT_ID": str(project.pk)}
    preview = client.post("/api/v1/training-runs/preflight/", installed["launch"], format="json", **headers)
    if preview.status_code != 200 or preview.data.get("status") != "approved":
        raise RuntimeError(f"preflight refused training: {preview.status_code} {preview.data}")
    launch = client.post(
        "/api/v1/training-runs/",
        {**installed["launch"], "preflight_token": preview.data["preflight_token"]},
        format="json",
        HTTP_IDEMPOTENCY_KEY=name,
        **headers,
    )
    if launch.status_code != 201:
        raise RuntimeError(f"launch failed: {launch.status_code} {launch.data}")
    set_active_tenant(tenant.pk)
    run = TrainingRun.all_objects.get(run_id=launch.data["run_id"])
    worker = Worker.all_objects.get(pk=installed["worker_id"])
    descriptor = claim_job(worker)
    if not descriptor:
        raise RuntimeError("CPU worker did not claim the training job")
    # A run of a few steps on a few examples earns no landscape and no map, and here both are wanted.
    with patch.multiple(inside, FIRST=900.0, FIRST_SHARE=1e9), patch.object(example_map, "FEWEST", 5):
        outcome = execute_claim(worker, descriptor, training_worker_executor)
    run.refresh_from_db()
    if not (outcome.get("committed") and outcome.get("status") == "succeeded" and run.status == "completed" and run.current_step == steps):
        attempt = JobAttempt.all_objects.filter(job_id=run.job_id).order_by("-started_at").first()
        detail = attempt.error if attempt else ""
        raise RuntimeError(
            f"training did not finish {steps} CPU steps: outcome={outcome} status={run.status} step={run.current_step} error={detail}"
        )
    print(f"completed {run.current_step} SmolLM2-135M CPU LoRA steps", flush=True)
    rows = TrainingInsight.all_objects.filter(training_run=run)
    measured = rows.filter(kind="start").first()
    kinds = list(rows.order_by("step").values_list("kind", "step"))
    if measured is None or (steps >= 3 and measured.payload["landscape"] != "measured") or not {"layers", "trend"} <= {kind for kind, _ in kinds}:
        raise RuntimeError(f"The run did not measure what happens inside the model: {kinds}")
    print(f"measured inside the model: landscape {measured.payload['landscape']}, rows {kinds}", flush=True)
    for look in rows.filter(kind="look"):
        print(f"gradient at step {look.step}: promised {look.payload['steep']}, a small step gave {look.payload['checked']}", flush=True)
    if steps >= 3:
        drawn = rows.filter(kind="map").order_by("step").last()
        if drawn is None:
            raise RuntimeError(f"The run made no map of its examples: {measured.payload.get('map')}")
        print(f"map at step {drawn.step}: {len(drawn.payload['x'])} examples, wrong {drawn.payload['wrong']}, links {drawn.payload['links']}", flush=True)
    from modelanvil.runners.training.hf_runtime import FILE_HASHES, LIMITS

    verify_snapshot(directory, FILE_HASHES, LIMITS)
    export_root = Path(tempfile.mkdtemp(prefix="modelanvil-golden-export-"))
    try:
        archive = export_root / "candidate.zip"
        _write_native_export(client, headers, run.run_id, archive)
        infer_exported_candidate(archive)
    finally:
        shutil.rmtree(export_root, ignore_errors=True)
    return run.current_step


def _git(destination: Path, *args: str) -> None:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    completed = subprocess.run(["git", "-C", str(destination), *args], env=env)
    if completed.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed")


def clone_sha(sha: str, destination: Path) -> None:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    subprocess.run(["git", "init", str(destination)], check=True, env=env)
    _git(destination, "remote", "add", "origin", REMOTE)
    _git(destination, "fetch", "--depth", "1", "origin", sha)
    _git(destination, "checkout", "--detach", "FETCH_HEAD")
    head = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
    if head != sha:
        raise SystemExit(f"checked out {head}, not {sha}")


def run_shell(command: str, cwd: Path) -> None:
    print(f"+ {command}", flush=True)
    completed = subprocess.run(["bash", "-o", "pipefail", "-c", command], cwd=cwd)
    if completed.returncode != 0:
        raise SystemExit(f"command failed ({completed.returncode}): {command}")


def orchestrate(sha: str, steps: int) -> int:
    if not _SHA.fullmatch(sha):
        print("Pass the 40-character lowercase commit SHA to clone.", file=sys.stderr)
        return 2
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        print(f"Golden path trains 1–{MAX_STEPS} CPU steps.", file=sys.stderr)
        return 2
    destination = Path(tempfile.mkdtemp(prefix="modelanvil-golden-"))
    print(f"cloning {sha} into {destination}", flush=True)
    try:
        clone_sha(sha, destination)
        guide = destination / GUIDE
        if not guide.exists():  # commits before the guide kept these blocks in the README
            guide = destination / "README.md"
        documented = guide.read_text(encoding="utf-8")
        for command in install_commands(documented):
            run_shell(command, destination)
        run_shell(train_command(documented, steps), destination)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        print(f"golden path left the checkout at {destination}", file=sys.stderr)
        return exc.code if isinstance(exc.code, int) else 1
    except Exception as exc:
        print(f"golden path failed: {exc.__class__.__name__}: {exc}", file=sys.stderr)
        print(f"golden path left the checkout at {destination}", file=sys.stderr)
        return 1
    shutil.rmtree(destination)
    print(f"golden path completed {steps} SmolLM2-135M CPU steps and independent inference at {sha}", flush=True)
    return 0


def train_cli(steps: int) -> int:
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        print(f"Golden path trains 1–{MAX_STEPS} CPU steps.", file=sys.stderr)
        return 2
    if os.environ.get("MODELANVIL_PUBLIC_MODEL_DOWNLOADS") != "1":
        print(
            "Pinned model download is disabled. Set MODELANVIL_PUBLIC_MODEL_DOWNLOADS=1 "
            "for the public SmolLM2 snapshot. Refusing to skip training.",
            file=sys.stderr,
        )
        return 1
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        os.environ.pop(name, None)
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "modelanvil.settings")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import django

    django.setup()
    directory = root / "data" / "smollm2-135m"
    print("downloading or verifying the pinned public SmolLM2-135M snapshot", flush=True)
    try:
        completed = prepare_and_train(directory, steps)
    except Exception as exc:
        print(f"pinned SmolLM2 CPU run failed: {exc.__class__.__name__}: {exc}", file=sys.stderr)
        return 1
    if completed != steps:
        print(f"CPU training stopped at {completed} steps; expected {steps}.", file=sys.stderr)
        return 1
    return 0


def _steps_flag(argv: list[str]) -> int | None:
    if not argv:
        return DEFAULT_STEPS
    if len(argv) != 2 or argv[0] != "--steps":
        print("Usage: scripts/golden_path.sh <sha> [--steps N]", file=sys.stderr)
        return None
    try:
        return int(argv[1])
    except ValueError:
        print("Steps must be an integer from 1 to 10.", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--train" in argv:
        steps = _steps_flag([item for item in argv if item != "--train"])
        if steps is None:
            return 2
        return train_cli(steps)
    if not argv or argv[0].startswith("-"):
        print("Usage: scripts/golden_path.sh <sha> [--steps N]", file=sys.stderr)
        return 2
    steps = _steps_flag(argv[1:])
    if steps is None:
        return 2
    return orchestrate(argv[0], steps)


if __name__ == "__main__":
    sys.exit(main())
