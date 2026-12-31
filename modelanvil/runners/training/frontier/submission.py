"""Wire a saved frontier plan to the real distributed trainer on a rented Kubernetes runtime.

Renders a JobSet whose command runs ``scripts/frontier_distributed_pretrain.py`` with
the plan's architecture, steps and parallelism layout, then offers an explicit,
credential-gated ``kubectl apply -f -`` submission. No network call happens unless
``submit_k8s`` is called with ``confirm=True`` and ``KUBECONFIG`` is set in the
environment. The trainer supports dense GQA/SwiGLU and MoE data-parallel, FSDP2,
tensor-parallel (TP x DP), context-parallel (CP x DP), expert-parallel (EP x DP) or
pipeline-parallel (PP x DP, GPipe, including tied embeddings and MoE models), combined
TP x PP x DP, TP x CP x DP or TP x EP x DP (MoE) training on tokenized corpus shards;
unsupported plan patterns and layouts (MLA, linear/sliding attention, other combined
model-parallel axes, any model-parallel axis with ZeRO-3) are refused before rendering.

The JobSet uses c10d rendezvous to assign ranks, independent of pod hostname suffixes.
"""
from __future__ import annotations

import math
import os
import re
import shlex
import subprocess
from pathlib import PurePosixPath
from typing import Any

from modelanvil.runners.training.frontier.runtime_config import normalize_model_config

_IMAGE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@-]{0,299}$")
_HOST = re.compile(r"^[a-z0-9]([a-z0-9.-]{0,251}[a-z0-9])?$")
_PATH = re.compile(r"^/[A-Za-z0-9._/-]{1,250}$")
_JOB = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
UNSUPPORTED_SPEC = ("attention_sinks", "k_eq_v", "kv_shared_layers", "sandwich_norm", "output_bias", "mlp_bias",
                    "linear_attention_layers", "local_attention_layers", "mtp_modules", "encoder_parameters",
                    "engram_parameters")


def trainer_supports_plan(plan: dict[str, Any]) -> tuple[bool, list[str]]:
    """Whether the current distributed PyTorch trainer implements this plan's model and training shape."""
    reasons: list[str] = []
    if not isinstance(plan, dict) or plan.get("schema_version") != "modelanvil.frontier-plan.v1":
        return False, ["not a frontier plan"]
    if plan.get("media"):
        reasons.append("generative media training")
    model = plan.get("model") or {}
    spec = model.get("spec") or {}
    training = plan.get("training") or {}
    for key in ("mla_kv_lora_rank", "mla_q_lora_rank", "mla_qk_nope_head_dim", "mla_qk_rope_head_dim", "mla_v_head_dim"):
        if spec.get(key):
            reasons.append("MLA attention")
            break
    if spec.get("attention") == "mla":
        reasons.append("MLA attention")
    for key in UNSUPPORTED_SPEC:
        if spec.get(key):
            reasons.append(key)
    if spec.get("attention_pattern") or spec.get("ffn_pattern"):
        reasons.append("per-layer attention/FFN inventory")
    if spec.get("sliding_window"):
        reasons.append("sliding window")
    if spec.get("attention_bias"):
        reasons.append("attention bias")
    if spec.get("gated") is False:
        reasons.append("non-gated MLP")
    if not plan.get("feasible"):
        reasons.append("infeasible cluster plan")
    if training.get("zero_stage") in (1, 2):
        reasons.append("ZeRO stage 1 or 2")
    if not plan.get("media"):
        try:
            normalize_model_config(model.get("architecture_config"))
        except ValueError as exc:
            reasons.append(str(exc))
    if (plan.get("compute") or {}).get("steps", 0) > 10_000_000:
        reasons.append("more than 10,000,000 steps")
    if training.get("gradient_accumulation_steps", 1) > 100_000:
        reasons.append("more than 100,000 gradient accumulation steps")
    if training.get("precision") not in (None, "bf16"):
        reasons.append(f"precision {training.get('precision')} (trainer supports fp32/bf16)")
    parallel = plan.get("parallel") or {}
    if not plan.get("compute") or not parallel:
        reasons.append("no computed training layout")
    else:
        tp = int(parallel.get("tensor", 1) or 1)
        cp = int(parallel.get("context", 1) or 1)
        pp = int(parallel.get("pipeline", 1) or 1)
        ep = int(parallel.get("expert", 1) or 1)
        world = int((plan.get("cluster") or {}).get("world_size", 0) or 0)
        if pp > 1 and tp > 1 and world and world % (pp * tp):
            reasons.append("world size must be divisible by pipeline stages times tensor parallelism")
        if cp > 1 and tp > 1 and world and world % (cp * tp):
            reasons.append("world size must be divisible by context times tensor parallelism")
        if pp > 1 and (cp > 1 or ep > 1):
            reasons.append("combined pipeline with context or expert parallelism (only TP x PP x DP and TP x CP x DP are supported)")
        if ep > 1 and cp > 1:
            reasons.append("combined expert with context parallelism (only TP x PP x DP, TP x CP x DP and TP x EP x DP are supported)")
        if ep > 1 and tp > 1 and world and world % (ep * tp):
            reasons.append("world size must be divisible by expert times tensor parallelism")
        if ep > 1:
            if world and world % ep:
                reasons.append("expert parallelism that does not divide the cluster world size")
            experts = int(spec.get("experts", 1) or 1)
            if experts <= 1:
                reasons.append("expert parallelism needs a MoE model (experts > 1)")
            elif experts % ep:
                reasons.append("expert parallelism that does not divide the number of experts")
            if training.get("zero_stage") == 3:
                reasons.append("expert parallelism combined with ZeRO-3/FSDP (trainer supports EP with data-parallel DDP)")
        if pp > 1:
            if world and world % pp:
                reasons.append("pipeline parallelism that does not divide the cluster world size")
            if int(spec.get("layers") or 0) < pp:
                reasons.append("pipeline parallelism with more stages than layers")
            if training.get("zero_stage") == 3:
                reasons.append("pipeline parallelism combined with ZeRO-3/FSDP (trainer supports pipeline with data-parallel DDP)")
        if tp > 1:
            if world and world % tp:
                reasons.append("tensor parallelism that does not divide the cluster world size")
            heads, kv_heads = spec.get("heads"), spec.get("kv_heads", spec.get("heads"))
            if (heads and heads % tp) or (kv_heads and kv_heads % tp):
                reasons.append("tensor parallelism that does not divide attention heads/KV heads")
            for key in ("intermediate", "expert_intermediate", "shared_intermediate"):
                width = spec.get(key, 0)
                if width and width % tp:
                    reasons.append(f"tensor parallelism that does not divide {key}")
                    break
            if training.get("zero_stage") == 3:
                reasons.append("tensor parallelism combined with ZeRO-3/FSDP (trainer supports TP with data-parallel DDP)")
        if cp > 1:
            if world and world % cp:
                reasons.append("context parallelism that does not divide the cluster world size")
            sequence = training.get("sequence_length")
            if sequence and int(sequence) % cp:
                reasons.append("context parallelism that does not divide sequence_length")
            if training.get("zero_stage") == 3:
                reasons.append("context parallelism combined with ZeRO-3/FSDP (trainer supports CP with data-parallel DDP)")
    return not reasons, sorted(set(reasons))


def trainer_command(plan: dict[str, Any], *, corpus_manifest: str = "/data/corpus/manifest.json",
                    output_dir: str = "/data/run", learning_rate: float = 0.0003,
                    checkpoint_every: int | None = None) -> str:
    """Return the entrypoint and arguments *after* torchrun, which invokes Python itself."""
    if not _PATH.fullmatch(corpus_manifest) or not _PATH.fullmatch(output_dir):
        raise ValueError("corpus_manifest and output_dir must be absolute cluster paths using letters, digits and ._/- only.")
    return shlex.join([*trainer_arguments(plan, learning_rate, checkpoint_every),
                       "--corpus-manifest", corpus_manifest, "--output-dir", output_dir])


def trainer_arguments(plan: dict[str, Any], learning_rate: float = 0.0003,
                      checkpoint_every: int | None = None) -> list[str]:
    supported, reasons = trainer_supports_plan(plan)
    if not supported:
        raise ValueError("The distributed trainer does not implement this plan yet: " + ", ".join(reasons) + ".")
    training, compute, checkpoints = plan["training"], plan["compute"], plan["checkpoints"]
    parallel = plan.get("parallel") or {}
    tensor = int(parallel.get("tensor", 1) or 1)
    context = int(parallel.get("context", 1) or 1)
    pipeline = int(parallel.get("pipeline", 1) or 1)
    expert = int(parallel.get("expert", 1) or 1)
    if pipeline > 1:
        strategy = "pipeline"
    elif context > 1:
        strategy = "context"
    elif expert > 1:
        strategy = "expert"
    elif tensor > 1:
        strategy = "tensor"
    else:
        strategy = "fsdp2" if training["zero_stage"] == 3 else "ddp"
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate) or not 1e-6 <= learning_rate <= 1.0):
        raise ValueError("learning_rate must be between 1e-6 and 1.")
    every = checkpoint_every if checkpoint_every is not None else checkpoints["every_steps"]
    if type(every) is not int or not 0 <= every <= 10**9:
        raise ValueError("checkpoint_every must be a nonnegative integer up to 1,000,000,000.")
    precision = "bf16" if training.get("precision") == "bf16" else "fp32"
    parts = [
        "scripts/frontier_distributed_pretrain.py", "--world-size", str(int(plan["cluster"]["world_size"])),
        "--steps", str(int(compute["steps"])), "--sequence-length", str(int(training["sequence_length"])),
        "--micro-batch-size", str(int(training["micro_batch_size"])),
        "--gradient-accumulation-steps", str(int(training["gradient_accumulation_steps"])),
        "--strategy", strategy, "--precision", precision, "--learning-rate", repr(float(learning_rate)),
        "--checkpoint-every", str(every), "--seed", "0",
    ]
    if training.get("activation_checkpointing"):
        parts.append("--activation-checkpointing")
    if strategy == "fsdp2":
        parts.extend(["--checkpoint-retention", str(int(training["checkpoint_retention"]))])
    if pipeline > 1:
        parts.extend(["--pp-size", str(pipeline)])
        if tensor > 1:
            parts.extend(["--tp-size", str(tensor)])
    elif context > 1:
        parts.extend(["--cp-size", str(context)])
        if tensor > 1:
            parts.extend(["--tp-size", str(tensor)])
    elif expert > 1:
        parts.extend(["--ep-size", str(expert)])
        if tensor > 1:
            parts.extend(["--tp-size", str(tensor)])
    elif tensor > 1:
        parts.extend(["--tp-size", str(tensor)])
    return parts


def render_k8s_submission(plan: dict[str, Any], *, image: str, master_addr: str, corpus_manifest: str = "/data/corpus/manifest.json",
                          output_dir: str = "/data/run", job_name: str = "frontier-run", learning_rate: float = 0.0003,
                          checkpoint_every: int | None = None, data_claim: str | None = None) -> dict[str, Any]:
    """Render a Kubernetes JobSet running the real distributed trainer. Nothing is submitted."""
    if not isinstance(image, str) or not _IMAGE.fullmatch(image):
        raise ValueError("image must be a container image reference without spaces (registry/repo:tag or @sha256:...).")
    if not isinstance(master_addr, str) or not _HOST.fullmatch(master_addr):
        raise ValueError("master_addr must be a lowercase DNS hostname of the rank-0 pod/service.")
    if not isinstance(job_name, str) or not _JOB.fullmatch(job_name):
        raise ValueError("job_name must be a lowercase slug of letters, digits and dashes.")
    command = trainer_command(plan, corpus_manifest=corpus_manifest, output_dir=output_dir,
                              learning_rate=learning_rate, checkpoint_every=checkpoint_every)
    if data_claim is not None:
        for path in map(PurePosixPath, (corpus_manifest, output_dir)):
            if not path.is_relative_to("/data") or ".." in path.parts:
                raise ValueError("When using data_claim, keep the corpus and output paths under /data.")
    from modelanvil.runners.training.frontier.manifests import k8s_jobset
    manifest = k8s_jobset(plan, job_name, data_claim=data_claim)
    if "image: REPLACE_WITH_TRAINER_IMAGE" not in manifest or manifest.count("value: REPLACE_ME") != 2:
        raise ValueError("The JobSet template changed; update render_k8s_submission.")
    manifest = manifest.replace("image: REPLACE_WITH_TRAINER_IMAGE", f"image: {image}", 1)
    manifest = manifest.replace(
        "                    - name: FRONTIER_TRAIN_CMD\n                      value: REPLACE_ME",
        f"                    - name: FRONTIER_TRAIN_CMD\n                      value: {command}", 1)
    manifest = manifest.replace(
        "                    - name: MASTER_ADDR\n                      value: REPLACE_ME",
        f"                    - name: MASTER_ADDR\n                      value: {master_addr}", 1)
    if "value: REPLACE_ME" in manifest:
        raise ValueError("The JobSet template still has an unfilled placeholder.")
    notes = [
        "Submission is an explicit operator action; ModelAnvil never submits automatically.",
        f"The pod image needs this repository and PyTorch. Make {corpus_manifest} and its shards readable on all workers.",
        "Tensor-parallel (-strategy tensor --tp-size N), context-parallel (-strategy context --cp-size N [--tp-size T]), pipeline (-strategy pipeline --pp-size N [--tp-size T]) and expert-parallel (-strategy expert --ep-size N) commands assume contiguous rank blocks per replica (rank layout is contiguous for TP, pipeline stages and combined axes) and data-parallel replicas over the remaining ranks; launch the JobSet with contiguous ranks per pod (one process per GPU). Pipeline stages exchange activations and gradients over the rendezvous process group, so stages should be co-located where interconnect allows.",
        "c10d assigns ranks at rendezvous. No NODE_RANK or hostname suffix parsing is required.",
        (f"Mounts existing claim {data_claim} at /data on every worker. Verify read/write access from all nodes."
         if data_claim else "Configure shared storage for the corpus and checkpoints before submitting this job."),
    ]
    return {
        "runtime": "kubernetes", "job_name": job_name, "image": image, "master_addr": master_addr,
        "command": command, "files": {"k8s-jobset.yaml": manifest},
        "submit": {"argv": ["kubectl", "apply", "-f", "-"], "stdin": manifest, "required_env": ["KUBECONFIG"]},
        "notes": notes, "submitted": False, "execution": {"status": "rendered_not_submitted", "template_only": False},
        "model_supported": True,
    }


def submit_k8s(rendered: dict[str, Any], *, confirm: bool = False, env: dict[str, str] | None = None,
               runner=None) -> dict[str, Any]:
    """Apply a rendered JobSet with kubectl. Requires confirm=True and a KUBECONFIG environment."""
    if confirm is not True:
        raise ValueError("Refusing to submit without confirm=True.")
    environment = os.environ if env is None else env
    if not environment.get("KUBECONFIG"):
        raise ValueError("Set KUBECONFIG (for example in the gitignored .env) before submitting a JobSet.")
    submit = rendered.get("submit") or {}
    argv, stdin = submit.get("argv"), submit.get("stdin")
    if argv != ["kubectl", "apply", "-f", "-"] or not isinstance(stdin, str):
        raise ValueError("Rendered submission is not a kubectl apply payload.")
    execute = runner or subprocess.run
    try:
        completed = execute(argv, input=stdin, text=True, capture_output=True, env=environment, timeout=120)
    except FileNotFoundError:
        raise ValueError("kubectl is not installed on this server.") from None
    if completed.returncode != 0:
        raise RuntimeError("kubectl apply failed: " + (completed.stderr or completed.stdout or "")[-500:].strip())
    return {"submitted": True, "stdout": (completed.stdout or "")[:2000],
            "job_name": rendered.get("job_name"), "runtime": rendered.get("runtime")}


__all__ = ["render_k8s_submission", "submit_k8s", "trainer_command", "trainer_supports_plan"]
