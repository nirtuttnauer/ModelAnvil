"""Frontier model-creation planning, wired into the training API.

These are the actions behind ``/api/v1/training-runs/frontier-*``: catalog and readiness,
sizing any model from an SLM to a frontier envelope, distributed cluster plans, the
capacity advisor, saved plans and launch bundles. The models are ``runners.FrontierPlan``
and ``compute.FrontierRunner``; nothing here is a separate app.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid

from django.db.models import Q
from rest_framework import serializers
from rest_framework.exceptions import NotFound
from rest_framework.response import Response

from modelanvil.compute.models import FrontierRunner
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.models import get_accessible_queryset
from modelanvil.runners.models import FrontierPlan
from modelanvil.runners.training.frontier import catalog
from modelanvil.runners.training.frontier.capacity import CONSTRAINT_KEYS, MAX_CLUSTERS, suggest_capacity
from modelanvil.runners.training.frontier.custom_runner import validate_runner_input
from modelanvil.runners.training.frontier.flavors import flavor_rows, load_flavors, resolve_flavor
from modelanvil.runners.training.frontier.manifests import launch_bundle
from modelanvil.runners.training.frontier.planner import plan_training
from modelanvil.runners.training.frontier.readiness import readiness
from modelanvil.runners.training.frontier.sizing import KINDS, MAX_TARGET, MIN_TARGET, SIZING_INPUTS, size_model

REQUEST_KEYS = {"flavor", "model", "training", "cluster", "runner_id", "custom_runner"}
PLAN_POST_KEYS = REQUEST_KEYS | {"name"}
PREVIEW_KEYS = PLAN_POST_KEYS | {"include_bundle", "job_name"}
RUNTIME_FOR_RUNNER_KIND = {"slurm": "slurm", "kubernetes": "kubernetes"}


def _no_store(response: Response) -> Response:
    response["Cache-Control"] = "no-store"
    return response


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _person(request) -> str:
    return str(getattr(request.user, "name", "") or "")[:120]


def catalog_payload() -> dict:
    from modelanvil.runners.training.frontier.media import FAMILIES, media_rows
    from modelanvil.runners.training.frontier.spec import TIERS, preset
    try:
        flavors, flavors_error = flavor_rows(), None
    except ValueError as exc:
        flavors = []
        # Never disclose server filesystem paths through a configuration error.
        flavors_error = re.sub(r"/[^\s:]+", "<path>", str(exc))
    flavors = [{key: value for key, value in row.items() if key != "flavor_file"} for row in flavors]
    return {
        **catalog.catalog(), "tiers": [preset(tier) for tier in TIERS], "flavors": flavors,
        "flavors_error": flavors_error,
        "sizing": {"min_parameters": MIN_TARGET, "max_parameters": MAX_TARGET, "kinds": list(KINDS)},
        "media": {"families": list(FAMILIES), "presets": media_rows()},
    }


def readiness_payload() -> dict:
    return readiness()


def size_payload(data) -> dict:
    if not isinstance(data, dict):
        raise serializers.ValidationError("Send a JSON object.")
    unknown = set(data) - set(SIZING_INPUTS)
    if unknown:
        raise serializers.ValidationError(f"Unknown sizing fields: {', '.join(sorted(unknown))}.")
    if "target_parameters" not in data:
        raise serializers.ValidationError({"target_parameters": "Give the total parameter target, for example 7000000000."})
    try:
        return size_model(**data)
    except ValueError as exc:
        raise serializers.ValidationError(str(exc)) from None


def capacity_payload(data) -> dict:
    if not isinstance(data, dict):
        raise serializers.ValidationError("Send a JSON object.")
    unknown = set(data) - {"clusters", "flavors", "constraints"}
    if unknown:
        raise serializers.ValidationError(f"Unknown fields: {', '.join(sorted(unknown))}.")
    clusters = data.get("clusters") or []
    if not isinstance(clusters, list):
        raise serializers.ValidationError({"clusters": "Send a list of connected clusters."})
    clusters = [dict(cluster) if isinstance(cluster, dict) else cluster for cluster in clusters]
    constraints = data.get("constraints") or {}
    if not isinstance(constraints, dict):
        raise serializers.ValidationError({"constraints": "Send an object of capacity constraints."})
    constraints = dict(constraints)
    flavors = data.get("flavors") or []
    if not isinstance(flavors, list) or any(not isinstance(item, str) for item in flavors):
        raise serializers.ValidationError({"flavors": "Send a list of flavor ids from frontier.toml."})
    if flavors:
        try:
            known = load_flavors()
        except ValueError as exc:
            raise serializers.ValidationError({"flavors": str(exc)}) from None
        for flavor_id in flavors:
            try:
                resolved = resolve_flavor(flavor_id)
            except ValueError as exc:
                raise serializers.ValidationError({"flavors": str(exc)}) from None
            # Flavor training settings that capacity understands become defaults; explicit constraints win.
            for key, value in known[flavor_id]["training"].items():
                if key in CONSTRAINT_KEYS and key not in constraints:
                    constraints[key] = value
            clusters.append({"label": known[flavor_id]["label"], **resolved["cluster"]})
    if not clusters:
        raise serializers.ValidationError("Give at least one connected cluster or flavor.")
    if len(clusters) > MAX_CLUSTERS:
        raise serializers.ValidationError({"clusters": f"Evaluate at most {MAX_CLUSTERS} clusters at a time."})
    try:
        return suggest_capacity(clusters, constraints=constraints)
    except ValueError as exc:
        raise serializers.ValidationError(str(exc)) from None


def pilot_payload(data) -> dict:
    """Run the bounded from-scratch CPU pretraining pilot (random init, corpus windows, AdamW, export)."""
    from modelanvil.runners.training import registry
    from modelanvil.runners.training.frontier.pretrain_pilot import train_pilot
    if not isinstance(data, dict):
        raise serializers.ValidationError("Send a JSON object.")
    unknown = set(data) - {"text", "steps", "arch", "learning_rate", "seed"}
    if unknown:
        raise serializers.ValidationError(f"Unknown pilot fields: {', '.join(sorted(unknown))}.")
    text = data.get("text")
    if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 64_000:
        raise serializers.ValidationError({"text": "Send a non-empty plain-text corpus of at most 64,000 bytes."})
    steps = data.get("steps", 10)
    if type(steps) is not int or not 1 <= steps <= 60:
        raise serializers.ValidationError({"steps": "steps must be an integer from 1 to 60 for the synchronous pilot."})
    learning_rate = data.get("learning_rate", 0.03)
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not 1e-5 <= learning_rate <= 1:
        raise serializers.ValidationError({"learning_rate": "learning_rate must be between 0.00001 and 1."})
    seed = data.get("seed", 0)
    if type(seed) is not int or not 0 <= seed <= 2 ** 31 - 1:
        raise serializers.ValidationError({"seed": "seed must be a non-negative integer."})
    arch = data.get("arch", {"n_layer": 1, "n_head": 2, "n_embd": 8, "context_window": 8})
    try:
        result = train_pilot(text, arch=arch, steps=steps, learning_rate=float(learning_rate), seed=seed,
                             eval_every=max(1, steps // 2), validation_fraction=0.15)
    except ValueError as exc:
        raise serializers.ValidationError(str(exc)) from None
    bundle = result["bundle"]
    verification = registry.verify_bundle(bundle)
    sample = registry.generate_completion(bundle, prompt=text[:16], max_new_tokens=8)
    summary = {key: value for key, value in result.items() if key not in ("model", "optimizer", "bundle", "checkpoint")}
    return {
        **summary,
        "checkpoint": {"step": result["checkpoint"]["step"], "digest": result["checkpoint"]["digest"],
                       "tokens_processed": result["checkpoint"]["tokens_processed"]},
        "verification": {"is_loadable": verification["is_loadable"], "format": verification["format"],
                         "weights_sha256": verification["weights_sha256"]},
        "sample_completion": sample["completion"],
        "bundle": bundle,
    }


MEDIA_PILOT_KEYS = {"images", "steps", "arch", "learning_rate", "seed", "batch_size", "samples"}


def media_pilot_payload(data) -> dict:
    """Run the bounded from-scratch CPU rectified-flow image pilot on tiny base64 PPM images."""
    import base64
    from modelanvil.runners.training.frontier import media_pilot
    if not isinstance(data, dict):
        raise serializers.ValidationError("Send a JSON object.")
    unknown = set(data) - MEDIA_PILOT_KEYS
    if unknown:
        raise serializers.ValidationError(f"Unknown media pilot fields: {', '.join(sorted(unknown))}.")
    encoded_images = data.get("images")
    if not isinstance(encoded_images, list) or not 2 <= len(encoded_images) <= media_pilot.LIMITS["max_images"]:
        raise serializers.ValidationError({"images": f"Provide 2-{media_pilot.LIMITS['max_images']} base64-encoded binary P6 PPM images."})
    images = []
    for item in encoded_images:
        if not isinstance(item, str) or len(item) > 8192:
            raise serializers.ValidationError({"images": "Each image must be a base64 PPM string of at most 8192 characters."})
        try:
            raw = base64.b64decode(item, validate=True)
        except Exception:
            raise serializers.ValidationError({"images": "Images must be valid base64 PPM data."}) from None
        try:
            image = media_pilot.parse_ppm(raw)
        except ValueError as exc:
            raise serializers.ValidationError({"images": str(exc)}) from None
        if images and image.shape != images[0].shape:
            raise serializers.ValidationError({"images": "All images must have the same square size."})
        images.append(image)
    steps = data.get("steps", 20)
    if type(steps) is not int or not 1 <= steps <= 60:
        raise serializers.ValidationError({"steps": "steps must be an integer from 1 to 60 for the synchronous pilot."})
    learning_rate = data.get("learning_rate", 0.01)
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not 1e-5 <= learning_rate <= 1:
        raise serializers.ValidationError({"learning_rate": "learning_rate must be between 0.00001 and 1."})
    seed = data.get("seed", 0)
    if type(seed) is not int or not 0 <= seed <= 2 ** 31 - 1:
        raise serializers.ValidationError({"seed": "seed must be a non-negative integer."})
    batch_size = data.get("batch_size", 2)
    if type(batch_size) is not int or not 1 <= batch_size <= media_pilot.LIMITS["batch_size"]:
        raise serializers.ValidationError({"batch_size": f"batch_size must be an integer from 1 to {media_pilot.LIMITS['batch_size']}."})
    samples = data.get("samples", 1)
    if type(samples) is not int or not 1 <= samples <= media_pilot.LIMITS["samples"]:
        raise serializers.ValidationError({"samples": f"samples must be an integer from 1 to {media_pilot.LIMITS['samples']}."})
    arch = data.get("arch", {})
    if not isinstance(arch, dict):
        raise serializers.ValidationError({"arch": "arch must be an object."})
    arch = {"image_size": int(images[0].shape[1]), **arch}
    try:
        result = media_pilot.train_media_pilot(
            images, arch=arch, steps=steps, learning_rate=float(learning_rate), seed=seed,
            batch_size=batch_size, sample_count=samples, eval_every=max(1, steps // 2))
    except ValueError as exc:
        raise serializers.ValidationError(str(exc)) from None
    summary = {key: value for key, value in result.items() if key not in ("model", "optimizer", "checkpoint")}
    summary["checkpoint"] = {"step": result["checkpoint"]["step"], "digest": result["checkpoint"]["digest"],
                             "samples_seen": result["checkpoint"]["samples_seen"]}
    return summary


AUDIO_PILOT_KEYS = {"clips", "steps", "arch", "learning_rate", "seed", "batch_size", "samples"}


def audio_pilot_payload(data) -> dict:
    """Run the bounded from-scratch CPU rectified-flow audio/music waveform pilot on tiny WAV clips."""
    import base64
    import numpy as np
    from modelanvil.runners.training.frontier import audio_pilot
    if not isinstance(data, dict):
        raise serializers.ValidationError("Send a JSON object.")
    unknown = set(data) - AUDIO_PILOT_KEYS
    if unknown:
        raise serializers.ValidationError(f"Unknown audio pilot fields: {', '.join(sorted(unknown))}.")
    encoded = data.get("clips")
    if not isinstance(encoded, list) or not 2 <= len(encoded) <= audio_pilot.LIMITS["max_clips"]:
        raise serializers.ValidationError({"clips": f"Provide 2-{audio_pilot.LIMITS['max_clips']} base64-encoded mono 16-bit PCM WAV clips."})
    clips = []
    sample_rate = None
    for item in encoded:
        if not isinstance(item, str) or len(item) > 12000:
            raise serializers.ValidationError({"clips": "Each clip must be a base64 WAV string of at most 12000 characters."})
        try:
            raw = base64.b64decode(item, validate=True)
        except Exception:
            raise serializers.ValidationError({"clips": "Clips must be valid base64 WAV data."}) from None
        try:
            pcm, rate = audio_pilot.parse_wav(raw)
        except ValueError as exc:
            raise serializers.ValidationError({"clips": str(exc)}) from None
        if sample_rate is None:
            sample_rate = rate
        elif rate != sample_rate or pcm.size != clips[0].size:
            raise serializers.ValidationError({"clips": "All clips must have the same sample rate and sample count."})
        clips.append(pcm)
    steps = data.get("steps", 20)
    if type(steps) is not int or not 1 <= steps <= 60:
        raise serializers.ValidationError({"steps": "steps must be an integer from 1 to 60 for the synchronous pilot."})
    learning_rate = data.get("learning_rate", 0.01)
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not 1e-5 <= learning_rate <= 1:
        raise serializers.ValidationError({"learning_rate": "learning_rate must be between 0.00001 and 1."})
    seed = data.get("seed", 0)
    if type(seed) is not int or not 0 <= seed <= 2 ** 31 - 1:
        raise serializers.ValidationError({"seed": "seed must be a non-negative integer."})
    batch_size = data.get("batch_size", 2)
    if type(batch_size) is not int or not 1 <= batch_size <= audio_pilot.LIMITS["batch_size"]:
        raise serializers.ValidationError({"batch_size": f"batch_size must be an integer from 1 to {audio_pilot.LIMITS['batch_size']}."})
    samples = data.get("samples", 1)
    if type(samples) is not int or not 1 <= samples <= audio_pilot.LIMITS["samples"]:
        raise serializers.ValidationError({"samples": f"samples must be an integer from 1 to {audio_pilot.LIMITS['samples']}."})
    arch = data.get("arch", {})
    if not isinstance(arch, dict):
        raise serializers.ValidationError({"arch": "arch must be an object."})
    arch = {"samples": int(clips[0].size), "hidden": 16, "depth": 2, **arch}
    try:
        result = audio_pilot.train_audio_pilot(
            np.stack(clips), sample_rate, arch=arch, steps=steps, learning_rate=float(learning_rate),
            seed=seed, batch_size=batch_size, sample_count=samples, eval_every=max(1, steps // 2))
    except ValueError as exc:
        raise serializers.ValidationError(str(exc)) from None
    summary = {key: value for key, value in result.items() if key not in ("model", "optimizer", "checkpoint")}
    summary["checkpoint"] = {"step": result["checkpoint"]["step"], "digest": result["checkpoint"]["digest"],
                             "samples_seen": result["checkpoint"]["samples_seen"]}
    return summary


VIDEO_PILOT_KEYS = {"clips", "steps", "arch", "learning_rate", "seed", "batch_size", "samples"}


def video_pilot_payload(data) -> dict:
    """Run the bounded from-scratch CPU rectified-flow video pilot on tiny PPM frame stacks."""
    import base64
    import numpy as np
    from modelanvil.runners.training.frontier import video_pilot
    from modelanvil.runners.training.frontier.media_pilot import parse_ppm
    if not isinstance(data, dict):
        raise serializers.ValidationError("Send a JSON object.")
    unknown = set(data) - VIDEO_PILOT_KEYS
    if unknown:
        raise serializers.ValidationError(f"Unknown video pilot fields: {', '.join(sorted(unknown))}.")
    encoded_clips = data.get("clips")
    if not isinstance(encoded_clips, list) or not 2 <= len(encoded_clips) <= video_pilot.LIMITS["max_clips"]:
        raise serializers.ValidationError({"clips": f"Provide 2-{video_pilot.LIMITS['max_clips']} clips, each a list of base64 PPM frames."})
    clips = []
    frame_count = image_size = None
    for clip in encoded_clips:
        if not isinstance(clip, list) or not 2 <= len(clip) <= video_pilot.LIMITS["max_frames"]:
            raise serializers.ValidationError({"clips": f"Each clip must contain 2-{video_pilot.LIMITS['max_frames']} base64 PPM frames."})
        if frame_count is None:
            frame_count = len(clip)
        elif len(clip) != frame_count:
            raise serializers.ValidationError({"clips": "All clips must have the same frame count and frame size."})
        frames = []
        for item in clip:
            if not isinstance(item, str) or len(item) > 4096:
                raise serializers.ValidationError({"clips": "Each frame must be a base64 PPM string of at most 4096 characters."})
            try:
                raw = base64.b64decode(item, validate=True)
            except Exception:
                raise serializers.ValidationError({"clips": "Frames must be valid base64 PPM data."}) from None
            try:
                frame = parse_ppm(raw)
            except ValueError as exc:
                raise serializers.ValidationError({"clips": str(exc)}) from None
            if image_size is None:
                image_size = frame.shape[1]
            if frame.shape != (image_size, image_size, 3):
                raise serializers.ValidationError({"clips": "All clips must have the same frame count and frame size."})
            frames.append(frame)
        clips.append(frames)
    steps = data.get("steps", 20)
    if type(steps) is not int or not 1 <= steps <= 60:
        raise serializers.ValidationError({"steps": "steps must be an integer from 1 to 60 for the synchronous pilot."})
    learning_rate = data.get("learning_rate", 0.01)
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not 1e-5 <= learning_rate <= 1:
        raise serializers.ValidationError({"learning_rate": "learning_rate must be between 0.00001 and 1."})
    seed = data.get("seed", 0)
    if type(seed) is not int or not 0 <= seed <= 2 ** 31 - 1:
        raise serializers.ValidationError({"seed": "seed must be a non-negative integer."})
    batch_size = data.get("batch_size", 2)
    if type(batch_size) is not int or not 1 <= batch_size <= video_pilot.LIMITS["batch_size"]:
        raise serializers.ValidationError({"batch_size": f"batch_size must be an integer from 1 to {video_pilot.LIMITS['batch_size']}."})
    samples = data.get("samples", 1)
    if type(samples) is not int or not 1 <= samples <= video_pilot.LIMITS["samples"]:
        raise serializers.ValidationError({"samples": f"samples must be an integer from 1 to {video_pilot.LIMITS['samples']}."})
    arch = data.get("arch", {})
    if not isinstance(arch, dict):
        raise serializers.ValidationError({"arch": "arch must be an object."})
    arch = {"frames": frame_count, "image_size": image_size, "hidden": 16, "depth": 2, **arch}
    try:
        result = video_pilot.train_video_pilot(
            np.stack([np.stack(clip) for clip in clips]), arch=arch, steps=steps,
            learning_rate=float(learning_rate), seed=seed, batch_size=batch_size,
            sample_count=samples, eval_every=max(1, steps // 2))
    except ValueError as exc:
        raise serializers.ValidationError(str(exc)) from None
    summary = {key: value for key, value in result.items() if key not in ("model", "optimizer", "checkpoint")}
    summary["checkpoint"] = {"step": result["checkpoint"]["step"], "digest": result["checkpoint"]["digest"],
                             "samples_seen": result["checkpoint"]["samples_seen"]}
    return summary


def _runner_snapshot(runner: dict) -> dict:
    return {"runner_id": str(runner["runner_id"]) if runner.get("runner_id") else None,
            "name": runner["name"], "kind": runner["kind"], "command_template": runner["command_template"],
            "environment": runner.get("environment") or {}, "secret_env": runner.get("secret_env") or [],
            "notes": runner.get("notes", ""), "created_by": runner.get("created_by", "")}


def _resolve_request(data, *, project_id, author=""):
    """Validate a plan request and compute it. Returns (plan, request_record, custom_runner)."""
    if not isinstance(data, dict):
        raise serializers.ValidationError("Send a JSON object.")
    unknown = set(data) - PREVIEW_KEYS
    if unknown:
        raise serializers.ValidationError(f"Unknown fields: {', '.join(sorted(unknown))}.")
    data = dict(data)
    flavor_id = data.pop("flavor", None)
    if flavor_id is not None:
        try:
            resolved = resolve_flavor(flavor_id, model=data.get("model"), training=data.get("training"), cluster=data.get("cluster"))
        except ValueError as exc:
            raise serializers.ValidationError({"flavor": str(exc)}) from None
        data["model"], data["training"], data["cluster"] = resolved["model"], resolved["training"], resolved["cluster"]
    if "model" not in data or "cluster" not in data:
        raise serializers.ValidationError("Give a flavor, or both model and cluster.")
    tenant_id = get_active_tenant()
    cluster = dict(data["cluster"]) if isinstance(data.get("cluster"), dict) else data.get("cluster")
    runner = None
    if data.get("runner_id"):
        try:
            identifier = uuid.UUID(str(data["runner_id"]))
        except (ValueError, TypeError):
            raise serializers.ValidationError({"runner_id": "Send the UUID of a saved custom runner."}) from None
        row = (FrontierRunner.all_objects.filter(tenant_id=tenant_id, runner_id=identifier)
               .filter(Q(project_id=project_id) | Q(project__isnull=True)).first())
        if row is None:
            raise serializers.ValidationError({"runner_id": "Custom runner is unavailable in this project."})
        runner = _runner_snapshot({"runner_id": row.runner_id, "name": row.name, "kind": row.kind,
                                   "command_template": row.command_template, "environment": row.environment,
                                   "secret_env": row.secret_env, "notes": row.notes, "created_by": row.created_by})
    elif data.get("custom_runner") is not None:
        raw = data["custom_runner"]
        if not isinstance(raw, dict) or set(raw) - {"name", "kind", "command_template", "environment", "secret_env", "notes"}:
            raise serializers.ValidationError({"custom_runner": "Send name, kind, command_template, environment, secret_env and notes only."})
        notes = raw.get("notes")
        try:
            runner = validate_runner_input(name=raw.get("name"), kind=raw.get("kind"),
                                           command_template=raw.get("command_template"),
                                           environment=raw.get("environment"), secret_env=raw.get("secret_env"),
                                           notes="" if notes is None else notes)
        except ValueError as exc:
            raise serializers.ValidationError({"custom_runner": str(exc)}) from None
    if runner is not None:
        if not isinstance(cluster, dict):
            raise serializers.ValidationError("cluster must be an object.")
        mapped = RUNTIME_FOR_RUNNER_KIND.get(runner["kind"], "custom")
        current = cluster.get("runtime")
        if current in (None, "custom"):
            cluster = {**cluster, "runtime": mapped}
        elif current != mapped:
            # Vendor runtimes whose launch kind is 'custom' (Prime Intellect, Jarvis Labs, ...) accept any runner.
            vendor_custom = isinstance(current, str) and current in catalog.RUNTIMES and catalog.RUNTIMES[current]["kind"] == "custom"
            if not vendor_custom:
                allowed = "runtime 'custom' (or omit runtime)" if mapped == "custom" else f"runtime 'custom' or '{mapped}'"
                raise serializers.ValidationError(
                    {"cluster.runtime": f"Custom runner kind '{runner['kind']}' writes a '{mapped}' runtime; use {allowed}."})
    try:
        plan = plan_training(data["model"], data.get("training") or {}, cluster)
    except ValueError as exc:
        raise serializers.ValidationError(str(exc)) from None
    if plan["cluster"]["runtime"]["id"] == "custom" and runner is None:
        raise serializers.ValidationError("A custom runtime needs a registered custom runner (runner_id) or inline custom_runner.")
    record = {key: data[key] for key in ("model", "training", "cluster") if key in data}
    record["cluster"] = cluster if isinstance(cluster, dict) else data.get("cluster")
    if flavor_id is not None:
        record["flavor"] = flavor_id
    if runner is not None:
        if not runner.get("runner_id"):
            runner["created_by"] = author
        record["custom_runner"] = runner
        if data.get("runner_id"):
            record["runner_id"] = str(data["runner_id"])
    return plan, record, runner


def preview(request) -> Response:
    if not isinstance(request.data, dict):
        raise serializers.ValidationError("Send a JSON object.")
    include_bundle = request.data.get("include_bundle", True)
    if type(include_bundle) is not bool:
        raise serializers.ValidationError({"include_bundle": "Send true or false."})
    job_name = request.data.get("job_name", "frontier-run")
    plan, _, runner = _resolve_request(request.data, project_id=get_active_project(), author=_person(request))
    body = {"plan": plan}
    if include_bundle:
        try:
            body["bundle"] = launch_bundle(plan, job_name=job_name, custom_runner=runner)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
    return _no_store(Response(body))


def _plan_detail(row: FrontierPlan) -> dict:
    return {"plan_id": str(row.plan_id), "name": row.name, "plan_digest": row.plan_digest,
            "feasible": row.feasible, "model_name": row.model_name, "accelerator": row.accelerator,
            "runtime": row.runtime, "created_by": row.created_by, "created_at": row.created_at,
            "request": row.request, "plan": row.result}


def plan_or_404(plan_id) -> FrontierPlan:
    try:
        identifier = uuid.UUID(str(plan_id))
    except (ValueError, TypeError):
        raise NotFound() from None
    row = get_accessible_queryset(FrontierPlan).filter(
        tenant_id=get_active_tenant(), project_id=get_active_project(), plan_id=identifier).first()
    if row is None:
        raise NotFound()
    return row


def list_plans() -> Response:
    rows = (get_accessible_queryset(FrontierPlan).filter(tenant_id=get_active_tenant(), project_id=get_active_project())
            .order_by("-created_at")[:100])
    return _no_store(Response({"results": [{
        "plan_id": str(row.plan_id), "name": row.name, "feasible": row.feasible, "model_name": row.model_name,
        "accelerator": row.accelerator, "runtime": row.runtime, "created_at": row.created_at,
    } for row in rows]}))


def create_plan(request) -> Response:
    if not isinstance(request.data, dict):
        raise serializers.ValidationError("Send a JSON object.")
    tenant_id, project_id = get_active_tenant(), get_active_project()
    if not project_id:
        raise serializers.ValidationError("Select a project to save a frontier plan.")
    name = request.data.get("name")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 140:
        raise serializers.ValidationError({"name": "Name the plan with 1-140 characters."})
    unknown = set(request.data) - PLAN_POST_KEYS
    if unknown:
        raise serializers.ValidationError(f"Unknown fields: {', '.join(sorted(unknown))}.")
    plan, record, _ = _resolve_request(request.data, project_id=project_id, author=_person(request))
    row = FrontierPlan.all_objects.create(
        tenant_id=tenant_id, project_id=project_id, name=name.strip(), request=record, result=plan,
        plan_digest=_digest(plan), feasible=plan["feasible"], model_name=plan["model"]["name"],
        accelerator=plan["cluster"]["accelerator"]["id"], runtime=plan["cluster"]["runtime"]["id"],
        created_by=_person(request))
    record_audit("frontier.plan.create", "frontier_plan", str(row.plan_id),
                 input_snapshot={"feasible": row.feasible, "runtime": row.runtime, "accelerator": row.accelerator,
                                 "model": row.model_name, "has_custom_runner": "custom_runner" in record})
    return _no_store(Response(_plan_detail(row), status=201))


def delete_plan(plan_id) -> Response:
    row = plan_or_404(plan_id)
    identifier = str(row.plan_id)
    row.delete()
    record_audit("frontier.plan.delete", "frontier_plan", identifier)
    return Response(status=204)


def plan_bundle(request, plan_id) -> Response:
    row = plan_or_404(plan_id)
    job_name = request.query_params.get("job_name", "frontier-run")
    runner = (row.request or {}).get("custom_runner")
    try:
        bundle = launch_bundle(row.result, job_name=job_name, custom_runner=runner)
    except ValueError as exc:
        raise serializers.ValidationError(str(exc)) from None
    return _no_store(Response(bundle))


TOKENIZER_PUBLISH_KEYS = {"name", "text", "vocab_size", "min_frequency"}


def publish_bpe_tokenizer(request) -> Response:
    """Train a bounded byte-level BPE tokenizer and register it as a TokenizerVersion."""
    from modelanvil.api.views.models_evals import TokenizerVersionSerializer
    from modelanvil.runners.training.frontier.tokenizer_bpe import MAX_TEXT_BYTES, MAX_VOCAB, MIN_VOCAB
    from modelanvil.runners.training.frontier.tokenizer_registry import publish_bpe_tokenizer as publish

    if not isinstance(request.data, dict):
        raise serializers.ValidationError("Send a JSON object.")
    unknown = set(request.data) - TOKENIZER_PUBLISH_KEYS
    if unknown:
        raise serializers.ValidationError(f"Unknown fields: {', '.join(sorted(unknown))}.")
    tenant_id, project_id = get_active_tenant(), get_active_project()
    if not project_id:
        raise serializers.ValidationError("Select a project to publish a tokenizer.")
    name = request.data.get("name")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 200 or any(ord(ch) < 32 for ch in name.strip()):
        raise serializers.ValidationError({"name": "Name the tokenizer with 1-200 printable characters."})
    text = request.data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise serializers.ValidationError({"text": "Provide non-empty plain text."})
    if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        raise serializers.ValidationError({"text": f"Text exceeds the {MAX_TEXT_BYTES}-byte bounded BPE trainer limit."})
    vocab_size = request.data.get("vocab_size", 512)
    min_frequency = request.data.get("min_frequency", 2)
    if type(vocab_size) is not int or not MIN_VOCAB <= vocab_size <= MAX_VOCAB:
        raise serializers.ValidationError({"vocab_size": f"Must be an integer from {MIN_VOCAB} to {MAX_VOCAB}."})
    if type(min_frequency) is not int or not 2 <= min_frequency <= 1_000_000:
        raise serializers.ValidationError({"min_frequency": "Must be an integer from 2 to 1,000,000."})
    try:
        published = publish(text, name=name, tenant_id=tenant_id, project_id=project_id,
                            vocab_size=vocab_size, min_frequency=min_frequency)
    except ValueError as exc:
        raise serializers.ValidationError(str(exc)) from None
    version, artifact = published["tokenizer"], published["artifact"]
    record_audit("tokenizer.bpe.publish", "tokenizer_version", str(version.tokenizer_id),
                 input_snapshot={"name": version.name, "revision_no": version.revision_no,
                                 "vocab_size": version.vocabulary_size,
                                 "configuration_digest": version.configuration_digest,
                                 "artifact_sha256": artifact.sha256, "artifact_byte_size": artifact.byte_size})
    artifact.refresh_from_db()
    body = TokenizerVersionSerializer(version).data
    body["artifact"] = {"artifact_id": str(artifact.artifact_id), "sha256": artifact.sha256,
                        "byte_size": artifact.byte_size, "media_type": artifact.media_type, "state": artifact.state}
    body["tokenizer_summary"] = published["summary"]
    body["execution"] = {
        "status": "trained_and_registered",
        "scope": "bounded byte-level BPE (260-4096 tokens, <=1 MiB plain text, byte-v1 base vocabulary); "
                 "no chat template, vocabulary evaluation or frontier-scale tokenizer training",
    }
    return _no_store(Response(body, status=201))


def tokenizer_artifact_payload(version) -> Response:
    from modelanvil.runners.training.frontier.tokenizer_registry import read_registered_tokenizer
    try:
        payload, tokenizer, artifact = read_registered_tokenizer(version)
    except ValueError as exc:
        return Response({"detail": str(exc)}, status=409)
    response = Response(payload)
    response["Cache-Control"] = "no-store"
    response["X-Tokenizer-Digest"] = tokenizer.digest
    response["X-Artifact-SHA256"] = artifact.sha256
    return response


__all__ = [
    "audio_pilot_payload", "catalog_payload", "capacity_payload", "create_plan", "delete_plan", "list_plans",
    "media_pilot_payload", "plan_bundle", "plan_or_404", "preview", "publish_bpe_tokenizer",
    "readiness_payload", "size_payload", "tokenizer_artifact_payload", "video_pilot_payload",
]
