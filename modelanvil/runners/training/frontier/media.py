"""Planning arithmetic for generative media families: image, video and music.

The frontier layer started with decoder-only language models. The same headquarters
must also plan generative image models (diffusion / flow transformers such as the
Nano Banana class of instruction-editing models), video models (spatiotemporal DiT
such as the Kling class) and music models (codec-token autoregressive or latent
diffusion such as the Suno class).

These are **planning envelopes**, not descriptions of any company's undisclosed
architecture. Parameter and FLOP counts follow the documented approximations below
and inherit the blocking gaps in :mod:`readiness`: a bounded CPU/NumPy rectified-flow
image pilot exists in :mod:`media_pilot`, but no full VAE/latent trainer, text
conditioning, video or audio/music trainer, dataset pipeline or evaluation suite is
built yet. Plans are exported as the same template-only launch bundles as
language-model plans.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

from modelanvil.runners.training.frontier.readiness import blocking_gaps

GIB = 1024 ** 3
USABLE_FRACTION = 0.90
FRAGMENTATION = 1.06
WORKSPACE_BYTES = GIB
RECOMPUTE_FACTOR = 4 / 3
PUE = 1.15
FAMILIES = ("image", "video", "music")
PRECISIONS = ("bf16", "fp8")
MAX_GRID = 8192
MAX_LAYERS = 256
MAX_HIDDEN = 32_768
TRAINING_KEYS = {
    "samples", "precision", "zero_stage", "activation_checkpointing", "micro_batch_size",
    "gradient_accumulation_steps", "mfu", "parallel", "checkpoint_every_steps", "checkpoint_retention",
    "checkpoint_write_gbps", "checkpoint_every_minutes",
}


def _whole(value: Any, name: str, low: int = 0, high: int = 1 << 30) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


def _positive(value: Any, name: str, low: int = 1, high: int = 1 << 30) -> int:
    return _whole(value, name, low, high)


def _number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}.")
    return float(value)


def _flag(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be true or false.")
    return value


def _name(value: Any, default: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= 80:
        raise ValueError("name must be 1-80 characters.")
    return value


def _common_blocks(data: dict[str, Any]) -> dict[str, int]:
    return {
        "layers": _positive(data.get("layers", 48), "layers", high=MAX_LAYERS),
        "hidden": _positive(data.get("hidden", 4096), "hidden", high=MAX_HIDDEN),
        "heads": _positive(data.get("heads", 32), "heads", high=2048),
        "kv_heads": _positive(data.get("kv_heads", 8), "kv_heads", high=2048),
        "head_dim": _positive(data.get("head_dim", 128), "head_dim", high=1024),
        "intermediate": _positive(data.get("intermediate", 12288), "intermediate", high=1 << 20),
        "text_dim": _positive(data.get("text_dim", 4096), "text_dim", high=MAX_HIDDEN),
        "text_tokens": _positive(data.get("text_tokens", 512), "text_tokens", high=1_000_000),
    }


def _validate_blocks(values: dict[str, Any], fields: dict[str, int]) -> dict[str, Any]:
    if fields["heads"] % fields["kv_heads"]:
        raise ValueError("kv_heads must divide heads.")
    config = {}
    for name, low, high in (
        ("text_encoder_parameters", 0, 1 << 46), ("vae_parameters", 0, 1 << 46),
        ("text_dim", 64, MAX_HIDDEN), ("text_tokens", 1, 1_000_000),
        ("layers", 1, MAX_LAYERS), ("hidden", 64, MAX_HIDDEN), ("heads", 1, 2048),
        ("kv_heads", 1, 2048), ("head_dim", 16, 1024), ("intermediate", 64, 1 << 20),
    ):
        config[name] = _whole(values.get(name), name, low, high)
    for name in ("text_encoder_trainable", "gated", "cross_attention"):
        config[name] = _flag(values.get(name), name)
    config.update(fields)
    return config


@dataclass(frozen=True)
class ImageSpec:
    """Latent diffusion / rectified-flow transformer for text-to-image and instruction editing."""

    name: str = "image"
    height: int = 1024
    width: int = 1024
    vae_downsample: int = 8
    patch_size: int = 2
    latent_channels: int = 16
    layers: int = 48
    hidden: int = 4096
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    intermediate: int = 12288
    text_dim: int = 4096
    text_tokens: int = 512
    text_encoder_parameters: int = 4_700_000_000
    text_encoder_trainable: bool = False
    vae_parameters: int = 84_000_000
    gated: bool = True
    cross_attention: bool = True
    image_conditioning_tokens: int = 0
    sampling_steps: int = 28
    family: str = "image"


@dataclass(frozen=True)
class VideoSpec:
    """Spatiotemporal diffusion transformer for text-to-video (optional joint audio latents)."""

    name: str = "video"
    width: int = 1280
    height: int = 720
    fps: int = 24
    seconds: float = 5.0
    spatial_downsample: int = 8
    temporal_compression: int = 4
    patch_size: int = 2
    latent_channels: int = 16
    attention_mode: str = "factorized"  # factorized (spatial + temporal) or full3d
    layers: int = 48
    hidden: int = 4096
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    intermediate: int = 12288
    text_dim: int = 4096
    text_tokens: int = 512
    text_encoder_parameters: int = 4_700_000_000
    text_encoder_trainable: bool = False
    vae_parameters: int = 700_000_000
    gated: bool = True
    cross_attention: bool = True
    audio_latents: int = 0
    audio_branch_parameters: int = 0
    sampling_steps: int = 50
    family: str = "video"


@dataclass(frozen=True)
class MusicSpec:
    """Codec-token language model or latent diffusion model for music generation."""

    name: str = "music"
    generator: str = "codec_ar"  # codec_ar or latent_diffusion
    sample_rate: int = 48_000
    codebooks: int = 8
    codebook_size: int = 4096
    frame_rate: int = 50
    max_seconds: int = 180
    latent_frame_rate: int = 25
    latent_dim: int = 64
    diffusion_steps: int = 30
    layers: int = 32
    hidden: int = 4096
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    intermediate: int = 12288
    text_dim: int = 4096
    text_tokens: int = 256
    text_encoder_parameters: int = 1_000_000_000
    text_encoder_trainable: bool = False
    codec_parameters: int = 300_000_000
    gated: bool = True
    family: str = "music"


def _spec_from(data: Any) -> ImageSpec | VideoSpec | MusicSpec:
    if not isinstance(data, dict):
        raise ValueError("A media model spec must be an object with a family.")
    family = data.get("family")
    if family not in FAMILIES:
        raise ValueError(f"family must be one of: {', '.join(FAMILIES)}.")
    if family == "image":
        allowed = set(ImageSpec.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown image fields: {', '.join(sorted(unknown))}.")
        spec = ImageSpec(name=_name(data.get("name", "image"), "image"), family="image")
        fields = {f: getattr(spec, f) for f in allowed if f not in ("name", "family")}
        fields.update({k: v for k, v in data.items() if k not in ("name", "family")})
        return _validate_image(spec.name, fields)
    if family == "video":
        allowed = set(VideoSpec.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown video fields: {', '.join(sorted(unknown))}.")
        spec = VideoSpec(name=_name(data.get("name", "video"), "video"), family="video")
        fields = {f: getattr(spec, f) for f in allowed if f not in ("name", "family")}
        fields.update({k: v for k, v in data.items() if k not in ("name", "family")})
        return _validate_video(spec.name, fields)
    allowed = set(MusicSpec.__dataclass_fields__)
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown music fields: {', '.join(sorted(unknown))}.")
    spec = MusicSpec(name=_name(data.get("name", "music"), "music"), family="music")
    fields = {f: getattr(spec, f) for f in allowed if f not in ("name", "family")}
    fields.update({k: v for k, v in data.items() if k not in ("name", "family")})
    return _validate_music(spec.name, fields)


def _validate_image(name: str, fields: dict[str, Any]) -> ImageSpec:
    height = _positive(fields.get("height"), "height", high=MAX_GRID)
    width = _positive(fields.get("width"), "width", high=MAX_GRID)
    downsample = _positive(fields.get("vae_downsample"), "vae_downsample", high=128)
    patch = _positive(fields.get("patch_size"), "patch_size", high=64)
    channels = _positive(fields.get("latent_channels"), "latent_channels", high=256)
    cond_tokens = _whole(fields.get("image_conditioning_tokens"), "image_conditioning_tokens", high=1_000_000)
    sampling = _positive(fields.get("sampling_steps"), "sampling_steps", high=1000)
    common = _validate_blocks(fields, _common_blocks(fields))
    return ImageSpec(name=name, height=height, width=width, vae_downsample=downsample, patch_size=patch,
                     latent_channels=channels, image_conditioning_tokens=cond_tokens, sampling_steps=sampling,
                     **common)


def _validate_video(name: str, fields: dict[str, Any]) -> VideoSpec:
    width = _positive(fields.get("width"), "width", high=MAX_GRID)
    height = _positive(fields.get("height"), "height", high=MAX_GRID)
    fps = _positive(fields.get("fps"), "fps", high=240)
    seconds = _number(fields.get("seconds"), "seconds", 0.25, 3600)
    downsample = _positive(fields.get("spatial_downsample"), "spatial_downsample", high=128)
    temporal = _positive(fields.get("temporal_compression"), "temporal_compression", high=64)
    patch = _positive(fields.get("patch_size"), "patch_size", high=64)
    channels = _positive(fields.get("latent_channels"), "latent_channels", high=256)
    mode = fields.get("attention_mode")
    if mode not in ("factorized", "full3d"):
        raise ValueError("attention_mode must be 'factorized' or 'full3d'.")
    audio_latents = _whole(fields.get("audio_latents"), "audio_latents", high=1_000_000)
    audio_params = _whole(fields.get("audio_branch_parameters"), "audio_branch_parameters", high=1 << 46)
    sampling = _positive(fields.get("sampling_steps"), "sampling_steps", high=2000)
    common = _validate_blocks(fields, _common_blocks(fields))
    return VideoSpec(name=name, width=width, height=height, fps=fps, seconds=seconds,
                     spatial_downsample=downsample, temporal_compression=temporal, patch_size=patch,
                     latent_channels=channels, attention_mode=mode, audio_latents=audio_latents,
                     audio_branch_parameters=audio_params, sampling_steps=sampling, **common)


def _validate_music(name: str, fields: dict[str, Any]) -> MusicSpec:
    generator = fields.get("generator")
    if generator not in ("codec_ar", "latent_diffusion"):
        raise ValueError("generator must be 'codec_ar' or 'latent_diffusion'.")
    sample_rate = _positive(fields.get("sample_rate"), "sample_rate", high=384_000)
    codebooks = _positive(fields.get("codebooks"), "codebooks", high=64)
    codebook_size = _positive(fields.get("codebook_size"), "codebook_size", low=16, high=1 << 20)
    frame_rate = _positive(fields.get("frame_rate"), "frame_rate", high=1000)
    max_seconds = _positive(fields.get("max_seconds"), "max_seconds", high=3600)
    latent_frame_rate = _positive(fields.get("latent_frame_rate"), "latent_frame_rate", high=1000)
    latent_dim = _positive(fields.get("latent_dim"), "latent_dim", high=4096)
    diffusion_steps = _positive(fields.get("diffusion_steps"), "diffusion_steps", high=2000)
    codec_params = _whole(fields.get("codec_parameters"), "codec_parameters", high=1 << 46)
    common = _validate_blocks(fields, _common_blocks(fields))
    return MusicSpec(name=name, generator=generator, sample_rate=sample_rate, codebooks=codebooks,
                     codebook_size=codebook_size, frame_rate=frame_rate, max_seconds=max_seconds,
                     latent_frame_rate=latent_frame_rate, latent_dim=latent_dim, diffusion_steps=diffusion_steps,
                     codec_parameters=codec_params, **common)


def _attn_layer_params(config: dict[str, Any], cross_attention: bool) -> int:
    h = config["hidden"]
    q_width = config["heads"] * config["head_dim"]
    kv_width = config["kv_heads"] * config["head_dim"]
    self_attn = h * q_width * 2 + 2 * h * kv_width
    cross = 2 * config["text_dim"] * q_width if cross_attention else 0
    factor = 3 if config["gated"] else 2
    mlp = factor * h * config["intermediate"]
    norms = 8 * h  # two RMSNorm widths plus AdaLN-style modulation
    return self_attn + cross + mlp + norms


def _image_facts(spec: ImageSpec) -> dict[str, Any]:
    latent_h = math.ceil(spec.height / (spec.vae_downsample * spec.patch_size))
    latent_w = math.ceil(spec.width / (spec.vae_downsample * spec.patch_size))
    image_tokens = latent_h * latent_w + spec.image_conditioning_tokens
    sequence = image_tokens + spec.text_tokens
    layer = _attn_layer_params(spec.__dict__, spec.cross_attention)
    patch_embed = spec.latent_channels * spec.patch_size * spec.patch_size * spec.hidden
    final = spec.hidden * spec.hidden + spec.latent_channels * spec.patch_size * spec.patch_size * spec.hidden + 2 * spec.hidden
    backbone = spec.layers * layer + patch_embed + final
    trainable = backbone + (spec.text_encoder_parameters if spec.text_encoder_trainable else 0)
    total = backbone + spec.text_encoder_parameters + spec.vae_parameters
    q_width = spec.heads * spec.head_dim
    weight_flops = 6 * backbone * sequence
    attention = 12 * spec.layers * q_width * sequence * sequence
    cross = 12 * spec.layers * q_width * sequence * spec.text_tokens if spec.cross_attention else 0
    text_forward = 2 * spec.text_encoder_parameters * spec.text_tokens
    train_flops = weight_flops + attention + cross + text_forward
    forward_flops = 2 * backbone * sequence + attention / 3 + cross / 3 + text_forward
    inference_flops = spec.sampling_steps * forward_flops
    return {
        "image_tokens": image_tokens, "sequence_tokens": sequence, "backbone_parameters": backbone,
        "trainable_parameters": trainable, "total_parameters": total,
        "train_flops_per_sample": train_flops, "inference_flops_per_sample": inference_flops,
        "latent_grid": [latent_h, latent_w], "text_tokens": spec.text_tokens,
        "objective": "rectified-flow / diffusion transformer, one random timestep per training sample",
    }


def _video_facts(spec: VideoSpec) -> dict[str, Any]:
    frames = max(1, round(spec.fps * spec.seconds))
    latent_frames = max(1, math.ceil(frames / spec.temporal_compression))
    spatial_h = math.ceil(spec.height / (spec.spatial_downsample * spec.patch_size))
    spatial_w = math.ceil(spec.width / (spec.spatial_downsample * spec.patch_size))
    spatial_tokens = spatial_h * spatial_w
    video_tokens = latent_frames * spatial_tokens
    sequence = video_tokens + spec.text_tokens + spec.audio_latents
    layer = _attn_layer_params(spec.__dict__, spec.cross_attention)
    latent_channels = spec.latent_channels
    patch_embed = latent_channels * spec.patch_size * spec.patch_size * spec.hidden
    final = spec.hidden * spec.hidden + latent_channels * spec.patch_size * spec.patch_size * spec.hidden + 2 * spec.hidden
    backbone = spec.layers * layer + patch_embed + final
    trainable = backbone + spec.audio_branch_parameters + (spec.text_encoder_parameters if spec.text_encoder_trainable else 0)
    total = backbone + spec.audio_branch_parameters + spec.text_encoder_parameters + spec.vae_parameters
    q_width = spec.heads * spec.head_dim
    weight_flops = 6 * backbone * sequence
    if spec.attention_mode == "full3d":
        attention = 12 * spec.layers * q_width * sequence * sequence
    else:
        attention = (12 * spec.layers * q_width * latent_frames * spatial_tokens * spatial_tokens
                     + 12 * spec.layers * q_width * spatial_tokens * latent_frames * latent_frames)
    cross = 12 * spec.layers * q_width * sequence * spec.text_tokens if spec.cross_attention else 0
    text_forward = 2 * spec.text_encoder_parameters * spec.text_tokens
    train_flops = weight_flops + attention + cross + text_forward
    forward_flops = 2 * backbone * sequence + attention / 3 + cross / 3 + text_forward
    inference_flops = spec.sampling_steps * forward_flops
    return {
        "frames": frames, "latent_frames": latent_frames,
        "spatial_tokens_per_frame": spatial_tokens, "video_tokens": video_tokens,
        "sequence_tokens": sequence, "backbone_parameters": backbone,
        "trainable_parameters": trainable, "total_parameters": total,
        "train_flops_per_sample": train_flops, "inference_flops_per_sample": inference_flops,
        "text_tokens": spec.text_tokens, "audio_latents": spec.audio_latents,
        "objective": f"video diffusion transformer, {spec.attention_mode} attention, one random timestep per clip",
    }


def _music_facts(spec: MusicSpec) -> dict[str, Any]:
    layer = _attn_layer_params(spec.__dict__, cross_attention=False)
    transformer = spec.layers * layer
    q_width = spec.heads * spec.head_dim
    if spec.generator == "codec_ar":
        tokens_per_second = spec.frame_rate * spec.codebooks
        context_tokens = spec.max_seconds * tokens_per_second
        embeddings = spec.codebooks * spec.codebook_size * spec.hidden * 2  # token embeddings + output heads
        backbone = transformer + embeddings
        trainable = backbone + (spec.text_encoder_parameters if spec.text_encoder_trainable else 0)
        total = backbone + spec.text_encoder_parameters + spec.codec_parameters
        weight_flops = 6 * backbone * tokens_per_second
        attention = 12 * spec.layers * q_width * context_tokens * tokens_per_second
        text_forward = 2 * spec.text_encoder_parameters * spec.text_tokens  # once per clip
        train_flops_per_second = weight_flops + attention + text_forward / spec.max_seconds
        forward_per_second = 2 * backbone * tokens_per_second + attention / 3 + text_forward / spec.max_seconds
        inference_per_second = forward_per_second
        flops_per_clip = train_flops_per_second * spec.max_seconds
    else:
        tokens_per_second = spec.latent_frame_rate
        context_tokens = spec.max_seconds * tokens_per_second
        backbone = transformer + spec.latent_dim * spec.hidden * 2
        trainable = backbone + (spec.text_encoder_parameters if spec.text_encoder_trainable else 0)
        total = backbone + spec.text_encoder_parameters + spec.codec_parameters
        weight_flops = 6 * backbone * tokens_per_second
        attention = 12 * spec.layers * q_width * context_tokens * tokens_per_second
        text_forward = 2 * spec.text_encoder_parameters * spec.text_tokens
        train_flops_per_second = weight_flops + attention + text_forward / spec.max_seconds
        forward_per_second = 2 * backbone * tokens_per_second + attention / 3 + text_forward / spec.max_seconds
        inference_per_second = spec.diffusion_steps * forward_per_second
        flops_per_clip = train_flops_per_second * spec.max_seconds
    return {
        "tokens_per_second": tokens_per_second, "context_tokens": context_tokens,
        "seconds_per_sample": spec.max_seconds, "backbone_parameters": backbone,
        "trainable_parameters": trainable, "total_parameters": total,
        "train_flops_per_second": train_flops_per_second, "train_flops_per_sample": flops_per_clip,
        "inference_flops_per_second": inference_per_second,
        "inference_flops_per_sample": int(inference_per_second * spec.max_seconds),
        "text_tokens": spec.text_tokens,
        "objective": ("codec-token autoregressive language model, one training step per token stream"
                      if spec.generator == "codec_ar" else
                      "latent diffusion over audio latents, one random timestep per sample"),
    }


def media_facts(spec: ImageSpec | VideoSpec | MusicSpec) -> dict[str, Any]:
    if isinstance(spec, ImageSpec):
        return _image_facts(spec)
    if isinstance(spec, VideoSpec):
        return _video_facts(spec)
    return _music_facts(spec)


def media_breakdown(spec: ImageSpec | VideoSpec | MusicSpec) -> dict[str, int]:
    facts = media_facts(spec)
    total = int(facts["total_parameters"])
    trainable = int(facts["trainable_parameters"])
    frozen = total - trainable
    return {
        "total": total, "active": trainable, "trainable": trainable, "frozen": frozen,
        "backbone": int(facts["backbone_parameters"]), "mtp_total": 0, "encoder_total": frozen,
        "engram_total": 0, "dense_total": total, "routed_expert_parameters": 0,
        "routed_experts_per_token": 0, "embedding": 0, "lm_head": 0,
        "per_layer_total": int(facts["backbone_parameters"]) // spec.layers,
        "per_layer_active": int(facts["backbone_parameters"]) // spec.layers,
        "non_embedding_total": total, "norms_total": 0,
    }


def _digest(spec: ImageSpec | VideoSpec | MusicSpec) -> str:
    return hashlib.sha256(json.dumps(asdict(spec), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _architecture_config(spec: ImageSpec | VideoSpec | MusicSpec, facts: dict[str, Any]) -> dict[str, Any]:
    config: dict[str, Any] = {
        "schema_version": "modelanvil.frontier-media-architecture.v1",
        "family": spec.family,
        "name": spec.name,
        "layers": spec.layers, "hidden_size": spec.hidden, "num_attention_heads": spec.heads,
        "num_key_value_heads": spec.kv_heads, "head_dim": spec.head_dim,
        "intermediate_size": spec.intermediate, "ffn_activation": "swiglu" if spec.gated else "gelu",
        "conditioning": {"text_dim": spec.text_dim, "text_tokens": spec.text_tokens,
                         "text_encoder_parameters": spec.text_encoder_parameters,
                         "text_encoder_trainable": spec.text_encoder_trainable,
                         "cross_attention": getattr(spec, "cross_attention", False)},
        "parameter_count_total": int(facts["total_parameters"]),
        "parameter_count_trainable": int(facts["trainable_parameters"]),
        "spec_digest": _digest(spec),
    }
    if isinstance(spec, ImageSpec):
        config.update({
            "resolution": [spec.height, spec.width], "vae_downsample": spec.vae_downsample,
            "patch_size": spec.patch_size, "latent_channels": spec.latent_channels,
            "image_conditioning_tokens": spec.image_conditioning_tokens, "sampling_steps": spec.sampling_steps,
            "vae_parameters": spec.vae_parameters, "latent_grid": facts["latent_grid"],
            "sequence_tokens": facts["sequence_tokens"],
        })
    elif isinstance(spec, VideoSpec):
        config.update({
            "resolution": [spec.height, spec.width], "fps": spec.fps, "seconds": spec.seconds,
            "frames": facts["frames"], "latent_frames": facts["latent_frames"],
            "spatial_downsample": spec.spatial_downsample, "temporal_compression": spec.temporal_compression,
            "patch_size": spec.patch_size, "attention_mode": spec.attention_mode,
            "sequence_tokens": facts["sequence_tokens"], "sampling_steps": spec.sampling_steps,
            "vae_parameters": spec.vae_parameters, "audio_latents": spec.audio_latents,
            "audio_branch_parameters": spec.audio_branch_parameters,
        })
    else:
        config.update({
            "generator": spec.generator, "sample_rate": spec.sample_rate, "codebooks": spec.codebooks,
            "codebook_size": spec.codebook_size, "frame_rate": spec.frame_rate,
            "max_seconds": spec.max_seconds, "context_tokens": facts["context_tokens"],
            "tokens_per_second": facts["tokens_per_second"], "latent_frame_rate": spec.latent_frame_rate,
            "latent_dim": spec.latent_dim, "diffusion_steps": spec.diffusion_steps,
            "codec_parameters": spec.codec_parameters,
        })
    return config


# --- Presets: planning envelopes, not claims about any company's model ------------------
MEDIA_PRESETS: dict[str, dict[str, Any]] = {
    "image-frontier": {
        "label": "Image frontier (Nano Banana-class envelope)",
        "description": "Instruction-conditioned image generation and editing: a flow transformer over image and reference-image tokens with a frozen text encoder and VAE.",
        "target_samples": 200_000_000, "unit": "images",
        "spec": ImageSpec(name="image-frontier", height=1024, width=1024, layers=48, hidden=4096, heads=32,
                          kv_heads=8, head_dim=128, intermediate=12288, text_tokens=512,
                          text_encoder_parameters=4_700_000_000, vae_parameters=84_000_000,
                          image_conditioning_tokens=1024, sampling_steps=28),
    },
    "video-frontier": {
        "label": "Video frontier (Kling-class envelope)",
        "description": "Text-to-video spatiotemporal transformer with factorized spatial and temporal attention, a 3D VAE and a frozen text encoder.",
        "target_samples": 2_000_000, "unit": "clips",
        "spec": VideoSpec(name="video-frontier", width=1280, height=720, fps=24, seconds=5.0,
                          layers=48, hidden=4096, heads=32, kv_heads=8, head_dim=128, intermediate=12288,
                          attention_mode="factorized", text_tokens=512,
                          text_encoder_parameters=4_700_000_000, vae_parameters=700_000_000, sampling_steps=50),
    },
    "music-frontier": {
        "label": "Music frontier (Suno-class envelope)",
        "description": "Full-song music generation with an eight-codebook 50 Hz audio codec, a long-context token transformer and frozen text/lyrics conditioning.",
        "target_samples": 200_000, "unit": "songs",
        "spec": MusicSpec(name="music-frontier", generator="codec_ar", sample_rate=48_000, codebooks=8,
                          codebook_size=4096, frame_rate=50, max_seconds=180, layers=32, hidden=4096,
                          heads=32, kv_heads=8, head_dim=128, intermediate=12288, text_tokens=256,
                          text_encoder_parameters=1_000_000_000, codec_parameters=300_000_000),
    },
}


def is_media_model(value: Any) -> bool:
    if isinstance(value, str):
        return value in MEDIA_PRESETS
    return isinstance(value, dict) and ("family" in value or (isinstance(value.get("preset"), str) and value["preset"] in MEDIA_PRESETS))


def _resolve_media(model: Any) -> tuple[ImageSpec | VideoSpec | MusicSpec, dict[str, Any]]:
    if isinstance(model, str):
        row = MEDIA_PRESETS.get(model)
        if row is None:
            raise ValueError(f"Unknown media preset '{model}'. Choose one of: {', '.join(MEDIA_PRESETS)}.")
        return row["spec"], {"samples": row["target_samples"]}
    if isinstance(model, dict) and "preset" in model and set(model) == {"preset"}:
        row = MEDIA_PRESETS.get(model["preset"])
        if row is None:
            raise ValueError(f"Unknown media preset '{model['preset']}'.")
        return row["spec"], {"samples": row["target_samples"]}
    if isinstance(model, dict) and isinstance(model.get("spec"), dict):
        return _resolve_media(model["spec"])
    return _spec_from(model), {}


def media_rows() -> list[dict[str, Any]]:
    rows = []
    for preset_id, row in MEDIA_PRESETS.items():
        spec = row["spec"]
        facts = media_facts(spec)
        rows.append({
            "id": preset_id, "family": spec.family, "label": row["label"], "description": row["description"],
            "target_samples": row["target_samples"], "unit": row["unit"], "spec": asdict(spec),
            "breakdown": media_breakdown(spec),
            "sequence_tokens": facts["sequence_tokens"] if "sequence_tokens" in facts else facts["context_tokens"],
            "flops_per_sample": facts["train_flops_per_sample"],
            "inference_flops_per_sample": facts["inference_flops_per_sample"],
            "unit_note": "Planning envelope only; the generative-media trainer, dataset pipeline, VAE/codec and evaluators are not built.",
        })
    return rows


# --- Planning -------------------------------------------------------------------------
def _normalize_media_training(raw: dict[str, Any], model_defaults: dict[str, Any]) -> dict[str, Any]:
    merged = {**model_defaults, **{k: v for k, v in (raw or {}).items() if v is not None}}
    unknown = set(merged) - TRAINING_KEYS
    if unknown:
        raise ValueError(f"Unknown training fields: {', '.join(sorted(unknown))}.")
    samples = _positive(merged.get("samples", 1_000_000), "samples", high=10 ** 12)
    precision = merged.get("precision", "bf16")
    if precision not in PRECISIONS:
        raise ValueError("precision must be 'bf16' or 'fp8'.")
    zero = _whole(merged.get("zero_stage", 3), "zero_stage", high=3)
    checkpointing = _flag(merged.get("activation_checkpointing", True), "activation_checkpointing")
    micro = _positive(merged.get("micro_batch_size", 1), "micro_batch_size", high=4096)
    accum = _positive(merged.get("gradient_accumulation_steps", 1), "gradient_accumulation_steps", high=1_000_000)
    mfu = _number(merged.get("mfu", 0.35), "mfu", 0.01, 0.95)
    every = _whole(merged.get("checkpoint_every_steps", 0), "checkpoint_every_steps", high=10 ** 9)
    retention = _positive(merged.get("checkpoint_retention", 3), "checkpoint_retention", high=20)
    write_gbps = _number(merged.get("checkpoint_write_gbps", 4.0), "checkpoint_write_gbps", 0.01, 100_000)
    every_minutes = _number(merged.get("checkpoint_every_minutes", 30.0), "checkpoint_every_minutes", 0.1, 10_080)
    parallel = merged.get("parallel", "auto")
    if parallel is None:
        parallel = "auto"
    if parallel != "auto":
        if not isinstance(parallel, dict):
            raise ValueError("parallel must be 'auto' or an object with tensor and context.")
        unknown = set(parallel) - {"tensor", "context"}
        if unknown:
            raise ValueError(f"Unknown media parallel fields: {', '.join(sorted(unknown))}.")
        parallel = {k: _positive(v, f"parallel.{k}", high=1024) for k, v in parallel.items()}
    return {
        "samples": samples, "precision": precision, "zero_stage": zero,
        "activation_checkpointing": checkpointing, "micro_batch_size": micro,
        "gradient_accumulation_steps": accum, "mfu": mfu, "parallel": parallel,
        "checkpoint_every_steps": every, "checkpoint_retention": retention,
        "checkpoint_write_gbps": write_gbps, "checkpoint_every_minutes": every_minutes,
    }


def _parallel_candidates(spec, training: dict[str, Any], world: int, sequence: int):
    fixed = None if training["parallel"] == "auto" else training["parallel"]
    heads, kv = spec.heads, spec.kv_heads
    tp_values = [fixed["tensor"]] if fixed and "tensor" in fixed else [tp for tp in (1, 2, 4, 8) if heads % tp == 0 and kv % tp == 0]
    cp_values = [fixed["context"]] if fixed and "context" in fixed else [cp for cp in (1, 2, 4, 8) if sequence % cp == 0]
    found = []
    for tp in sorted(set(tp_values)):
        for cp in sorted(set(cp_values)):
            if world % (tp * cp) or heads % tp or kv % tp or sequence % cp:
                continue
            found.append({"tensor": tp, "pipeline": 1, "expert": 1, "context": cp, "data": world // (tp * cp)})
    if fixed:
        for key, value in fixed.items():
            if not any(p[key] == value for p in found):
                raise ValueError(f"parallel.{key}={value} cannot be formed on {world} devices for this model")
    found.sort(key=lambda p: (p["tensor"] * p["context"], p["tensor"], p["context"]))
    return found


def _memory(spec, facts: dict[str, Any], training: dict[str, Any], accelerator: dict[str, Any], world: int, parallel: dict[str, int]):
    tp, cp, dp = parallel["tensor"], parallel["context"], parallel["data"]
    z = training["zero_stage"]
    total, trainable = int(facts["total_parameters"]), int(facts["trainable_parameters"])
    sequence = int(facts["sequence_tokens"] if "sequence_tokens" in facts else facts["context_tokens"])
    weight_bytes = 1 if training["precision"] == "fp8" else 2
    weights = total * weight_bytes / (tp * dp if z == 3 else tp)
    grads = trainable * 4 / (tp * dp if z >= 2 else tp)
    optimizer = trainable * 12 / (tp * dp if z >= 1 else tp)
    tokens_per_rank = training["micro_batch_size"] * sequence / (tp * cp)
    hidden = spec.hidden
    if training["activation_checkpointing"]:
        activations = tokens_per_rank * (16 * hidden * 2 + spec.layers * 2 * hidden * 2)
    else:
        activations = tokens_per_rank * spec.layers * 16 * hidden * 2
    workspace = WORKSPACE_BYTES
    total_bytes = (weights + grads + optimizer + activations) * FRAGMENTATION + workspace
    capacity = accelerator["memory_gib"] * GIB
    usable = capacity * USABLE_FRACTION
    return {
        "strategy": parallel,
        "weights_bytes": int(weights), "gradients_bytes": int(grads), "optimizer_bytes": int(optimizer),
        "activations_bytes": int(activations), "logits_bytes": 0, "workspace_bytes": workspace,
        "fragmentation_factor": FRAGMENTATION, "total_bytes": int(total_bytes),
        "capacity_bytes": int(capacity), "usable_bytes": int(usable), "usable_fraction": USABLE_FRACTION,
        "utilization": round(total_bytes / usable, 4), "fits": total_bytes <= usable,
    }


def _blocked(spec, facts, training, cluster) -> dict[str, Any]:
    runtime = cluster["runtime"]
    return {
        "schema_version": "modelanvil.frontier-plan.v1",
        "execution": {"status": "plan_only", "frontier_execution_ready": False, "blocking_gaps": blocking_gaps()},
        "model": {"name": spec.name, "family": spec.family, "spec": asdict(spec), "breakdown": media_breakdown(spec),
                  "digest": _digest(spec), "architecture_config": _architecture_config(spec, facts)},
        "media": {"family": spec.family, "unit": None, "facts": {k: v for k, v in facts.items() if isinstance(v, (int, float, str, dict))}},
        "training": training, "cluster": {**cluster, "total_gpus": 0}, "parallel": None, "memory": None,
        "compute": None, "data": None, "checkpoints": None, "feasible": False,
        "warnings": [f"Runtime '{runtime['id']}' is not a GPU training runtime. {runtime['note']}"],
        "advice": ["Use a GPU training runtime such as nebius, kubernetes, slurm, skypilot, runpod-clusters, together-clusters or custom."],
    }


def plan_media_training(model: Any, training: dict[str, Any] | None = None, cluster: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute a generative-media training plan. Raises ValueError for invalid input."""
    from modelanvil.runners.training.frontier.planner import normalize_cluster
    if training is not None and not isinstance(training, dict):
        raise ValueError("training must be an object.")
    if cluster is None or not isinstance(cluster, dict):
        raise ValueError("cluster must be an object with accelerator, nodes, gpus_per_node and runtime.")
    spec, defaults = _resolve_media(model)
    normalized = _normalize_media_training(dict(training or {}), defaults)
    shaped = normalize_cluster(cluster)
    accelerator, runtime = shaped["accelerator"], shaped["runtime"]
    facts = media_facts(spec)
    sequence = int(facts.get("sequence_tokens") or facts["context_tokens"])
    if not runtime["can_train"]:
        return _blocked(spec, facts, normalized, shaped)
    if normalized["precision"] == "fp8" and not accelerator.get("fp8_tflops"):
        raise ValueError(f"{accelerator['name']} has no FP8 compute; use precision 'bf16'.")
    world = shaped["world_size"]
    layouts = _parallel_candidates(spec, normalized, world, sequence)
    if not layouts:
        raise ValueError("No valid parallel layout for this model and world size.")
    memories = [(p, _memory(spec, facts, normalized, accelerator, world, p)) for p in layouts]
    fitting = [(p, m) for p, m in memories if m["fits"]]
    chosen_parallel, memory = fitting[0] if fitting else min(memories, key=lambda pair: pair[1]["total_bytes"])
    dp = chosen_parallel["data"]

    global_batch = normalized["micro_batch_size"] * normalized["gradient_accumulation_steps"] * dp
    steps = math.ceil(normalized["samples"] / global_batch)
    processed = steps * global_batch
    flop_key = "train_flops_per_sample"
    per_sample = int(facts[flop_key])
    model_flops = per_sample * processed
    recompute = RECOMPUTE_FACTOR if normalized["activation_checkpointing"] else 1.0
    total_flops = int(round(model_flops * recompute))
    peak_key = "fp8_tflops" if normalized["precision"] == "fp8" else "bf16_tflops"
    peak = accelerator[peak_key] * 1e12
    effective = world * peak * normalized["mfu"]
    wall_seconds = total_flops / effective
    wall_hours = wall_seconds / 3600.0
    gpu_hours = wall_hours * world
    cost = gpu_hours * shaped["hourly_rate_per_gpu"]
    energy = world * accelerator["power_watts"] / 1000.0 * wall_hours * PUE
    step_seconds = wall_seconds / steps
    weight_bytes = 1 if normalized["precision"] == "fp8" else 2
    trainable = int(facts["trainable_parameters"])
    total_params = int(facts["total_parameters"])
    checkpoint_bytes = int(total_params * weight_bytes + trainable * 12)
    write_seconds = checkpoint_bytes / (normalized["checkpoint_write_gbps"] * 1e9)
    if normalized["checkpoint_every_steps"] == 0:
        target_seconds = max(normalized["checkpoint_every_minutes"] * 60.0, 10.0 * write_seconds)
        every_steps = max(1, min(steps, int(round(target_seconds / max(step_seconds, 1e-9)))))
    else:
        every_steps = min(steps, normalized["checkpoint_every_steps"])
    count = math.ceil(steps / every_steps)
    kept = min(count, normalized["checkpoint_retention"])
    overhead = count * write_seconds
    weights_shard = chosen_parallel["tensor"] * (dp if normalized["zero_stage"] == 3 else 1)
    optimizer_shard = chosen_parallel["tensor"] * (dp if normalized["zero_stage"] >= 1 else 1)
    sharded_bytes = int(total_params * weight_bytes / weights_shard + trainable * 12 / optimizer_shard)
    unit = {"image": "images", "video": "clips", "music": "songs"}[spec.family]

    warnings = []
    if runtime["pilot_only"]:
        warnings.append(f"'{runtime['id']}' is a single-node pilot runtime. {runtime['note']}")
    if overhead / wall_seconds > 0.05:
        warnings.append(f"Synchronous checkpoints take about {100 * overhead / wall_seconds:.1f}% of wall time; use asynchronous checkpointing or lower the cadence.")
    if normalized["mfu"] > 0.55:
        warnings.append("An MFU above 55% is optimistic; verify on the rented hardware.")
    warnings.append("Generative-media planning is an estimate over a chosen envelope. The media trainer, dataset pipeline, VAE/codec and evaluators are not built yet.")
    warnings.append("All numbers are planning estimates, not measurements.")
    advice = []
    if not memory["fits"]:
        if not normalized["activation_checkpointing"]:
            advice.append("Turn on activation_checkpointing.")
        if normalized["zero_stage"] < 3:
            advice.append("Use zero_stage 3 (FSDP) to shard weights, gradients and optimizer state across data-parallel ranks.")
        if normalized["precision"] == "bf16" and accelerator.get("fp8_tflops"):
            advice.append("Use precision 'fp8' to halve weight memory.")
        advice.append("Add nodes, lower micro_batch_size, or set parallel.context/tensor to shard the long sequence or layers.")
    elif chosen_parallel["tensor"] == 1 and chosen_parallel["context"] == 1:
        advice.append("Pure FSDP layout fits. Add tensor or context parallelism only if measured throughput needs it.")

    latent_bytes = (int(facts.get("sequence_tokens") or facts["context_tokens"]) * normalized["samples"] * 2) if normalized["samples"] <= 10 ** 10 else None
    unit_seconds = spec.max_seconds if spec.family == "music" else None
    return {
        "schema_version": "modelanvil.frontier-plan.v1",
        "execution": {"status": "plan_only", "frontier_execution_ready": False, "blocking_gaps": blocking_gaps()},
        "model": {"name": spec.name, "family": spec.family, "spec": asdict(spec), "breakdown": media_breakdown(spec),
                  "digest": _digest(spec), "architecture_config": _architecture_config(spec, facts)},
        "media": {
            "family": spec.family, "unit": unit, "unit_seconds": unit_seconds, "samples": normalized["samples"],
            "sequence_tokens": sequence, "facts": {k: v for k, v in facts.items() if isinstance(v, (int, float, str, dict))},
            "objective": facts["objective"],
        },
        "training": normalized,
        "cluster": {**shaped, "total_gpus": world},
        "parallel": {**chosen_parallel, "candidates_checked": len(layouts), "candidates_fitting": len(fitting),
                     "layout": "auto" if normalized["parallel"] == "auto" else "explicit"},
        "memory": memory,
        "compute": {
            "parameters_total": total_params, "parameters_active": trainable,
            "parameters_total_billion": round(total_params / 1e9, 3), "parameters_active_billion": round(trainable / 1e9, 3),
            "flops_per_token": 0, "flops_per_sample": per_sample,
            "global_batch_samples": global_batch, "global_batch_tokens": global_batch, "steps": steps,
            "tokens": normalized["samples"], "samples": normalized["samples"], "tokens_processed": processed,
            "samples_processed": processed, "model_flops": model_flops, "recompute_factor": round(recompute, 4),
            "total_flops": total_flops, "peak_flops_per_gpu": peak, "effective_flops_per_second": round(effective, 2),
            "mfu": normalized["mfu"], "wall_seconds": round(wall_seconds, 2), "wall_hours": round(wall_hours, 3),
            "wall_days": round(wall_hours / 24.0, 3), "gpu_hours": round(gpu_hours, 2), "cost_usd": round(cost, 2),
            "hourly_rate_per_gpu": shaped["hourly_rate_per_gpu"], "energy_kwh": round(energy, 2),
            "step_seconds": round(step_seconds, 4), "tokens_per_second": round(processed / wall_seconds, 4),
            "samples_per_second": round(processed / wall_seconds, 6),
            "inference_flops_per_sample": int(facts["inference_flops_per_sample"]),
        },
        "data": {
            "samples": normalized["samples"], "unit": unit, "sequence_tokens": sequence,
            "tokenized_bytes": latent_bytes, "tokenized_gib": round(latent_bytes / GIB, 2) if latent_bytes else None,
            "shards_1gib": math.ceil(latent_bytes / GIB) if latent_bytes else None,
            "required_read_gbps": round(processed / wall_seconds * sequence * 2 / 1e9, 4),
            "note": "Latent/token storage uses two bytes per sequence token per training sample; raw media bytes depend on resolution, duration and codec.",
        },
        "checkpoints": {
            "every_steps": every_steps, "every_minutes": round(every_steps * step_seconds / 60.0, 2),
            "count": count, "bytes_per_checkpoint": checkpoint_bytes, "gib_per_checkpoint": round(checkpoint_bytes / GIB, 2),
            "sharded_bytes_per_rank": sharded_bytes, "sharded_gib_per_rank": round(sharded_bytes / GIB, 2),
            "write_seconds": round(write_seconds, 2), "retention": normalized["checkpoint_retention"],
            "storage_gib": round(kept * checkpoint_bytes / GIB, 2), "overhead_seconds": round(overhead, 2),
            "overhead_fraction": round(overhead / wall_seconds, 4),
            "max_lost_work_seconds": round(every_steps * step_seconds + write_seconds, 2),
            "includes": "model weights plus optimizer moments for trainable parameters; frozen encoders are stored without optimizer state",
        },
        "feasible": bool(memory["fits"]),
        "warnings": warnings,
        "advice": advice,
    }


__all__ = [
    "FAMILIES", "ImageSpec", "MEDIA_PRESETS", "MusicSpec", "TRAINING_KEYS", "VideoSpec", "is_media_model",
    "media_breakdown", "media_facts", "media_rows", "plan_media_training",
]
