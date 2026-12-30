"""Bounded CPU generative-audio pilot: a tiny rectified-flow waveform model trained from scratch.

This is a real, runnable audio/music training loop, deliberately tiny and honest:

- input data are mono 16-bit PCM WAV clips (64-512 samples, 2-32 clips, sample rate
  4-48 kHz) with a held-out validation split;
- the model is a small NumPy MLP velocity field over normalized waveform samples plus
  sinusoidal time features, initialized from scratch;
- training uses the rectified-flow objective ``x_t=(1-t)x0+t eps``, target ``eps-x0``,
  MSE loss, hand-written gradients, global clipping and AdamW;
- checkpoints carry weights, AdamW moments, step, sample rate, dataset digest and
  options under a canonical SHA-256 digest; per-step noise/batch draws derive from
  ``(seed, step)`` so resume is bit-exact;
- sampling integrates Euler steps from Gaussian noise to normalized waveforms, writes
  16-bit PCM WAV bytes and returns them as base64 with SHA-256/peak/RMS summaries.

It is bounded audio-only: short monophonic waveform clips, no codec/audio tokenizer,
latent space, convolutional/transformer backbone, text conditioning, stereo/music
arrangement, dataset curation/evaluator or GPU path. Those remain missing in readiness.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

RUNTIME_ID = "modelanvil.frontier-audio-pilot.v1"
FORMAT = "modelanvil.frontier-audio-checkpoint.v1"
FAMILY = "music"
TIME_DIM = 8
LIMITS = {
    "min_samples": 64, "max_samples": 512, "min_clips": 2, "max_clips": 32,
    "min_hidden": 8, "max_hidden": 64, "min_depth": 1, "max_depth": 2,
    "min_sample_rate": 4000, "max_sample_rate": 48000,
    "steps": 200, "batch_size": 8, "samples": 4, "sample_steps": 32, "wav_bytes": 8192,
}
DEFAULT_ARCH = {"samples": 256, "hidden": 24, "depth": 2}


def _whole(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


def _number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}.")
    return float(value)


def validate_arch(arch: dict[str, Any] | None) -> dict[str, int]:
    if arch is None:
        return dict(DEFAULT_ARCH)
    if not isinstance(arch, dict):
        raise ValueError("arch must be an object.")
    unknown = set(arch) - set(DEFAULT_ARCH)
    if unknown:
        raise ValueError(f"Unknown arch fields: {', '.join(sorted(unknown))}.")
    merged = {**DEFAULT_ARCH, **arch}
    return {
        "samples": _whole(merged["samples"], "samples", LIMITS["min_samples"], LIMITS["max_samples"]),
        "hidden": _whole(merged["hidden"], "hidden", LIMITS["min_hidden"], LIMITS["max_hidden"]),
        "depth": _whole(merged["depth"], "depth", LIMITS["min_depth"], LIMITS["max_depth"]),
    }


def encode_wav(samples: Any, sample_rate: int) -> bytes:
    """Encode mono 16-bit PCM samples (int16 or integer values in range) as WAV bytes."""
    rate = _whole(sample_rate, "sample_rate", LIMITS["min_sample_rate"], LIMITS["max_sample_rate"])
    array = np.asarray(samples)
    if array.ndim != 1 or array.size < 1:
        raise ValueError("samples must be a one-dimensional non-empty array.")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError("samples must be integers (16-bit PCM).")
    if int(array.min()) < -32768 or int(array.max()) > 32767:
        raise ValueError("samples must be in the signed 16-bit range.")
    raw = array.astype("<i2", copy=False).tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(raw)
    return buffer.getvalue()


def parse_wav(raw: bytes) -> tuple[np.ndarray, int]:
    """Parse mono 16-bit PCM WAV bytes into an int16 sample array and sample rate."""
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError("WAV data must be bytes.")
    if len(raw) > LIMITS["wav_bytes"] or len(raw) < 44:
        raise ValueError(f"WAV input must be 44-{LIMITS['wav_bytes']} bytes.")
    try:
        with wave.open(io.BytesIO(bytes(raw)), "rb") as stream:
            if stream.getnchannels() != 1:
                raise ValueError("Only mono WAV clips are supported.")
            if stream.getsampwidth() != 2:
                raise ValueError("Only 16-bit PCM WAV clips are supported.")
            if stream.getcomptype() != "NONE":
                raise ValueError("Only uncompressed PCM WAV clips are supported.")
            rate = stream.getframerate()
            count = stream.getnframes()
            frames = stream.readframes(count)
    except (wave.Error, EOFError):
        raise ValueError("WAV input is not a valid WAV file.") from None
    if not LIMITS["min_sample_rate"] <= rate <= LIMITS["max_sample_rate"]:
        raise ValueError("WAV sample rate must be from 4000 to 48000 Hz.")
    if not LIMITS["min_samples"] <= count <= LIMITS["max_samples"]:
        raise ValueError(f"WAV clips must have {LIMITS['min_samples']}-{LIMITS['max_samples']} samples.")
    if len(frames) != count * 2:
        raise ValueError("WAV clip sample data is truncated.")
    return np.frombuffer(frames, dtype="<i2").astype(np.int16, copy=True), int(rate)


def prepare_clips(clips: Any, *, samples: int, sample_rate: int, validation_fraction: float = 0.2) -> dict[str, Any]:
    """Validate equal-length mono int16 clips and split them deterministically."""
    rate = _whole(sample_rate, "sample_rate", LIMITS["min_sample_rate"], LIMITS["max_sample_rate"])
    try:
        array = np.asarray(clips)
    except Exception:
        raise ValueError("clips must be a list of mono 16-bit PCM sample arrays.") from None
    if array.ndim != 2:
        raise ValueError("clips must have shape (count, samples).")
    count, length = array.shape
    if not LIMITS["min_clips"] <= count <= LIMITS["max_clips"]:
        raise ValueError(f"Supply {LIMITS['min_clips']}-{LIMITS['max_clips']} clips.")
    if not LIMITS["min_samples"] <= length <= LIMITS["max_samples"] or length != samples:
        raise ValueError(f"All clips must have exactly {samples} samples (within {LIMITS['min_samples']}-{LIMITS['max_samples']}).")
    if not np.issubdtype(array.dtype, np.integer) or int(array.min()) < -32768 or int(array.max()) > 32767:
        raise ValueError("Clip samples must be signed 16-bit integers.")
    array = array.astype(np.int16, copy=False)
    validation_fraction = _number(validation_fraction, "validation_fraction", 0.01, 0.5)
    validation_count = max(1, int(round(count * validation_fraction)))
    validation_count = min(validation_count, count - 1)
    train_raw, validation_raw = array[:count - validation_count], array[count - validation_count:]
    hasher = hashlib.sha256()
    hasher.update(str(rate).encode("ascii") + b":" + str(length).encode("ascii") + b":")
    hasher.update(array.tobytes())

    def prepare(part: np.ndarray) -> np.ndarray:
        return part.astype(np.float64) / 32768.0

    return {
        "count": count, "samples": length, "sample_rate": rate, "train_count": len(train_raw),
        "validation_count": len(validation_raw), "dataset_sha256": hasher.hexdigest(),
        "validation_fraction": validation_fraction, "train": prepare(train_raw),
        "validation": prepare(validation_raw),
    }


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _time_features(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    columns = [t, 1.0 - t]
    for frequency in (1.0, 2.0, 3.0):
        angle = math.pi * frequency * t
        columns.extend([np.cos(angle), np.sin(angle)])
    return np.stack(columns, axis=1)


class WaveFlowMLP:
    """Velocity field v(x_t, t) over normalized waveform samples with exact NumPy gradients."""

    def __init__(self, arch: dict[str, int] | None, seed: int = 0) -> None:
        self.arch = validate_arch(arch)
        self.samples, self.hidden, self.depth = self.arch["samples"], self.arch["hidden"], self.arch["depth"]
        rng = np.random.default_rng(seed)
        tensors: dict[str, np.ndarray] = {}
        fan_in = self.samples + TIME_DIM
        for index in range(self.depth):
            tensors[f"W{index}"] = rng.standard_normal((self.hidden, fan_in)) * math.sqrt(1.0 / fan_in)
            tensors[f"b{index}"] = np.zeros(self.hidden, dtype=np.float64)
            fan_in = self.hidden
        tensors["Wout"] = rng.standard_normal((self.samples, fan_in)) * math.sqrt(1.0 / fan_in)
        tensors["bout"] = np.zeros(self.samples, dtype=np.float64)
        self.tensors = tensors

    def parameter_count(self) -> int:
        return sum(int(value.size) for value in self.tensors.values())

    def forward(self, flat: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        hidden = np.concatenate([flat, _time_features(t)], axis=1)
        cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for index in range(self.depth):
            pre = hidden @ self.tensors[f"W{index}"].T + self.tensors[f"b{index}"]
            sigmoid = _sigmoid(pre)
            cache.append((hidden, pre, sigmoid))
            hidden = pre * sigmoid
        return hidden @ self.tensors["Wout"].T + self.tensors["bout"], cache

    def loss_and_gradients(self, x0: np.ndarray, eps: np.ndarray, t: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        t = np.asarray(t, dtype=np.float64).reshape(-1)
        x_t = (1.0 - t[:, None]) * x0 + t[:, None] * eps
        target = eps - x0
        prediction, cache = self.forward(x_t, t)
        difference = prediction - target
        loss = float(np.mean(difference * difference))
        d_output = (2.0 / difference.size) * difference
        grads: dict[str, np.ndarray] = {}
        last_input, last_pre, last_sigmoid = cache[-1]
        grads["Wout"] = d_output.T @ (last_pre * last_sigmoid)
        grads["bout"] = d_output.sum(axis=0)
        d_hidden = d_output @ self.tensors["Wout"]
        for index in range(self.depth - 1, -1, -1):
            layer_input, pre, sigmoid = cache[index]
            d_pre = d_hidden * sigmoid * (1.0 + pre * (1.0 - sigmoid))
            grads[f"W{index}"] = d_pre.T @ layer_input
            grads[f"b{index}"] = d_pre.sum(axis=0)
            if index > 0:
                d_hidden = d_pre @ self.tensors[f"W{index}"]
        return loss, grads


class AudioAdamW:
    """AdamW over a WaveFlowMLP tensor dict with JSON-serializable moments."""

    def __init__(self, model: WaveFlowMLP, *, learning_rate: float = 0.01, beta1: float = 0.9,
                 beta2: float = 0.999, epsilon: float = 1e-8, weight_decay: float = 0.01) -> None:
        self.model = model
        self.learning_rate, self.beta1, self.beta2, self.epsilon, self.weight_decay = (
            learning_rate, beta1, beta2, epsilon, weight_decay)
        self._m = {name: np.zeros_like(value) for name, value in model.tensors.items()}
        self._v = {name: np.zeros_like(value) for name, value in model.tensors.items()}
        self._t = 0

    def step(self, gradients: dict[str, np.ndarray]) -> None:
        self._t += 1
        for name, value in self.model.tensors.items():
            gradient = gradients[name]
            m = self.beta1 * self._m[name] + (1.0 - self.beta1) * gradient
            v = self.beta2 * self._v[name] + (1.0 - self.beta2) * gradient * gradient
            self._m[name], self._v[name] = m, v
            corrected_m = m / (1.0 - self.beta1 ** self._t)
            corrected_v = v / (1.0 - self.beta2 ** self._t)
            update = corrected_m / (np.sqrt(corrected_v) + self.epsilon) + self.weight_decay * value
            self.model.tensors[name] = value - self.learning_rate * update

    def state(self) -> dict[str, Any]:
        return {"m": {name: value.ravel().tolist() for name, value in self._m.items()},
                "v": {name: value.ravel().tolist() for name, value in self._v.items()}, "t": self._t}

    def load_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or not isinstance(state.get("m"), dict) or not isinstance(state.get("v"), dict):
            raise ValueError("Optimizer state is malformed.")
        if type(state.get("t")) is not int or state["t"] < 0:
            raise ValueError("Optimizer update count must be a non-negative integer.")
        if set(state["m"]) != set(self.model.tensors) or set(state["v"]) != set(self.model.tensors):
            raise ValueError("Optimizer moments do not match the model parameters.")
        for name, tensor in self.model.tensors.items():
            m = np.asarray(state["m"][name], dtype=np.float64)
            v = np.asarray(state["v"][name], dtype=np.float64)
            if m.size != tensor.size or v.size != tensor.size or not np.isfinite(m).all() or not np.isfinite(v).all():
                raise ValueError("Optimizer moments do not match the model parameters.")
            self._m[name] = m.reshape(tensor.shape).copy()
            self._v[name] = v.reshape(tensor.shape).copy()
        self._t = state["t"]


def _clip_gradients(gradients: dict[str, np.ndarray], max_norm: float) -> float:
    norm = math.sqrt(sum(float(np.sum(gradient * gradient)) for gradient in gradients.values()))
    if not math.isfinite(norm):
        raise ValueError("Non-finite gradient norm.")
    if norm > max_norm and norm > 0.0:
        scale = max_norm / (norm + 1e-12)
        for name in gradients:
            gradients[name] = gradients[name] * scale
    return norm


def _probes(flat_audio: np.ndarray, seeds: tuple[int, ...]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(list(seeds))
    return {"x0": np.tile(flat_audio, (3, 1)),
            "eps": np.repeat(rng.standard_normal(flat_audio.shape), 3, axis=0),
            "t": np.tile(np.array([0.25, 0.5, 0.75]), len(flat_audio))}


def _evaluate(model: WaveFlowMLP, probes: dict[str, np.ndarray]) -> float:
    loss, _ = model.loss_and_gradients(probes["x0"], probes["eps"], probes["t"])
    return loss


def _checkpoint_state(model: WaveFlowMLP, optimizer: AudioAdamW, *, step: int, samples_seen: int,
                      arch: dict[str, int], seed: int, sample_rate: int, learning_rate: float,
                      weight_decay: float, max_grad_norm: float, batch_size: int,
                      validation_fraction: float, dataset_sha256: str) -> dict[str, Any]:
    payload = {
        "format": FORMAT, "runtime": RUNTIME_ID, "family": FAMILY, "arch": arch, "seed": seed,
        "sample_rate": sample_rate, "step": step, "samples_seen": samples_seen,
        "dataset_sha256": dataset_sha256,
        "optimizer_options": {"learning_rate": learning_rate, "weight_decay": weight_decay,
                              "max_grad_norm": max_grad_norm, "batch_size": batch_size,
                              "validation_fraction": validation_fraction},
        "weights": {name: value.tolist() for name, value in model.tensors.items()},
        "optimizer": optimizer.state(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload["digest"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def load_checkpoint(state: dict[str, Any]) -> dict[str, Any]:
    """Validate an audio pilot checkpoint digest, shapes and bounds and rebuild model/optimizer."""
    if not isinstance(state, dict) or state.get("format") != FORMAT or state.get("runtime") != RUNTIME_ID:
        raise ValueError("Not a frontier audio pilot checkpoint.")
    digest = state.get("digest")
    payload = {key: value for key, value in state.items() if key != "digest"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if not isinstance(digest, str) or hashlib.sha256(canonical.encode("utf-8")).hexdigest() != digest:
        raise ValueError("Checkpoint digest mismatch; the file was changed or corrupted.")
    if state.get("family") != FAMILY:
        raise ValueError("Checkpoint family is not music.")
    arch = validate_arch(state.get("arch"))
    sample_rate = _whole(state.get("sample_rate"), "sample_rate", LIMITS["min_sample_rate"], LIMITS["max_sample_rate"])
    step = _whole(state.get("step"), "step", 0, LIMITS["steps"])
    samples_seen = _whole(state.get("samples_seen"), "samples_seen", 0, 10 ** 12)
    seed = _whole(state.get("seed"), "seed", 0, 2 ** 31 - 1)
    dataset_sha256 = state.get("dataset_sha256")
    if not isinstance(dataset_sha256, str) or len(dataset_sha256) != 64:
        raise ValueError("Checkpoint dataset digest is invalid.")
    options = state.get("optimizer_options")
    if not isinstance(options, dict):
        raise ValueError("Checkpoint is missing optimizer options.")
    learning_rate = _number(options.get("learning_rate"), "learning_rate", 1e-6, 1.0)
    weight_decay = _number(options.get("weight_decay"), "weight_decay", 0.0, 1.0)
    max_grad_norm = _number(options.get("max_grad_norm"), "max_grad_norm", 0.01, 1e6)
    batch_size = _whole(options.get("batch_size"), "batch_size", 1, LIMITS["batch_size"])
    validation_fraction = _number(options.get("validation_fraction"), "validation_fraction", 0.01, 0.5)
    model = WaveFlowMLP(arch, seed)
    weights = state.get("weights")
    if not isinstance(weights, dict) or set(weights) != set(model.tensors):
        raise ValueError("Checkpoint weights are incomplete or contain unexpected tensors.")
    for name, expected in model.tensors.items():
        entry = weights[name]
        if not isinstance(entry, list):
            raise ValueError(f"Checkpoint tensor data invalid for {name}.")
        array = np.asarray(entry, dtype=np.float64)
        if array.shape != expected.shape or not np.isfinite(array).all():
            raise ValueError(f"Checkpoint tensor shape or values invalid for {name}.")
        model.tensors[name] = array.copy()
    optimizer = AudioAdamW(model, learning_rate=learning_rate, weight_decay=weight_decay)
    optimizer.load_state(state.get("optimizer"))
    if optimizer._t != step:
        raise ValueError("Checkpoint optimizer update count does not match its step.")
    return {"model": model, "optimizer": optimizer, "step": step, "samples_seen": samples_seen,
            "arch": arch, "seed": seed, "sample_rate": sample_rate, "dataset_sha256": dataset_sha256,
            "learning_rate": learning_rate, "weight_decay": weight_decay, "max_grad_norm": max_grad_norm,
            "batch_size": batch_size, "validation_fraction": validation_fraction}


def sample_clips(model: WaveFlowMLP, *, count: int = 1, steps: int = 8, seed: int = 0) -> list[np.ndarray]:
    """Integrate the learned waveform velocity field from Gaussian noise to int16 PCM clips."""
    count = _whole(count, "samples", 1, LIMITS["samples"])
    steps = _whole(steps, "sample_steps", 2, LIMITS["sample_steps"])
    seed = _whole(seed, "sample_seed", 0, 2 ** 31 - 1)
    rng = np.random.default_rng([seed, 0xA0D1])
    state = rng.standard_normal((count, model.samples))
    with np.errstate(over="raise", invalid="raise"):
        for index in range(steps):
            t = 1.0 - index / steps
            velocity, _ = model.forward(state, np.full(count, t))
            if not np.isfinite(velocity).all():
                raise ValueError("Model produced non-finite velocity during sampling.")
            state = state - velocity / steps
        if not np.isfinite(state).all():
            raise ValueError("Model produced non-finite samples.")
    pcm = np.clip(np.rint(state * 32768.0), -32768, 32767).astype("<i2")
    return [pcm[index].copy() for index in range(count)]


def train_audio_pilot(clips: Any, sample_rate: int, *, arch: dict[str, Any] | None = None,
                      steps: int = 40, until: int | None = None, learning_rate: float = 0.01,
                      weight_decay: float = 0.01, max_grad_norm: float = 1.0, seed: int = 0,
                      batch_size: int = 2, validation_fraction: float = 0.2, eval_every: int = 10,
                      checkpoint_every: int = 0, resume: dict[str, Any] | None = None,
                      checkpoint_path: str | Path | None = None, checkpoint_callback=None,
                      sample_count: int = 1, sample_steps: int = 8,
                      sample_seed: int | None = None) -> dict[str, Any]:
    """Train the bounded rectified-flow waveform audio pilot from scratch and sample WAV clips."""
    sample_rate = _whole(sample_rate, "sample_rate", LIMITS["min_sample_rate"], LIMITS["max_sample_rate"])
    if arch is None:
        try:
            length = int(np.asarray(clips).shape[1])
        except Exception:
            raise ValueError("clips must have shape (count, samples).") from None
        arch = {"samples": length, "hidden": DEFAULT_ARCH["hidden"], "depth": DEFAULT_ARCH["depth"]}
    arch = validate_arch(arch)
    steps = _whole(steps, "steps", 1, LIMITS["steps"])
    stop_step = steps if until is None else _whole(until, "until", 1, steps)
    learning_rate = _number(learning_rate, "learning_rate", 1e-6, 1.0)
    weight_decay = _number(weight_decay, "weight_decay", 0.0, 1.0)
    max_grad_norm = _number(max_grad_norm, "max_grad_norm", 0.01, 1e6)
    seed = _whole(seed, "seed", 0, 2 ** 31 - 1)
    batch_size = _whole(batch_size, "batch_size", 1, LIMITS["batch_size"])
    eval_every = _whole(eval_every, "eval_every", 0, steps)
    checkpoint_every = _whole(checkpoint_every, "checkpoint_every", 0, steps)
    sample_count = _whole(sample_count, "samples", 1, LIMITS["samples"])
    sample_steps = _whole(sample_steps, "sample_steps", 2, LIMITS["sample_steps"])
    sample_seed = (seed + 1_000_003) % (2 ** 31) if sample_seed is None else _whole(sample_seed, "sample_seed", 0, 2 ** 31 - 1)
    data = prepare_clips(clips, samples=arch["samples"], sample_rate=sample_rate,
                         validation_fraction=validation_fraction)
    if resume is not None:
        loaded = load_checkpoint(resume)
        if loaded["arch"] != arch:
            raise ValueError("Checkpoint architecture does not match the requested architecture.")
        if loaded["seed"] != seed:
            raise ValueError("Checkpoint seed does not match the requested seed.")
        if loaded["sample_rate"] != sample_rate:
            raise ValueError("Checkpoint sample_rate does not match the requested sample_rate.")
        if loaded["dataset_sha256"] != data["dataset_sha256"]:
            raise ValueError("Checkpoint dataset digest does not match the supplied clips.")
        for key, value in (("learning_rate", learning_rate), ("weight_decay", weight_decay),
                           ("max_grad_norm", max_grad_norm), ("batch_size", batch_size),
                           ("validation_fraction", data["validation_fraction"])):
            if loaded[key] != value:
                raise ValueError(f"Checkpoint {key} does not match the requested {key}.")
        model, optimizer = loaded["model"], loaded["optimizer"]
        start_step, samples_seen = loaded["step"], loaded["samples_seen"]
    else:
        model = WaveFlowMLP(arch, seed)
        optimizer = AudioAdamW(model, learning_rate=learning_rate, weight_decay=weight_decay)
        start_step, samples_seen = 0, 0
    if start_step >= stop_step:
        raise ValueError("The target step (steps or until) must be greater than the checkpoint step.")
    train_probes = _probes(data["train"], (seed, 0x1A2B3C))
    validation_probes = _probes(data["validation"], (seed, 0x7A11D))
    initial_train_loss = _evaluate(model, train_probes)
    initial_validation_loss = _evaluate(model, validation_probes)
    history: list[dict[str, Any]] = []
    latest_state: dict[str, Any] | None = None
    started = time.monotonic()
    for step in range(start_step, stop_step):
        rng = np.random.default_rng([seed, step, 0xA0D1])
        indices = rng.integers(0, len(data["train"]), size=batch_size)
        eps = rng.standard_normal((batch_size, data["samples"]))
        t = rng.random(batch_size)
        loss, gradients = model.loss_and_gradients(data["train"][indices], eps, t)
        if not math.isfinite(loss) or any(not np.isfinite(gradient).all() for gradient in gradients.values()):
            raise ValueError(f"Non-finite loss or gradient at step {step + 1}.")
        norm = _clip_gradients(gradients, max_grad_norm)
        optimizer.step(gradients)
        samples_seen += batch_size
        if eval_every and ((step + 1) % eval_every == 0 or step + 1 == stop_step):
            record: dict[str, Any] = {"step": step + 1, "train_loss": round(loss, 6), "grad_norm": round(norm, 6)}
            record["validation_loss"] = round(_evaluate(model, validation_probes), 6)
            history.append(record)
        if checkpoint_every and ((step + 1) % checkpoint_every == 0 or step + 1 == stop_step):
            latest_state = _checkpoint_state(
                model, optimizer, step=step + 1, samples_seen=samples_seen, arch=arch, seed=seed,
                sample_rate=sample_rate, learning_rate=learning_rate, weight_decay=weight_decay,
                max_grad_norm=max_grad_norm, batch_size=batch_size,
                validation_fraction=data["validation_fraction"], dataset_sha256=data["dataset_sha256"])
            if checkpoint_path is not None:
                _write_json(Path(checkpoint_path), latest_state)
            if checkpoint_callback is not None:
                checkpoint_callback(step + 1, latest_state)
    final_train_loss = _evaluate(model, train_probes)
    final_validation_loss = _evaluate(model, validation_probes)
    if latest_state is None:
        latest_state = _checkpoint_state(
            model, optimizer, step=stop_step, samples_seen=samples_seen, arch=arch, seed=seed,
            sample_rate=sample_rate, learning_rate=learning_rate, weight_decay=weight_decay,
            max_grad_norm=max_grad_norm, batch_size=batch_size,
            validation_fraction=data["validation_fraction"], dataset_sha256=data["dataset_sha256"])
    if checkpoint_path is not None:
        _write_json(Path(checkpoint_path), latest_state)
    generated = sample_clips(model, count=sample_count, steps=sample_steps, seed=sample_seed)
    samples = []
    for index, pcm in enumerate(generated):
        wav = encode_wav(pcm, sample_rate)
        samples.append({
            "index": index, "format": "wav-pcm16-mono", "sample_rate": sample_rate,
            "samples": int(pcm.size), "duration_ms": round(1000.0 * int(pcm.size) / sample_rate, 3),
            "wav_base64": base64.b64encode(wav).decode("ascii"), "sha256": hashlib.sha256(wav).hexdigest(),
            "byte_size": len(wav), "peak": int(np.abs(pcm.astype(np.int32)).max()),
            "rms": round(float(np.sqrt(np.mean((pcm.astype(np.float64) / 32768.0) ** 2))), 5),
        })
    return {
        "runtime": RUNTIME_ID, "family": FAMILY, "arch": arch, "steps": steps, "ran_to_step": stop_step,
        "complete": stop_step == steps, "start_step": start_step, "learning_rate": learning_rate,
        "weight_decay": weight_decay, "max_grad_norm": max_grad_norm, "seed": seed, "batch_size": batch_size,
        "sample_rate": sample_rate,
        "clips": {"count": data["count"], "train": data["train_count"], "validation": data["validation_count"],
                  "samples": data["samples"], "sample_rate": sample_rate,
                  "duration_ms": round(1000.0 * data["samples"] / sample_rate, 3),
                  "dataset_sha256": data["dataset_sha256"], "validation_fraction": data["validation_fraction"]},
        "samples_seen": samples_seen, "samples_per_step": batch_size,
        "initial_train_loss": round(initial_train_loss, 6), "final_train_loss": round(final_train_loss, 6),
        "initial_validation_loss": round(initial_validation_loss, 6),
        "final_validation_loss": round(final_validation_loss, 6),
        "train_loss_decreased": final_train_loss < initial_train_loss,
        "validation_loss_decreased": final_validation_loss < initial_validation_loss,
        "history": history, "duration_seconds": round(time.monotonic() - started, 4),
        "samples": samples, "sample_steps": sample_steps, "sample_seed": sample_seed,
        "model": model, "optimizer": optimizer, "checkpoint": latest_state,
        "execution": {"status": "executed_cpu_audio_pilot", "device": "cpu",
                      "scope": "single-process bounded CPU/NumPy rectified-flow waveform pilot on tiny mono 16-bit "
                               "PCM WAV clips; no codec/latent space, text conditioning, stereo or music model"},
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False))
    temporary.replace(path)


__all__ = [
    "AudioAdamW", "DEFAULT_ARCH", "FAMILY", "FORMAT", "LIMITS", "RUNTIME_ID", "WaveFlowMLP",
    "encode_wav", "load_checkpoint", "parse_wav", "prepare_clips", "sample_clips",
    "train_audio_pilot", "validate_arch",
]
