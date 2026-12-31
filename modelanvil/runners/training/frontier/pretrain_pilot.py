"""First executable slice of from-scratch pretraining: a bounded CPU pilot trainer.

This is a real, runnable next-token pretraining loop, not a simulation:

- weights start from deterministic random initialization (no base model);
- a plain-text corpus is tokenized with the byte tokenizer and cut into fixed
  context windows, with a held-out validation split;
- every optimizer step computes exact gradients through a decoder-only
  transformer (``ArrayTransformer``), clips them and applies AdamW;
- checkpoints contain model weights, optimizer moments, step, token count and
  data position, and resuming continues bit-exactly;
- the trained model exports as a Safetensors bundle that the existing
  ``general_runtime`` verifier loads and can generate text from.

Scope is deliberately small and honest: one CPU process, byte vocabulary (260),
at most 4 layers, 32 hidden units, 64 context tokens, 1,000 steps and 2 MiB of
text. It proves the from-scratch recipe end to end at pilot scale. Multi-node
GPU pretraining of a frontier model is not implemented by this module.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from modelanvil.runners.training.array_transformer import ArrayAdamW, ArrayTransformer
from modelanvil.runners.training.general_transformer import GENERAL_RUNTIME_ID

RUNTIME_ID = "modelanvil.frontier-pretrain-pilot.v1"
FORMAT = "modelanvil.frontier-pretrain-checkpoint.v1"
LIMITS = {
    "vocab_size": 260, "n_layer": 4, "n_head": 4, "n_embd": 32, "context_window": 64,
    "steps": 1000, "corpus_bytes": 2 * 1024 * 1024,
}
TOKENIZER = {"kind": "byte-v1", "vocab_size": 260, "pad_id": 0, "bos_id": 1, "eos_id": 2, "unk_id": 3}
DEFAULT_ARCH = {"n_layer": 2, "n_head": 2, "n_embd": 16, "context_window": 16}


def _whole(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


def _number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}.")
    return float(value)


def validate_arch(arch: dict[str, Any]) -> dict[str, int]:
    if not isinstance(arch, dict):
        raise ValueError("arch must be an object.")
    allowed = {"n_layer", "n_head", "n_embd", "context_window"}
    if set(arch) - allowed:
        raise ValueError(f"Unknown arch fields: {', '.join(sorted(set(arch) - allowed))}.")
    n_layer = _whole(arch.get("n_layer"), "n_layer", 1, LIMITS["n_layer"])
    n_head = _whole(arch.get("n_head"), "n_head", 1, LIMITS["n_head"])
    n_embd = _whole(arch.get("n_embd"), "n_embd", 4, LIMITS["n_embd"])
    context = _whole(arch.get("context_window"), "context_window", 2, LIMITS["context_window"])
    if n_embd % n_head:
        raise ValueError("n_embd must be divisible by n_head.")
    if n_embd // n_head < 2:
        raise ValueError("Each head needs at least two dimensions.")
    return {"n_layer": n_layer, "n_head": n_head, "n_embd": n_embd, "context_window": context}


def tokenize_bytes(text: str) -> list[int]:
    """Byte-level token ids (4 + UTF-8 byte), matching the byte-v1 tokenizer without special tokens."""
    if not isinstance(text, str):
        raise ValueError("text must be a string.")
    raw = text.encode("utf-8")
    if len(raw) > LIMITS["corpus_bytes"] * 4:
        raise ValueError("text is too large for the CPU pilot.")
    return [4 + byte for byte in raw]


def decode_bytes(ids: list[int]) -> str:
    return bytes(i - 4 for i in ids if 4 <= i < 260).decode("utf-8", errors="replace")


def prepare_corpus(text: str, *, context_window: int, validation_fraction: float = 0.15) -> dict[str, Any]:
    """Tokenize plain text and cut overlapping next-token windows into train and validation splits."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Give a non-empty text corpus.")
    _whole(context_window, "context_window", 2, LIMITS["context_window"])
    if isinstance(validation_fraction, bool) or not isinstance(validation_fraction, (int, float)) or not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be a number from 0.05 to 0.5.")
    raw = text.encode("utf-8")
    if len(raw) > LIMITS["corpus_bytes"]:
        raise ValueError(f"The corpus is {len(raw)} bytes; the CPU pilot accepts at most {LIMITS['corpus_bytes']} bytes.")
    stream = tokenize_bytes(text)
    stride = context_window - 1
    windows = [stream[start:start + context_window] for start in range(0, len(stream) - context_window + 1, stride)]
    if len(windows) < 4:
        raise ValueError("The corpus is too short for this context window; provide more text or a smaller context_window.")
    validation_count = max(1, int(round(len(windows) * validation_fraction)))
    validation_count = min(validation_count, len(windows) - 2)
    train = windows[:-validation_count]
    validation = windows[-validation_count:]
    digest = hashlib.sha256(raw).hexdigest()
    return {
        "train": train, "validation": validation, "bytes": len(raw), "tokens": len(stream),
        "windows": len(windows), "train_windows": len(train), "validation_windows": len(validation),
        "predicted_tokens_per_step": context_window - 1, "corpus_sha256": digest,
        "context_window": context_window,
    }


def _order_index(seed: int, position: int, length: int) -> int:
    """Deterministic window choice so a checkpoint only needs the step position to resume exactly."""
    with np.errstate(over="ignore"):
        value = (np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(position + 1) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        value ^= value >> np.uint64(30)
        value = (value * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        value ^= value >> np.uint64(27)
    return int(value) % length


def _init_model(arch: dict[str, int], seed: int) -> ArrayTransformer:
    if type(seed) is not int or not 0 <= seed <= 2 ** 31 - 1:
        raise ValueError("seed must be an integer from 0 to 2^31-1.")
    model = ArrayTransformer(vocab_size=LIMITS["vocab_size"], n_layer=arch["n_layer"], n_head=arch["n_head"],
                             n_embd=arch["n_embd"], context_window=arch["context_window"])
    rng = np.random.default_rng(seed)
    scale = 0.02
    for name, value in model.tensors.items():
        if name.endswith("ln.weight") or name.endswith("ln_f.weight") or ".mlp_ln.weight" in name:
            model.tensors[name] = np.ones_like(value)
        elif name.endswith("bias"):
            model.tensors[name] = np.zeros_like(value)
        else:
            model.tensors[name] = rng.normal(0.0, scale, size=value.shape).astype(np.float64)
    model.tensors["lm_head.weight"] = rng.normal(0.0, scale, size=model.tensors["lm_head.weight"].shape).astype(np.float64)
    return model


def _learning_rate(base: float, step: int, total: int) -> float:
    warmup = max(1, min(total // 10, 20))
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def _grad_norm(gradients: dict[str, np.ndarray]) -> float:
    return float(math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values())))


def _clip(gradients: dict[str, np.ndarray], max_norm: float) -> float:
    norm = _grad_norm(gradients)
    if norm > max_norm and norm > 0:
        scale = max_norm / norm
        for name in gradients:
            gradients[name] = gradients[name] * scale
    return norm


def _evaluate(model: ArrayTransformer, windows: list[list[int]]) -> float:
    losses = [model.loss(tokens) for tokens in windows]
    return float(sum(losses) / len(losses))


def _checkpoint_state(model: ArrayTransformer, optimizer: ArrayAdamW, *, step: int, tokens_processed: int,
                      arch: dict[str, int], seed: int, learning_rate: float, samples_seen: int,
                      max_grad_norm: float) -> dict[str, Any]:
    payload = {
        "format": FORMAT, "runtime": RUNTIME_ID, "step": step, "tokens_processed": tokens_processed,
        "samples_seen": samples_seen, "arch": dict(arch), "seed": seed, "learning_rate": learning_rate,
        "max_grad_norm": max_grad_norm,
        "optimizer_options": {"beta1": optimizer.beta1, "beta2": optimizer.beta2,
                              "epsilon": optimizer.epsilon, "weight_decay": optimizer.weight_decay},
        "weights": {name: {"shape": list(value.shape), "data": value.ravel().tolist()} for name, value in model.tensors.items()},
        "optimizer": optimizer.state(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload["digest"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def load_checkpoint(state: dict[str, Any]) -> dict[str, Any]:
    """Validate a checkpoint's digest and bounds and rebuild model, optimizer and counters."""
    if not isinstance(state, dict) or state.get("format") != FORMAT or state.get("runtime") != RUNTIME_ID:
        raise ValueError("Not a frontier pretraining pilot checkpoint.")
    digest = state.get("digest")
    payload = {key: value for key, value in state.items() if key != "digest"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if not isinstance(digest, str) or hashlib.sha256(canonical.encode()).hexdigest() != digest:
        raise ValueError("Checkpoint digest mismatch; the file was changed or corrupted.")
    arch = validate_arch(state.get("arch"))
    step = _whole(state.get("step"), "step", 0, LIMITS["steps"])
    tokens_processed = _whole(state.get("tokens_processed"), "tokens_processed", 0, 10 ** 12)
    samples_seen = _whole(state.get("samples_seen"), "samples_seen", 0, 10 ** 12)
    seed = _whole(state.get("seed"), "seed", 0, 2 ** 31 - 1)
    learning_rate = _number(state.get("learning_rate"), "learning_rate", 1e-6, 1.0)
    max_grad_norm = _number(state.get("max_grad_norm"), "max_grad_norm", 0.01, 1e6)
    options = state.get("optimizer_options")
    if not isinstance(options, dict):
        raise ValueError("Checkpoint is missing optimizer options.")
    beta1 = _number(options.get("beta1"), "beta1", 0.0, 0.9999)
    beta2 = _number(options.get("beta2"), "beta2", 0.0, 0.99999)
    epsilon = _number(options.get("epsilon"), "epsilon", 1e-12, 1.0)
    weight_decay = _number(options.get("weight_decay"), "weight_decay", 0.0, 1.0)
    model = _init_model(arch, seed)
    weights = state.get("weights")
    if not isinstance(weights, dict) or set(weights) != set(model.tensors):
        raise ValueError("Checkpoint weights are incomplete or contain unexpected tensors.")
    for name, value in model.tensors.items():
        entry = weights[name]
        if not isinstance(entry, dict) or entry.get("shape") != list(value.shape):
            raise ValueError(f"Checkpoint tensor shape mismatch for {name}.")
        data = np.asarray(entry.get("data"), dtype=np.float64)
        if data.ndim != 1 or data.size != value.size or not np.isfinite(data).all():
            raise ValueError(f"Checkpoint tensor data invalid for {name}.")
        model.tensors[name] = data.reshape(value.shape)
    optimizer = ArrayAdamW(model, learning_rate=learning_rate, beta1=beta1, beta2=beta2,
                           epsilon=epsilon, weight_decay=weight_decay)
    optimizer.load_state(state.get("optimizer"))
    if optimizer._t != step:
        raise ValueError("Checkpoint optimizer update count does not match its step.")
    return {"model": model, "optimizer": optimizer, "step": step, "tokens_processed": tokens_processed,
            "samples_seen": samples_seen, "arch": arch, "seed": seed, "learning_rate": learning_rate,
            "weight_decay": weight_decay, "max_grad_norm": max_grad_norm}


def train_pilot(text: str, *, arch: dict[str, Any] | None = None, steps: int = 20,
                until: int | None = None,
                learning_rate: float = 0.02, weight_decay: float = 0.01, max_grad_norm: float = 1.0,
                seed: int = 0, validation_fraction: float = 0.15, eval_every: int = 5,
                checkpoint_every: int = 0, resume: dict[str, Any] | None = None,
                checkpoint_path: str | Path | None = None, checkpoint_callback=None) -> dict[str, Any]:
    """Run the bounded from-scratch pretraining pilot on CPU.

    Returns metrics, the final model, exportable bundle and (optionally) checkpoint state.
    """
    arch = validate_arch(DEFAULT_ARCH if arch is None else arch)
    steps = _whole(steps, "steps", 1, LIMITS["steps"])
    stop_step = steps if until is None else _whole(until, "until", 1, steps)
    learning_rate = _number(learning_rate, "learning_rate", 1e-6, 1.0)
    weight_decay = _number(weight_decay, "weight_decay", 0.0, 1.0)
    max_grad_norm = _number(max_grad_norm, "max_grad_norm", 0.01, 1e6)
    seed = _whole(seed, "seed", 0, 2 ** 31 - 1)
    eval_every = _whole(eval_every, "eval_every", 0, LIMITS["steps"])
    checkpoint_every = _whole(checkpoint_every, "checkpoint_every", 0, LIMITS["steps"])
    corpus = prepare_corpus(text, context_window=arch["context_window"], validation_fraction=validation_fraction)
    if resume is not None:
        loaded = load_checkpoint(resume)
        if loaded["arch"] != arch:
            raise ValueError("Checkpoint architecture does not match the requested architecture.")
        if loaded["seed"] != seed:
            raise ValueError("Checkpoint seed does not match the requested seed.")
        if loaded["learning_rate"] != learning_rate:
            raise ValueError("Checkpoint learning rate does not match the requested learning rate.")
        if loaded["weight_decay"] != weight_decay:
            raise ValueError("Checkpoint weight_decay does not match the requested weight_decay.")
        if loaded["max_grad_norm"] != max_grad_norm:
            raise ValueError("Checkpoint max_grad_norm does not match the requested max_grad_norm.")
        model, optimizer = loaded["model"], loaded["optimizer"]
        start_step, samples_seen = loaded["step"], loaded["samples_seen"]
    else:
        model = _init_model(arch, seed)
        optimizer = ArrayAdamW(model, learning_rate=learning_rate, weight_decay=weight_decay)
        start_step, samples_seen = 0, 0
    if start_step >= stop_step:
        raise ValueError("The target step (steps or until) must be greater than the checkpoint step.")
    initial_train_loss = _evaluate(model, corpus["train"])
    initial_validation_loss = _evaluate(model, corpus["validation"])
    history: list[dict[str, float]] = []
    latest_state: dict[str, Any] | None = None
    started = time.monotonic()
    train = corpus["train"]
    predicted_per_step = corpus["predicted_tokens_per_step"]
    for step in range(start_step, stop_step):
        optimizer.learning_rate = _learning_rate(learning_rate, step, steps)
        index = _order_index(seed, step, len(train))
        tokens = train[index]
        loss, gradients = model.loss_and_gradients(tokens)
        if not math.isfinite(loss) or any(not np.isfinite(g).all() for g in gradients.values()):
            raise ValueError(f"Non-finite loss or gradient at step {step + 1}.")
        norm = _clip(gradients, max_grad_norm)
        optimizer.step(gradients)
        samples_seen += 1
        if eval_every and ((step + 1) % eval_every == 0 or step + 1 == stop_step):
            history.append({"step": step + 1, "train_loss": round(loss, 6), "grad_norm": round(norm, 6)})
        if checkpoint_every and ((step + 1) % checkpoint_every == 0 or step + 1 == stop_step):
            latest_state = _checkpoint_state(model, optimizer, step=step + 1, tokens_processed=samples_seen * predicted_per_step,
                                             arch=arch, seed=seed, learning_rate=learning_rate, samples_seen=samples_seen,
                                             max_grad_norm=max_grad_norm)
            if checkpoint_path is not None:
                _write_json(Path(checkpoint_path), latest_state)
            if checkpoint_callback is not None:
                checkpoint_callback(step + 1, latest_state)
    final_train_loss = _evaluate(model, train[:min(len(train), 32)])
    final_validation_loss = _evaluate(model, corpus["validation"])
    tokens_processed = samples_seen * predicted_per_step
    if latest_state is None:
        latest_state = _checkpoint_state(model, optimizer, step=stop_step, tokens_processed=tokens_processed, arch=arch,
                                         seed=seed, learning_rate=learning_rate, samples_seen=samples_seen,
                                         max_grad_norm=max_grad_norm)
    duration = time.monotonic() - started
    if checkpoint_path is not None:
        _write_json(Path(checkpoint_path), latest_state)
    bundle = export_bundle(model, arch=arch, seed=seed, steps=steps, tokens_processed=tokens_processed,
                           corpus_sha256=corpus["corpus_sha256"], initial_train_loss=initial_train_loss,
                           final_train_loss=final_train_loss, final_validation_loss=final_validation_loss)
    return {
        "runtime": RUNTIME_ID, "arch": arch, "steps": steps, "ran_to_step": stop_step,
        "complete": stop_step == steps, "start_step": start_step,
        "learning_rate": learning_rate, "seed": seed, "tokens_per_step": predicted_per_step,
        "tokens_processed": tokens_processed, "samples_seen": samples_seen,
        "corpus": {key: corpus[key] for key in ("bytes", "tokens", "windows", "train_windows", "validation_windows", "corpus_sha256")},
        "initial_train_loss": round(initial_train_loss, 6), "final_train_loss": round(final_train_loss, 6),
        "initial_validation_loss": round(initial_validation_loss, 6), "final_validation_loss": round(final_validation_loss, 6),
        "train_loss_decreased": final_train_loss < initial_train_loss,
        "validation_loss_decreased": final_validation_loss < initial_validation_loss,
        "history": history, "duration_seconds": round(duration, 4),
        "model": model, "optimizer": optimizer, "checkpoint": latest_state, "bundle": bundle,
        "execution": {"status": "executed_cpu_pilot", "device": "cpu",
                      "scope": "single-process bounded CPU/NumPy reference pilot; not multi-node GPU pretraining"},
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False))
    temporary.replace(path)


def export_bundle(model: ArrayTransformer, *, arch: dict[str, int], seed: int, steps: int, tokens_processed: int,
                  corpus_sha256: str, initial_train_loss: float, final_train_loss: float,
                  final_validation_loss: float) -> dict[str, Any]:
    """Export a general-runtime Safetensors bundle that the existing verifier and inference path accepts."""
    from modelanvil.runners.training.engine import pack_safetensors
    raw, manifest = pack_safetensors(model.export_tensors())
    config = {
        "runtime": GENERAL_RUNTIME_ID, "vocab_size": LIMITS["vocab_size"],
        "n_layer": arch["n_layer"], "n_head": arch["n_head"], "n_embd": arch["n_embd"],
        "context_window": arch["context_window"], "tokenizer": "byte-v1",
        "initialization": "random_from_scratch", "seed": seed,
    }
    return {
        "config.json": config,
        "weights_manifest.json": manifest,
        "model.safetensors.b64": base64.b64encode(raw).decode("ascii"),
        "tokenizer_config.json": dict(TOKENIZER),
        "provenance.json": {
            "runtime": RUNTIME_ID, "initialization": "random_from_scratch", "seed": seed, "steps": steps,
            "tokens_processed": tokens_processed, "corpus_sha256": corpus_sha256,
            "initial_train_loss": round(initial_train_loss, 6), "final_train_loss": round(final_train_loss, 6),
            "final_validation_loss": round(final_validation_loss, 6),
            "is_pretrained_pilot": True, "production_qualified": False,
        },
    }


__all__ = [
    "FORMAT", "LIMITS", "RUNTIME_ID", "TOKENIZER", "decode_bytes", "export_bundle", "load_checkpoint",
    "prepare_corpus", "tokenize_bytes", "train_pilot", "validate_arch",
]
