"""Evaluation cases run on a paired phone (experimental).

The computer renders and tokenizes every case exactly as its own runtime does, the phone runs
the model greedily in its browser (compute/phone/llama.js) and sends back token ids, and the
computer decodes and scores them with the same scorer. Only Safetensors snapshots of the Llama,
Mistral and Qwen2 layouts that fit a phone's memory can run here.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from modelanvil.runners.training.runtime import digest

PHONE_DIR = Path(__file__).with_name('phone')
RUNTIME_ID = 'modelanvil.phone-evaluation.v1'
CONTRACT = {'runtime': RUNTIME_ID, 'decoding': 'greedy', 'formats': ['plain', 'native_template'], 'device': 'phone'}
CONTRACT_DIGEST = digest(CONTRACT)
BUILD_DIGEST = hashlib.sha256(b''.join(path.read_bytes() for path in (
    PHONE_DIR / 'llama.js', PHONE_DIR / 'worker.js', Path(__file__)))).hexdigest()
ARCHITECTURES = ('LlamaForCausalLM', 'MistralForCausalLM', 'Qwen2ForCausalLM')
# Weights are held as 32-bit floats in the browser. 400M parameters is about 1.6 GB.
MAX_PARAMETERS = 400_000_000
# A case waits this long for a phone that has stopped checking in before the attempt fails.
PHONE_GONE_SECONDS = 15 * 60
# A case fails after the phone reports this many errors on it, or loses it this many times (page reloaded, tab killed).
MAX_CASE_ERRORS = 3
MAX_CASE_LOSSES = 3
DEVICE = 'phone'


def parameter_count(config: dict) -> int:
    """The same count as llama.js Llama.parameterCount."""
    h, heads = config['hidden_size'], config['num_attention_heads']
    kv = config.get('num_key_value_heads') or heads
    d = config.get('head_dim') or h // heads
    layer = h * heads * d * 2 + h * kv * d * 2 + 3 * h * config['intermediate_size'] + 2 * h
    if (config.get('architectures') or [None])[0] == 'Qwen2ForCausalLM' or config.get('attention_bias'):
        layer += heads * d + 2 * kv * d + (h if config.get('attention_bias') else 0)
    return config['vocab_size'] * h * (2 if config.get('tie_word_embeddings') is False else 1) + config['num_hidden_layers'] * layer + h


def unsupported(config: dict) -> str | None:
    """Why a phone cannot run this model, or None. Mirrors llama.js unsupported()."""
    architecture = (config.get('architectures') or [None])[0]
    if architecture not in ARCHITECTURES:
        return f'Phones run {", ".join(ARCHITECTURES)} models; this one is {architecture or "unknown"}.'
    params = config.get('rope_parameters') or {}
    scaling = config.get('rope_scaling') or (params if params.get('rope_type') not in (None, 'default') else None)
    kind = scaling and (scaling.get('rope_type') or scaling.get('type'))
    if scaling and kind not in ('default', 'llama3'):
        return f'Rotary scaling "{kind}" is not supported on phones yet.'
    if config.get('hidden_act', 'silu') != 'silu':
        return f'Activation {config["hidden_act"]} is not supported on phones yet.'
    window = config.get('sliding_window')
    # Qwen2 only slides when use_sliding_window is set; Mistral slides whenever a window is set.
    if window and (config.get('use_sliding_window') or (architecture == 'MistralForCausalLM' and window < 2048)):
        return 'Sliding-window attention is not supported on phones yet.'
    if config.get('mlp_bias'):
        return 'MLP biases are not supported on phones yet.'
    if config.get('quantization_config'):
        return 'Quantized weights are not supported on phones yet.'
    if (params.get('partial_rotary_factor') or config.get('partial_rotary_factor') or 1) != 1:
        return 'Partial rotary embeddings are not supported on phones yet.'
    try:
        count = parameter_count(config)
    except (KeyError, TypeError, ZeroDivisionError):
        return 'The model configuration is incomplete.'
    if count > MAX_PARAMETERS:
        return f'This model has {count / 1e6:.0f}M parameters; phones run models up to {MAX_PARAMETERS // 1_000_000}M.'
    return None


def weight_files(plan: dict) -> dict:
    """The files a phone downloads: the config and the Safetensors weights (no tokenizer)."""
    if plan.get('format') != 'safetensors':
        raise ValueError('Phones run Safetensors snapshots.')
    if 'adapter_config.json' in plan['files']:
        raise ValueError('Phones run complete models; publish the trained model merged (not as an adapter) first.')
    names = [name for name in plan['files'] if name == 'config.json' or name.endswith('.safetensors')]
    if 'config.json' not in names or len(names) < 2:
        raise ValueError('The snapshot has no config.json or weights.')
    return {name: plan['files'][name] for name in names}


def check_model(version, tenant, project) -> dict:
    """Raise ValueError when a phone cannot evaluate this version; return its config."""
    import io
    from modelanvil.runners.inference import copy_verified, snapshot
    plan = snapshot(version, tenant, project)
    files = weight_files(plan)
    target = io.BytesIO()
    copy_verified(files['config.json'], tenant, project, target)
    config = json.loads(target.getvalue())
    problem = unsupported(config)
    if problem:
        raise ValueError(problem)
    return config


# ----------------------------------------------------------------------------- the work bridge

class Unit:
    """One case for one phone: sent when the phone asks for work, answered with token ids."""

    def __init__(self, phone_id: str, payload: dict, files: dict):
        import uuid
        self.id = uuid.uuid4().hex
        self.phone_id, self.payload, self.files = phone_id, payload, files
        self.leased_at = None
        self.submitted_at = time.monotonic()
        self.errors = self.losses = 0
        self.result = None
        self.done = threading.Event()


class Bridge:
    """Hands evaluation cases from the executors in this process to phones polling over HTTPS."""

    def __init__(self):
        self.lock = threading.Condition()
        self.queues: dict[str, list[Unit]] = {}
        self.units: dict[str, Unit] = {}
        self.seen: dict[str, float] = {}

    def submit(self, phone_id: str, payload: dict, files: dict) -> Unit:
        unit = Unit(phone_id, payload, files)
        with self.lock:
            self.queues.setdefault(phone_id, []).append(unit)
            self.units[unit.id] = unit
            self.lock.notify_all()
        return unit

    def touch(self, phone_id: str):
        with self.lock:
            self.seen[phone_id] = time.monotonic()

    def last_seen(self, phone_id: str) -> float | None:
        with self.lock:
            return self.seen.get(phone_id)

    def next(self, phone_id: str, wait: float) -> Unit | None:
        """The phone's oldest waiting unit (a released one comes back first), waiting up to ``wait`` seconds."""
        deadline = time.monotonic() + wait
        with self.lock:
            while True:
                self.seen[phone_id] = time.monotonic()
                queue = self.queues.get(phone_id) or []
                # A phone works on one case at a time, so asking again means it lost the one it held
                # (the page reloaded or the browser closed it): offer that case again, a few times at most.
                for unit in list(queue):
                    if unit.leased_at is not None and not unit.done.is_set():
                        unit.leased_at = None
                        unit.losses += 1
                        if unit.losses >= MAX_CASE_LOSSES:
                            self._fail(unit, 'The phone kept stopping during this case (the page reloaded or the browser closed it).')
                for unit in queue:
                    if unit.leased_at is None and not unit.done.is_set():
                        unit.leased_at = time.monotonic()
                        return unit
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self.lock.wait(min(remaining, 5))

    def get(self, phone_id: str, unit_id: str) -> Unit:
        with self.lock:
            unit = self.units.get(unit_id)
        if unit is None or unit.phone_id != phone_id:
            raise LookupError('That case is not this phone\'s.')
        return unit

    def release(self, phone_id: str, unit_id: str):
        """The phone stopped (unplugged, too warm): the case goes back to the front of its queue."""
        unit = self.get(phone_id, unit_id)
        with self.lock:
            unit.leased_at = None
            self.lock.notify_all()

    def fail(self, phone_id: str, unit_id: str, message: str):
        """The phone could not run the case. It is tried again, and fails for good after a few errors."""
        unit = self.get(phone_id, unit_id)
        with self.lock:
            unit.leased_at = None
            unit.errors += 1
            if unit.errors >= MAX_CASE_ERRORS:
                self._fail(unit, f'The phone could not run this case: {message or "unknown error"}')
            self.lock.notify_all()

    def _fail(self, unit, message):
        if not unit.done.is_set():
            unit.result = {'error': message[:300]}
            unit.done.set()
            self._forget(unit)

    def complete(self, phone_id: str, unit_id: str, result: dict):
        unit = self.get(phone_id, unit_id)
        with self.lock:
            if unit.done.is_set():
                return
            unit.result = result
            unit.done.set()
            self._forget(unit)

    def cancel(self, unit: Unit):
        with self.lock:
            unit.done.set()
            self._forget(unit)

    def _forget(self, unit):
        self.units.pop(unit.id, None)
        queue = self.queues.get(unit.phone_id) or []
        if unit in queue:
            queue.remove(unit)

    def allowed_file(self, phone_id: str, sha: str):
        """(tenant, project, ref) of a weight file this phone currently has a case for, or None."""
        with self.lock:
            for unit in self.queues.get(phone_id) or []:
                for entry in unit.files.values():
                    if entry['sha256'] == sha:
                        return entry
        return None


BRIDGE = Bridge()


# ----------------------------------------------------------------------------- the executor side

def decoded_text(tokenizer, generated: list[int]) -> str:
    """What the computer's own runtime streams for these tokens (inference.generate's decode loop)."""
    decoded, so_far = '', []
    for token in generated:
        so_far.append(token)
        text = tokenizer.decode(so_far, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if not text.endswith('�') and text.startswith(decoded):
            decoded = text
    return decoded


def phone_for_worker(worker):
    from modelanvil.compute.models import PhoneHelper
    return PhoneHelper.all_objects.filter(worker_id=worker.pk).first()


@contextmanager
def predictor(version, run, max_tokens, context, *, bridge: Bridge = BRIDGE, poll=2.0):
    """predict(prompt) -> text for one model version, computed on the phone this worker stands for."""
    from transformers import AutoTokenizer
    from modelanvil.runners.inference import rendered_prompt, snapshot, staged_snapshot, verified_artifact
    phone = phone_for_worker(context.attempt.worker)
    if phone is None:
        raise ValueError('This worker is not a paired phone.')
    plan = snapshot(version, run.tenant_id, run.project_id)
    weights = weight_files(plan)
    files = {}
    for name, ref in weights.items():
        artifact = verified_artifact(ref, run.tenant_id, run.project_id)
        files[name] = {'sha256': artifact.sha256, 'size': artifact.byte_size, 'ref': ref, 'tenant': run.tenant_id,
                       'project': run.project_id}
    tokenizer_files = {name: ref for name, ref in plan['files'].items() if not name.endswith(('.safetensors', '.gguf'))}
    prompt_format = 'model' if run.protocol_ref['pins'].get('prompt_format') == 'native_template' else 'plain'
    with staged_snapshot(tokenizer_files, run.tenant_id, run.project_id) as directory:
        config = json.loads((directory / 'config.json').read_text())
        problem = unsupported(config)
        if problem:
            raise ValueError(problem)
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
    eos = tokenizer.eos_token_id
    model = {'key': digest({name: entry['sha256'] for name, entry in files.items()}), 'name': f'{version.model.name} v{version.revision_no}',
             'files': [{'name': name, 'sha256': entry['sha256'], 'size': entry['size']} for name, entry in sorted(files.items())]}
    context_limit = min(2048, config.get('max_position_embeddings', 2048))

    def predict(prompt):
        messages = [{'role': 'user', 'content': prompt}]
        text = rendered_prompt(tokenizer, messages, prompt_format)
        ids = tokenizer.encode(text, add_special_tokens=prompt_format == 'plain' or (prompt_format == 'model' and not bool(tokenizer.chat_template)))
        if not ids or len(ids) + max_tokens > context_limit:
            raise ValueError(f'Prompt and output must fit within {context_limit} tokens.')
        payload = {'model': model, 'prompt_ids': ids, 'max_new_tokens': max_tokens, 'eos_ids': [] if eos is None else [eos],
                   'max_context': len(ids) + max_tokens}
        unit = bridge.submit(str(phone.phone_id), payload, files)
        try:
            while not unit.done.wait(poll):
                if not context.heartbeat():
                    raise ValueError('Evaluation stopped while a case was on the phone.')
                # Not seen since the case was sent counts from when it was sent (the link may have just started).
                seen = max(bridge.last_seen(str(phone.phone_id)) or 0, unit.submitted_at)
                if time.monotonic() - seen > PHONE_GONE_SECONDS:
                    raise ValueError(f'{phone.name} stopped checking in; leave the ModelAnvil page open on it while it charges.')
        finally:
            if not unit.done.is_set():
                bridge.cancel(unit)
        result = unit.result or {}
        if result.get('error'):
            raise ValueError(f"{phone.name}: {result['error']}")
        tokens = result.get('tokens')
        vocab = config['vocab_size']
        if (not isinstance(tokens, list) or len(tokens) > max_tokens
                or any(type(t) is not int or not 0 <= t < vocab or t == eos for t in tokens)):
            raise ValueError(f'{phone.name} sent back an invalid answer.')
        return decoded_text(tokenizer, tokens)

    yield predict
