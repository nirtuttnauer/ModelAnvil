"""Experimental knowledge distillation for the pinned SmolLM2 training runtime.

A small student learns from a bigger teacher that shares its tokenizer. Every
training step mixes the usual next-token loss with a soft-target loss: the
student is pulled toward the teacher's full next-token distribution, softened
by a temperature, on the same answer tokens the normal loss trains on.

    loss = alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * cross_entropy

The torch path runs on the training worker; ``kd_loss_reference`` is a plain
Python version of the same formula that tests and documentation rely on.
"""
from __future__ import annotations

import math

METHOD = 'forward_kl_soft_targets_v1'
DEFAULTS = {'temperature': 2.0, 'alpha': 0.5}
TEMPERATURE_RANGE = (1.0, 8.0)
ALPHA_RANGE = (0.0, 1.0)
# Teacher weights are loaded in half precision next to the FP32 student.
TEACHER_MIN_MEMORY_BYTES = 16 * 1024**3


def enabled():
    from django.conf import settings
    return bool(getattr(settings, 'MODELANVIL_EXPERIMENTAL_DISTILLATION', False))


def validate_spec(spec):
    """Normalise a ``hyperparameters['distillation']`` value or raise ValueError."""
    if spec in (None, {}):
        return None
    if not enabled():
        raise ValueError('Learning from a bigger model is experimental; set MODELANVIL_EXPERIMENTAL_DISTILLATION=1 to turn it on.')
    if not isinstance(spec, dict):
        raise ValueError('Distillation settings must be an object with a teacher model.')
    unknown = set(spec) - {'teacher_model_version', 'temperature', 'alpha'}
    if unknown:
        raise ValueError('Unsupported distillation settings: ' + ', '.join(sorted(unknown)) + '.')
    teacher = spec.get('teacher_model_version')
    if type(teacher) is not int or teacher < 1:
        raise ValueError('Choose a teacher model for distillation.')
    values = {}
    for key, (low, high) in (('temperature', TEMPERATURE_RANGE), ('alpha', ALPHA_RANGE)):
        value = spec.get(key, DEFAULTS[key])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'Distillation {key} must be between {low:g} and {high:g}.')
        values[key] = float(value)
    if values['alpha'] == 0:
        raise ValueError('A distillation weight of 0 ignores the teacher; turn distillation off instead.')
    return {'teacher_model_version': teacher, **values}


def split_hyperparameters(hyperparameters):
    """Return (distillation spec, remaining hyperparameters)."""
    if not hyperparameters:
        return None, {}
    if not isinstance(hyperparameters, dict):
        raise ValueError('Hyperparameters must be a JSON object.')
    rest = {k: v for k, v in hyperparameters.items() if k != 'distillation'}
    return validate_spec(hyperparameters.get('distillation')), rest


def check_pair(*, student_source, teacher_source, student_config, teacher_config, recipe_type, sources):
    """Refuse teacher/student pairs that cannot share token-level targets."""
    small, guided, large = sources
    if recipe_type not in {'full_sft', 'lora_adapter'}:
        raise ValueError('Distillation works with fine-tuning (full or LoRA), not continued pretraining.')
    if student_source not in (small, guided):
        raise ValueError('Distillation trains the 135M student; the 1.7B model is the teacher.')
    if teacher_source != large:
        raise ValueError('Use the pinned SmolLM2 1.7B Instruct model as the teacher.')
    if teacher_config.get('vocab_size') != student_config.get('vocab_size'):
        raise ValueError('Teacher and student must share the same tokenizer vocabulary.')
    teacher_size = teacher_config.get('hidden_size', 0) * teacher_config.get('num_hidden_layers', 0)
    student_size = student_config.get('hidden_size', 0) * student_config.get('num_hidden_layers', 0)
    if teacher_size <= student_size:
        raise ValueError('The teacher must be bigger than the model being trained.')


def _log_softmax(row, temperature):
    scaled = [x / temperature for x in row]
    top = max(scaled)
    total = math.log(sum(math.exp(x - top) for x in scaled)) + top
    return [x - total for x in scaled]


def kd_loss_reference(student_logits, teacher_logits, labels, *, temperature=2.0, alpha=0.5):
    """Pure-Python reference. Logits are [position][vocab]; labels are token ids (-100 = ignored).

    Position t predicts labels[t + 1], matching Hugging Face's shifted causal loss.
    Returns a dict with ``loss``, ``kd`` and ``ce`` averaged over trained tokens.
    """
    kd = ce = 0.0
    count = 0
    for position in range(len(labels) - 1):
        target = labels[position + 1]
        if target == -100:
            continue
        count += 1
        student_t = _log_softmax(student_logits[position], temperature)
        teacher_t = _log_softmax(teacher_logits[position], temperature)
        kd += sum(math.exp(t) * (t - s) for t, s in zip(teacher_t, student_t))
        ce -= _log_softmax(student_logits[position], 1.0)[target]
    if not count:
        raise ValueError('The sample has no trained tokens to distill.')
    kd, ce = kd / count * temperature ** 2, ce / count
    return {'loss': alpha * kd + (1 - alpha) * ce, 'kd': kd, 'ce': ce, 'tokens': count}


def kd_loss(student_logits, teacher_logits, labels, *, temperature=2.0, alpha=0.5):
    """Torch version of ``kd_loss_reference`` for batched [batch, seq, vocab] logits."""
    import torch
    import torch.nn.functional as F
    student = student_logits[:, :-1, :].float()
    teacher = teacher_logits[:, :-1, :].float()
    targets = labels[:, 1:]
    mask = targets != -100
    count = mask.sum()
    if count.item() == 0:
        raise ValueError('The sample has no trained tokens to distill.')
    student_t = F.log_softmax(student / temperature, dim=-1)
    teacher_t = F.log_softmax(teacher / temperature, dim=-1)
    per_token = (teacher_t.exp() * (teacher_t - student_t)).sum(-1)
    kd = (per_token * mask).sum() / count * temperature ** 2
    ce = F.cross_entropy(student.reshape(-1, student.size(-1)), targets.reshape(-1), ignore_index=-100)
    return {'loss': alpha * kd + (1 - alpha) * ce, 'kd': kd, 'ce': ce, 'tokens': count}


def load_teacher(directory, device):
    """Load teacher weights frozen, in half precision on accelerators."""
    import torch
    from transformers import LlamaForCausalLM
    dtype = torch.float32 if device.type == 'cpu' else torch.float16
    model, info = LlamaForCausalLM.from_pretrained(str(directory), local_files_only=True, use_safetensors=True,
        dtype=dtype, attn_implementation='eager', output_loading_info=True)
    if info['missing_keys'] or info['unexpected_keys'] or info['mismatched_keys'] or info['error_msgs']:
        raise ValueError('Teacher weights do not completely match the pinned transformer.')
    model.eval()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(device)


def distillation_role(version):
    """'teacher', 'student' or None for a model version, from its pinned source only (no file reads)."""
    from modelanvil.runners.training.hf_runtime import GUIDED_SOURCE, LARGE_GUIDED_SOURCE, RUNTIME_ID, SOURCE
    if not enabled():
        return None
    if getattr(version, 'architecture_ref', None) != RUNTIME_ID or getattr(version, 'state', None) in ('archived', 'rejected'):
        return None
    source = (version.metadata or {}).get('source', SOURCE)
    if (version.metadata or {}).get('source_run_id'):
        return None  # Trained outputs are not pinned snapshots; only an imported base can teach or be distilled.
    if source == LARGE_GUIDED_SOURCE:
        return 'teacher'
    if source in (SOURCE, GUIDED_SOURCE):
        return 'student'
    return None
