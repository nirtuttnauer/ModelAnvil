"""Named deployments: one stable model name for apps, swapped to a new version in one step.

Apps send ``"model": "<deployment name>"`` to the OpenAI-compatible
``/api/v1/inference/chat/completions`` route. The name resolves to the deployed
model version, and the deployment's system prompt and defaults fill in what the
request leaves out. Redeploying moves the name to a newer version; rollback moves
it back. Every change is kept in ``history``.
"""
from __future__ import annotations

import math
import re
from typing import Any

from django.db import transaction
from django.utils import timezone

from modelanvil.builds import homes
from modelanvil.runners import model_memory

NAME = re.compile(r'^[a-z0-9](?:[a-z0-9-]{0,46}[a-z0-9])?$')
UUID_LIKE = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.I)
HISTORY_LIMIT = 20
PROJECT_LIMIT = 50


def validate_name(name: Any) -> str:
    if not isinstance(name, str) or not NAME.match(name) or UUID_LIKE.match(name):
        raise ValueError('Use 1–48 lowercase letters, digits and dashes for the deployment name, starting and ending with a letter or digit.')
    return name


def suggested_name(text: str) -> str:
    """A valid name from a model or run label, such as 'Support bot v2' -> 'support-bot-v2'."""
    slug = re.sub(r'[^a-z0-9]+', '-', (text or '').lower()).strip('-')[:48].strip('-')
    return slug or 'my-model'


def validate_settings(*, system_prompt='', temperature=None, max_tokens=None):
    if not isinstance(system_prompt, str) or len(system_prompt) > 8000:
        raise ValueError('Keep the system prompt under 8,000 characters.')
    if temperature is not None and (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                                    or not math.isfinite(temperature) or not 0 <= temperature <= 2):
        raise ValueError('Temperature must be between 0 and 2.')
    if max_tokens is not None and (type(max_tokens) is not int or not 1 <= max_tokens <= 256):
        raise ValueError('Reply length must be 1–256 tokens.')
    return {'system_prompt': system_prompt.strip(), 'temperature': None if temperature is None else float(temperature), 'max_tokens': max_tokens}


def _entry(version, actor, action, unproven=''):
    """``unproven`` is the blind-test outcome of a model a person deployed although it was not shown to be better."""
    return {**({'chosen_by': 'person', 'unproven': unproven} if unproven else {}),
            'model_version_id': str(version.model_version_id), 'model_name': version.model.name,
            'revision_no': version.revision_no, 'action': action, 'actor': str(actor or ''), 'at': timezone.now().isoformat()}


def deploy(*, tenant, project, name, version, actor, system_prompt='', temperature=None, max_tokens=None, action='deploy',
           from_canary=False, unproven=''):
    """Create the deployment or point it at ``version``. Returns (deployment, created).

    Pointing it at another version by hand ends a running canary (its counts no longer compare what is live).
    """
    from modelanvil.runners.models import ModelDeployment
    name = validate_name(name)
    settings = validate_settings(system_prompt=system_prompt, temperature=temperature, max_tokens=max_tokens)
    with transaction.atomic():
        current = ModelDeployment.all_objects.select_for_update().filter(tenant_id=tenant, project=project, name=name).first()
        if current is None:
            if ModelDeployment.all_objects.filter(tenant_id=tenant, project=project).count() >= PROJECT_LIMIT:
                raise ValueError(f'A project can keep at most {PROJECT_LIMIT} deployments.')
            created = ModelDeployment.all_objects.create(tenant_id=tenant, project=project, name=name, model_version=version,
                created_by=str(actor or ''), history=[_entry(version, actor, 'deploy', unproven)], **settings)
            model_memory.remember(created, version=version, previous_uuid=None, how=action, actor=actor)
            homes.link_deployment(created)
            return created, True
        changed = current.model_version_id != version.pk
        action = action if changed else 'settings'
        if changed and not from_canary:
            from modelanvil.runners import canary
            canary.cancel_for(current, 'The deployment was pointed at another version by hand, so the canary ended.', actor)
        previous = current.model_version.model_version_id
        current.model_version = version
        for key, value in settings.items():
            setattr(current, key, value)
        current.history = [*current.history, _entry(version, actor, action, unproven)][-HISTORY_LIMIT:]
        current.save()
        if changed:
            model_memory.remember(current, version=version, previous_uuid=previous, how=action, actor=actor)
            homes.link_deployment(current)
        return current, False


def previous_version_id(deployment):
    """The version deployed before the current one, from history."""
    current = str(deployment.model_version.model_version_id)
    for entry in reversed(deployment.history):
        if entry.get('model_version_id') and entry['model_version_id'] != current:
            return entry['model_version_id']
    return None


def rollback(deployment, *, actor, resolve_version):
    previous = previous_version_id(deployment)
    if previous is None:
        raise ValueError('There is no earlier version to roll back to.')
    version = resolve_version(previous)
    if version is None:
        raise ValueError('The earlier version is no longer available in this project.')
    from modelanvil.runners import canary
    with transaction.atomic():
        canary.cancel_for(deployment, 'The deployment was rolled back, so the canary ended.', actor)
        current = deployment.model_version.model_version_id
        deployment.model_version = version
        deployment.history = [*deployment.history, _entry(version, actor, 'rollback')][-HISTORY_LIMIT:]
        deployment.save(update_fields=['model_version', 'history', 'updated_at'])
        model_memory.remember(deployment, version=version, previous_uuid=current, how='rollback', actor=actor)
    return deployment


def resolve(model: Any, *, tenant, project):
    """The deployment an OpenAI-style ``model`` value names, or None for model IDs and unknown names."""
    if not isinstance(model, str) or UUID_LIKE.match(model) or not NAME.match(model):
        return None
    from modelanvil.runners.models import ModelDeployment
    return ModelDeployment.all_objects.select_related('model_version').filter(tenant_id=tenant, project=project, name=model).first()


def apply(body: dict, deployment, version=None) -> dict:
    """Request body with the deployment's version (or ``version``, for a canary) and defaults; explicit request values win."""
    value = {**body, 'model': str((version or deployment.model_version).model_version_id)}
    messages = value.get('messages')
    if deployment.system_prompt and isinstance(messages, list) and not any(
            isinstance(m, dict) and m.get('role') in ('system', 'developer') for m in messages):
        value['messages'] = [{'role': 'system', 'content': deployment.system_prompt}, *messages]
    if deployment.temperature is not None and 'temperature' not in value:
        value['temperature'] = deployment.temperature
    if deployment.max_tokens is not None and 'max_tokens' not in value and 'max_completion_tokens' not in value:
        value['max_tokens'] = deployment.max_tokens
    return value
