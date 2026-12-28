"""Who is behind an audit event: a person, a key, an agent, a worker or ModelAnvil itself.

Signing in puts the caller on the request context (``tenancy.set_active_actor``). The names are copied
into the event when it is written, so the history still answers "who did this" after a key is renamed or
removed. Email addresses are never copied: the history page looks them up for the people who may see them.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

PERSON, KEY, AGENT, WORKER, SYSTEM = 'person', 'key', 'agent', 'worker', 'system'
#: Kinds that call sites and the request use for a key, a worker and a person.
KEY_KINDS = ('api_key', 'principal')
WORKER_KINDS = ('worker', 'worker_credential')


class ActorMissing(ValueError):
    """An audit event that would not say who acted. Pass the actor, or call ``record_system_audit`` with a reason."""


@dataclass(frozen=True)
class Actor:
    kind: str  # the column's value: user, api_key, worker or system
    id: uuid.UUID | None
    type: str
    name: str = ''
    person_id: uuid.UUID | None = None
    person_name: str = ''
    reference: str = ''  # for a worker, whose id is a number: 'worker:12'


def person_fields(user) -> dict:
    if user is None:
        return {}
    name = (user.name or '').strip()
    return {'person_id': user.pk, 'person_name': '' if '@' in name else name[:200]}


def _of_person(user) -> Actor:
    return Actor('user', user.pk, PERSON, **person_fields(user))


def _of_key(key, *, signed_in: bool) -> Actor:
    grant = getattr(key, 'agent_grant', None)
    if grant is not None:
        return Actor('api_key', key.pk, AGENT, name=grant.client.name[:200], **person_fields(grant.user or key.created_by))
    if signed_in and key.created_by_id:
        return Actor('api_key', key.pk, PERSON, **person_fields(key.created_by))
    return Actor('api_key', key.pk, KEY, name=key.name, **person_fields(key.created_by))


def _find_key(actor_id):
    from modelanvil.identity.models import ApiKey
    return ApiKey.objects.select_related('created_by', 'agent_grant__client', 'agent_grant__user').filter(pk=actor_id).first()


def _find_worker(actor_id):
    from modelanvil.jobs.models import WorkerCredential
    return WorkerCredential.all_objects.select_related('worker').filter(pk=actor_id).first() if str(actor_id).isdigit() else None


def _as_uuid(value):
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


def resolve(actor_id=None, actor_kind=None) -> Actor:
    """The actor a call names, or else the one signed in to the active request. Raises ``ActorMissing`` without either."""
    from modelanvil.core.tenancy import get_active_actor, get_active_request
    active = get_active_actor()
    if actor_id in (None, ''):
        if active is None:
            user = getattr(get_active_request(), 'user', None)
            if user is None or not getattr(user, 'is_authenticated', False) or not hasattr(user, 'email'):
                raise ActorMissing('This audit event names nobody. Pass actor_id and actor_kind, or use record_system_audit with a reason.')
            return _of_person(user)
        actor_id, actor_kind = active.id, active.kind
    if actor_kind in WORKER_KINDS:
        credential = _find_worker(actor_id)
        if credential is None:
            raise ActorMissing('This worker credential is not known.')
        return Actor('worker', None, WORKER, name=credential.worker.name[:200], reference=f'worker:{credential.worker_id}')
    found = _as_uuid(actor_id)
    if found is None:
        raise ActorMissing(f'"{actor_kind}" is not identified by a UUID. Pass the id of the person or key.')
    signed_in = bool(active and active.signed_in and active.id == found)
    # Several services call every caller a "user" while the id is the key's: the key decides.
    key = _find_key(found)
    if key is not None:
        return _of_key(key, signed_in=signed_in)
    from modelanvil.identity.models import User
    user = User.objects.filter(pk=found).first()
    if user is not None:
        return _of_person(user)
    return Actor('api_key', found, KEY) if actor_kind in KEY_KINDS else Actor('user', found, PERSON)
