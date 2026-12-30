"""Make a model live: the one way in for the web API, builds, the choice of a next version and canaries.

``go_live`` checks the role, access, that the model can answer, and that an agent does not choose for a person. It moves
the name and writes the audit event in one step, so a model never goes live without a record of who did it and why.
"""
from __future__ import annotations

from django.db import transaction

from modelanvil.core.models import record_audit, record_system_audit
from modelanvil.core.tenancy import get_active_tenant
from modelanvil.identity.callers import Caller
from modelanvil.identity.models import Role, check_resource_access, get_accessible_queryset
from modelanvil.runners import deployments


class NotLive(ValueError):
    """A model that can't go live. ``field`` names the choice to change."""

    def __init__(self, field, message):
        super().__init__(message)
        self.field = field


def check_can_answer(version, system_prompt=''):
    """Refuse a model that can't answer chat requests, or not with this system prompt."""
    from modelanvil.runners.capabilities import model_capabilities
    chat = model_capabilities(version)['chat']
    if not chat['eligible']:
        raise NotLive('model_version', f'This model cannot answer chat requests yet: {chat["reason"]}')
    if isinstance(system_prompt, str) and system_prompt.strip() and chat.get('format') == 'cpu-reference':
        raise NotLive('system_prompt', 'This model answers one plain prompt; leave the system prompt empty.')


def go_live(caller: Caller, *, project, name, version, build=None, record=None, **settings):
    """Serve ``version`` under ``name``. Returns (deployment, created). Raises ``ValueError`` with the reason when it can't.

    ``build`` is the build that made the model, looked up when left out. ``record`` adds facts to the audit event.
    """
    from modelanvil.builds import history, homes, verdicts
    caller.require(Role.ENGINEER)
    if not check_resource_access(version):
        raise NotLive('model_version', 'Choose a model in this project.')
    check_can_answer(version, settings.get('system_prompt', ''))
    if caller.agent and homes.is_next_version(version):
        raise NotLive('model_version', 'This is a next version of a model, and a person chooses when it goes live. '
                                       'Show them the comparison and ask them to open the model in ModelAnvil.')
    build = build or verdicts.maker(version)
    unproven = verdicts.unproven_outcome(build)
    with transaction.atomic():
        item, created = deployments.deploy(tenant=get_active_tenant(), project=project, name=name, version=version,
                                           actor=caller.user_id, unproven=unproven, **settings)
        record_audit('deployment.deploy', 'model_deployment', item.deployment_id, actor_id=caller.id, actor_kind=caller.kind, input_snapshot={
            'model_version': str(version.model_version_id), 'created': created, 'unproven': unproven or None,
            **(history.facts(build) if build else {}), **(record or {})})
    return item, created


def go_back(caller: Caller, deployment):
    """Serve the version that was live before this one."""
    from modelanvil.runners.models import ModelVersion
    caller.require(Role.ENGINEER)

    def accessible(identifier):
        return get_accessible_queryset(ModelVersion).filter(model_version_id=identifier).first()

    with transaction.atomic():
        deployments.rollback(deployment, actor=caller.user_id, resolve_version=accessible)
        record_audit('deployment.rollback', 'model_deployment', deployment.deployment_id, actor_id=caller.id, actor_kind=caller.kind,
                     input_snapshot={'model_version': str(deployment.model_version.model_version_id)})
    return deployment


def promote(canary, deployment, *, actor, reason, by_itself):
    """Serve a canary's new version with the settings the name already has.

    When the canary decided ``by_itself`` nobody asked at that moment, so ModelAnvil is the one on record, with the reason.
    A promotion by hand is on record as the person's decision about the canary.
    """
    version = canary.candidate_version
    with transaction.atomic():
        deployments.deploy(tenant=deployment.tenant_id, project=deployment.project, name=deployment.name, version=version,
                           actor=actor, system_prompt=deployment.system_prompt, temperature=deployment.temperature,
                           max_tokens=deployment.max_tokens, action='canary', from_canary=True)
        if by_itself:
            record_system_audit('deployment.canary_promote', 'model_deployment', deployment.deployment_id, reason=reason,
                                tenant_id=deployment.tenant_id, project_id=deployment.project_id,
                                input_snapshot={'canary_id': str(canary.canary_id), 'status': 'promoted',
                                                'model_version': str(version.model_version_id)})
