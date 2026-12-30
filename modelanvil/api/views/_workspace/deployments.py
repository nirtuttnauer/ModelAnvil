"""Named model deployment, canary, and self-improvement endpoints."""
from django.core.exceptions import ValidationError as DjangoValidationError
from django.db import transaction
from rest_framework import serializers
from rest_framework.decorators import action
from rest_framework.response import Response

from modelanvil.api.views._workspace.common import selected_project
from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.builds import names
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_tenant
from modelanvil.identity.models import get_accessible_queryset
from modelanvil.runners.models import ModelDeployment, ModelVersion


def _made(items):
    """The names of every version these deployments serve or served, in one lookup."""
    return names.built_versions(one for item in items for one in
                                (item.model_version.model_version_id, *(entry.get('model_version_id') for entry in item.history)))


def _deployment_json(item, request=None, canaries=None, made=None):
    from modelanvil.runners.deployments import previous_version_id
    version = item.model_version
    if made is None:
        made = _made([item])
    here = made.get(str(version.model_version_id))
    return {
        'deployment_id': str(item.deployment_id), 'name': item.name, 'model': item.name,
        'model_version_id': str(version.model_version_id), 'model_version': version.pk, 'model_name': version.model.name,
        'display_name': names.text(here, version.model.name), 'built_version': here,
        'revision_no': version.revision_no, 'system_prompt': item.system_prompt, 'temperature': item.temperature,
        'max_tokens': item.max_tokens, 
        'history': [{**entry, 'built_version': made.get(str(entry.get('model_version_id')))} for entry in reversed(item.history)],
        'can_roll_back': previous_version_id(item) is not None,
        'catch_failures': item.catch_failures,
        **({'canary': canaries.get(item.pk)} if canaries is not None else {}),
        'created_at': item.created_at.isoformat(), 'updated_at': item.updated_at.isoformat(),
    }


def _running_canaries(items):
    """{deployment pk: running canary json} in one query, or None when canaries are off (the key is left out)."""
    from modelanvil.runners import canary
    from modelanvil.runners.models import DeploymentCanary
    if not canary.feature_enabled():
        return None
    rows = DeploymentCanary.all_objects.filter(deployment__in=[i.pk for i in items], status='running').select_related('candidate_version')
    return {row.deployment_id: canary.as_json(row) for row in rows}


def _cycle_json(cycle):
    return {
        'cycle_id': str(cycle.cycle_id), 'trigger': cycle.trigger, 'status': cycle.status, 'fixes': len(cycle.failure_ids),
        'example_count': cycle.example_count, 'reason': cycle.reason, 'gate': cycle.gate,
        'previous_version_id': str(cycle.previous_version_id) if cycle.previous_version_id else None,
        'candidate_version_id': str(cycle.candidate_version_id) if cycle.candidate_version_id else None,
        'training_run_id': str(cycle.training_run_id) if cycle.training_run_id else None,
        'evaluation_run_id': str(cycle.evaluation_run_id) if cycle.evaluation_run_id else None,
        'created_at': cycle.created_at.isoformat(), 'finished_at': cycle.finished_at.isoformat() if cycle.finished_at else None,
    }


def _self_improvement_json(item):
    from modelanvil.runners import self_improvement as si
    from modelanvil.runners.models import ImprovementCycle, SelfImprovementPolicy
    policy = SelfImprovementPolicy.all_objects.filter(deployment=item).first()
    cycles = ImprovementCycle.all_objects.filter(deployment=item).order_by('-created_at', '-pk')[:10]
    return {
        'available': si.feature_enabled(), 'flag': si.FLAG,
        'policy': {'enabled': policy.enabled, 'cadence': policy.cadence, 'hour_utc': policy.hour_utc, 'min_fixes': policy.min_fixes}
        if policy else None,
        'next_run': si.next_run(policy).isoformat() if policy and policy.enabled else None,
        'pending_fixes': len(si.pending_fixes(item)), 'has_recipe': si.lineage_run(item.model_version) is not None,
        'cycles': [_cycle_json(c) for c in cycles],
        'promoted': ImprovementCycle.all_objects.filter(deployment=item, status='promoted').count(),
    }


class DeploymentViewSet(TenantScopedViewSet):
    """Named deployments: apps call a stable name on the chat completions route; redeploy swaps the version."""
    queryset = ModelDeployment.objects.all()
    serializer_class = None
    pagination_class = None
    http_method_names = ['get', 'post', 'delete', 'head', 'options']
    lookup_field = 'name'
    lookup_value_regex = '[a-z0-9-]{1,48}'

    def _queryset(self):
        return ModelDeployment.all_objects.select_related('model_version__model').filter(
            tenant_id=get_active_tenant(), project=selected_project(),
        )

    def _require_engineer(self):
        from modelanvil.identity.models import Role, role_at_least
        if not role_at_least(getattr(self.request, 'modelanvil_role', None), Role.ENGINEER):
            from rest_framework.exceptions import PermissionDenied
            raise PermissionDenied('Engineer role is required to change deployments.')

    def _get(self, name):
        item = self._queryset().filter(name=name).first()
        if item is None:
            from rest_framework.exceptions import NotFound
            raise NotFound('No deployment with this name in the project.')
        return item

    def _chat_version(self, identifier):
        from modelanvil.runners.capabilities import model_capabilities
        try:
            version = get_accessible_queryset(ModelVersion).select_related('model').filter(model_version_id=identifier).first()
        except (ValueError, DjangoValidationError):
            version = None
        if version is None:
            raise serializers.ValidationError({'model_version': 'Choose a model in this project.'})
        chat = model_capabilities(version)['chat']
        if not chat['eligible']:
            raise serializers.ValidationError({'model_version': f'This model cannot answer chat requests yet: {chat["reason"]}'})
        return version

    def list(self, request):
        items = list(self._queryset())
        canaries, made = _running_canaries(items), _made(items)
        return Response({'results': [_deployment_json(item, canaries=canaries, made=made) for item in items]})

    def retrieve(self, request, name=None):
        item = self._get(name)
        return Response(_deployment_json(item, canaries=_running_canaries([item])))

    def create(self, request):
        """Deploy in one step: create the name, or point an existing name at this version."""
        from modelanvil.runners import deployments
        from modelanvil.runners.capabilities import model_capabilities
        from modelanvil.builds import history, homes
        from modelanvil.builds.verdicts import maker, unproven_outcome
        self._require_engineer()
        data = request.data if isinstance(request.data, dict) else {}
        unknown = set(data) - {'name', 'model_version', 'system_prompt', 'temperature', 'max_tokens'}
        if unknown:
            raise serializers.ValidationError('Unsupported deployment fields: ' + ', '.join(sorted(unknown)))
        version = self._chat_version(data.get('model_version'))
        if getattr(request.auth, 'agent_grant', None) and homes.is_next_version(version):
            raise serializers.ValidationError({'model_version': 'This is a next version of a model, and a person chooses when it goes live. '
                                                                'Show them the comparison and ask them to open the model in ModelAnvil.'})
        if (data.get('system_prompt') or '').strip() and model_capabilities(version)['chat'].get('format') == 'cpu-reference':
            raise serializers.ValidationError({'system_prompt': 'This model answers one plain prompt; leave the system prompt empty.'})
        build = maker(version)
        try:
            with transaction.atomic():
                item, created = deployments.deploy(
                    tenant=get_active_tenant(), project=selected_project(), name=data.get('name'),
                    version=version, actor=request.user.pk, system_prompt=data.get('system_prompt', ''),
                    temperature=data.get('temperature'), max_tokens=data.get('max_tokens'),
                    unproven=unproven_outcome(build),
                )
                record_audit(
                    'deployment.deploy', 'model_deployment', item.deployment_id,
                    input_snapshot={'model_version': str(version.model_version_id), 'created': created,
                                    'unproven': item.history[-1].get('unproven'), **(history.facts(build) if build else {})},
                )
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        return Response(_deployment_json(item), status=201 if created else 200)

    @action(detail=True, methods=['post'], url_path='rollback')
    def rollback(self, request, name=None):
        from modelanvil.runners import deployments
        self._require_engineer()
        item = self._get(name)

        def resolve_version(identifier):
            return get_accessible_queryset(ModelVersion).filter(model_version_id=identifier).first()

        try:
            deployments.rollback(item, actor=request.user.pk, resolve_version=resolve_version)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        record_audit(
            'deployment.rollback', 'model_deployment', item.deployment_id,
            input_snapshot={'model_version': str(item.model_version.model_version_id)},
        )
        return Response(_deployment_json(self._get(name)))

    @action(detail=True, methods=['post'], url_path='catch-failures')
    def catch_failures(self, request, name=None):
        """Turn automatic failure catching on or off: empty, cut-off and looping replies go to the failure inbox."""
        self._require_engineer()
        data = request.data if isinstance(request.data, dict) else {}
        if set(data) != {'enabled'} or type(data['enabled']) is not bool:
            raise serializers.ValidationError('Send {"enabled": true} or {"enabled": false}.')
        item = self._get(name)
        item.catch_failures = data['enabled']
        item.save(update_fields=['catch_failures', 'updated_at'])
        record_audit(
            'deployment.catch_failures', 'model_deployment', item.deployment_id,
            input_snapshot={'enabled': item.catch_failures},
        )
        return Response(_deployment_json(item))

    @action(detail=True, methods=['get', 'post'], url_path='self-improvement')
    def self_improvement(self, request, name=None):
        """Experimental: retrain this deployment on its inbox fixes on a schedule, promoting only on a passed gate."""
        from modelanvil.runners import self_improvement as si
        item = self._get(name)
        if request.method == 'POST':
            self._require_engineer()
            data = request.data if isinstance(request.data, dict) else {}
            if set(data) - {'enabled', 'cadence', 'hour_utc', 'min_fixes'} or type(data.get('enabled')) is not bool:
                raise serializers.ValidationError('Send enabled (true or false), and optionally cadence, hour_utc and min_fixes.')
            try:
                policy = si.configure(
                    item, actor=request.user.pk, owner=getattr(request.auth, 'created_by', None),
                    enabled=data['enabled'],
                    **{k: data[k] for k in ('cadence', 'hour_utc', 'min_fixes') if k in data},
                )
            except ValueError as exc:
                raise serializers.ValidationError(str(exc)) from None
            record_audit(
                'deployment.self_improvement', 'model_deployment', item.deployment_id,
                input_snapshot={
                    'enabled': policy.enabled, 'cadence': policy.cadence,
                    'hour_utc': policy.hour_utc, 'min_fixes': policy.min_fixes,
                },
            )
        return Response(_self_improvement_json(item))

    @action(detail=True, methods=['post'], url_path='self-improvement/run')
    def self_improvement_run(self, request, name=None):
        """Start a cycle now with whatever fixes are waiting, instead of waiting for the schedule."""
        from modelanvil.runners import self_improvement as si
        from modelanvil.runners.models import SelfImprovementPolicy
        self._require_engineer()
        item = self._get(name)
        policy = SelfImprovementPolicy.all_objects.filter(deployment=item, enabled=True).first()
        try:
            if policy is None:
                si.require_feature()
                raise si.SelfImprovementError('Turn on self-improvement for this deployment first.')
            cycle = si.start(policy, trigger='manual', force=True)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        try:
            si.advance(cycle, si.api_driver(policy))
        except ValueError as exc:
            si._finish(cycle, 'failed', str(exc))
        record_audit(
            'deployment.self_improvement_run', 'model_deployment', item.deployment_id,
            input_snapshot={'cycle_id': str(cycle.cycle_id)},
        )
        return Response(_self_improvement_json(item), status=201)

    @action(detail=True, methods=['get', 'post'], url_path='canary')
    def canary(self, request, name=None):
        """Experimental: send a share of traffic to a new version, then promote or roll back on what it served."""
        from modelanvil.runners import canary
        from modelanvil.runners.models import DeploymentCanary
        item = self._get(name)
        if request.method == 'POST':
            self._require_engineer()
            data = request.data if isinstance(request.data, dict) else {}
            unknown = set(data) - {'model_version', 'percent', 'min_requests', 'minutes'}
            if unknown:
                raise serializers.ValidationError('Unsupported canary fields: ' + ', '.join(sorted(unknown)))
            try:
                canary.require_feature()
                version = self._chat_version(data.get('model_version'))
                from modelanvil.runners.capabilities import model_capabilities
                if item.system_prompt and model_capabilities(version)['chat'].get('format') == 'cpu-reference':
                    raise canary.CanaryError('This model answers one plain prompt, but the deployment adds a system prompt.')
                row = canary.start(
                    item, version, actor=request.user.pk,
                    **{k: data.get(k) for k in ('percent', 'min_requests', 'minutes')},
                )
            except canary.CanaryError as exc:
                raise serializers.ValidationError(str(exc)) from None
            record_audit(
                'deployment.canary_start', 'model_deployment', item.deployment_id,
                input_snapshot={
                    'model_version': str(version.model_version_id),
                    'percent': row.percent, 'min_requests': row.min_requests, 'minutes': row.minutes,
                },
            )
        rows = DeploymentCanary.all_objects.filter(deployment=item).select_related('candidate_version')[:10]
        current = next((r for r in rows if r.status == 'running'), None)
        return Response(
            {
                'available': canary.feature_enabled(), 'flag': canary.FLAG,
                'running': canary.as_json(current) if current else None,
                'recent': [canary.as_json(r) for r in rows if r.status != 'running'],
            },
            status=201 if request.method == 'POST' else 200,
        )

    def _decide_canary(self, request, name, decide, event):
        from modelanvil.runners import canary
        self._require_engineer()
        item = self._get(name)
        current = canary.running(item)
        try:
            canary.require_feature()
            if current is None:
                raise canary.CanaryError('No canary is running on this deployment.')
            row = decide(current, actor=request.user.pk)
        except canary.CanaryError as exc:
            raise serializers.ValidationError(str(exc)) from None
        record_audit(
            event, 'model_deployment', item.deployment_id,
            input_snapshot={'canary_id': str(row.canary_id), 'status': row.status},
        )
        return Response({'canary': canary.as_json(row), 'deployment': _deployment_json(self._get(name))})

    @action(detail=True, methods=['post'], url_path='canary/promote')
    def canary_promote(self, request, name=None):
        from modelanvil.runners import canary
        return self._decide_canary(request, name, canary.promote_now, 'deployment.canary_promote')

    @action(detail=True, methods=['post'], url_path='canary/rollback')
    def canary_rollback(self, request, name=None):
        from modelanvil.runners import canary
        return self._decide_canary(request, name, canary.rollback_now, 'deployment.canary_rollback')

    @action(detail=True, methods=['get'], url_path='memory')
    def memory(self, request, name=None):
        """What each version on this deployment learned and why it went live, newest first."""
        from modelanvil.runners import model_memory
        return Response(model_memory.summary(self._get(name)))

    def destroy(self, request, name=None):
        self._require_engineer()
        item = self._get(name)
        record_audit('deployment.remove', 'model_deployment', item.deployment_id)
        item.delete()
        return Response(status=204)
