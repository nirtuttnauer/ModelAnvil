"""Experimental: deployments that retrain themselves on their own failure-inbox fixes.

Off unless ``MODELANVIL_EXPERIMENTAL_SELF_TRAINING=1``. An engineer turns it on per deployment. Then, on its
schedule (or when someone presses Run now), a cycle runs when enough new fixes have piled up:

1. **Prepare**: every saved chat example in the project (the new fixes included) becomes a training dataset.
   When the deployed model came from a ModelAnvil run, its original training data is mixed back in so the new
   version does not forget old skills.
2. **Train**: the deployed model's own recipe runs again (same base model, tokenizer, method and settings) on that
   data, through the normal preflight, budget and worker checks.
3. **Gate**: the candidate is scored on the protected test suite and read with the same rule as ``anvil gate``:
   only a decisive win with no regressed slice passes.
4. **Promote or hold**: a pass points the deployment at the candidate (rollback stays one click away). With canary
   rollouts on (``MODELANVIL_EXPERIMENTAL_CANARY=1``) the candidate first serves a share of live traffic and is
   promoted only if it answers as well as the live version there (``modelanvil.runners.canary``). Anything
   else keeps the current model and says why. When no automatic test can judge the model, the cycle is held with
   the candidate ready for a person to try and promote.

Each step goes through the public API in-process (``agent_access.Dispatcher``), authenticated with an engineer key
made for the policy, so roles, budgets, audit and validation apply exactly as for a person.
``manage.py improve_deployments`` advances every cycle; run it every few minutes (cron or the worker host).
"""
from __future__ import annotations

import json
import logging
from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from modelanvil import experiments

logger = logging.getLogger(__name__)

FLAG = experiments.variable('SELF_TRAINING')
CADENCES = {'nightly': timedelta(days=1), 'weekly': timedelta(days=7)}
ACTIVE = ('preparing', 'training', 'evaluating', 'canary')
FINISHED = ('promoted', 'held', 'failed')
MAX_STEPS = 3000
EPOCHS = 3
MAX_CYCLES_KEPT = 50


class SelfImprovementError(ValueError):
    """A cycle that cannot start or continue, with a reason the person can act on."""


class NoGate(SelfImprovementError):
    """No automatic test can judge this model, so nothing is promoted on its own."""


def feature_enabled() -> bool:
    return experiments.enabled('SELF_TRAINING')


def require_feature():
    if not feature_enabled():
        raise SelfImprovementError(f'Self-improving deployments are experimental. Set {FLAG}=1 on the server to use them.')


# --- policy -----------------------------------------------------------------------------------

def validate_settings(*, cadence='nightly', hour_utc=2, min_fixes=5):
    if cadence not in CADENCES:
        raise SelfImprovementError('Cadence is nightly or weekly.')
    if type(hour_utc) is not int or not 0 <= hour_utc <= 23:
        raise SelfImprovementError('Hour is 0 to 23 (UTC).')
    if type(min_fixes) is not int or not 1 <= min_fixes <= 1000:
        raise SelfImprovementError('Wait for 1 to 1,000 new fixes before retraining.')
    return {'cadence': cadence, 'hour_utc': hour_utc, 'min_fixes': min_fixes}


def retire_policy_key(sender, instance, **kwargs):
    """A policy going away (its deployment was deleted) switches off the key it acted with."""
    from modelanvil.identity.models import ApiKey
    if instance.api_key_id:
        ApiKey.objects.filter(pk=instance.api_key_id).update(is_active=False)


def configure(deployment, *, actor, enabled, owner=None, **values):
    """Turn the policy on or off and save its schedule. Turning it on makes the engineer key it acts with.

    ``owner`` is the person who turned it on: the key is theirs, so it stops working if they leave the workspace.
    """
    from modelanvil.agent_access.secret_box import seal
    from modelanvil.identity.models import ApiKey, Role, generate_api_key
    from modelanvil.runners.models import SelfImprovementPolicy
    require_feature()
    values = validate_settings(**values)
    with transaction.atomic():
        policy, _ = SelfImprovementPolicy.all_objects.select_for_update().get_or_create(
            tenant_id=deployment.tenant_id, deployment=deployment, defaults={'project': deployment.project})
        for key, value in values.items():
            setattr(policy, key, value)
        policy.enabled, policy.updated_by = bool(enabled), str(actor or '')
        if policy.enabled and (policy.api_key is None or not policy.api_key.is_active):
            secret, hashed = generate_api_key()
            policy.api_key = ApiKey.objects.create(tenant_id=deployment.tenant_id, project=deployment.project, role=Role.ENGINEER,
                name=f'Self-improvement · {deployment.name}'[:200], secret_hash=hashed, created_by=owner)
            policy.sealed_key = seal({'secret': secret})
        if not policy.enabled and policy.api_key is not None:
            ApiKey.objects.filter(pk=policy.api_key_id).update(is_active=False)
            policy.api_key, policy.sealed_key = None, ''
        policy.save()
    return policy


def last_cycle(deployment):
    from modelanvil.runners.models import ImprovementCycle
    return ImprovementCycle.all_objects.filter(deployment=deployment).order_by('-created_at', '-pk').first()


def next_run(policy, now=None):
    """The next scheduled time (UTC): the policy hour, at least one cadence after the last cycle started.

    Today's slot still counts for an hour after it passes, so a scheduler that runs every few minutes never misses it.
    """
    now = now or timezone.now()
    previous = last_cycle(policy.deployment)
    earliest = previous.created_at + CADENCES[policy.cadence] - timedelta(minutes=30) if previous else None
    slot = now.replace(hour=policy.hour_utc, minute=0, second=0, microsecond=0)
    if slot <= now - timedelta(hours=1):
        slot += timedelta(days=1)
    while earliest is not None and slot < earliest:
        slot += timedelta(days=1)
    return slot


def is_due(policy, now=None) -> bool:
    now = now or timezone.now()
    if not policy.enabled:
        return False
    previous = last_cycle(policy.deployment)
    if previous is not None and previous.status in ACTIVE:
        return False
    return next_run(policy, now) <= now


def pending_fixes(deployment):
    """Fixes saved from this deployment's failures since its last cycle started."""
    from modelanvil.runners.failure_inbox import current
    from modelanvil.runners.models import FailureReport
    rows = current(FailureReport.all_objects.filter(deployment=deployment, status='trained'))
    previous = last_cycle(deployment)
    if previous is not None:
        rows = rows.filter(updated_at__gt=previous.created_at).exclude(failure_id__in=_uuids(previous.failure_ids))
    return list(rows.order_by('updated_at'))


def _uuids(values):
    import uuid
    out = []
    for value in values or []:
        try:
            out.append(uuid.UUID(str(value)))
        except ValueError:
            continue
    return out


def lineage_run(version):
    """The finished ModelAnvil run that produced this model version, or None."""
    from modelanvil.runners.models import TrainingRun
    return (TrainingRun.all_objects.filter(output_model_version=version, status='completed')
            .select_related('dataset_revision').order_by('-created_at').first())


# --- cycles -----------------------------------------------------------------------------------

def start(policy, *, trigger='schedule', force=False):
    """Open a cycle when enough fixes are waiting. Returns the cycle, or raises with why not."""
    from modelanvil.runners.models import ChatExample, ImprovementCycle
    require_feature()
    deployment = policy.deployment
    previous = last_cycle(deployment)
    if previous is not None and previous.status in ACTIVE:
        raise SelfImprovementError('A cycle is already running for this deployment.')
    fixes = pending_fixes(deployment)
    if len(fixes) < (1 if force else policy.min_fixes):
        raise SelfImprovementError(f'{len(fixes)} new {"fix is" if len(fixes) == 1 else "fixes are"} waiting; '
                                   f'retraining starts at {1 if force else policy.min_fixes}.')
    if lineage_run(deployment.model_version) is None:
        raise SelfImprovementError(f'{deployment.model_version.model.name} was not trained in ModelAnvil, so there is no recipe '
                                   'to repeat. Fine-tune it once from Fine-tune, deploy that, and it can improve itself from then on.')
    cycle = ImprovementCycle.all_objects.create(
        tenant_id=deployment.tenant_id, project=deployment.project, deployment=deployment, deployment_name=deployment.name,
        trigger=trigger, failure_ids=[str(f.failure_id) for f in fixes],
        example_count=ChatExample.all_objects.filter(project=deployment.project).count(),
        previous_version_id=deployment.model_version.model_version_id)
    stale = list(ImprovementCycle.all_objects.filter(deployment=deployment).order_by('-created_at', '-pk')
                 .values_list('pk', flat=True)[MAX_CYCLES_KEPT:])
    if stale:
        ImprovementCycle.all_objects.filter(pk__in=stale).delete()
    return cycle


def _finish(cycle, status, reason, **fields):
    cycle.status, cycle.reason, cycle.finished_at = status, reason, timezone.now()
    for key, value in fields.items():
        setattr(cycle, key, value)
    cycle.save()
    return cycle


def training_rows(project) -> list[dict]:
    """Every saved chat example in the project, as role-preserving training records."""
    from modelanvil.runners.models import ChatExample
    return [{'messages': row.messages} for row in ChatExample.all_objects.filter(project=project).order_by('created_at', 'pk')]


def advance(cycle, driver):
    """Move a cycle one step forward. Safe to call repeatedly; a finished cycle is returned unchanged."""
    if cycle.status in FINISHED:
        return cycle
    deployment = cycle.deployment
    if deployment is None:
        return _finish(cycle, 'failed', 'The deployment was removed.')
    try:
        if cycle.status == 'preparing':
            lineage = lineage_run(deployment.model_version)
            if lineage is None:
                return _finish(cycle, 'failed', 'The deployed model no longer has a ModelAnvil training run to repeat.')
            rows = training_rows(deployment.project)
            revision, train_rows, note = driver.build_dataset(cycle, rows, lineage)
            steps = max(1, min(MAX_STEPS, int(train_rows or len(rows)) * EPOCHS))
            run_id = driver.retrain(cycle, lineage, revision, steps)
            cycle.status, cycle.dataset_revision, cycle.training_run_id, cycle.reason = 'training', revision, run_id, note
            cycle.save()
            return cycle
        if cycle.status == 'training':
            status, candidate, message = driver.training(cycle.training_run_id)
            if status in ('failed', 'cancelled'):
                return _finish(cycle, 'failed', message or f'Training {status}.')
            if status != 'completed':
                return cycle
            if not candidate:
                return _finish(cycle, 'failed', 'Training finished without a model to try.')
            cycle.candidate_version_id = candidate
            try:
                cycle.evaluation_run_id = driver.evaluate(cycle.training_run_id)
            except NoGate as exc:
                return _finish(cycle, 'held', f'{exc} The new version is ready: try it in the Playground and deploy it if you prefer its answers.')
            cycle.status = 'evaluating'
            cycle.save()
            return cycle
        if cycle.status == 'evaluating':
            gate = driver.gate(cycle.evaluation_run_id)
            if gate.get('outcome') == 'incomplete' and gate.get('status') in ('pending', 'running', 'queued', None):
                return cycle
            if gate.get('outcome') != 'pass':
                return _finish(cycle, 'held', f'Kept the current model. {gate.get("reason") or "The new version did not clearly win."}', gate=gate)
            passed = gate.get('reason') or 'The new version clearly beat the old one on the protected test suite.'
            from modelanvil.runners import canary
            if canary.feature_enabled():
                cycle.canary_id = driver.canary(deployment, cycle.candidate_version_id)
                cycle.status, cycle.gate, cycle.reason = 'canary', gate, f'{passed} Now trying it on live traffic.'
                cycle.save()
                return cycle
            driver.promote(deployment, cycle.candidate_version_id)
            return _finish(cycle, 'promoted', passed, gate=gate)
        if cycle.status == 'canary':
            from modelanvil.runners.models import DeploymentCanary
            row = DeploymentCanary.all_objects.filter(canary_id=cycle.canary_id).first()
            if row is None:
                return _finish(cycle, 'failed', 'The canary for the new version was removed.')
            if row.status == 'running':
                return cycle
            if row.status == 'promoted':
                return _finish(cycle, 'promoted', row.reason)
            return _finish(cycle, 'held', f'Kept the current model. {row.reason}')
    except SelfImprovementError as exc:
        return _finish(cycle, 'failed', str(exc))
    return cycle


def tick(now=None, driver_for=None):
    """Advance active cycles and open due ones. Returns (deployment name, status, reason) for each touched cycle."""
    from modelanvil.runners.models import ImprovementCycle, SelfImprovementPolicy
    if not feature_enabled():
        return []
    now = now or timezone.now()
    driver_for = driver_for or api_driver
    report = []
    for cycle in ImprovementCycle.all_objects.filter(status__in=ACTIVE).select_related('deployment__model_version__model'):
        policy = SelfImprovementPolicy.all_objects.filter(deployment=cycle.deployment).first()
        try:
            # A cycle waiting on its canary only reads the canary, so it needs no driver (and its policy may be off by now).
            cycle = advance(cycle, None if cycle.status == 'canary' else driver_for(policy))
        except SelfImprovementError as exc:
            cycle = _finish(cycle, 'failed', str(exc))
        except Exception as exc:  # one broken cycle must not stop the others
            logger.exception('Self-improvement cycle failed')
            cycle = _finish(cycle, 'failed', f'Unexpected error: {exc.__class__.__name__}.')
        report.append((cycle.deployment_name, cycle.status, cycle.reason))
    for policy in SelfImprovementPolicy.all_objects.filter(enabled=True).select_related('deployment__model_version__model'):
        if not is_due(policy, now):
            continue
        try:
            cycle = start(policy)
        except SelfImprovementError as exc:
            report.append((policy.deployment.name, 'skipped', str(exc)))
            continue
        except Exception as exc:  # one broken policy must not stop the others
            logger.exception('Self-improvement cycle could not start')
            report.append((policy.deployment.name, 'skipped', f'Unexpected error: {exc.__class__.__name__}.'))
            continue
        try:
            cycle = advance(cycle, driver_for(policy))
        except SelfImprovementError as exc:
            cycle = _finish(cycle, 'failed', str(exc))
        except Exception as exc:  # noqa: BLE001 - finish it as failed rather than leave it half-started
            logger.exception('Self-improvement cycle failed')
            cycle = _finish(cycle, 'failed', f'Unexpected error: {exc.__class__.__name__}.')
        report.append((cycle.deployment_name, cycle.status, cycle.reason))
    return report


# --- the real driver: the public API, in-process ------------------------------------------------

def _compute_of(lineage) -> dict:
    """The pool, runner and budget the original run used, so the retrain passes the same preflight."""
    from modelanvil.budgets.models import BudgetReservation
    from modelanvil.runners.models import RunnerManifest
    out = {}
    if lineage.pool_id:
        out['pool'] = lineage.pool_id
    contract = ((lineage.hardware_config or {}).get('pins') or {}).get('contract_digest')
    if contract:
        runner = RunnerManifest.all_objects.filter(tenant_id=lineage.tenant_id, compatibility__contract_digest=contract,
                                                   enabled=True).order_by('-pk').first()
        if runner is not None:
            out['runner_manifest'] = runner.pk
    if lineage.resource_reservation_id:
        reservation = BudgetReservation.all_objects.filter(reservation_id=lineage.resource_reservation_id).select_related('policy').first()
        if reservation is not None:
            out['budget_policy_id'] = str(reservation.policy.policy_id)
    return out


def _explain(exc) -> str:
    """The tool's message plus the blocking preflight checks, so a held cycle says what to fix."""
    details = getattr(exc, 'details', None)
    checks = details.get('checks') if isinstance(details, dict) else None
    if isinstance(checks, dict):  # long lists arrive shortened to their last items
        checks = checks.get('last')
    blocking = [f"{c.get('reason', '')} {c.get('corrective_action', '')}".strip() for c in checks or []
                if isinstance(c, dict) and c.get('blocking')]
    return ' '.join([str(exc), *blocking[:3]])[:1000]


class _Outer:
    """The minimum of an incoming request the dispatcher reads."""
    scheme = 'http'
    META = {'REMOTE_ADDR': '127.0.0.1'}

    def get_host(self):
        hosts = [h for h in getattr(settings, 'ALLOWED_HOSTS', []) if h and h != '*']
        return hosts[0].lstrip('.') if hosts else 'localhost'


class ApiDriver:
    def __init__(self, policy):
        from modelanvil.agent_access.dispatch import Dispatcher
        from modelanvil.agent_access.secret_box import SecretUnavailable, unseal
        from modelanvil.agent_access.tools import Context
        if policy is None or not policy.enabled or not policy.sealed_key:
            raise SelfImprovementError('Self-improvement was turned off for this deployment.')
        try:
            secret = unseal(policy.sealed_key)['secret']
        except (SecretUnavailable, KeyError) as exc:
            raise SelfImprovementError('The key this policy acts with cannot be read. Turn self-improvement off and on again.') from exc
        self.ctx = Context(Dispatcher(_Outer(), authorization=f'Bearer {secret}', project_id=policy.project_id),
                           project_id=str(policy.project_id))

    def _tool(self, handler, args):
        from modelanvil.agent_access.tools import ToolError
        try:
            return handler(self.ctx, args)
        except ToolError as exc:
            raise SelfImprovementError(_explain(exc)) from exc

    def _call(self, method, path, step, **kwargs):
        from modelanvil.agent_access.tools import ToolError
        try:
            return self.ctx.ok(method, path, step, **kwargs)
        except ToolError as exc:
            raise SelfImprovementError(str(exc)) from exc

    def build_dataset(self, cycle, rows, lineage):
        from modelanvil.agent_access import tools
        if not rows:
            raise SelfImprovementError('There are no saved examples to train on.')
        content = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
        uploaded = self._tool(tools.upload_dataset, {'name': f'{cycle.deployment_name} fixes · {timezone.now():%Y-%m-%d}',
                                                     'content': content, 'format': 'jsonl', 'purpose': 'training'})
        revision = uploaded['revision']
        train = (revision.get('split_counts') or {}).get('train') or revision.get('row_count')
        if lineage.dataset_revision_id:
            try:
                mixed = self._call('POST', '/dataset-revisions/mix/', 'Mixing in the original data', body={
                    'components': [{'dataset_revision': lineage.dataset_revision_id, 'weight': 1},
                                   {'dataset_revision': revision['id'], 'weight': 1}],
                    'name': f'{cycle.deployment_name} replay + fixes', 'confirm': True})
                mixed_revision = mixed.get('revision') or {}
                if mixed_revision.get('id'):
                    counts = (mixed_revision.get('metadata') or {}).get('split_counts') or {}
                    return mixed_revision['id'], counts.get('train') or mixed_revision.get('row_count') or train, \
                        'Trained on the fixes mixed with the original training data.'
            except SelfImprovementError as exc:
                return revision['id'], train, f'Trained on saved examples only; the original data could not be mixed in ({exc}).'
        return revision['id'], train, 'Trained on saved examples.'

    def retrain(self, cycle, lineage, revision, steps):
        from modelanvil.agent_access import tools
        hardware = lineage.hardware_config or {}
        configuration = {'recipe_type': lineage.recipe_type, 'base_model_version': lineage.base_model_version_id,
                         'tokenizer_version': lineage.tokenizer_version_id, 'dataset_revision': revision, 'total_steps': steps,
                         'initialization_seed': lineage.initialization_seed, 'hyperparameters': lineage.hyperparameters or {},
                         'execution_mode': hardware.get('execution_mode', 'worker')}
        configuration.update(_compute_of(lineage))
        run = self._tool(tools.start_training_run, {'configuration': configuration})
        return run.get('run_id')

    def training(self, run_id):
        from modelanvil.agent_access import tools
        detail = self._tool(tools.get_training_run, {'run_id': str(run_id)})
        return detail.get('status'), detail.get('output_model_version_uuid'), detail.get('error') or ''

    def evaluate(self, run_id):
        from modelanvil.agent_access import tools
        try:
            queued = self._tool(tools.evaluate_training_run, {'run_id': str(run_id)})
        except SelfImprovementError as exc:
            raise NoGate(f'No automatic test can judge this model yet ({exc})') from exc
        return queued['evaluation']['run_id']

    def gate(self, evaluation_run_id):
        from modelanvil.agent_access import tools
        return self._tool(tools.check_regression_gate, {'run_id': str(evaluation_run_id)})

    def promote(self, deployment, version_id):
        from modelanvil.agent_access import tools
        args = {'name': deployment.name, 'model_version': str(version_id)}
        if deployment.system_prompt:
            args['system_prompt'] = deployment.system_prompt
        if deployment.temperature is not None:
            args['temperature'] = deployment.temperature
        if deployment.max_tokens is not None:
            args['max_tokens'] = deployment.max_tokens
        self._tool(tools.deploy_model, args)

    def canary(self, deployment, version_id):
        started = self._call('POST', f'/deployments/{deployment.name}/canary/', 'Trying the new version on live traffic',
                             body={'model_version': str(version_id)})
        return (started.get('running') or {}).get('canary_id')


def api_driver(policy):
    return ApiDriver(policy)
