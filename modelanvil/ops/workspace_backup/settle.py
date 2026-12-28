"""Clean a restored workspace of what belonged to the computer it came from.

A job that was running when the backup was made is not running here, and must
not start by itself on this computer. Pairings, device claims and worker
sign-ins point at hardware that may not be the same.
"""
from __future__ import annotations

import logging
from importlib import import_module

from django.db import transaction
from django.utils import timezone

STOPPED = 'Stopped: this workspace was restored from a backup that was made while this was unfinished.'
# What settles each kind of job's own record, the same functions its worker and the lease check use.
FINALIZERS = {
    'qualified_training': 'modelanvil.runners.training.registry:finalize_job',
    'qualified_evaluation': 'modelanvil.runners.eval_worker:finalize_evaluation',
    'model_import': 'modelanvil.runners.model_catalog:finalize_import',
    'specialist_inference': 'modelanvil.runners.specialist_jobs:finalize_job',
    'recipe_execution': 'modelanvil.data.recipe_jobs:finalize_job',
    'embedding_build': 'modelanvil.rag.embedding_jobs:finalize_job',
    'qualified_tool_chat': 'modelanvil.runners.tool_jobs:finalize_job',
    'qualified_audio_generation': 'modelanvil.runners.audio_generation:finalize_job',
    'qualified_dpo': 'modelanvil.runners.alignment.execution:finalize_worker_job',
    'qualified_rlhf': 'modelanvil.runners.alignment.execution:finalize_worker_job',
}
log = logging.getLogger(__name__)


def _finalize(job) -> None:
    from modelanvil.budgets.models import BudgetReservation
    kind = job.payload.get('type') if isinstance(job.payload, dict) else None
    target = FINALIZERS.get(kind)
    if target:
        module, name = target.split(':')
        try:
            with transaction.atomic():
                getattr(import_module(module), name)(job, 'failed')
        except Exception:  # noqa: BLE001 - one odd record must not block the whole restore; the sweep below still marks it
            log.exception('could not settle the record of job %s', job.job_id)
    BudgetReservation.all_objects.filter(tenant_id=job.tenant_id, job_id=job.job_id, state=BudgetReservation.State.RESERVED).update(
        state=BudgetReservation.State.RELEASED, settled_at=timezone.now())


def stop_jobs() -> list[str]:
    from django.db.models import F

    from modelanvil.jobs.models import Job, JobAttempt, Worker
    now, names = timezone.now(), []
    for attempt in JobAttempt.all_objects.filter(status=JobAttempt.Status.RUNNING):
        JobAttempt.all_objects.filter(pk=attempt.pk).update(status=JobAttempt.Status.EXPIRED, completed_at=now, error=STOPPED, updated_at=now)
        if attempt.worker_id:
            Worker.all_objects.filter(pk=attempt.worker_id).update(slots=F('slots') + attempt.slots_reserved)
    for job in Job.all_objects.filter(status__in=(Job.Status.QUEUED, Job.Status.RUNNING)).order_by('pk'):
        Job.all_objects.filter(pk=job.pk).update(status=Job.Status.FAILED, claimed_by=None, lease_expires_at=None, fencing_token='', updated_at=now)
        job.refresh_from_db()
        _finalize(job)
        # A finalizer may have saved the job object it was given.
        Job.all_objects.filter(pk=job.pk).update(status=Job.Status.FAILED)
        names.append(job.name)
    return names


def stop_runs() -> None:
    """Runs that worked inside the app, or whose job left them behind."""
    from modelanvil.runners.models import AlignmentRun, EvaluationRun, ModelImport, TrainingRun
    for model in (TrainingRun, EvaluationRun, AlignmentRun):
        model.all_objects.filter(status__in=('pending', 'running')).update(status='failed', updated_at=timezone.now())
    ModelImport.all_objects.filter(status__in=('queued', 'running')).update(status='failed', updated_at=timezone.now())


def stop_builds() -> list[str]:
    """Builds stop at the step they were on. "Carry on from here" continues them with everything they already made."""
    from modelanvil.builds import pipeline
    from modelanvil.builds.models import ModelBuild
    names = []
    for build in ModelBuild.all_objects.filter(status__in=('queued', 'running')).order_by('pk'):
        pipeline._mark(build, build.step, 'failed', STOPPED)
        pipeline._finish(build, 'failed', STOPPED)
        build.save()
        names.append(build.name)
    # A build that waits for a person keeps waiting; only the old computer's hold on it goes.
    ModelBuild.all_objects.filter(status='waiting').update(claimed_until=None)
    return names


def forget_hardware() -> dict:
    from modelanvil.artifacts.models import TransferSession, WorkerArtifactGrant
    from modelanvil.compute.models import ComputeAllocation, HomeComputer, PhoneHelper, PhonePairing
    from modelanvil.jobs.models import DeviceClaim, Worker, WorkerCredential
    from modelanvil.live.models import LiveChange
    from modelanvil.runners.models import LocalTrainingHost
    now = timezone.now()
    found = {'home_computers': list(HomeComputer.all_objects.values_list('name', flat=True)),
             'phones': list(PhoneHelper.all_objects.values_list('name', flat=True)),
             # Still rented and still costing money, but controlled from the other computer.
             'rented_computers': list(ComputeAllocation.all_objects.exclude(state__in=('released', 'failed')).values_list('worker__name', flat=True))}
    for rows in (HomeComputer.all_objects, PhoneHelper.all_objects, PhonePairing.all_objects, DeviceClaim.objects, LocalTrainingHost.objects, LiveChange.objects):
        rows.all().delete()
    Worker.all_objects.update(status=Worker.Status.OFFLINE, last_heartbeat_at=None)
    WorkerCredential.all_objects.filter(revoked_at=None).update(revoked_at=now)
    WorkerArtifactGrant.all_objects.filter(revoked_at=None).update(revoked_at=now)
    TransferSession.all_objects.filter(state='open').update(state='aborted')
    return found


def adopt_for_desktop() -> None:
    """A workspace from a local checkout has its own people. The desktop app's one person becomes an owner of it."""
    from django.db.models import Count

    from modelanvil.desktop import DESKTOP_USER
    from modelanvil.identity.models import Membership, Project, Role, Tenant, User
    if Membership.objects.filter(user__email=DESKTOP_USER, role=Role.OWNER).exists():
        return
    sizes = dict(Project.all_objects.values_list('tenant_id').annotate(Count('pk')))
    tenant = max(Tenant.objects.all(), key=lambda row: sizes.get(row.pk, 0), default=None)
    if tenant is None:
        return
    user = User.objects.filter(email=DESKTOP_USER).first()
    if user is None:
        user = User(email=DESKTOP_USER, name='You')
        user.set_unusable_password()
        user.save()
    Membership.objects.update_or_create(tenant=tenant, user=user, defaults={'role': Role.OWNER})


def settle(*, desktop: bool = False) -> dict:
    with transaction.atomic():
        builds = stop_builds()
        jobs = stop_jobs()
        stop_runs()
        found = forget_hardware()
        if desktop:
            adopt_for_desktop()
    return {'stopped': {'jobs': jobs, 'builds': builds}, **found}
