"""The one list of job kinds that own a record, and how each is settled.

A job's ``payload['type']`` names its kind. Most kinds keep a record of their
own beside the job (a training run, an evaluation, a model import), and that
record has to end when the job does. A job ends in four places: its worker
reports a result, its worker's lease expires, lease reconciliation gives up on
it, or a workspace is restored from a backup. All four settle it through this
module, so a new kind is registered once, here.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any

SUCCEEDED, FAILED, CANCELLED, INTERRUPTED = 'succeeded', 'failed', 'cancelled', 'interrupted'


@dataclass(frozen=True)
class JobKind:
    """How one kind of job settles its own record."""

    #: ``module:function``, called as ``function(job, status)``. Imported when
    #: used, because these modules import the job models themselves.
    finalizer: str
    #: The finalizer's answer is the job's final status. Without this it only
    #: updates its own record and its return value is ignored.
    decides_status: bool = False
    #: A result that arrives after a cancel request is passed on as cancelled.
    #: Kinds without this look at ``job.desired_action`` themselves.
    cancel_wins: bool = False
    #: Also told when a lost worker's job goes back to the queue, not only when it ends.
    sees_requeue: bool = False

    def finalize(self, job, status: str) -> Any:
        module, name = self.finalizer.split(':')
        return getattr(import_module(module), name)(job, status)


_ALIGNMENT = JobKind('modelanvil.runners.alignment.execution:finalize_worker_job', decides_status=True, sees_requeue=True)

JOB_KINDS: dict[str, JobKind] = {
    'qualified_training': JobKind('modelanvil.runners.training.registry:finalize_job', decides_status=True, cancel_wins=True),
    'qualified_evaluation': JobKind('modelanvil.runners.eval_worker:finalize_evaluation', cancel_wins=True),
    'model_import': JobKind('modelanvil.runners.model_catalog:finalize_import'),
    'specialist_inference': JobKind('modelanvil.runners.specialist_jobs:finalize_job', cancel_wins=True),
    'recipe_execution': JobKind('modelanvil.data.recipe_jobs:finalize_job', cancel_wins=True),
    'embedding_build': JobKind('modelanvil.rag.embedding_jobs:finalize_job', decides_status=True, cancel_wins=True),
    'qualified_tool_chat': JobKind('modelanvil.runners.tool_jobs:finalize_job', decides_status=True, sees_requeue=True),
    'qualified_audio_generation': JobKind('modelanvil.runners.audio_generation:finalize_job', decides_status=True, sees_requeue=True),
    'dataset_acquisition': JobKind('modelanvil.data.bank.acquisition:finalize_job'),
    'qualified_dpo': _ALIGNMENT,
    'qualified_rlhf': _ALIGNMENT,
}


def job_kind(job) -> JobKind | None:
    """The registered kind of a job, or None when nothing but the job itself has to end."""
    name = job.payload.get('type') if isinstance(job.payload, dict) else None
    kind = JOB_KINDS.get(name) if isinstance(name, str) else None
    if kind is None and hasattr(job, 'alignment_run'):
        # Jobs of alignment runs are also known by their run, whatever their payload says.
        return _ALIGNMENT
    return kind


def _answer(kind: JobKind, job, status: str) -> str:
    from modelanvil.jobs.models import Job
    answer = kind.finalize(job, status)
    if not kind.decides_status or answer is None:
        return status
    if answer not in Job.Status.values:
        raise ValueError('Job finalizer returned an invalid durable status.')
    return answer


def settle_result(job, status: str) -> str:
    """Settle the record of a job whose worker reported a result. Returns the job's final status."""
    kind = job_kind(job)
    if kind is None:
        return status
    if kind.cancel_wins and job.desired_action == 'cancel':
        status = CANCELLED
    return _answer(kind, job, status)


def settle_lost(job) -> str:
    """Settle the record of a job that lost its worker, after its new status is set.

    Returns the status the job should have; the caller saves it.
    """
    kind = job_kind(job)
    if kind is None or not (kind.sees_requeue or job.status in (FAILED, INTERRUPTED)):
        return job.status
    return _answer(kind, job, job.status)


def settle_abandoned(job) -> None:
    """Settle the record of a job that has already been marked failed for good."""
    kind = job_kind(job)
    if kind is not None:
        kind.finalize(job, FAILED)
