"""Record job and run status changes, and training steps, as telemetry events.

``post_init`` remembers the status (and training step) an instance was
loaded with; ``post_save`` compares and emits an event when it changed.
Queryset ``update()`` calls skip signals, so they are not recorded here.
"""

from __future__ import annotations

import logging

from django.db.models.signals import post_init, post_save

from modelanvil.ops import telemetry

_SEEN = "_observability_seen"

_FAILED = {"failed", "interrupted"}


def _kind(instance) -> tuple[str, str]:
    name = type(instance).__name__
    return {
        "Job": ("jobs", "Job"),
        "TrainingRun": ("training", "Training run"),
        "EvaluationRun": ("evaluation", "Evaluation run"),
        "AlignmentRun": ("training", "Alignment run"),
    }[name]


def _identity(instance) -> str:
    return str(getattr(instance, "job_id", None) if type(instance).__name__ == "Job" else getattr(instance, "run_id", ""))


def _remember(sender, instance, **_kwargs) -> None:
    instance.__dict__[_SEEN] = (instance.__dict__.get("status"), instance.__dict__.get("current_step"))


def _changed(sender, instance, created, raw=False, **_kwargs) -> None:
    if raw:
        return
    try:
        _record(instance, created)
    except Exception:  # noqa: BLE001 - telemetry must never break a save
        logging.getLogger("modelanvil.ops").debug("status telemetry failed", exc_info=True)
    finally:
        _remember(sender, instance)


def _record(instance, created: bool) -> None:
    source, label = _kind(instance)
    before_status, before_step = instance.__dict__.get(_SEEN, (None, None))
    status = instance.status
    common = {"tenant": instance.tenant_id, "project": getattr(instance, "project_id", None)}
    identity = _identity(instance)
    if created or (before_status is not None and status != before_status):
        level = logging.ERROR if status in _FAILED else logging.WARNING if status == "cancelled" else logging.INFO
        telemetry.emit(source, f"{label} {status.replace('_', ' ')}" if not created else f"{label} created ({status})",
                       level=level, **common, kind=type(instance).__name__, id=identity,
                       status=status, previous=None if created else before_status,
                       name=getattr(instance, "name", None), recipe=getattr(instance, "recipe_type", None)
                       or getattr(instance, "algorithm", None))
        telemetry.metrics.inc("modelanvil_run_transitions_total", {"kind": type(instance).__name__, "status": status})
    step = getattr(instance, "current_step", None)
    if type(instance).__name__ == "TrainingRun" and not created and step and before_step is not None and step != before_step:
        telemetry.emit("training", f"Training step {step}/{instance.total_steps}", **common,
                       id=identity, step=step, total_steps=instance.total_steps, loss=instance.latest_loss)
        telemetry.metrics.inc("modelanvil_training_steps_total", amount=max(1, step - (before_step or 0)))


def connect() -> None:
    from modelanvil.jobs.models import Job
    from modelanvil.runners.models import AlignmentRun, EvaluationRun, TrainingRun

    for model in (Job, TrainingRun, EvaluationRun, AlignmentRun):
        post_init.connect(_remember, sender=model, dispatch_uid=f"observability.init.{model.__name__}")
        post_save.connect(_changed, sender=model, dispatch_uid=f"observability.save.{model.__name__}")
