"""Core models: tenant context, audit events, idempotency keys.

The tenancy model is the most important invariant in the platform. Two
enforcement layers work together:

1. **Field-level** — every tenant-scoped row carries a ``tenant_id`` and a
   database index on it. Queries *must* filter by tenant.
2. **Queryset-level** — :class:`TenantScopedQuerySet` /
   :class:`TenantScopedManager` automatically scope queries to the active
   tenant, so a missing manual filter cannot leak another tenant's data.

The active tenant is resolved per-request from the authenticated principal
(API key or session) and stored on the request; see
:mod:`modelanvil.core.tenancy`.
"""

from __future__ import annotations


from typing import Any

from django.db import models
from django.utils import timezone

from modelanvil.core.audit_protection import HistoryProtected, ProtectedQuerySet
from modelanvil.core.ids import uuid7
from modelanvil.core.tenancy import get_active_tenant


class TenantScopedQuerySet(models.QuerySet):
    """A queryset automatically filtered to the active tenant.

    If no tenant is active (e.g. a system/background task), the queryset is
    *not* filtered — callers in that context are responsible for scoping.
    This is deliberate: silently returning nothing would hide bugs.
    """

    def _apply_tenant(self) -> "TenantScopedQuerySet":
        tenant = get_active_tenant()
        if tenant is not None:
            return super().filter(tenant_id=tenant)
        return self

    def all(self) -> "TenantScopedQuerySet":
        return self._apply_tenant()

    def filter(self, *args: Any, **kwargs: Any) -> "TenantScopedQuerySet":
        queryset = super().filter(*args, **kwargs)
        tenant = get_active_tenant()
        if tenant is not None:
            # Use the base QuerySet method: calling filter() here re-enters
            # this override and recurses indefinitely.
            queryset = models.QuerySet.filter(queryset, tenant_id=tenant)
        return queryset


class TenantScopedManager(models.Manager):
    def get_queryset(self) -> TenantScopedQuerySet:
        return TenantScopedQuerySet(self.model, using=self._db)._apply_tenant()

    def all(self) -> TenantScopedQuerySet:
        return self.get_queryset()


class TenantContextModel(models.Model):
    """Abstract base for every tenant-scoped model.

    Adds a ``tenant_id`` UUID and the scoped manager. Concrete models
    subclass this and define their own fields.
    """

    tenant_id = models.UUIDField(
        db_index=True,
        help_text="Owning tenant. Set automatically from the active tenant context on save.",
    )
    created_at = models.DateTimeField(default=timezone.now, db_index=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = TenantScopedManager()
    all_objects = models.Manager()

    class Meta:
        abstract = True

    def save(self, *args: Any, **kwargs: Any) -> None:
        if not self.tenant_id:
            tenant = get_active_tenant()
            if tenant is None:
                raise ValueError(
                    f"{self.__class__.__name__}.tenant_id not set and no active "
                    "tenant context; refusing to save an unscoped row"
                )
            self.tenant_id = tenant
        super().save(*args, **kwargs)


class ProtectedTenantQuerySet(ProtectedQuerySet, TenantScopedQuerySet):
    pass


class ProtectedTenantManager(TenantScopedManager):
    def get_queryset(self) -> ProtectedTenantQuerySet:
        return ProtectedTenantQuerySet(self.model, using=self._db)._apply_tenant()


class AuditRetention(models.Model):
    """Holds a row only inside the transaction that removes old events (core/audit_protection.py). Otherwise it is empty."""

    opened_at = models.DateTimeField(auto_now_add=True)


class AuditEvent(TenantContextModel):
    """An append-only audit record of a significant action.

    Neither this class nor the database lets a saved event be changed or
    removed; see core/audit_protection.py for the one retention route. The
    event captures *who* did *what* to *which* resource, with a JSON snapshot
    of the relevant input, so the audit trail is self-contained. It points to
    its workspace by id only, so it outlives the workspace.
    """

    class Action(models.TextChoices):
        CREATE = "create"
        UPDATE = "update"
        DELETE = "delete"
        AUTH = "auth"
        JOB_LIFECYCLE = "job_lifecycle"
        BUDGET = "budget"
        TENANCY = "tenancy"

    event_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project_id = models.UUIDField(null=True, blank=True, db_index=True)
    actor_id = models.UUIDField(null=True, blank=True, db_index=True)
    actor_kind = models.CharField(
        max_length=16,
        choices=[("user", "user"), ("api_key", "api_key"), ("worker", "worker"), ("system", "system")],
        default="system",
    )
    # Who acted, as it was at that moment. Empty on events from before these columns existed.
    actor_type = models.CharField(max_length=16, blank=True, default="",
                                  choices=[(value, value) for value in ("person", "key", "agent", "worker", "system")])
    actor_name = models.CharField(max_length=200, blank=True, default="")
    person_id = models.UUIDField(null=True, blank=True)
    person_name = models.CharField(max_length=200, blank=True, default="")
    system_reason = models.CharField(max_length=200, blank=True, default="")
    action = models.CharField(max_length=32, choices=Action.choices)
    resource_type = models.CharField(max_length=64)
    resource_id = models.UUIDField(null=True, blank=True)
    input_snapshot = models.JSONField(default=dict, blank=True)
    result = models.CharField(max_length=16, choices=[("ok", "ok"), ("denied", "denied"), ("error", "error")], default="ok")

    objects = ProtectedTenantManager()
    all_objects = models.Manager.from_queryset(ProtectedQuerySet)()

    class Meta:
        ordering = ("-created_at", "-id")
        indexes = [
            models.Index(fields=["resource_type", "resource_id"]),
        ]

    def __str__(self) -> str:
        return f"{self.action} {self.resource_type}:{self.resource_id} by {self.actor_id}"

    def save(self, *args: Any, **kwargs: Any) -> None:
        if not self._state.adding or args or kwargs.get("force_update") or kwargs.get("update_fields") is not None:
            raise HistoryProtected()
        # Without this, an event that carries the id of a saved one would overwrite it.
        super().save(**{**kwargs, "force_insert": True})

    def delete(self, *args: Any, **kwargs: Any) -> None:
        raise HistoryProtected()


#: Events about the whole workspace: who may do what, the installation's keys, its backups and the history itself. They belong to no
#: project, whichever one was open, and only administrators see them (api/views/audit.py).
WORKSPACE_EVENTS = ("api_key", "membership", "team_membership", "project_membership", "project_grant", "invitation",
                    "installation_key", "passport_identity", "audit_history", "workspace_backup", "deleted_project")


def _write_audit(actor, action, resource_type, resource_id, *, input_snapshot, result, tenant_id, project_id=None, system_reason=""):
    from modelanvil.core.tenancy import get_active_project
    event = AuditEvent(
        tenant_id=tenant_id or get_active_tenant() or uuid7(),
        project_id=None if resource_type in WORKSPACE_EVENTS else project_id or get_active_project(),
        actor_id=actor.id,
        actor_kind=actor.kind,
        actor_type=actor.type,
        actor_name=actor.name,
        person_id=actor.person_id,
        person_name=actor.person_name,
        system_reason=system_reason,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        input_snapshot={**(input_snapshot or {}), **({"actor_reference": actor.reference} if actor.reference else {})},
        result=result,
    )
    event.save()
    return event


def record_audit(
    action: str,
    resource_type: str,
    resource_id: Any = None,
    *,
    actor_id: Any = None,
    actor_kind: str | None = None,
    input_snapshot: dict | None = None,
    result: str = "ok",
    tenant_id: Any = None,
) -> AuditEvent:
    """Write an audit event for the caller of the active request, or for the actor given.

    Raises :class:`~modelanvil.core.audit_actors.ActorMissing` when neither says who acted: work without a
    caller uses :func:`record_system_audit`. The history cannot be edited, so the snapshot holds ids, counts and choices. Leave out
    the names and the text of builds, datasets, deployments and examples: deleting those must not leave them here.
    """
    from modelanvil.core.audit_actors import resolve
    return _write_audit(resolve(actor_id, actor_kind), action, resource_type, resource_id,
                        input_snapshot=input_snapshot, result=result, tenant_id=tenant_id)


def record_system_audit(
    action: str,
    resource_type: str,
    resource_id: Any = None,
    *,
    reason: str,
    input_snapshot: dict | None = None,
    result: str = "ok",
    tenant_id: Any = None,
    project_id: Any = None,
) -> AuditEvent:
    """Write an audit event for work nobody asked for at that moment, such as a schedule or a command.

    ``reason`` says in plain words why ModelAnvil did it. It needs no request, tenant or user.
    """
    from modelanvil.core.audit_actors import SYSTEM, Actor
    if not reason.strip():
        raise ValueError("Say why the system did this.")
    return _write_audit(Actor("system", None, SYSTEM), action, resource_type, resource_id, input_snapshot=input_snapshot,
                        result=result, tenant_id=tenant_id, project_id=project_id, system_reason=reason.strip()[:200])


class ProjectPrivacyPolicy(TenantContextModel):
    """An administrator's restriction on the installation's acquisition destinations."""

    project = models.OneToOneField('identity.Project', on_delete=models.CASCADE)
    offline = models.BooleanField(default=False)
    acquisition_origins = models.JSONField(default=list)
    external_generation_targets = models.JSONField(default=list)
    mcp_targets = models.JSONField(default=list)
    code_execution = models.BooleanField(default=False)
    measurement_retention_days = models.PositiveSmallIntegerField(default=30)
    unused_build_days = models.PositiveSmallIntegerField(null=True, blank=True)  # empty: builds stay until somebody deletes them


class ActivationEvent(TenantContextModel):
    """Content-free measurements stored only in this installation."""

    event_id = models.UUIDField()
    session_id = models.UUIDField(db_index=True)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE)
    kind = models.CharField(max_length=24, choices=[('workspace_opened', 'Workspace opened'), ('activity', 'Activity')])
    active_milliseconds = models.PositiveIntegerField(default=0)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('tenant_id', 'project', 'event_id'), name='activation_event_unique')]


class CleanupRun(TenantContextModel):
    """The last clean-up of one kind of expiring data in one workspace. See ``modelanvil.ops.cleanup``.

    Holds times, counts and the type of an error, never text. ``claim`` belongs to the process that is
    cleaning now and lapses at ``claimed_until``.
    """

    kind = models.CharField(max_length=24)
    next_at = models.DateTimeField(default=timezone.now)
    claim = models.UUIDField(null=True, blank=True)
    claimed_until = models.DateTimeField(null=True, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    succeeded_at = models.DateTimeField(null=True, blank=True)
    removed = models.PositiveIntegerField(default=0)
    failed = models.PositiveIntegerField(default=0)
    error = models.CharField(max_length=80, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('tenant_id', 'kind'), name='cleanup_run_unique')]


class Deletion(TenantContextModel):
    """Something a person deleted for good, and how far that is. See ``modelanvil.ops.deletion``.

    ``files`` are the stored files still to be removed. They are written down in the transaction that removes the
    records, so a stop in between leaves nothing behind that nobody knows about. Holds ids and counts, never text.
    """

    class State(models.TextChoices):
        STOPPING = 'stopping', 'Stopping its work'
        FILES = 'files', 'Removing its files'
        DONE = 'done', 'Done'
        REFUSED = 'refused', 'Refused'

    deletion_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.SET_NULL, null=True, related_name='+')
    kind = models.CharField(max_length=24)
    target = models.UUIDField()
    options = models.JSONField(default=dict, blank=True)
    state = models.CharField(max_length=12, choices=State.choices, default=State.STOPPING)
    files = models.JSONField(default=list, blank=True)
    summary = models.JSONField(default=dict, blank=True)
    claim = models.UUIDField(null=True, blank=True)
    claimed_until = models.DateTimeField(null=True, blank=True)
    next_at = models.DateTimeField(default=timezone.now)
    attempts = models.PositiveIntegerField(default=0)
    error = models.CharField(max_length=80, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('tenant_id', 'kind', 'target'), name='deletion_target_unique')]


class ImprovementDecision(TenantContextModel):
    """An explicit decision about one verified candidate/baseline comparison."""

    decision_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.PROTECT)
    evaluation = models.ForeignKey('runners.EvaluationRun', on_delete=models.PROTECT)
    training = models.ForeignKey('runners.TrainingRun', on_delete=models.PROTECT)
    outcome = models.CharField(max_length=8, choices=[('accept', 'Accept'), ('reject', 'Reject')])
    evidence_digest = models.CharField(max_length=64)
    candidate_accuracy = models.FloatField()
    baseline_accuracy = models.FloatField()
    accepted_improvement = models.BooleanField(default=False)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('tenant_id', 'project', 'evaluation'), name='improvement_decision_unique')]


class IdempotencyKey(TenantContextModel):
    """Durable idempotency record for mutating API requests.

    A client supplies an ``Idempotency-Key`` header on a mutating request.
    The first request executes and stores its response; replays with the
    same key return the stored response without re-executing. Keys are
    scoped to (tenant, method, path, key) so identical keys on different
    endpoints never collide.
    """

    key = models.CharField(max_length=128, db_index=True)
    principal = models.CharField(max_length=160, default="legacy")
    http_method = models.CharField(max_length=8)
    path = models.CharField(max_length=512)
    request_hash = models.CharField(max_length=64)
    response_status = models.PositiveSmallIntegerField(null=True)
    response_body = models.JSONField(null=True)
    completed_at = models.DateTimeField(null=True)

    class Meta:
        unique_together = ("tenant_id", "principal", "http_method", "path", "key")
        ordering = ("-created_at",)

    def is_expired(self, ttl_seconds: int) -> bool:
        if self.completed_at is None:
            return False
        cutoff = timezone.now() - timezone.timedelta(seconds=ttl_seconds)
        return self.completed_at < cutoff
