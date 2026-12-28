"""Durable allocation intents with conservative recovery and verified cleanup."""
import re
import json
import math
from datetime import timedelta
from decimal import Decimal
from urllib.parse import urlsplit

from django.db import transaction
from django.utils import timezone

from modelanvil.budgets.models import BudgetPolicy, BudgetReservation, UsageEvent
from modelanvil.compute.models import ComputeAllocation as Allocation
from modelanvil.compute.plugins import PluginError, ProviderError, compute_provider, definition, validate_configuration
from modelanvil.compute.remote_gpu import RemoteGPUConfig, RemoteGPUError, validate_cold_pull_estimate
from modelanvil.core.models import record_audit, record_system_audit
from modelanvil.core.privacy import PrivacyRefused, refuse_when_offline
from modelanvil.core.ids import uuid7
from modelanvil.identity.models import Tenant
from modelanvil.jobs.models import Job, JobAttempt, Worker, WorkerCredential, generate_worker_credential


def allocation_name(allocation):
    return "modelanvil-" + str(allocation.allocation_id)


WORKER_MODES = ("agent", "database")


def _validate_bootstrap(entry):
    image = entry.get("image", "")
    endpoint = entry.get("worker_endpoint", "")
    parsed = urlsplit(endpoint)
    mode = entry.get("worker_mode", "agent")
    # A Slurm cluster without containers runs an installed Python environment instead of an image.
    image_ok = re.fullmatch(r"[^\s]+@sha256:[a-f0-9]{64}", image) or (
        not image and (entry.get("options") or {}).get("container_runtime") == "none")
    endpoint_ok = (parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password
                   and not parsed.query and not parsed.fragment and parsed.path.rstrip("/") == "/api/v1/workers"
                   and "\\" not in endpoint and not any(ord(c) <= 32 for c in endpoint))
    if mode not in WORKER_MODES or not image_ok or not endpoint_ok or not isinstance(entry.get("worker_executor"), str):
        raise PluginError("Compute plugin requires a pinned image, HTTPS worker endpoint and installed executor.")
    profile = entry.get("worker_profile", "")
    if profile and (mode != "database" or not re.fullmatch(r"[a-z0-9-]{1,40}", profile)):
        raise PluginError("A worker profile needs worker_mode database.")
    remote_gpu = None
    if "remote_gpu" in entry:
        if mode != "agent":
            raise PluginError("The remote GPU adapter currently requires the outbound agent worker mode.")
        try:
            remote_gpu = RemoteGPUConfig.from_mapping(entry["remote_gpu"])
        except RemoteGPUError as exc:
            raise PluginError("Invalid remote GPU adapter configuration.") from exc
    return remote_gpu


def _audit(*, actor_id, actor_kind, **event):
    """Name the caller, or say that the routine check did it."""
    if actor_id:
        return record_audit(actor_id=actor_id, actor_kind=actor_kind, **event)
    return record_system_audit(reason="Routine check of rented computers, which also returns them on time", **event)


def allocate(*, tenant_id, request_id, plugin_id, pool, spec, lifetime_seconds, policy_id, actor_id=None, actor_kind=None):
    entry, digest = definition(plugin_id, tenant_id, "compute")
    try:
        # Checking on and stopping a machine that is already rented still works offline, so it cannot run up a bill.
        refuse_when_offline("Renting a computer")
    except PrivacyRefused as exc:
        raise PluginError(str(exc)) from None
    validate_configuration(entry["configuration_schema"], spec)
    remote_gpu = _validate_bootstrap(entry)
    task_entry, task_digest = None, None
    if entry.get("task_plugin"):
        task_entry, task_digest = definition(entry["task_plugin"], tenant_id, "task")
        if entry["worker_executor"] != "modelanvil.compute.task_worker:execute":
            raise PluginError("Task-backed compute requires the installed task dispatcher.")
    if pool.tenant_id != tenant_id or pool.status != "active":
        raise PluginError("An active pool in the current tenant is required.")
    # The tenant lock serializes requests before an allocation row exists.
    with transaction.atomic():
        Tenant.objects.select_for_update().get(tenant_id=tenant_id)
        existing = Allocation.all_objects.filter(tenant_id=tenant_id, request_id=request_id).first()
        if existing:
            if (existing.plugin_id != plugin_id or existing.spec != spec or existing.worker.pool_id != pool.pk
                    or existing.reservation.policy.policy_id != policy_id
                    or int((existing.expires_at - existing.created_at).total_seconds()) != lifetime_seconds):
                raise PluginError("Allocation request ID was already used with different parameters.")
            return existing
        provider = compute_provider(plugin_id, tenant_id)
        policy = BudgetPolicy.all_objects.filter(tenant_id=tenant_id, policy_id=policy_id, unit="allocation_seconds", currency="").first()
        if policy is None:
            raise PluginError("An allocation_seconds budget policy in this tenant is required.")
        now = timezone.now()
        capabilities = dict(entry.get("worker_capabilities", {}))
        if remote_gpu is not None:
            capabilities.update(remote_gpu=True, remote_gpu_plugin_digest=digest)
        if task_entry:
            capabilities.update(task_plugin=entry["task_plugin"], task_plugin_digest=task_digest)
        worker = Worker.all_objects.create(tenant_id=tenant_id, pool=pool, name="external-" + str(request_id),
                                           capabilities=capabilities, slots=1)
        token, secret_hash = generate_worker_credential()
        WorkerCredential.all_objects.create(tenant_id=tenant_id, worker=worker, secret_hash=secret_hash,
                                             expires_at=now + timedelta(seconds=lifetime_seconds))
        allocation_id = uuid7()
        reservation = BudgetReservation.reserve(tenant_id=tenant_id, policy=policy, job_id=allocation_id,
                                                 estimated_amount=lifetime_seconds)
        allocation = Allocation.all_objects.create(tenant_id=tenant_id, allocation_id=allocation_id,
            request_id=request_id, plugin_id=plugin_id, plugin_digest=digest, spec=spec, worker=worker,
            created_at=now, expires_at=now + timedelta(seconds=lifetime_seconds), reservation=reservation)
        _audit(tenant_id=tenant_id, action="create", resource_type="compute_allocation",
                     resource_id=allocation.allocation_id, actor_id=actor_id, actor_kind=actor_kind,
                     input_snapshot={"plugin_id": plugin_id})

    bootstrap = {"image": entry.get("image", ""), "lifetime_seconds": lifetime_seconds, "env": {
        "MODELANVIL_WORKER_TOKEN": token, "MODELANVIL_WORKER_ENDPOINT": entry["worker_endpoint"],
        "MODELANVIL_WORKER_ID": str(worker.pk), "MODELANVIL_WORKER_POOL": pool.name,
        "MODELANVIL_WORKER_EXECUTOR": entry["worker_executor"], "MODELANVIL_TENANT_ID": str(tenant_id),
        "MODELANVIL_RESULT_EGRESS": pool.result_egress,
        "MODELANVIL_WORKER_MODE": entry.get("worker_mode", "agent"),
    }}
    if entry.get("worker_profile"):
        bootstrap["env"]["MODELANVIL_WORKER_PROFILE"] = entry["worker_profile"]
    if remote_gpu is not None:
        bootstrap["env"]["MODELANVIL_REMOTE_GPU"] = remote_gpu.to_json()
    if task_entry:
        bootstrap["env"].update(MODELANVIL_TASK_PLUGIN=entry["task_plugin"],
            MODELANVIL_PLUGINS=json.dumps({entry["task_plugin"]: task_entry}))
    try:
        resource = provider.create(allocation_name(allocation), spec, bootstrap)
        _check_resource(allocation, resource)
    except Exception as exc:
        uncertain = not isinstance(exc, ProviderError) or exc.uncertain
        with transaction.atomic():
            current = Allocation.all_objects.select_for_update().get(pk=allocation.pk)
            if current.state != Allocation.State.RELEASED and not current.provider_resource_id:
                current.state = Allocation.State.UNCERTAIN if uncertain else Allocation.State.FAILED
                current.error_code = exc.code if isinstance(exc, ProviderError) else "provider_create_uncertain"
                current.save()
                if not uncertain:
                    _disable_worker(current)
                    current.reservation.release()
    else:
        with transaction.atomic():
            current = Allocation.all_objects.select_for_update().get(pk=allocation.pk)
            if current.state != Allocation.State.RELEASED:
                current.provider_resource_id = resource["id"]
                current.provider_status = resource["status"]
                current.state = Allocation.State.ACTIVE
                current.save()
    allocation.refresh_from_db()
    if allocation.release_requested or allocation.expires_at <= timezone.now():
        return reconcile(allocation, release=True, actor_id=actor_id, actor_kind=actor_kind)
    return allocation


@transaction.atomic
def _locked_remote_attempt(*, tenant_id, attempt_id, worker_id, fencing_token, allow_cancel=False):
    """Lock in the same attempt -> job -> worker order as artifact access."""
    attempt = JobAttempt.all_objects.select_for_update().filter(
        tenant_id=tenant_id, attempt_id=attempt_id, worker_id=worker_id,
    ).first()
    if attempt is None:
        raise RemoteGPUError("stale_fence_token")
    job = Job.all_objects.select_for_update().filter(pk=attempt.job_id, tenant_id=tenant_id).first()
    worker = Worker.all_objects.select_for_update().filter(pk=worker_id, tenant_id=tenant_id).first()
    now = timezone.now()
    if (job is None or worker is None or worker.pool_id != job.pool_id
            or attempt.status != JobAttempt.Status.RUNNING
            or attempt.fencing_token != fencing_token
            or attempt.lease_expires_at is None or attempt.lease_expires_at <= now
            or job.status != Job.Status.RUNNING or job.fencing_token != fencing_token
            or job.claimed_by_id != worker_id
            or (not allow_cancel and job.desired_action != Job.DesiredAction.RUN)):
        raise RemoteGPUError("stale_fence_token")
    allocation = Allocation.all_objects.select_for_update().filter(
        tenant_id=tenant_id, worker_id=worker_id,
    ).first()
    if (allocation is None or allocation.state != Allocation.State.ACTIVE
            or allocation.release_requested or allocation.expires_at <= now
            or allocation.reservation.state != BudgetReservation.State.RESERVED):
        raise RemoteGPUError("cold_pull_allocation_inactive")
    entry, digest = definition(allocation.plugin_id, tenant_id, "compute")
    if digest != allocation.plugin_digest or "remote_gpu" not in entry:
        raise RemoteGPUError("remote_gpu_config_invalid")
    try:
        config = RemoteGPUConfig.from_mapping(entry["remote_gpu"])
    except RemoteGPUError:
        raise RemoteGPUError("remote_gpu_config_invalid") from None
    return attempt, allocation, config


@transaction.atomic
def authorize_cold_pull(*, tenant_id, attempt_id, worker_id, fencing_token, estimated_seconds, estimated_bytes):
    attempt, allocation, config = _locked_remote_attempt(
        tenant_id=tenant_id, attempt_id=attempt_id, worker_id=worker_id, fencing_token=fencing_token,
    )
    validate_cold_pull_estimate(config, estimated_seconds, estimated_bytes)
    if timezone.now() + timedelta(seconds=estimated_seconds) > allocation.expires_at:
        raise RemoteGPUError("cold_pull_budget_exceeded")
    return {"ok": True, "attempt_id": str(attempt.attempt_id), "allocation_id": str(allocation.allocation_id)}


@transaction.atomic
def record_cold_pull(*, tenant_id, attempt_id, worker_id, fencing_token, actual_seconds, bytes_transferred):
    attempt, allocation, config = _locked_remote_attempt(
        tenant_id=tenant_id, attempt_id=attempt_id, worker_id=worker_id, fencing_token=fencing_token,
        allow_cancel=True,
    )
    if (isinstance(actual_seconds, bool) or not isinstance(actual_seconds, (int, float))
            or not math.isfinite(actual_seconds) or actual_seconds < 0
            or isinstance(bytes_transferred, bool) or not isinstance(bytes_transferred, int)
            or not 0 <= bytes_transferred <= 1024 ** 4):
        raise RemoteGPUError("cold_pull_usage_invalid")
    event = UsageEvent.record(
        tenant_id=tenant_id,
        provider_event_key=f"cold-pull:{allocation.allocation_id}:{attempt.attempt_id}",
        quantity=actual_seconds, unit=allocation.reservation.policy.unit,
        reservation=allocation.reservation,
        detail={
            "allocation_id": str(allocation.allocation_id), "attempt_id": str(attempt.attempt_id),
            "bytes_transferred": bytes_transferred,
            "over_configured_cap": actual_seconds > config.cold_pull_max_seconds
            or bytes_transferred > config.cold_pull_max_bytes,
        },
    )
    return {"ok": True, "usage_id": str(event.usage_id),
            "over_configured_cap": event.detail["over_configured_cap"]}


def _check_resource(allocation, resource):
    if (not isinstance(resource, dict) or resource.get("name") != allocation_name(allocation)
            or not isinstance(resource.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", resource["id"])
            or not isinstance(resource.get("status"), str) or not re.fullmatch(r"[A-Z_]{1,32}", resource["status"])
            or allocation.provider_resource_id and resource["id"] != allocation.provider_resource_id):
        raise ProviderError("provider_identity_mismatch")


def _disable_worker(allocation):
    Worker.all_objects.filter(pk=allocation.worker_id, tenant_id=allocation.tenant_id).update(status=Worker.Status.OFFLINE)
    WorkerCredential.all_objects.filter(worker_id=allocation.worker_id, revoked_at__isnull=True).update(revoked_at=timezone.now())


def reconcile(allocation, *, release=False, actor_id=None, actor_kind=None):
    # Commit cancellation intent and credential revocation before network I/O.
    with transaction.atomic():
        current = Allocation.all_objects.select_for_update().get(pk=allocation.pk, tenant_id=allocation.tenant_id)
        if current.state in (Allocation.State.RELEASED, Allocation.State.FAILED):
            return current
        if release or current.release_requested or current.expires_at <= timezone.now():
            current.release_requested = True
            current.save(update_fields=("release_requested", "updated_at"))
            _disable_worker(current)
    return _reconcile(current, actor_id=actor_id, actor_kind=actor_kind)


@transaction.atomic
def _reconcile(allocation, *, actor_id=None, actor_kind=None):
    allocation = Allocation.all_objects.select_for_update().select_related("worker", "reservation").get(
        pk=allocation.pk, tenant_id=allocation.tenant_id)
    if allocation.state in (Allocation.State.RELEASED, Allocation.State.FAILED):
        return allocation
    try:
        provider = compute_provider(allocation.plugin_id, allocation.tenant_id, allocation.plugin_digest)
        if allocation.provider_resource_id:
            resource = provider.inspect(allocation.provider_resource_id)
        else:
            matches = provider.find(allocation_name(allocation))
            if len(matches) != 1:
                # An eventually consistent list cannot prove a timed-out create
                # failed. Never submit create again with this allocation intent.
                if not matches and (allocation.release_requested or allocation.expires_at <= timezone.now()):
                    # Nothing carries this allocation's name and it is no longer meant
                    # to run: stop holding the tenant's budget. The allocation itself
                    # stays non-terminal so a resource that appears late is still cleaned up.
                    allocation.reservation.release()
                raise ProviderError("provider_create_unresolved")
            resource = matches[0]
        if resource is not None:
            _check_resource(allocation, resource)
            allocation.provider_resource_id = resource["id"]
            allocation.provider_status = resource["status"]
            if allocation.release_requested:
                provider.release(resource["id"])
                resource = provider.inspect(resource["id"])
                if resource is not None:
                    _check_resource(allocation, resource)
        # TERMINATED and FAILED both mean the cluster freed the capacity; FAILED keeps an error code.
        if resource is None or resource["status"] in ("TERMINATED", "FAILED"):
            allocation.state = Allocation.State.RELEASED
            allocation.released_at = timezone.now()
            _disable_worker(allocation)
            elapsed = Decimal(str(max(0, (allocation.released_at - allocation.created_at).total_seconds())))
            if allocation.reservation.state == BudgetReservation.State.RESERVED:
                allocation.reservation.settle(elapsed)
        else:
            allocation.state = Allocation.State.RELEASING if allocation.release_requested else Allocation.State.ACTIVE
            allocation.provider_status = resource["status"]
        allocation.error_code = "provider_job_failed" if resource is not None and resource["status"] == "FAILED" else ""
    except (ProviderError, PluginError) as exc:
        allocation.state = Allocation.State.RELEASING if allocation.release_requested else Allocation.State.UNCERTAIN
        allocation.error_code = exc.code if isinstance(exc, ProviderError) else "plugin_unavailable"
    except Exception:
        allocation.state = Allocation.State.RELEASING if allocation.release_requested else Allocation.State.UNCERTAIN
        allocation.error_code = "provider_reconcile_uncertain"
    allocation.save()
    _audit(tenant_id=allocation.tenant_id, action="update", resource_type="compute_allocation",
                 resource_id=allocation.allocation_id, actor_id=actor_id, actor_kind=actor_kind,
                 input_snapshot={"state": allocation.state,
                     "release_requested": allocation.release_requested}, result="error" if allocation.error_code else "ok")
    return allocation
