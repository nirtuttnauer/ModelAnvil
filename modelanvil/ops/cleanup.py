"""The clean-up service: removes everything whose time limit has passed, without anyone opening a page.

Each kind of expiring data is one entry in ``KINDS``. Every workspace has one ``CleanupRun`` row per kind, which
says when it last ran, how it went and when it runs next. The desktop app and the build runner start
``start_schedule()``; servers run ``manage.py run_cleanup --loop``. Several of them may run at the same time:

* A run is claimed with one conditional update, renewed between batches, and lapses if its process dies.
* Every removal checks its limit again at the moment it deletes, so even a lapsed claim cannot remove something
  that was renewed, or remove it twice.

A limit that passed while the computer was off is handled at the next start, because the next run is due by then.
Only counts and the type of an error are recorded, never text. Audit events are never removed here.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable

from django.db import IntegrityError, OperationalError, transaction
from django.db.models import Q
from django.utils import timezone

logger = logging.getLogger(__name__)

INTERVAL = timedelta(hours=6)  # well inside the promise that nothing stays more than a day after its limit
RETRY = timedelta(minutes=30)
LATE = timedelta(hours=24)
CLAIM = timedelta(minutes=10)
BATCH = 100
POLL_SECONDS = 60.0
PART_DAYS = 1  # parts of an upload are kept this long after it finished, stopped or ran out of time


class Incomplete(RuntimeError):
    """Something could not be removed completely yet; the next run tries again."""


@dataclass(frozen=True)
class Kind:
    """``find`` returns the next ids past their limit after ``after``, in order. ``remove`` handles those ids and
    returns how many it really removed; ``one_by_one`` kinds get a single id per call."""
    name: str
    find: Callable[[Any, datetime, Any, int], list]
    remove: Callable[[list, datetime], int]
    one_by_one: bool = False


def _next(rows, after, size: int) -> list:
    if after is not None:
        rows = rows.filter(pk__gt=after)
    return list(rows.order_by('pk').values_list('pk', flat=True)[:size])


# -- the kinds ------------------------------------------------------------------------------------------------------
def _failures(now):
    from modelanvil.runners.models import FailureReport
    return FailureReport.all_objects.filter(expires_at__lte=now)


def _remove_failures(ids, now):
    from modelanvil.runners.models import FailureReport
    return _failures(now).filter(pk__in=ids).delete()[1].get(FailureReport._meta.label, 0)


def _find_memory(tenant, now, after, size):
    from modelanvil.runners import model_memory
    return _next(model_memory.expired(tenant, now), after, size)


def _remove_memory(ids, now):
    from modelanvil.runners import model_memory
    return sum(model_memory.scrub(pk, now) for pk in ids)


def _measurements(tenant, now):
    from modelanvil.core.models import ActivationEvent
    from modelanvil.core.privacy import past_retention
    return ActivationEvent.all_objects.filter(past_retention(tenant, now), tenant_id=tenant)


def _remove_measurements(ids, now):
    from modelanvil.core.models import ActivationEvent
    # Asked again, in case the period was made longer since the ids were read.
    tenant = ActivationEvent.all_objects.filter(pk__in=ids).values_list('tenant_id', flat=True).first()
    return _measurements(tenant, now).filter(pk__in=ids).delete()[0] if tenant else 0


def _replays(now):
    from modelanvil.core.models import IdempotencyKey
    from modelanvil.runners.inference_replay import RETENTION_SECONDS
    return IdempotencyKey.all_objects.filter(principal__startswith='inference:', completed_at__lt=now - timedelta(seconds=RETENTION_SECONDS))


def _feedback(now):
    from modelanvil.annotation.models import ApplicationFeedback
    return ApplicationFeedback.all_objects.filter(Q(deleted_at__isnull=True, expires_at__lte=now) | Q(cleanup_pending=True))


def _remove_feedback(ids, now):
    from modelanvil.annotation import feedback
    from modelanvil.annotation.models import ApplicationFeedback
    event = _feedback(now).filter(pk=ids[0]).first()
    if event is None:
        return 0
    expired = event.deleted_at is None
    feedback.erase(event)
    if ApplicationFeedback.all_objects.filter(pk=event.pk, cleanup_pending=True).exists():
        raise Incomplete('The text is gone, and its files are still waiting to be removed.')
    return int(expired)


def _find_uploads(tenant, now, after, size):
    from modelanvil.artifacts import transfers
    if after is None:
        transfers.expire_open(now, tenant_id=tenant)
    return _next(transfers.purgeable(now - timedelta(days=PART_DAYS)).filter(tenant_id=tenant), after, size)


def _remove_uploads(ids, now):
    from modelanvil.artifacts import transfers
    from modelanvil.artifacts.storage import artifact_storage_backend
    parts = transfers.purge_parts(ids[0], cutoff=now - timedelta(days=PART_DAYS), now=now, backend=artifact_storage_backend())
    return int(bool(parts))


def _find_partial_files(tenant, now, after, size):
    from modelanvil.artifacts.storage import artifact_storage_backend
    find = getattr(artifact_storage_backend(), 'abandoned', None)
    if find is None:
        return []
    names = sorted(find(tenant, before=(now - timedelta(days=PART_DAYS)).timestamp()))
    return [(tenant, name) for name in names if after is None or name > after[1]][:size]


def _remove_partial_files(ids, now):
    from modelanvil.artifacts.storage import artifact_storage_backend
    backend = artifact_storage_backend()
    for tenant, name in ids:
        backend.delete(tenant, name)
    return len(ids)


def _find_unused_builds(tenant, now, after, size):
    from modelanvil.builds import unused
    return unused.due(tenant, now, after, size)


def _remove_unused_build(ids, now):
    from modelanvil.builds import unused
    return unused.remove(ids, now)


KINDS = (
    Kind('failures', lambda tenant, now, after, size: _next(_failures(now).filter(tenant_id=tenant), after, size), _remove_failures),
    Kind('model_memory', _find_memory, _remove_memory),
    Kind('measurements', lambda tenant, now, after, size: _next(_measurements(tenant, now), after, size), _remove_measurements),
    Kind('replays', lambda tenant, now, after, size: _next(_replays(now).filter(tenant_id=tenant), after, size),
         lambda ids, now: _replays(now).filter(pk__in=ids).delete()[0]),
    Kind('feedback', lambda tenant, now, after, size: _next(_feedback(now).filter(tenant_id=tenant), after, size), _remove_feedback, one_by_one=True),
    Kind('uploads', _find_uploads, _remove_uploads, one_by_one=True),
    Kind('partial_files', _find_partial_files, _remove_partial_files),
    Kind('unused_builds', _find_unused_builds, _remove_unused_build, one_by_one=True),
)


# -- one run --------------------------------------------------------------------------------------------------------
def _runs():
    from modelanvil.core.models import CleanupRun
    return CleanupRun.all_objects


def _due(now) -> Q:
    # Twice as far away as any time written here can only come from a clock that was wrong, so it does not count.
    due = Q(next_at__lte=now) | Q(next_at__gt=now + 2 * INTERVAL)
    free = Q(claimed_until__isnull=True) | Q(claimed_until__lte=now) | Q(claimed_until__gt=now + 2 * CLAIM)
    return due & free


def _claim(tenant, kind: Kind, now) -> uuid.UUID | None:
    """Take this run, or None when it is not due or another process has it."""
    rows = _runs().filter(tenant_id=tenant, kind=kind.name)
    if not rows.exists():
        try:
            with transaction.atomic():
                _runs().create(tenant_id=tenant, kind=kind.name, next_at=now)
        except IntegrityError:
            pass  # another process made it first
    token = uuid.uuid4()
    return token if rows.filter(_due(now)).update(claim=token, claimed_until=now + CLAIM, started_at=now) else None


def _remove(kind: Kind, ids: list, now) -> tuple[int, int, str]:
    """Remove a batch. When it fails, each item is tried alone, so one damaged item cannot keep the others."""
    if not kind.one_by_one:
        try:
            return kind.remove(ids, now), 0, ''
        except OperationalError:
            raise
        except Exception:  # noqa: BLE001 - found again item by item below
            if len(ids) == 1:
                raise
    removed, failed, error = 0, 0, ''
    for item in ids:
        try:
            removed += kind.remove([item], now)
        except OperationalError:
            raise
        except Exception as exc:  # noqa: BLE001 - counted and shown, without its text
            failed, error = failed + 1, type(exc).__name__
    return removed, failed, error


def clean(tenant, kind: Kind, *, pause: float = 0.0) -> bool:
    """Run one kind for one workspace when it is due. Returns whether this process did the work."""
    token = _claim(tenant, kind, timezone.now())
    if token is None:
        return False
    mine = _runs().filter(tenant_id=tenant, kind=kind.name, claim=token)
    removed, failed, error, after = 0, 0, '', None
    try:
        while ids := kind.find(tenant, timezone.now(), after, BATCH):
            done, missed, reason = _remove(kind, ids, timezone.now())
            removed, failed, error, after = removed + done, failed + missed, reason or error, ids[-1]
            if not mine.update(claimed_until=timezone.now() + CLAIM):
                return True  # the claim lapsed (a long sleep, say) and another process carries on
            if pause:
                time.sleep(pause)
    except Exception as exc:  # noqa: BLE001 - recorded for the owner and tried again soon
        failed, error = failed + 1, type(exc).__name__
    now = timezone.now()
    result = {'claim': None, 'claimed_until': None, 'finished_at': now, 'removed': removed, 'failed': failed, 'error': error[:80],
              'next_at': now + (RETRY if failed else INTERVAL)}
    if not failed:
        result['succeeded_at'] = now
    mine.update(**result)
    if failed:
        # No traceback: an error's own words can quote the data.
        logger.error('Clean-up of %s left %d item(s) behind (%s). It tries again in %d minutes.',
                     kind.name, failed, error, RETRY.total_seconds() // 60)
    if removed:
        from modelanvil.core.models import record_system_audit
        record_system_audit('delete', 'expired_data', reason='The clean-up service removed data past its time limit', tenant_id=tenant,
                            input_snapshot={'kind': kind.name, 'count': removed})
    return True


def run_due(*, pause: float = 0.0) -> int:
    """Run every clean-up that is due, in every workspace. Returns how many this process ran."""
    from modelanvil.identity.models import Tenant
    ran = 0
    for tenant in list(Tenant.objects.order_by('pk').values_list('pk', flat=True)):
        for kind in KINDS:
            try:
                ran += clean(tenant, kind, pause=pause)
            except Exception as exc:  # noqa: BLE001 - for example a busy database; the other kinds still run
                logger.error('Clean-up of %s could not start (%s).', kind.name, type(exc).__name__)
    from modelanvil.ops import deletion
    deletion.run_open()  # carries on what a person deleted, when the process that began it was stopped
    return ran


# -- the schedule ---------------------------------------------------------------------------------------------------
_started = threading.Lock()


def start_schedule(*, delay: float = POLL_SECONDS, pause: float = 0.25) -> threading.Thread | None:
    """Clean up in the background of a process that does something else, starting after its first minute.

    The pauses between small batches leave the database and the processor to the person's own work.
    """
    if not _started.acquire(blocking=False):
        return None

    def loop() -> None:
        from django.db import close_old_connections
        time.sleep(delay)
        while True:
            try:
                run_due(pause=pause)
            except Exception as exc:  # noqa: BLE001 - the loop must outlive one bad pass
                logger.error('A clean-up pass failed (%s).', type(exc).__name__)
            finally:
                close_old_connections()
            time.sleep(POLL_SECONDS)

    thread = threading.Thread(target=loop, name='clean-up', daemon=True)
    thread.start()
    return thread


def status(tenant) -> list[dict]:
    """How the last clean-up of each kind went, for the people of one workspace."""
    now, rows = timezone.now(), {row.kind: row for row in _runs().filter(tenant_id=tenant)}
    result = []
    for kind in KINDS:
        row = rows.get(kind.name)
        if row is None or row.finished_at is None:
            state = 'waiting'
        elif row.failed:
            state = 'failed'
        else:
            state = 'late' if row.succeeded_at < now - LATE else 'ok'
        result.append({'kind': kind.name, 'state': state,
                       'finished_at': row.finished_at if row else None, 'succeeded_at': row.succeeded_at if row else None,
                       'removed': row.removed if row else 0, 'failed': row.failed if row else 0, 'error': row.error if row else ''})
    return result
