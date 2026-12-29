"""The history is written once. These are the parts that keep it that way, and the one route that may shorten it.

Two layers refuse changes: the model (``AuditEvent`` in core/models.py) and rules inside the database, which also hold for SQL
written by hand. Old events leave only through :func:`remove_before`, which writes its own event. Nobody can edit one.

Django rebuilds a SQLite table for some migrations, and a rebuilt table has lost its rules. They are therefore put back after
every ``migrate`` (:func:`keep_rules`), not only by the migration that first added them.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from datetime import timedelta

from django.db import connections, models, router, transaction
from django.utils import timezone

EVENTS, WINDOW = 'core_auditevent', 'core_auditretention'
FIXED = 'Events in the history cannot be changed or removed.'
#: Retention never reaches the last month, so a mistake or a break-in cannot be cleared away on the same day.
KEEP_AT_LEAST = timedelta(days=30)
RESOURCE, ACTION = 'audit_history', 'audit_history.retention'
KEPT = (RESOURCE, 'passport_identity')


class HistoryProtected(Exception):
    """Something tried to change or remove an event."""

    def __init__(self, message=FIXED):
        super().__init__(message)


class ProtectedQuerySet(models.QuerySet):
    """Rows that can be added and read. Mixed into both managers of ``AuditEvent``."""

    def _refuse(self, *args, **kwargs):
        raise HistoryProtected()

    update = delete = bulk_update = update_or_create = _raw_delete = _refuse
    update.alters_data = delete.alters_data = True
    update.queryset_only = delete.queryset_only = True

    def bulk_create(self, objs, *args, **kwargs):
        if kwargs.get('update_conflicts') or any(args[2:3]):
            raise HistoryProtected()
        return super().bulk_create(objs, *args, **kwargs)


def refuse_removal(sender, **kwargs):
    """Stops a cascade, which removes rows without calling ``delete`` on them."""
    raise HistoryProtected()


# ---------------------------------------------------------------------------
# Rules inside the database
# ---------------------------------------------------------------------------

SQLITE = {
    'audit_history_no_change': f"BEFORE UPDATE ON {EVENTS} BEGIN SELECT RAISE(ABORT, '{FIXED}'); END",
    'audit_history_no_removal': f"BEFORE DELETE ON {EVENTS} WHEN NOT EXISTS (SELECT 1 FROM {WINDOW}) BEGIN SELECT RAISE(ABORT, '{FIXED}'); END",
    # INSERT OR REPLACE removes the row it replaces without asking the rule above.
    'audit_history_no_replacement': f"BEFORE INSERT ON {EVENTS} WHEN EXISTS (SELECT 1 FROM {EVENTS} WHERE id = NEW.id OR event_id = NEW.event_id) "
                                    f"BEGIN SELECT RAISE(ABORT, '{FIXED}'); END",
}
POSTGRESQL_FUNCTION = f"""
CREATE OR REPLACE FUNCTION audit_history_fixed() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' AND EXISTS (SELECT 1 FROM {WINDOW}) THEN
        RETURN OLD;
    END IF;
    RAISE EXCEPTION '{FIXED}' USING ERRCODE = 'integrity_constraint_violation';
END $$
"""
POSTGRESQL = {
    'audit_history_no_change': f'BEFORE UPDATE OR DELETE ON {EVENTS} FOR EACH ROW EXECUTE FUNCTION audit_history_fixed()',
    'audit_history_no_emptying': f'BEFORE TRUNCATE ON {EVENTS} FOR EACH STATEMENT EXECUTE FUNCTION audit_history_fixed()',
}


def _rules(connection):
    return {'sqlite': SQLITE, 'postgresql': POSTGRESQL}.get(connection.vendor, {})


def missing_rules(connection):
    """The rules this database should have and does not."""
    wanted = _rules(connection)
    if not wanted:
        return ['this kind of database has no rules']
    query = ("SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = %s" if connection.vendor == 'sqlite'
             else "SELECT tgname FROM pg_trigger WHERE tgrelid = to_regclass(%s) AND NOT tgisinternal AND tgenabled IN ('O', 'A')")
    with connection.cursor() as cursor:
        cursor.execute(query, [EVENTS])
        return sorted(set(wanted) - {name for name, in cursor.fetchall()})


def remove_rules(connection):
    with connection.cursor() as cursor:
        for name in _rules(connection):
            cursor.execute(f'DROP TRIGGER IF EXISTS {name}' + (f' ON {EVENTS}' if connection.vendor == 'postgresql' else ''))
        if connection.vendor == 'postgresql':
            cursor.execute('DROP FUNCTION IF EXISTS audit_history_fixed()')


def install_rules(connection):
    remove_rules(connection)
    with connection.cursor() as cursor:
        if connection.vendor == 'postgresql':
            cursor.execute(POSTGRESQL_FUNCTION)
        for name, rule in _rules(connection).items():
            cursor.execute(f'CREATE TRIGGER {name} {rule}')


def keep_rules(sender, using, **kwargs):
    """After every ``migrate``: put back the rules a rebuilt table lost. Does nothing when the migration was undone."""
    connection = connections[using]
    if _rules(connection) and {EVENTS, WINDOW} <= set(connection.introspection.table_names()) and missing_rules(connection):
        with transaction.atomic(using=using):
            install_rules(connection)


# ---------------------------------------------------------------------------
# The one way out
# ---------------------------------------------------------------------------

@contextmanager
def _open_window(using):
    """Let this transaction, and no other, remove events. The row is never visible outside it."""
    from modelanvil.core.models import AuditRetention
    with transaction.atomic(using=using):
        opened = AuditRetention.objects.using(using).create()
        yield
        opened.delete()


def remove_before(before, *, reason, tenant_id=None, apply=False):
    """Remove events older than ``before``, in one workspace or all. Returns ``{tenant id: how many}``.

    Each workspace that loses events gets one new event that says how many, up to when and why. Those events are never removed,
    and neither is the record of a new passport identity: older passports are explained by it.
    Without ``apply`` nothing changes.
    """
    from modelanvil.core.models import AuditEvent, record_system_audit
    if before > timezone.now() - KEEP_AT_LEAST:
        raise ValueError(f'The last {KEEP_AT_LEAST.days} days of the history always stay. Choose an earlier date.')
    using = router.db_for_write(AuditEvent)
    with _open_window(using) if apply else nullcontext():
        old = models.QuerySet(AuditEvent, using=using).filter(created_at__lt=before).exclude(resource_type__in=KEPT)
        if tenant_id is not None:
            old = old.filter(tenant_id=tenant_id)
        counts = {row['tenant_id']: row['count'] for row in old.order_by().values('tenant_id').annotate(count=models.Count('pk'))}
        if apply and counts:
            old._raw_delete(using)
            for tenant, count in counts.items():
                record_system_audit(ACTION, RESOURCE, reason=reason, tenant_id=tenant,
                                    input_snapshot={'removed': count, 'before': before.isoformat()})
    return counts
