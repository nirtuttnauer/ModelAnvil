"""What can be checked about the history on this installation. Run by ``manage.py check_audit_history``.

It finds a missing rule, an event somebody edited through the product's own code before the rules existed, and removed events on
SQLite, where event numbers have no gaps. It cannot find a careful change by somebody who controls the computer.
"""
from __future__ import annotations

from datetime import timedelta

from django.db import connections, router
from django.db.models import Count, F, Max, Min

from modelanvil.core.audit_protection import RESOURCE, missing_rules
from modelanvil.core.models import AuditEvent


def check_history(tenant_id=None) -> dict:
    """Facts about the whole history, or one workspace's. ``ok`` is false when something needs a person's attention."""
    connection = connections[router.db_for_read(AuditEvent)]
    events = AuditEvent.all_objects.order_by()
    chosen = events if tenant_id is None else events.filter(tenant_id=tenant_id)
    facts = chosen.aggregate(events=Count('pk'), first=Min('created_at'), last=Max('created_at'))
    # Written once, so the two times are moments apart. The database refuses changes now, but not before this rule was added.
    changed = chosen.filter(updated_at__gt=F('created_at') + timedelta(minutes=1)).count()
    removed = sum(row.get('removed', 0) for row in events.filter(resource_type=RESOURCE).values_list('input_snapshot', flat=True))
    unexplained = None
    if connection.vendor == 'sqlite' and tenant_id is None:
        with connection.cursor() as cursor:
            cursor.execute('SELECT seq FROM sqlite_sequence WHERE name = %s', [AuditEvent._meta.db_table])
            row = cursor.fetchone()
        unexplained = max(0, (row[0] if row else 0) - facts['events'] - removed)
    missing = missing_rules(connection)
    return {**facts, 'without_who_acted': chosen.filter(actor_type='', actor_id=None).count(), 'changed': changed,
            'removed_by_retention': removed, 'missing_numbers': unexplained, 'missing_rules': missing,
            'ok': not (missing or changed or unexplained)}
