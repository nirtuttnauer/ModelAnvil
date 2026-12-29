"""Saved events stay as they were written, and only the retention route removes old ones."""
import json
from datetime import timedelta
from io import StringIO

from django.core.management import CommandError, call_command
from django.db import DatabaseError, connection, transaction
from django.db.models.deletion import Collector
from django.test import TestCase, TransactionTestCase, tag
from django.utils import timezone

from modelanvil.core.audit_protection import (EVENTS, HistoryProtected, install_rules, missing_rules, remove_before,
                                              remove_rules)
from modelanvil.core.ids import uuid7
from modelanvil.core.models import AuditEvent, AuditRetention, record_system_audit
from modelanvil.identity.models import Project, Team, Tenant


def event(tenant, days=0, **fields):
    at = timezone.now() - timedelta(days=days)
    return AuditEvent.all_objects.create(tenant_id=tenant, action='update', resource_type='project_privacy', created_at=at, **fields)


class HistoryCase:
    def setUp(self):
        self.tenant = Tenant.objects.create(slug='history', name='History')

    def contents(self):
        return list(AuditEvent.all_objects.order_by('pk').values('pk', 'action', 'result', 'input_snapshot', 'updated_at'))


class ModelTests(HistoryCase, TestCase):
    """The product's own code."""

    def refused(self, *attempts):
        before = self.contents()
        for name, attempt in attempts:
            with self.subTest(name), self.assertRaises(HistoryProtected), transaction.atomic():
                attempt()
            self.assertEqual(self.contents(), before)

    def test_no_change_reaches_a_saved_event(self):
        saved = event(self.tenant.pk)
        saved.action = 'forged'
        read = AuditEvent.all_objects.get(pk=saved.pk)
        self.refused(
            ('save', saved.save), ('save some fields', lambda: saved.save(update_fields=['action'])), ('save after reading', read.save),
            ('update', lambda: AuditEvent.all_objects.filter(pk=saved.pk).update(action='forged')),
            ('update through the scoped manager', lambda: AuditEvent.objects.update(action='forged')),
            ('update nothing', lambda: AuditEvent.all_objects.none().update(action='forged')),
            ('bulk update', lambda: AuditEvent.all_objects.bulk_update([saved], ['action'])),
            ('update or create', lambda: AuditEvent.all_objects.update_or_create(pk=saved.pk, defaults={'action': 'forged'})),
            ('bulk create over it', lambda: AuditEvent.all_objects.bulk_create([saved], update_conflicts=True, update_fields=['action'], unique_fields=['id'])),
        )

    def test_no_removal_reaches_a_saved_event(self):
        saved = event(self.tenant.pk)

        def cascade():
            collector = Collector(using='default')
            collector.collect([saved])
            collector.delete()
        self.refused(('delete', saved.delete), ('bulk delete', AuditEvent.all_objects.filter(pk=saved.pk).delete),
                     ('scoped bulk delete', AuditEvent.objects.all().delete), ('raw delete', lambda: AuditEvent.all_objects.all()._raw_delete('default')),
                     ('cascade', cascade))

    def test_an_event_with_the_id_of_a_saved_one_does_not_replace_it(self):
        saved = event(self.tenant.pk)
        before = self.contents()
        with self.assertRaises(DatabaseError), transaction.atomic():
            AuditEvent(pk=saved.pk, tenant_id=self.tenant.pk, action='forged', resource_type='x').save()
        self.assertEqual(self.contents(), before)

    def test_deleting_a_workspace_and_its_project_keeps_their_history(self):
        team = Team.objects.create(tenant_id=self.tenant.pk, slug='team', name='Team')
        project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='p', name='P')
        event(self.tenant.pk, project_id=project.pk)
        before = self.contents()
        project.delete()
        team.delete()
        self.tenant.delete()
        self.assertFalse(Tenant.objects.filter(slug='history').exists())
        self.assertEqual(self.contents(), before)


class DatabaseTests(HistoryCase, TestCase):
    """SQL written by hand, on whichever database runs the tests."""

    def refused(self, statement, params=()):
        with self.assertRaisesMessage(DatabaseError, 'Events in the history cannot be changed or removed.'), transaction.atomic(), connection.cursor() as cursor:
            cursor.execute(statement, params)

    def test_direct_statements_fail(self):
        saved = event(self.tenant.pk)
        before = self.contents()
        self.refused(f"UPDATE {EVENTS} SET action = 'forged'")
        self.refused(f"UPDATE {EVENTS} SET action = 'forged' WHERE id = %s", [saved.pk])
        self.refused(f'DELETE FROM {EVENTS}')
        if connection.vendor == 'postgresql':
            self.refused(f'TRUNCATE {EVENTS}')
        else:
            columns = ', '.join(column.name for column in connection.introspection.get_table_description(connection.cursor(), EVENTS))
            self.refused(f'INSERT OR REPLACE INTO {EVENTS} ({columns}) SELECT {columns} FROM {EVENTS}')
        self.assertEqual(self.contents(), before)

    def test_the_rules_are_there_after_every_migration_and_can_be_put_back(self):
        self.assertEqual(missing_rules(connection), [])
        remove_rules(connection)
        self.assertNotEqual(missing_rules(connection), [])
        call_command('migrate', verbosity=0)  # nothing to migrate, as on every start of the desktop app
        self.assertEqual(missing_rules(connection), [])
        install_rules(connection)  # installing twice is fine
        self.assertEqual(missing_rules(connection), [])


@tag('pg')
class PostgresTests(DatabaseTests):
    """The same statements in the job that has PostgreSQL."""

    def test_the_statements_ran_on_postgresql(self):
        self.assertEqual(connection.vendor, 'postgresql')


class MigrationTests(TransactionTestCase):
    def test_the_migration_can_be_undone_and_applied_again(self):
        event(uuid7())
        self.addCleanup(call_command, 'migrate', 'core', verbosity=0)
        call_command('migrate', 'core', '0010', verbosity=0)
        with connection.cursor() as cursor:
            cursor.execute(f"UPDATE {EVENTS} SET action = 'edited'")
            self.assertEqual(cursor.rowcount, 1)
        call_command('migrate', 'core', verbosity=0)
        self.assertEqual(missing_rules(connection), [])
        with self.assertRaises(DatabaseError), connection.cursor() as cursor:
            cursor.execute(f"UPDATE {EVENTS} SET action = 'forged'")


@tag('pg')
class PostgresMigrationTests(MigrationTests):
    pass


class RetentionTests(HistoryCase, TestCase):
    def setUp(self):
        super().setUp()
        self.other = uuid7()  # a workspace that no longer exists
        event(self.tenant.pk, 400)
        event(self.tenant.pk, 200)
        event(self.other, 400)
        event(self.tenant.pk)
        self.year_ago = timezone.now() - timedelta(days=365)

    def run_command(self, *args):
        out = StringIO()
        call_command('remove_old_audit_history', *args, stdout=out)
        return out.getvalue()

    def test_old_events_leave_and_an_event_says_so(self):
        self.assertEqual(remove_before(self.year_ago, reason='Yearly cleanup', apply=True), {self.tenant.pk: 1, self.other: 1})
        self.assertEqual(AuditEvent.all_objects.filter(created_at__lt=self.year_ago).count(), 0)
        for tenant in (self.tenant.pk, self.other):
            told = AuditEvent.all_objects.get(tenant_id=tenant, resource_type='audit_history')
            self.assertEqual((told.actor_type, told.system_reason, told.input_snapshot),
                             ('system', 'Yearly cleanup', {'removed': 1, 'before': self.year_ago.isoformat()}))
        self.assertFalse(AuditRetention.objects.exists())
        with self.assertRaises(DatabaseError), transaction.atomic(), connection.cursor() as cursor:
            cursor.execute(f'DELETE FROM {EVENTS}')  # the way out is closed again

    def test_one_workspace_only(self):
        self.assertEqual(remove_before(self.year_ago, reason='Asked for', tenant_id=self.other, apply=True), {self.other: 1})
        self.assertEqual(AuditEvent.all_objects.filter(tenant_id=self.tenant.pk).count(), 3)

    def test_the_events_about_retention_and_the_last_month_stay(self):
        for action, resource in (('audit_history.retention', 'audit_history'), ('passport.identity_change', 'passport_identity')):
            AuditEvent.all_objects.create(tenant_id=self.tenant.pk, action=action, resource_type=resource, created_at=timezone.now() - timedelta(days=900))
        self.assertEqual(remove_before(self.year_ago, reason='Again'), {self.tenant.pk: 1, self.other: 1})
        with self.assertRaisesMessage(ValueError, 'The last 30 days of the history always stay.'):
            remove_before(timezone.now() - timedelta(days=29), reason='Too soon', apply=True)

    def test_a_failure_removes_nothing(self):
        with self.assertRaises(ValueError), transaction.atomic():
            remove_before(self.year_ago, reason=' ', apply=True)
        self.assertEqual(AuditEvent.all_objects.count(), 4)
        self.assertFalse(AuditRetention.objects.exists())

    def test_the_command_previews_first(self):
        day = self.year_ago.strftime('%Y-%m-%d')
        self.assertIn('2 events are from before', self.run_command('--before', day))
        self.assertEqual(AuditEvent.all_objects.count(), 4)
        self.assertIn('Removed 2 events', self.run_command('--before', day, '--apply'))
        for wrong in (['--before', 'soon'], ['--before', day, '--workspace', 'mine'], ['--before', timezone.now().strftime('%Y-%m-%d')]):
            with self.assertRaises(CommandError):
                self.run_command(*wrong)


class CheckTests(TransactionTestCase):
    """The command an owner runs. Real transactions, so that numbers count from what was really saved."""

    def check(self):
        out = StringIO()
        try:
            call_command('check_audit_history', '--json', stdout=out)
        except CommandError as exc:
            return json.loads(out.getvalue()), str(exc)
        return json.loads(out.getvalue()), ''

    def tamper(self, statement):
        remove_rules(connection)
        with connection.cursor() as cursor:
            cursor.execute(statement)

    def setUp(self):
        self.tenant = uuid7()
        with connection.cursor() as cursor:
            cursor.execute('DELETE FROM sqlite_sequence WHERE name = %s', [EVENTS])
        for _ in range(3):
            record_system_audit('update', 'project_privacy', reason='Test', tenant_id=self.tenant)

    def test_an_untouched_history_passes(self):
        found, problem = self.check()
        self.assertEqual((found['ok'], found['events'], found['missing_numbers'], problem), (True, 3, 0, ''))
        out = StringIO()
        call_command('check_audit_history', stdout=out)
        self.assertIn('The database refuses changes', out.getvalue())

    def test_retention_explains_what_is_missing(self):
        old = timezone.now() - timedelta(days=60)
        AuditEvent.all_objects.create(tenant_id=self.tenant, action='a', resource_type='b', created_at=old, actor_type='system')
        remove_before(old + timedelta(days=1), reason='Test', apply=True)
        found, problem = self.check()
        self.assertEqual((found['removed_by_retention'], found['missing_numbers'], problem), (1, 0, ''))

    def test_missing_rules_and_missing_events_are_reported(self):
        self.tamper(f'DELETE FROM {EVENTS} WHERE id = (SELECT MIN(id) FROM {EVENTS})')
        found, problem = self.check()
        self.assertEqual(found['missing_numbers'], 1)
        self.assertIn('The database does not refuse changes', problem)
        self.assertIn('1 events are missing', problem)
        install_rules(connection)
        self.assertNotIn('does not refuse', self.check()[1])
