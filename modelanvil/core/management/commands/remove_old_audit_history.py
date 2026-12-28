"""The one way to remove events from the history: the old ones, all of them up to a date, with an event that says so."""
from datetime import datetime
from uuid import UUID

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from modelanvil.core.audit_protection import KEEP_AT_LEAST, remove_before


class Command(BaseCommand):
    help = (f'Preview how many events are older than a date. Use --apply to remove them; an event then says how many and why. '
            f'The last {KEEP_AT_LEAST.days} days always stay.')

    def add_arguments(self, parser):
        parser.add_argument('--before', required=True, metavar='YYYY-MM-DD', help='Remove events from before this day.')
        parser.add_argument('--workspace', metavar='ID', help='Only this workspace, also one that was deleted.')
        parser.add_argument('--reason', default='Old events were removed with the retention command on this computer')
        parser.add_argument('--apply', action='store_true')

    def handle(self, *args, **options):
        try:
            before = timezone.make_aware(datetime.strptime(options['before'], '%Y-%m-%d'))
            workspace = UUID(options['workspace']) if options['workspace'] else None
        except ValueError:
            raise CommandError('Write --before like 2027-01-31, and --workspace as the id of a workspace.') from None
        try:
            counts = remove_before(before, reason=options['reason'], tenant_id=workspace, apply=options['apply'])
        except ValueError as exc:
            raise CommandError(str(exc)) from None
        for tenant, count in sorted(counts.items(), key=str):
            self.stdout.write(f'Workspace {tenant}: {count} events')
        total = sum(counts.values())
        self.stdout.write(f'Removed {total} events from before {options["before"]}.' if options['apply']
                          else f'{total} events are from before {options["before"]}. Nothing was removed; add --apply to remove them.')
