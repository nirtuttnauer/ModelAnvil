"""Say whether the history on this installation is protected and complete, as far as that can be known."""
import json

from django.core.management.base import BaseCommand, CommandError

from modelanvil.ops.audit_verification import check_history

NEEDS = {
    'missing_rules': 'The database does not refuse changes to events. Run "manage.py migrate" to put the rules back.',
    'changed': 'events were changed after they were written.',
    'missing_numbers': 'events are missing, and no retention event says why.',
}


class Command(BaseCommand):
    help = ('Check the history: whether the database refuses changes, and whether events were changed or are missing. '
            'It cannot prove that somebody who controls this computer changed nothing.')

    def add_arguments(self, parser):
        parser.add_argument('--json', action='store_true', help='Print the result for a script.')

    def handle(self, *args, **options):
        found = check_history()
        if options['json']:
            self.stdout.write(json.dumps(found, default=str))
        else:
            span = f' from {found["first"]:%Y-%m-%d} to {found["last"]:%Y-%m-%d}' if found['events'] else ''
            self.stdout.write(f'{found["events"]} events{span}. {found["without_who_acted"]} from before names were kept. '
                              f'{found["removed_by_retention"]} removed by retention.')
        if not found['ok']:
            problems = [NEEDS['missing_rules']] if found['missing_rules'] else []
            problems += [f'{found[key]} {NEEDS[key]}' for key in ('changed', 'missing_numbers') if found[key]]
            raise CommandError(' '.join(problems))
        if not options['json']:
            self.stdout.write('The database refuses changes to them, and no change or gap was found.')
