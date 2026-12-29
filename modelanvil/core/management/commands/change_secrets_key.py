"""Change the key that saved connections are protected with. Every connection keeps working."""
import json

from django.core.management.base import BaseCommand, CommandError

from modelanvil.core import change_key

STEPS = (
    'This installation\'s keys come from its settings, so this command cannot replace them by itself:\n'
    '  1. Set MODELANVIL_SECRETS_KEY to a new value. Set MODELANVIL_OLD_SECRETS_KEYS to the value in use now\n'
    '     (the old MODELANVIL_SECRETS_KEY, or DJANGO_SECRET_KEY if there was none).\n'
    '  2. Restart every service, then run this command again.\n'
    '  3. When it says the old key is no longer needed, remove MODELANVIL_OLD_SECRETS_KEYS.\n'
    'A server installed with deploy/selfhost/modelanvil.py does all of this with "modelanvil.py change-key".')


class Command(BaseCommand):
    help = ('Give saved connections a new key. It says for each connection whether it moved, and can be run again if it was stopped. '
            'Keys and saved values are never shown.')

    def add_arguments(self, parser):
        parser.add_argument('--dry-run', action='store_true', help='Only say what would happen.')
        parser.add_argument('--new-passport-identity', action='store_true',
                            help='Also sign model passports with a new key, for when the old one may have leaked. Passports made before stay valid '
                                 'but show the earlier identity.')
        parser.add_argument('--json', action='store_true', help='Print the result for a script.')

    def handle(self, *args, dry_run=False, new_passport_identity=False, **options):
        from django.conf import settings
        try:
            report = change_key.change(dry_run=dry_run, identity=new_passport_identity)
        except (ValueError, change_key.ChangeRunning) as exc:
            raise CommandError(str(exc)) from None
        if options['json']:
            self.stdout.write(json.dumps(report.as_json()))
        else:
            self.tell(report)
            if not report.own_keys and not settings.MODELANVIL_OLD_SECRETS_KEYS and not report.count(change_key.MOVED):
                self.stdout.write(STEPS)
        if not dry_run and not report.finished and not options['json']:  # a script reads "finished"
            raise CommandError('Some connections were in use and still need the old key. Run the same command again.')

    def tell(self, report):
        words = {'moved': 'Would move' if report.dry_run else 'Moved', 'current': 'Uses the current key', 'busy': 'In use, not moved yet',
                 'failed': 'Failed: no key of this installation opens it. Connect it again in Settings'}
        for row in report.connections:
            word = 'Failed for now: still saved under an old example secret' if row.get('example') else words[row['result']]
            self.stdout.write(f'{word}: {row["kind"]}' + (f' "{row["name"]}"' if row['name'] else ''))
        self.stdout.write(f'{len(report.connections)} saved connections: {report.count("moved")} {"would move" if report.dry_run else "moved"}, '
                          f'{report.count("current")} already on the current key, {report.count("failed")} failed.')
        if any(row.get('example') for row in report.connections):
            self.stdout.write('Run "python manage.py replace_example_secret" to move the connections saved under the example secret. '
                              'They work again after that, so nobody has to connect them again.')
        if report.identity:
            self.stdout.write(f'Passports are now signed as {report.identity["to"]}. Before, it was {report.identity["from"]}.')
        if report.restart:
            self.stdout.write('This installation has a new key and a new main secret. Restart ModelAnvil now to use them everywhere.')
        elif report.finished and not report.dry_run:
            self.stdout.write('The old key is no longer needed.')
