"""Print the running ModelAnvil version and whether a newer release is out."""
import json

from django.core.management.base import BaseCommand

from modelanvil.version import update_status


class Command(BaseCommand):
    help = 'Show the running ModelAnvil version and whether a newer release is published.'

    def add_arguments(self, parser):
        parser.add_argument('--json', dest='as_json', action='store_true', help='Print the full result as JSON.')

    def handle(self, *args, as_json=False, **options):
        status = update_status(force=True)
        if as_json:
            self.stdout.write(json.dumps(status, indent=2, default=str))
            return
        self.stdout.write(f"ModelAnvil {status['current']}")
        if status['update_available']:
            self.stdout.write(f"A newer release is out: {status['latest']}. {status['release_url']}")
        elif status.get('checked'):
            self.stdout.write('You have the newest release.')
        else:
            self.stdout.write(f"Couldn't check for updates ({status.get('reason')}). Releases: {status['releases_url']}")

