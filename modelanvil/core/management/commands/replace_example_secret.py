"""Move saved connections off a secret published in the source code, onto this installation's own.

Local installations used to run with an example secret from the repository, and saved credentials were encrypted
with it. Those example values are public, so this command can open what they sealed and seal it again. It changes
nothing that already opens with the current secret, so it is safe to run on every start and after an interruption.
"""
from collections import Counter

from django.conf import settings
from django.core.management.base import BaseCommand

from modelanvil.core import change_key
from modelanvil.core.installation_secrets import PUBLIC_DEFAULTS


def earlier_materials():
    materials = sorted(PUBLIC_DEFAULTS)
    # OpenCode keys had a random file of their own while the main secret was an example value.
    try:
        materials.append((settings.MODELANVIL_HOME / 'storage' / 'opencode-sealing-key').read_text().strip())
    except OSError:
        pass
    return [material for material in materials if material]


class Command(BaseCommand):
    help = "Re-encrypt saved connections that were protected with an example secret from the source code."

    def add_arguments(self, parser):
        parser.add_argument('--dry-run', action='store_true', help='Only say what would change.')

    def handle(self, *args, dry_run=False, **options):
        found = change_key.reseal(earlier_materials(), dry_run=dry_run, keep=True)
        moved, lost = (Counter(row['kind'] for row in found if row['result'] in results)
                       for results in ((change_key.MOVED,), (change_key.FAILED, change_key.BUSY)))
        for name, count in sorted(moved.items()):
            self.stdout.write(f'{name}: {count} {"would be " if dry_run else ""}re-encrypted with this installation\'s own secret.')
        if moved:
            self.stdout.write(self.style.WARNING(
                'These credentials were protected with a value anyone can read in the source code. If someone else could '
                'copy this database or a backup of it, replace them at the service they belong to.'))
        for name, count in sorted(lost.items()):
            self.stdout.write(self.style.WARNING(
                f'{name}: {count} could not be read with this installation\'s secret. Connect again in Settings, '
                'or start with the secret that was used before.'))
        if not moved and not lost:
            self.stdout.write('Saved connections already use this installation\'s own secret.')
