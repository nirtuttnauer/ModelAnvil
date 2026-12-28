"""Restore a backup into a new folder. The workspace in use is never written to."""
from __future__ import annotations

import json
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from modelanvil.ops.workspace_backup import BackupError, console
from modelanvil.ops.workspace_backup.restore import restore_into


class Command(BaseCommand):
    help = ('Restore a backup into a new folder, upgrade it for this version and stop what was running. The current workspace is '
            'not changed: start ModelAnvil with MODELANVIL_HOME set to the new folder to use it. ' + console.EXIT_CODES)

    def add_arguments(self, parser):
        parser.add_argument('folder', type=Path, help='The backup folder.')
        parser.add_argument('--into', type=Path, required=True, help='A folder that does not exist yet.')
        parser.add_argument('--backup', help='The name of one backup. Defaults to the newest.')
        console.add_password_arguments(parser)
        parser.add_argument('--json', action='store_true', help='Print the result as JSON.')

    def handle(self, *args, **options):
        password = console.read_password(options)
        self.stderr.style_func = None
        target = options['into'].expanduser().absolute()
        try:
            report = restore_into(target, options['folder'].expanduser().absolute(), options['backup'], password=password,
                                  progress=console.Progress(self.stderr, quiet=options['verbosity'] == 0))
        except BackupError as error:
            raise console.failure(error) from None
        except KeyboardInterrupt:
            raise CommandError('Stopped. The new folder was removed.', returncode=console.STOPPED) from None
        if options['json']:
            self.stdout.write(json.dumps(report, indent=2, sort_keys=True))
            return
        held = ', '.join(f'{count} {name.replace("_", " ")}' for name, count in report['summary'].items() if count) or 'an empty workspace'
        self.stdout.write(self.style.SUCCESS(f'Backup {report["backup_id"]} is restored in {target}: {held}.'))
        for name in report['stopped']['builds']:
            self.stdout.write(f'  Stopped, carry it on from its page: build {name}')
        for name in report['stopped']['jobs']:
            self.stdout.write(f'  Stopped: job {name}')
        for item in report['reconnect']:
            self.stdout.write(f'  Connect again: {item["kind"]} {item["name"]}'.rstrip())
        for name in report['rented_computers']:
            self.stdout.write(self.style.WARNING(f'  Still rented when the backup was made, check it at its provider: {name}'))
        self.stdout.write(f'Your current workspace was not changed. To use the restored one, start ModelAnvil with MODELANVIL_HOME={target}')
