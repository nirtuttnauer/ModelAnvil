"""Read a whole backup and say whether it can be restored here. Changes nothing."""
from __future__ import annotations

import json
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from modelanvil.ops.workspace_backup import BackupError, console
from modelanvil.ops.workspace_backup.check import check_backup


class Command(BaseCommand):
    help = 'Read a whole backup and say whether it can be restored here. It changes nothing. ' + console.EXIT_CODES

    def add_arguments(self, parser):
        parser.add_argument('folder', type=Path, help='The backup folder.')
        parser.add_argument('--backup', help='The name of one backup. Defaults to the newest.')
        console.add_password_arguments(parser)
        parser.add_argument('--json', action='store_true', help='Print the result as JSON.')

    def handle(self, *args, **options):
        password = console.read_password(options)
        self.stderr.style_func = None
        try:
            result = check_backup(options['folder'].expanduser().absolute(), options['backup'], password=password,
                                  progress=console.Progress(self.stderr, quiet=options['verbosity'] == 0))
        except BackupError as error:
            raise console.failure(error) from None
        except KeyboardInterrupt:
            raise CommandError('Stopped.', returncode=console.STOPPED) from None
        if options['json']:
            self.stdout.write(json.dumps(result, indent=2, sort_keys=True))
            return
        self.stdout.write(self.style.SUCCESS(f'Backup {result["backup_id"]} is complete and undamaged.'))
        self.stdout.write(f'It was made by ModelAnvil {result["app_version"]} and holds {result["files"]} stored files, {console.size(result["bytes"])}.')
