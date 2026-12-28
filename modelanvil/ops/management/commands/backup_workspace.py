"""Back up the whole workspace into a folder: database, trained models and every other stored file."""
from __future__ import annotations

import json
import time
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from modelanvil.ops.workspace_backup import BackupError, console
from modelanvil.ops.workspace_backup.create import create_backup


class Command(BaseCommand):
    help = ('Back up the whole workspace into a folder. It works while ModelAnvil is in use, and a later backup into the '
            'same folder copies only new files. Without a password, saved sign-ins are left out. '
            'There is no command yet that restores a backup. ' + console.EXIT_CODES)

    def add_arguments(self, parser):
        parser.add_argument('folder', type=Path, help='An empty or new folder, or the folder of an earlier backup.')
        console.add_password_arguments(parser)
        parser.add_argument('--json', action='store_true', help='Print the result as JSON.')

    def handle(self, *args, **options):
        password = console.read_password(options, new=True)
        progress = console.Progress(self.stderr, quiet=options['verbosity'] == 0)
        # Progress is not an error, so it is not printed in red.
        self.stderr.style_func = None
        try:
            result = create_backup(options['folder'].expanduser().absolute(), password=password, progress=progress)
        except BackupError as error:
            raise console.failure(error) from None
        except KeyboardInterrupt:
            raise CommandError('Stopped. Files that were already copied are used again next time.', returncode=console.STOPPED) from None
        if options['json']:
            self.stdout.write(json.dumps(result, indent=2, sort_keys=True))
            return
        self.report(result)

    def report(self, result: dict) -> None:
        made = time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(result['created_at']))
        held = ', '.join(f'{count} {name.replace("_", " ")}' for name, count in result['summary'].items() if count) or 'an empty workspace'
        self.stdout.write(self.style.SUCCESS(f'Backup {result["backup_id"]} is complete ({made}, {result["seconds"]} s).'))
        self.stdout.write(f'It holds {held}: {result["files"]} stored files, {console.size(result["bytes"])}.')
        self.stdout.write(f'Copied {console.size(result["copied_bytes"])}; {result["reused_files"]} files were already in the folder.')
        if result['repaired_files']:
            self.stdout.write(self.style.WARNING(f'{result["repaired_files"]} stored files in the folder were damaged and have been copied again. '
                                                 'Check the disk that holds the folder.'))
        self.stdout.write('This version can\'t restore a backup yet, so keep the original too.')
        left_out = result['not_included']
        if left_out['secret_key']:
            self.stdout.write(self.style.WARNING(
                'This backup has no password. Anyone who can open the folder can read it. The secret key is not included, so '
                'saved sign-ins do not work after a restore.'))
        for connection in result['reconnect']:
            self.stdout.write(f'  Connect again after a restore: {connection["kind"]} {connection["name"]}'.rstrip())
        for job in left_out['running_jobs']:
            self.stdout.write(f'  Not included, still {job["status"]}: job {job["name"]}')
        for build in left_out['running_builds']:
            self.stdout.write(f'  Not finished in this backup: build {build["name"]} ({build["step"]})')
