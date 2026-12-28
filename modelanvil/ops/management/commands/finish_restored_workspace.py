"""The last step of a restore: upgrade the restored database and clear what belonged to the other computer.

``restore_workspace`` runs this in a process of its own, with MODELANVIL_HOME set to the new folder.
"""
from __future__ import annotations

import json
from pathlib import Path

from django.conf import settings
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError

from modelanvil.ops.workspace_backup.store import PARTIAL


class Command(BaseCommand):
    help = 'Internal: used by restore_workspace on the copy it is building.'
    requires_migrations_checks = False

    def add_arguments(self, parser):
        parser.add_argument('--desktop', action='store_true')

    def handle(self, *args, **options):
        # It stops jobs and removes pairings, so it must never run on a workspace somebody uses.
        if not Path(settings.MODELANVIL_HOME).name.startswith(PARTIAL):
            raise CommandError('This command only works on a workspace that restore_workspace is building.')
        call_command('migrate', interactive=False, verbosity=0)
        from modelanvil.ops.workspace_backup.settle import settle
        self.stdout.write(json.dumps(settle(desktop=options['desktop'])))
