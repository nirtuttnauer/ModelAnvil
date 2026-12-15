"""Management command to import and optionally verify a portable workspace archive (#299)."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError

from modelanvil.ops.workspace_archive import (
    WorkspaceArchiveError,
    import_workspace_archive,
    verify_workspace_restore,
)


class Command(BaseCommand):
    help = "Import a portable ModelAnvil workspace archive (.tar.gz) with pre-write validation."

    def add_arguments(self, parser):
        parser.add_argument("archive", help="Source .tar.gz archive path.")
        parser.add_argument("--storage-dir", default=None, help="Optional artifact storage destination directory.")
        parser.add_argument("--verify", action="store_true", help="Re-verify counts and hashes after import.")

    def handle(self, *args, **options):
        try:
            manifest = import_workspace_archive(options["archive"], storage_dir=options["storage_dir"])
            result = {"imported": manifest}
            if options["verify"]:
                result["verification"] = verify_workspace_restore(
                    options["archive"], storage_dir=options["storage_dir"]
                )
        except WorkspaceArchiveError as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(json.dumps(result, indent=2, sort_keys=True))
