"""Management command to export a portable, secret-free workspace archive (#299)."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand

from modelanvil.ops.workspace_archive import export_workspace_archive


class Command(BaseCommand):
    help = "Export a portable, versioned ModelAnvil workspace archive (.tar.gz) without secrets."

    def add_arguments(self, parser):
        parser.add_argument("output", help="Destination .tar.gz archive path.")
        parser.add_argument("--storage-dir", default=None, help="Optional artifact storage directory to include.")

    def handle(self, *args, **options):
        manifest = export_workspace_archive(options["output"], storage_dir=options["storage_dir"])
        self.stdout.write(json.dumps(manifest, indent=2, sort_keys=True))
