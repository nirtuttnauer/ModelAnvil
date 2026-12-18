"""Version a portable workspace snapshot in a git working tree, and optionally push it.

Team collaboration without a shared database: export the workspace archive into a
git repository your team already controls, commit it when its content changes, and
push. Another installation imports the archive with ``import_workspace``.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from modelanvil.ops.workspace_archive import WorkspaceArchiveError, export_workspace_archive

ARCHIVE_NAME = "modelanvil-workspace.tar.gz"
MANIFEST_NAME = "modelanvil-workspace.json"


class Command(BaseCommand):
    help = "Export the workspace into a git working tree, commit changes and optionally push."

    def add_arguments(self, parser):
        parser.add_argument("directory", help="Git working tree that holds the workspace snapshot.")
        parser.add_argument("--message", default=None, help="Commit message.")
        parser.add_argument("--remote-url", default=None, help="Add or update the origin remote.")
        parser.add_argument("--branch", default=None, help="Branch to commit to (created when missing).")
        parser.add_argument("--push", action="store_true", help="Push the commit to origin.")
        parser.add_argument("--storage-dir", default=None, help="Optional artifact storage directory to include.")

    def git(self, directory, *args, check=True):
        result = subprocess.run(["git", "-C", str(directory), *args], capture_output=True, text=True)
        if check and result.returncode:
            raise CommandError(f"git {' '.join(args)} failed: {result.stderr.strip() or result.stdout.strip()}")
        return result

    def handle(self, *args, **options):
        # Resolve first: the archive writer refuses a parent that traverses a symlink
        # (for example macOS's /var -> /private/var).
        directory = Path(options["directory"]).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / ".git").exists():
            self.git(directory, "init")
        if options["branch"]:
            branch = options["branch"]
            if self.git(directory, "rev-parse", "--verify", branch, check=False).returncode == 0:
                self.git(directory, "checkout", branch)
            else:
                self.git(directory, "checkout", "-b", branch)
        if options["remote_url"]:
            remotes = self.git(directory, "remote").stdout.split()
            if "origin" in remotes:
                self.git(directory, "remote", "set-url", "origin", options["remote_url"])
            else:
                self.git(directory, "remote", "add", "origin", options["remote_url"])
        # Keep the operator's identity; fill a local default only when git has none.
        if self.git(directory, "config", "user.email", check=False).returncode:
            self.git(directory, "config", "user.email", "modelanvil@localhost")
        if self.git(directory, "config", "user.name", check=False).returncode:
            self.git(directory, "config", "user.name", "ModelAnvil")

        staging = directory / f".{ARCHIVE_NAME}.{os.getpid()}.tmp"
        try:
            manifest = export_workspace_archive(staging, storage_dir=options["storage_dir"])
        except WorkspaceArchiveError as exc:
            staging.unlink(missing_ok=True)
            raise CommandError(str(exc)) from exc
        # The manifest's created_at and the gzip header timestamp change every export;
        # everything else identifies the workspace content, so unchanged content makes
        # no commit.
        def stable(value):
            return {key: item for key, item in (value or {}).items() if key != "created_at"}

        previous = None
        if (directory / MANIFEST_NAME).is_file():
            try:
                previous = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous = None
        if previous is not None and stable(previous) == stable(manifest):
            staging.unlink(missing_ok=True)
            current = self.git(directory, "rev-parse", "HEAD", check=False).stdout.strip() or None
            self.stdout.write(json.dumps({"state": "up_to_date", "directory": str(directory), "commit": current}, sort_keys=True))
            return
        os.replace(staging, directory / ARCHIVE_NAME)
        (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.git(directory, "add", "--", ARCHIVE_NAME, MANIFEST_NAME)
        if self.git(directory, "diff", "--cached", "--quiet", check=False).returncode == 0:
            self.stdout.write(json.dumps({"state": "up_to_date", "directory": str(directory)}, sort_keys=True))
            return
        message = options["message"] or f"ModelAnvil workspace snapshot {datetime.now(timezone.utc).isoformat(timespec='seconds')}"
        self.git(directory, "commit", "-m", message)
        commit = self.git(directory, "rev-parse", "HEAD").stdout.strip()
        branch = self.git(directory, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() or "HEAD"
        pushed = False
        if options["push"]:
            self.git(directory, "push", "-u", "origin", branch)
            pushed = True
        self.stdout.write(json.dumps({"state": "committed", "directory": str(directory), "commit": commit,
                                      "branch": branch, "pushed": pushed, "entities": manifest.get("entity_counts"),
                                      "files": [ARCHIVE_NAME, MANIFEST_NAME]}, indent=2, sort_keys=True))
