"""Git-backed workspace collaboration: export, commit, push and re-import."""
from __future__ import annotations

import json
import subprocess
import tempfile
from io import StringIO
from pathlib import Path

from django.core.management import call_command
from django.test import TestCase

from modelanvil.annotation.models import LabelSchema
from modelanvil.identity.models import Project, Team, Tenant
from modelanvil.ops.workspace_archive import validate_workspace_archive


class WorkspaceGitSyncTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug="git-sync", name="Git sync")
        self.team = Team.objects.create(tenant_id=self.tenant.pk, slug="team", name="Team")
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=self.team, slug="project", name="Project")
        self.schema = LabelSchema.objects.create(tenant_id=self.tenant.pk, name="Portable Sentiment",
                                                 kind=LabelSchema.Kind.CLASSIFICATION, classes=["positive", "negative"])

    def git(self, directory, *args):
        result = subprocess.run(["git", "-C", str(directory), *args], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def sync(self, *args):
        out = StringIO()
        call_command("sync_workspace_git", *args, stdout=out)
        return json.loads(out.getvalue())

    def test_export_commit_push_and_no_commit_without_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            remote, worktree = root / "remote.git", root / "workspace"
            subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
            first = self.sync(str(worktree), "--remote-url", str(remote), "--push", "--branch", "main")
            self.assertEqual(first["state"], "committed")
            self.assertTrue(first["pushed"])
            self.assertEqual(first["branch"], "main")
            self.assertIn("annotation.labelschema", first["entities"])
            self.assertTrue((worktree / "modelanvil-workspace.tar.gz").is_file())
            self.assertTrue((worktree / "modelanvil-workspace.json").is_file())
            commits = self.git(remote, "log", "--format=%H", "main").split()
            self.assertEqual(commits, [first["commit"]])

            again = self.sync(str(worktree), "--push", "--branch", "main")
            self.assertEqual(again["state"], "up_to_date")
            self.assertEqual(again["commit"], first["commit"])
            self.assertEqual(self.git(remote, "log", "--format=%H", "main").split(), [first["commit"]])

            LabelSchema.objects.create(tenant_id=self.tenant.pk, name="Second schema",
                                       kind=LabelSchema.Kind.CLASSIFICATION, classes=["yes", "no"])
            changed = self.sync(str(worktree), "--push", "--branch", "main")
            self.assertEqual(changed["state"], "committed")
            self.assertNotEqual(changed["commit"], first["commit"])
            self.assertEqual(len(self.git(remote, "log", "--format=%H", "main").split()), 2)

            # The committed snapshot is a valid, restorable workspace archive.
            verification, _records, _files = validate_workspace_archive(worktree.resolve() / "modelanvil-workspace.tar.gz")
            self.assertEqual(verification["entity_counts"]["annotation.labelschema"], 2)

    def test_a_plain_directory_becomes_a_repository(self):
        with tempfile.TemporaryDirectory() as temp:
            worktree = Path(temp) / "fresh"
            result = self.sync(str(worktree), "--message", "first snapshot")
            self.assertEqual(result["state"], "committed")
            self.assertTrue((worktree / ".git").is_dir())
            self.assertEqual(self.git(worktree, "log", "--format=%s").strip(), "first snapshot")
