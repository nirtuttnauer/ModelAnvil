"""Workspaces made by published versions, upgraded with this version's code. Nothing in them may get lost.

The samples in ``testdata/releases`` were made by the released code itself (scripts/upgrade_sample.py)."""
from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest import skipUnless
from unittest.mock import patch

from django.db import connection
from django.test import SimpleTestCase, TestCase, tag

from scripts import upgrade_sample

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / 'testdata' / 'releases'


def samples(database):
    return sorted(path.parent for path in SAMPLES.glob(f'*/{database}/manifest.json'))


class StoredSampleTests(SimpleTestCase):
    def test_every_release_has_a_sample_for_both_databases(self):
        versions = {path.name for path in SAMPLES.iterdir()}
        self.assertLessEqual({'0.2.0', '0.2.1'}, versions)
        for database in upgrade_sample.DUMPS:
            self.assertEqual({path.parent.name for path in samples(database)}, versions)

    def test_the_samples_are_small_and_hold_no_personal_data(self):
        size = 0
        for database, dump in upgrade_sample.DUMPS.items():
            for sample in samples(database):
                size += sum(path.stat().st_size for path in sample.iterdir())
                manifest = json.loads((sample / 'manifest.json').read_text())
                self.assertEqual((manifest['version'], manifest['database']), (sample.parent.name, database))
                with tempfile.TemporaryDirectory() as folder, patch.object(upgrade_sample, 'engine', return_value='sqlite'):
                    home = Path(folder)
                    if database == 'postgresql':  # only unpacked here, not loaded
                        with tarfile.open(sample / 'sample.tar.xz') as archive:
                            archive.extractall(home, filter='data')
                    else:
                        upgrade_sample.unpack(sample, home)
                    found = (home / dump).read_bytes().decode('utf-8', 'replace')
                self.assertEqual(set(re.findall(r'\w@([\w-]+\.[a-z]+)', found)), {'modelanvil.local'}, sample)
                self.assertIsNone(re.search(r'/(?:home|Users|root|tmp)/[\w-]+', found), sample)
        self.assertLess(size, 10_000_000)

    def test_a_changed_sample_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / 'sample'
            shutil.copytree(samples('sqlite')[0], copy)
            with (copy / 'sample.tar.xz').open('ab') as file:
                file.write(b'x')
            with self.assertRaisesMessage(SystemExit, 'was changed after it was made'):
                upgrade_sample.unpack(copy, Path(folder))


class SqliteUpgradeTests(SimpleTestCase):
    def test_every_release_upgrades_with_its_work_intact(self):
        for sample in samples('sqlite'):
            with self.subTest(sample.parent.name), tempfile.TemporaryDirectory() as home, patch.dict(os.environ):
                for name in [name for name in os.environ if name.startswith('DATABASE_')]:
                    del os.environ[name]
                result = upgrade_sample.check(sample, Path(home))
                self.assertEqual(result['problems'], [])
                self.assertGreaterEqual(result['records'], 7)


@tag('pg')
@skipUnless(connection.vendor == 'postgresql', 'Requires a PostgreSQL server')
class PostgresUpgradeTests(TestCase):
    def database(self):
        """An empty database of its own on the test server, with the environment pointing at it."""
        import psycopg
        settings = connection.settings_dict
        access = {'user': settings['USER'], 'password': settings['PASSWORD'], 'host': settings['HOST'] or 'localhost', 'port': settings['PORT'] or '5432'}
        name = f'upgrade_{uuid.uuid4().hex[:12]}'

        def run(statement):
            with psycopg.connect(dbname='postgres', autocommit=True, **access) as admin:
                admin.execute(statement)
        run(f'CREATE DATABASE {name}')
        self.addCleanup(run, f'DROP DATABASE {name} WITH (FORCE)')
        return patch.dict(os.environ, {'DATABASE_ENGINE': 'postgresql', 'DATABASE_NAME': name,
                                       **{f'DATABASE_{key.upper()}': str(value) for key, value in access.items()}})

    def test_every_release_upgrades_with_its_work_intact(self):
        for sample in samples('postgresql'):
            with self.subTest(sample.parent.name), tempfile.TemporaryDirectory() as home, self.database():
                result = upgrade_sample.check(sample, Path(home))
                self.assertEqual(result['problems'], [])
                self.assertGreaterEqual(result['records'], 7)

    def test_this_version_can_do_the_same_work(self):
        # Training, scoring an evaluation, deploying and answering, all on PostgreSQL.
        with tempfile.TemporaryDirectory() as home, self.database():
            facts = upgrade_sample.build(ROOT, Path(home), steps=20)
        self.assertIn('evaluation cases', facts['records'])

    def test_records_with_optional_relations_can_be_locked(self):
        # PostgreSQL refuses to lock the optional side of a join, so these must lock only their own row.
        from modelanvil.annotation.arena_review import review_comparison
        from modelanvil.runners.models import ChatComparison
        with self.assertRaises(ChatComparison.DoesNotExist):
            review_comparison(SimpleNamespace(pk=0))
