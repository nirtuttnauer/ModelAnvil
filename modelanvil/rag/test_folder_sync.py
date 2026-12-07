"""Folder-synced knowledge bases: path confinement, change detection and re-indexing."""
from io import StringIO
import os
from pathlib import Path
import tempfile

from django.core.management import call_command
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context, set_active_project, set_active_tenant
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.rag import folder_sync
from modelanvil.rag.models import KnowledgeBase, KnowledgeFolder, SourceDocument
from modelanvil.rag.retrieval import RetrievalEngine


class FolderFixture(TestCase):
    def setUp(self):
        reset_context(); self.addCleanup(reset_context)
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'notes'; self.root.mkdir()
        self.outside = Path(self.temp.name) / 'private'; self.outside.mkdir()
        (self.outside / 'secret.md').write_text('OUTSIDE-SECRET')
        self.settings = override_settings(MODELANVIL_KNOWLEDGE_FOLDER_ROOTS={'notes': str(self.root)}, ALLOWED_HOSTS=['testserver'])
        self.settings.enable(); self.addCleanup(self.settings.disable)
        self.tenant = Tenant.objects.create(name='Folder sync', slug='folder-sync')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='Team', slug='team')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='One', slug='one')
        self.base = KnowledgeBase.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='Notes')
        set_active_tenant(self.tenant.pk); set_active_project(self.project.pk)

    def write(self, name, text):
        path = self.root / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
        stat = path.stat(); os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))  # distinct mtime per write
        return path

    def texts(self, folder):
        folder.refresh_from_db(); set_active_tenant(self.tenant.pk); set_active_project(self.project.pk)
        return ' '.join(chunk.text for chunk in RetrievalEngine(folder.last_index).get_eligible_chunks())


class FolderSyncEngine(FolderFixture):
    def folder(self, **extra):
        return KnowledgeFolder.all_objects.create(tenant_id=self.tenant.pk, project=self.project, knowledge_base=self.base,
                                                  root='notes', **extra)

    def test_paths_stay_inside_configured_roots(self):
        self.assertEqual(folder_sync.resolve('notes', ''), self.root.resolve())
        (self.root / 'sub').mkdir()
        self.assertEqual(folder_sync.resolve('notes', 'sub/'), (self.root / 'sub').resolve())
        (self.root / 'escape').symlink_to(self.outside, target_is_directory=True)
        for root, path in [('other', ''), ('notes', '../private'), ('notes', 'escape'), ('notes', '.git'), ('notes', 'missing'), ('notes', 'a\x00b')]:
            with self.subTest(root=root, path=path), self.assertRaises(ValueError):
                folder_sync.resolve(root, path)
        with override_settings(MODELANVIL_KNOWLEDGE_FOLDER_ROOTS={}), self.assertRaisesRegex(ValueError, 'configured'):
            folder_sync.resolve('notes', '')

    def test_scan_skips_hidden_links_unsupported_empty_and_large_files(self):
        self.write('keep.md', 'Keep ALPHA'); self.write('deep/code.py', 'print("BETA")')
        self.write('.hidden.md', 'hidden'); self.write('.git/config.md', 'git'); self.write('node_modules/x.js', 'dep')
        self.write('image.png', 'png'); self.write('empty.txt', '')
        (self.root / 'big.txt').write_bytes(b'x' * (folder_sync.MAX_FILE_BYTES + 1))
        (self.root / 'link.md').symlink_to(self.outside / 'secret.md')
        files, skipped = folder_sync.scan(self.root)
        self.assertEqual(sorted(files), ['deep/code.py', 'keep.md'])
        self.assertEqual(list(skipped), ['big.txt'])

    def test_sync_indexes_only_changes_and_drops_removed_files(self):
        self.write('a.md', 'The beacon code is WILLOW.'); self.write('b.txt', 'Harbor opens at DAWN.')
        folder = self.folder()
        first = folder_sync.sync(folder)
        self.assertEqual((first['added'], first['changed'], first['removed'], first['index_built']), (['a.md', 'b.txt'], [], [], True))
        self.assertIn('WILLOW', self.texts(folder)); self.assertIn('DAWN', self.texts(folder))
        index = folder.last_index_id
        document = SourceDocument.all_objects.get(source_uri=folder_sync.source_uri(folder, 'a.md'))
        self.assertEqual(document.metadata['folder_sync']['relative_path'], 'a.md')

        again = folder_sync.sync(folder)
        self.assertFalse(again['index_built']); self.assertEqual(again['unchanged'], 2)
        folder.refresh_from_db(); self.assertEqual(folder.last_index_id, index)

        # Touching a file without changing its bytes is hashed but not re-indexed.
        path = self.root / 'b.txt'; stat = path.stat(); os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        self.assertFalse(folder_sync.sync(folder)['index_built'])

        self.write('a.md', 'The beacon code is now OSPREY.')
        changed = folder_sync.sync(folder)
        self.assertEqual((changed['added'], changed['changed'], changed['index_built']), ([], ['a.md'], True))
        text = self.texts(folder); self.assertIn('OSPREY', text); self.assertNotIn('WILLOW', text)

        (self.root / 'b.txt').unlink(); self.write('c.md', 'New file CEDAR.')
        result = folder_sync.sync(folder)
        self.assertEqual((result['added'], result['removed']), (['c.md'], ['b.txt']))
        text = self.texts(folder); self.assertIn('CEDAR', text); self.assertNotIn('DAWN', text)

        # A removed file that comes back with the same text is indexed again.
        self.write('b.txt', 'Harbor opens at DAWN.')
        self.assertEqual(folder_sync.sync(folder)['added'], ['b.txt']); self.assertIn('DAWN', self.texts(folder))

    def test_unreadable_file_is_reported_and_not_retried_until_it_changes(self):
        self.write('good.md', 'Good GAMMA'); (self.root / 'bad.txt').write_bytes(b'\xff\xfe\x00bad')
        folder = self.folder()
        result = folder_sync.sync(folder)
        self.assertEqual(result['added'], ['good.md']); self.assertIn('bad.txt', result['skipped'])
        with self.settings_patch_extract() as calls:
            again = folder_sync.sync(folder)
        self.assertIn('bad.txt', again['skipped']); self.assertEqual(calls, [])
        self.write('bad.txt', 'Fixed DELTA')
        self.assertEqual(folder_sync.sync(folder)['added'], ['bad.txt'])
        # An indexed file that stops extracting leaves the index.
        (self.root / 'good.md').write_bytes(b'\xff\xfe\x00'); stat = (self.root / 'good.md').stat()
        os.utime(self.root / 'good.md', ns=(stat.st_atime_ns, stat.st_mtime_ns + 9_000_000_000))
        result = folder_sync.sync(folder)
        self.assertEqual(result['removed'], ['good.md']); self.assertNotIn('GAMMA', self.texts(folder))

    def settings_patch_extract(self):
        from contextlib import contextmanager
        from unittest.mock import patch

        @contextmanager
        def watch():
            calls = []
            original = folder_sync.extract
            with patch.object(folder_sync, 'extract', side_effect=lambda raw, name: calls.append(name) or original(raw, name)):
                yield calls
        return watch()

    def test_index_limit_failure_rolls_back_and_records_the_error(self):
        self.write('a.md', 'First EPSILON'); folder = self.folder(); folder_sync.sync(folder)
        (self.root / 'a.md').unlink()
        for i in range(5):
            self.write(f'big{i}.txt', ('word ' * 100000)[:500000])
        with self.assertRaisesRegex(ValueError, '2 MB'):
            folder_sync.sync(folder)
        folder.refresh_from_db()
        self.assertIn('2 MB', folder.last_error); self.assertIn('a.md', folder.manifest)
        self.assertFalse(SourceDocument.all_objects.get(source_uri=folder_sync.source_uri(folder, 'a.md')).is_deleted)

    def test_watch_command_syncs_changed_folders(self):
        self.write('a.md', 'Command ZETA'); folder = self.folder()
        output = StringIO(); call_command('sync_knowledge_folders', stdout=output)
        self.assertIn('"index_built": true', output.getvalue()); self.assertIn('ZETA', self.texts(folder))
        output = StringIO(); call_command('sync_knowledge_folders', stdout=output)
        self.assertEqual(output.getvalue(), '')
        folder.watch = False; folder.save(); self.write('a.md', 'Command ETA')
        output = StringIO(); call_command('sync_knowledge_folders', stdout=output)
        self.assertEqual(output.getvalue(), '')
        output = StringIO(); call_command('sync_knowledge_folders', folder=str(folder.folder_id), stdout=output)
        self.assertIn('ETA', self.texts(folder))


class FolderSyncApi(FolderFixture):
    def client_for(self, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name=f'Folder {role}', role=role, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret, HTTP_X_PROJECT_ID=str(self.project.pk))
        return client

    def test_admin_links_folder_engineer_resyncs_and_unlink_keeps_documents(self):
        self.write('guide.md', 'The API key rotates WEEKLY.')
        owner, engineer = self.client_for(Role.OWNER), self.client_for(Role.ENGINEER)
        path = f'/api/v1/knowledge-bases/{self.base.kb_id}/folder/'
        self.assertEqual(owner.get('/api/v1/knowledge-bases/folder-roots/').json()['roots'], ['notes'])
        self.assertEqual(owner.get(path).json()['folder'], None)
        self.assertEqual(engineer.post(path, {'root': 'notes'}, format='json').status_code, 403)
        for bad in [{'root': 'notes', 'path': '../private'}, {'root': 'elsewhere'}, {'root': 'notes', 'extra': 1}]:
            self.assertEqual(owner.post(path, bad, format='json').status_code, 400, bad)
        self.assertFalse(KnowledgeFolder.all_objects.exists())

        response = owner.post(path, {'root': 'notes', 'path': ''}, format='json')
        self.assertEqual(response.status_code, 201, response.content)
        folder = response.json()['folder']
        self.assertEqual(folder['file_count'], 1); self.assertTrue(folder['last_result']['index_built']); self.assertIsNone(folder['last_error'])
        self.assertNotIn(str(self.root), response.content.decode())

        self.write('guide.md', 'The API key rotates DAILY.')
        response = engineer.post(path + 'sync/', {}, format='json')
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response.json()['folder']['last_result']['changed'], ['guide.md'])
        self.assertIn('DAILY', self.texts(KnowledgeFolder.all_objects.get()))

        self.assertEqual(engineer.post(path + 'unlink/', {}, format='json').status_code, 403)
        self.assertEqual(owner.post(path + 'unlink/', {}, format='json').status_code, 200)
        self.assertFalse(KnowledgeFolder.all_objects.exists())
        self.assertTrue(SourceDocument.all_objects.filter(knowledge_base=self.base, is_deleted=False).exists())
        self.assertEqual(engineer.post(path + 'sync/', {}, format='json').status_code, 400)

    def test_relinking_to_another_folder_replaces_its_files(self):
        self.write('a.md', 'First THETA'); self.write('sub/b.md', 'Second IOTA')
        owner = self.client_for(Role.OWNER); path = f'/api/v1/knowledge-bases/{self.base.kb_id}/folder/'
        self.assertEqual(owner.post(path, {'root': 'notes'}, format='json').json()['folder']['file_count'], 2)
        response = owner.post(path, {'root': 'notes', 'path': 'sub'}, format='json')
        self.assertEqual(response.json()['folder']['file_count'], 1)
        text = self.texts(KnowledgeFolder.all_objects.get()); self.assertIn('IOTA', text); self.assertNotIn('THETA', text)

    def test_other_project_cannot_manage_the_folder(self):
        other = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.project.team, name='Two', slug='two')
        owner = self.client_for(Role.OWNER)
        owner.credentials(HTTP_AUTHORIZATION=owner._credentials['HTTP_AUTHORIZATION'], HTTP_X_PROJECT_ID=str(other.pk))
        response = owner.post(f'/api/v1/knowledge-bases/{self.base.kb_id}/folder/', {'root': 'notes'}, format='json')
        self.assertIn(response.status_code, (403, 404))
        self.assertFalse(KnowledgeFolder.all_objects.exists())
