"""Hugging Face datasets into Data Lab: pinned, bounded, parquet converted, never a path outside the repo."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import hub_datasets

REV = 'b' * 40


def sibling(name, size):
    return SimpleNamespace(rfilename=name, size=size)


class FakeClient:
    def __init__(self, files=None, content=b'', size=None):
        self.files, self.content, self.size = files or {}, content, size
        self.downloads = []

    def dataset_info(self, repo, **kwargs):
        return SimpleNamespace(id=repo, sha=REV, gated=False, private=True, downloads=7, likes=2, last_modified=None,
            tags=['chat', 'license:mit'], card_data={'license': 'mit', 'pretty_name': 'Support chats'},
            siblings=[sibling(name, size) for name, size in self.files.items()])

    def get_paths_info(self, repo, paths, **kwargs):
        return [SimpleNamespace(size=self.size if self.size is not None else len(self.content))]

    def hf_hub_download(self, repo, filename, repo_type, revision, local_dir):
        self.downloads.append((repo, filename, repo_type, revision))
        path = Path(local_dir) / Path(filename).name
        path.write_bytes(self.content)
        return str(path)


@override_settings(ALLOWED_HOSTS=['testserver'], MODELANVIL_HUB_TOKENS={})
class HubDatasetTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug='ds', name='DS')
        team = Team.objects.create(tenant_id=self.tenant.pk, slug='team', name='Team')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='one', name='One')
        self.addCleanup(reset_context)
        scope = patch('modelanvil.core.privacy.acquisition_scope'); scope.start(); self.addCleanup(scope.stop)

    def client_for(self, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name=f'k-{role}', role=role, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        return client

    def test_inspect_lists_importable_files_train_first(self):
        files = {'README.md': 10, 'data/test-00000.parquet': 2000, 'data/train-00000.parquet': 5000, 'train.jsonl': 100,
                 'huge/train.csv': 40 * 2**20, 'images/a.png': 5, '../escape.jsonl': 5}
        with patch('modelanvil.runners.hub_datasets._client', return_value=FakeClient(files)):
            response = self.client_for(Role.VIEWER).get('/api/v1/hub-datasets/inspect/?repo_id=acme/support-chats')
        self.assertEqual(response.status_code, 200, response.content)
        body = response.json()
        self.assertEqual((body['revision'], body['license'], body['pretty_name'], body['private']), (REV, 'mit', 'Support chats', True))
        names = [f['filename'] for f in body['files']]
        self.assertEqual(names, ['train.jsonl', 'data/train-00000.parquet', 'data/test-00000.parquet', 'huge/train.csv'])
        self.assertFalse(body['files'][-1]['importable'])
        self.assertTrue(body['files'][1]['converted'])

    def test_bad_ids_are_refused(self):
        for bad in ['', 'nope', 'a/b/c', '../x', 'a/..']:
            with self.assertRaises(ValueError):
                hub_datasets.dataset_id(bad)

    def test_fetch_jsonl_passes_bytes_through_at_the_pinned_commit(self):
        content = b'{"text": "hello"}\n'
        fake = FakeClient(content=content)
        with patch('modelanvil.runners.hub_datasets._client', return_value=fake):
            response = self.client_for(Role.ENGINEER).get(f'/api/v1/hub-datasets/file/?repo_id=acme/chats&revision={REV}&filename=data/train.jsonl')
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response.content, content)
        self.assertEqual(response['X-Source-Format'], 'jsonl')
        self.assertIn('train.jsonl', response['Content-Disposition'])
        self.assertEqual(fake.downloads, [('acme/chats', 'data/train.jsonl', 'dataset', REV)])

    def test_viewers_cannot_fetch_files(self):
        response = self.client_for(Role.VIEWER).get(f'/api/v1/hub-datasets/file/?repo_id=acme/chats&revision={REV}&filename=train.jsonl')
        self.assertEqual(response.status_code, 403)

    def test_fetch_refuses_unpinned_paths_and_oversized_files(self):
        with patch('modelanvil.runners.hub_datasets._client', return_value=FakeClient(content=b'x', size=17 * 2**20)):
            for revision, filename in [('main', 'train.jsonl'), (REV, '../x.jsonl'), (REV, 'model.bin'), (REV, '/etc/passwd.csv')]:
                with self.assertRaises(ValueError):
                    hub_datasets.fetch_dataset_file('acme/chats', revision, filename, self.tenant.pk, self.project.pk)
            with self.assertRaisesRegex(ValueError, 'import limit'):
                hub_datasets.fetch_dataset_file('acme/chats', REV, 'train.jsonl', self.tenant.pk, self.project.pk)

    def test_size_mismatch_is_refused(self):
        with patch('modelanvil.runners.hub_datasets._client', return_value=FakeClient(content=b'abc', size=10)):
            with self.assertRaisesRegex(ValueError, 'did not match'):
                hub_datasets.fetch_dataset_file('acme/chats', REV, 'train.jsonl', self.tenant.pk, self.project.pk)

    def test_parquet_becomes_bounded_jsonl(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        rows = [{'messages': [{'role': 'user', 'content': f'q{i}'}, {'role': 'assistant', 'content': f'a{i}'}]} for i in range(12)]
        buffer = io.BytesIO(); pq.write_table(pa.Table.from_pylist(rows), buffer)
        with patch('modelanvil.runners.hub_datasets._client', return_value=FakeClient(content=buffer.getvalue())), \
             patch('modelanvil.runners.hub_datasets.MAX_ROWS', 5):
            result = hub_datasets.fetch_dataset_file('acme/chats', REV, 'data/train-00000.parquet', self.tenant.pk, self.project.pk)
        lines = result['content'].decode().splitlines()
        self.assertEqual((result['format'], result['filename'], len(lines)), ('jsonl', 'train-00000.jsonl', 5))
        self.assertEqual(json.loads(lines[0])['messages'][1]['content'], 'a0')
