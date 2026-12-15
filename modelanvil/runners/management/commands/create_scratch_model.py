"""Materialize a random-init Hammerhead block stack as a trainable model version.

This is the storage half of the scratch input resolver: a block spec becomes real
weights, a tokenizer version, a model and a model version, so the ordinary
any-model runtime can pretrain it on a registered worker.

    MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1 manage.py create_scratch_model \\
        --tenant-id <uuid> --project-id <uuid> --name hammerhead-scratch --spec blocks.json

The printed payload can be launched from the Fine-tune page (or with
``setup_scale_training``). Only dense stacks are materialized: the Hugging Face
bridge cannot represent hybrid, looped or mixture-of-experts blocks yet.
"""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import uuid
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from modelanvil import hammerhead
from modelanvil.artifacts.models import Artifact
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.identity.models import Project
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion
from modelanvil.runners.training import hf_runtime, scale_runtime


class Command(BaseCommand):
    help = 'Materialize a random-init Hammerhead block stack as a model version the any-model runtime can train.'

    def add_arguments(self, parser):
        parser.add_argument('--tenant-id', type=uuid.UUID, required=True)
        parser.add_argument('--project-id', type=uuid.UUID, required=True)
        parser.add_argument('--name', required=True)
        parser.add_argument('--spec', type=Path, required=True, help='Block-stack JSON')
        parser.add_argument('--seed', type=int, default=0)

    @transaction.atomic
    def handle(self, *args, **options):
        tenant, project, name = options['tenant_id'], options['project_id'], options['name'].strip()
        if not name or len(name) > 80:
            raise CommandError('Use a unique 1-80 character name.')
        if not Project.all_objects.filter(pk=project, tenant_id=tenant).exists():
            raise CommandError('Select a project belonging to the tenant.')
        if Model.all_objects.filter(tenant_id=tenant, name=name).exists():
            raise CommandError('Model name already exists; use a new name.')
        try:
            spec = json.loads(options['spec'].read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise CommandError(f'Read a JSON block stack: {exc}') from exc
        backend = artifact_storage_backend()
        if not hasattr(backend, 'root'):
            raise CommandError('This path requires shared local filesystem storage.')
        scale_runtime.require_enabled()
        scale_runtime.require_packages()
        with tempfile.TemporaryDirectory(prefix='hammerhead-scratch-') as raw:
            directory = Path(raw)
            exported = hammerhead.export_hf('nano', out=directory, context=spec.get('context'),
                                            seed=options['seed'], spec=spec)

            def store(path):
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                artifact = Artifact.all_objects.create(tenant_id=tenant, project_id=project,
                    storage_location_id='local', object_key=f'scratch-input/{uuid.uuid4()}/{path.name}',
                    sha256=sha, byte_size=path.stat().st_size, media_type='application/octet-stream')
                with path.open('rb') as stream:
                    upload_staged_artifact(artifact, stream, backend=backend)
                return artifact

            files = {path.name: hf_runtime.file_ref(store(path)) for path in sorted(directory.iterdir())}
            payload = json.dumps({'format': 'safetensors', 'source': 'scratch', 'files': files}, sort_keys=True).encode()
            manifest = Artifact.all_objects.create(tenant_id=tenant, project_id=project, storage_location_id='local',
                object_key=f'scratch-input/{uuid.uuid4()}/snapshot.json', sha256=hashlib.sha256(payload).hexdigest(),
                byte_size=len(payload), media_type='application/json')
            upload_staged_artifact(manifest, io.BytesIO(payload), backend=backend)
            tokenizer = hf_runtime._tokenizer(directory)
            tok = TokenizerVersion.all_objects.create(tenant_id=tenant, project_id=project, name=f'{name}-tokenizer',
                vocabulary_size=len(tokenizer), compatibility={'scratch': True},
                special_tokens={key: value for key, value in tokenizer.special_tokens_map.items() if isinstance(value, str)})
            model = Model.all_objects.create(tenant_id=tenant, project_id=project, name=name,
                                             intended_tasks=['text_generation'])
            version = ModelVersion.all_objects.create(tenant_id=tenant, project_id=project, model=model, revision_no=1,
                tokenizer=tok, architecture_ref=scale_runtime.ARCHITECTURE,
                artifact_manifest_id=str(manifest.artifact_id),
                parameters_count=exported['parameters'], state='draft',
                metadata={'snapshot_manifest': hf_runtime.file_ref(manifest), 'vocab_size': exported['vocab_size'],
                          'source': 'scratch', 'blocks': spec,
                          'configuration': json.loads((directory / 'config.json').read_text())})
        self.stdout.write(json.dumps({'model_version': version.pk, 'tokenizer_version': tok.pk,
                                      'parameters': exported['parameters'], 'vocab_size': exported['vocab_size'],
                                      'architecture': spec}, indent=2))
