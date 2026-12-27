"""Scratch input resolver: turn a block stack into the model version a run starts from.

A scratch run has no base model, so the runtime cannot be selected from one.
This module materializes the architecture spec into real random-init weights, a
tokenizer version, a model and a model version, and reuses that same version on
every later resolve so the launch pins stay identical between admission and
execution.
"""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import uuid
from pathlib import Path

from django.db import transaction

from modelanvil.runners.training import architecture as block_architecture
from modelanvil.artifacts.models import Artifact
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion
from modelanvil.runners.training import hf_runtime, scale_runtime


def architecture_digest(architecture):
    return hashlib.sha256(json.dumps(architecture, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def normalize_architecture(architecture):
    """Accept a block stack or the legacy n_layer/n_embd/n_head summary as one spec."""
    if isinstance(architecture, dict) and architecture.get('blocks'):
        return architecture
    if isinstance(architecture, dict) and all(architecture.get(name) for name in ('n_layer', 'n_embd', 'n_head')):
        layers, hidden, heads = int(architecture['n_layer']), int(architecture['n_embd']), int(architecture['n_head'])
        if hidden % heads:
            raise ValueError('Embedding width must divide by the attention head count.')
        return {'hidden': hidden, 'repeat': layers,
                'context': architecture.get('context') or architecture.get('max_seq_len') or 2048,
                'blocks': [{'type': 'attention', 'kind': 'gqa', 'heads': heads, 'kv_heads': heads,
                            'head_dim': hidden // heads},
                           {'type': 'mlp', 'kind': 'dense', 'intermediate': 4 * hidden}]}
    raise ValueError('Scratch pretraining requires an architecture specification: a block stack, '
                     'or n_layer, n_embd and n_head.')


def materialize_scratch_model(*, architecture, tenant, project, seed=42, label=None):
    """Find or create the random-init model version a scratch run starts from."""
    architecture = normalize_architecture(architecture)
    if tenant is None or project is None:
        raise ValueError('Scratch pretraining needs a tenant and a project.')
    digest = architecture_digest({key: value for key, value in architecture.items() if key != 'vocab'})
    existing = ModelVersion.all_objects.filter(tenant_id=tenant, project_id=project,
        metadata__source='scratch', metadata__blocks_digest=digest).order_by('pk').first()
    if existing is not None:
        return existing
    scale_runtime.require_enabled()
    scale_runtime.require_packages()
    backend = artifact_storage_backend()
    if not hasattr(backend, 'root'):
        raise ValueError('Scratch model storage needs shared local filesystem storage.')
    with transaction.atomic():
        existing = ModelVersion.all_objects.filter(tenant_id=tenant, project_id=project,
            metadata__source='scratch', metadata__blocks_digest=digest).order_by('pk').first()
        if existing is not None:
            return existing
        with tempfile.TemporaryDirectory(prefix='scratch-model-') as raw:
            directory = Path(raw)
            shape = block_architecture.shape_from_blocks(architecture, vocab=block_architecture.byte_tokenizer().vocab_size)
            block_architecture.require_dense_bridge(shape)
            exported = block_architecture.export_hf(out=directory, shape=shape, context=architecture.get('context'),
                                                    seed=seed)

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
            tok = TokenizerVersion.all_objects.create(tenant_id=tenant, project_id=project,
                name=f'scratch-{digest[:8]}-tokenizer', vocabulary_size=len(tokenizer),
                compatibility={'scratch': True},
                special_tokens={key: value for key, value in tokenizer.special_tokens_map.items() if isinstance(value, str)})
            model = Model.all_objects.create(tenant_id=tenant, project_id=project,
                                             name=f'Scratch-{digest[:8]}', intended_tasks=['text_generation'])
            return ModelVersion.all_objects.create(tenant_id=tenant, project_id=project, model=model, revision_no=1,
                tokenizer=tok, architecture_ref=scale_runtime.ARCHITECTURE,
                artifact_manifest_id=str(manifest.artifact_id), parameters_count=exported['parameters'],
                state='draft', metadata={'snapshot_manifest': hf_runtime.file_ref(manifest),
                    'vocab_size': exported['vocab_size'], 'source': 'scratch',
                    'blocks': architecture, 'blocks_digest': digest,
                    **({'label': label} if label else {}),
                    'configuration': json.loads((directory / 'config.json').read_text())})
