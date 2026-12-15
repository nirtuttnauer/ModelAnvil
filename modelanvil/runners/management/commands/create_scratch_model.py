"""Materialize a random-init Hammerhead block stack as a trainable model version.

A thin wrapper around :func:`modelanvil.runners.training.scratch.materialize_scratch_model`,
which the training resolver also calls for scratch runs:

    MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1 manage.py create_scratch_model \\
        --tenant-id <uuid> --project-id <uuid> --name hammerhead-scratch --spec blocks.json

Only dense stacks are materialized: the Hugging Face bridge cannot represent
hybrid, looped or mixture-of-experts blocks yet.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from modelanvil.identity.models import Project
from modelanvil.runners.training import scale_runtime
from modelanvil.runners.training.scratch import materialize_scratch_model


class Command(BaseCommand):
    help = 'Materialize a random-init Hammerhead block stack as a model version the any-model runtime can train.'

    def add_arguments(self, parser):
        parser.add_argument('--tenant-id', type=uuid.UUID, required=True)
        parser.add_argument('--project-id', type=uuid.UUID, required=True)
        parser.add_argument('--name', required=True, help='Human label for the materialized model')
        parser.add_argument('--spec', type=Path, required=True, help='Block-stack JSON')
        parser.add_argument('--seed', type=int, default=0)

    @transaction.atomic
    def handle(self, *args, **options):
        tenant, project, name = options['tenant_id'], options['project_id'], options['name'].strip()
        if not name or len(name) > 80:
            raise CommandError('Use a unique 1-80 character name.')
        if not Project.all_objects.filter(pk=project, tenant_id=tenant).exists():
            raise CommandError('Select a project belonging to the tenant.')
        try:
            spec = json.loads(options['spec'].read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise CommandError(f'Read a JSON block stack: {exc}') from exc
        scale_runtime.require_enabled()
        version = materialize_scratch_model(architecture=spec, tenant=tenant, project=project,
                                           seed=options['seed'], label=name)
        self.stdout.write(json.dumps({'model': version.model.name, 'model_version': version.pk,
                                      'tokenizer_version': version.tokenizer_id,
                                      'parameters': version.parameters_count,
                                      'vocab_size': version.metadata.get('vocab_size'),
                                      'architecture': spec}, indent=2))
