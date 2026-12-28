"""Publish a changed copy of a dataset version as the next version: some rows left out, or some answers renamed.

The version it starts from is never touched, so undoing a change is going back to it.
"""
from __future__ import annotations

import hashlib
import io
import json
import uuid

from django.db import transaction
from django.db.models import Max
from django.utils import timezone

from modelanvil.artifacts.models import Artifact, Dataset, DatasetRevision, LineageEdge
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.data import row_sources

ALGORITHM = 'modelanvil.dataset-edit.v1'
NAMESPACE = uuid.UUID('9b1d7c0e-3a52-4c1e-8f0a-6c2f4f0d7a10')


def _renamed(row, answer):
    """The row with its last answer replaced: new content, so a new sample id that points back at the old one."""
    row = json.loads(json.dumps(row))
    block = [b for b in row['blocks'] if b.get('role') == 'assistant'][-1]
    block['text'] = answer
    content = json.dumps(row['blocks'], ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    old = row['sample_id']
    row['sample_id'] = str(uuid.uuid5(NAMESPACE, f'{old}:{answer}'))
    row['provenance'] = {**row['provenance'], 'content_sha256': hashlib.sha256(content.encode()).hexdigest(),
                         'parent_sample_refs': [*row['provenance'].get('parent_sample_refs', []), old], 'transformation_revision_ref': ALGORITHM}
    row_sources.corrected(row)
    return row


def edited(prepared, *, exclude=(), rename=None, parent=''):
    """The prepared manifest without the samples in ``exclude`` and with the answers in ``rename`` ({sample id: new answer}) changed."""
    exclude, rename = set(exclude), rename or {}
    known = {row['sample_id'] for row in prepared['rows']}
    if not exclude | set(rename) or (exclude | set(rename)) - known:
        raise ValueError('Choose rows of this dataset version to change.')
    rows, names = [], {}
    for row in prepared['rows']:
        if row['sample_id'] in exclude:
            continue
        new = _renamed(row, rename[row['sample_id']]) if row['sample_id'] in rename else row
        names[row['sample_id']] = new['sample_id']
        rows.append(new)
    if not rows:
        raise ValueError('This would leave no rows.')
    manifest = {split: [names[i] for i in ids if i in names] for split, ids in prepared['split_manifest'].items()}
    before = prepared.get('recipe') or {}
    recipe = {'algorithm': ALGORITHM, 'parent_manifest_sha256': parent, 'excluded': sorted(exclude), 'renamed': dict(sorted(rename.items())),
              **({'extraction': before['extraction']} if before.get('extraction') else {})}
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    dropped = [*(prepared.get('dropped') or []), *({'sample_id': i, 'reasons': ['excluded.by_person']} for i in sorted(exclude))]
    return {'schema_version': prepared.get('schema_version', '1.0'), 'recipe': recipe, 'recipe_digest': digest, 'rows': rows,
            'split_manifest': manifest, 'row_count': len(rows), 'source_group_count': len({row['source_group_id'] for row in rows}), 'dropped': dropped}


def publish_edit(revision, prepared):
    """Publish ``prepared`` (from ``edited``) as the next version of the revision's dataset."""
    payload = json.dumps(prepared, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    with transaction.atomic():
        dataset = Dataset.all_objects.select_for_update().get(pk=revision.dataset_id, tenant_id=revision.tenant_id)
        manifest = Artifact.all_objects.create(tenant_id=dataset.tenant_id, project_id=dataset.project_id, storage_location_id='local',
            object_key=f'datasets/{dataset.dataset_id}/{uuid.uuid4()}.json', sha256=hashlib.sha256(payload).hexdigest(), byte_size=len(payload),
            media_type='application/json', metadata={'kind': 'prepared_dataset', 'edit': True})
        upload_staged_artifact(manifest, io.BytesIO(payload), backend=artifact_storage_backend())
        latest = DatasetRevision.all_objects.filter(dataset=dataset).aggregate(number=Max('revision_no'))['number'] or 0
        new = DatasetRevision.all_objects.create(tenant_id=dataset.tenant_id, project_id=revision.project_id, dataset=dataset, revision_no=latest + 1,
            schema_version=prepared['schema_version'], manifest_digest=manifest.sha256, manifest_artifact=manifest,
            recipe_digest=prepared['recipe_digest'], source_snapshots=[], row_count=prepared['row_count'],
            state=DatasetRevision.State.PUBLISHED, published_at=manifest.committed_at or timezone.now(),
            metadata={'preparation_kind': ALGORITHM, 'parent_revision_id': str(revision.revision_id), 'recipe': prepared['recipe'],
                      'source_group_count': prepared['source_group_count'],
                      'row_sources': row_sources.inherited(prepared, [revision], lambda row: str(revision.revision_id)),
                      'split_counts': {name: len(ids) for name, ids in prepared['split_manifest'].items()}})
        dataset.current_revision = new
        dataset.save(update_fields=['current_revision', 'updated_at'])
        LineageEdge.all_objects.create(tenant_id=dataset.tenant_id, parent_artifact=revision.manifest_artifact, child_artifact=manifest,
                                       relation='edited_dataset', detail={'recipe_digest': prepared['recipe_digest']})
    return new
