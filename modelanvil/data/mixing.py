"""Mix published datasets into one training set, with weights, curriculum order and leak-proof splits.

Small models are sensitive to what they see and in which order. A typical SLM run mixes
a task dataset with some general instruction data (so the model does not forget how to
chat), upweights a small but important dataset, and sometimes trains short, easy examples
first. This module builds such a mixture from already-published dataset revisions:

- Weights apply to **training rows only**. Each source keeps its own validation and test
  rows, so a mixture never moves a held-out example into training.
- Small sources can be **repeated** (up to 4x) to reach their share; every repeat gets a
  new deterministic sample id and is reported.
- **Exact duplicates** across sources are dropped, and any training row whose text also
  appears in a held-out split is removed (a leak guard).
- **Curriculum**: shuffled (default), short-to-long, or staged by source order.

The output is a prepared manifest in the same shape the preparation kernel produces, so
the rest of the platform (inspection, training import, comparisons) reads it unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import uuid

MAX_COMPONENTS = 8
MAX_ROWS = 10000
MAX_REPEAT = 4
CURRICULA = ('shuffle', 'short_to_long', 'staged')
NAMESPACE = uuid.UUID('5f0d6c2e-6a0e-4bd4-9a51-6a7f8f1f5b11')
ALGORITHM = 'modelanvil.dataset-mixture.v2'


def row_text(row):
    return '\n'.join(block.get('text', '') for block in row.get('blocks') or [] if isinstance(block.get('text'), str))


def content_digest(row):
    roles = [(block.get('role') or '', block.get('text') or '') for block in row.get('blocks') or [] if isinstance(block, dict)]
    return hashlib.sha256(json.dumps(roles, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def _validate(components, total_train, curriculum, max_repeat):
    if not isinstance(components, list) or not 2 <= len(components) <= MAX_COMPONENTS:
        raise ValueError(f'Mix 2–{MAX_COMPONENTS} datasets.')
    labels = set()
    for component in components:
        weight = component.get('weight')
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 < weight <= 100:
            raise ValueError('Each dataset needs a weight above 0 and at most 100.')
        if component['label'] in labels:
            raise ValueError('Choose each dataset version only once.')
        labels.add(component['label'])
    if total_train is not None and (type(total_train) is not int or not 1 <= total_train <= MAX_ROWS):
        raise ValueError(f'The mixture size must be 1–{MAX_ROWS:,} training rows.')
    if curriculum not in CURRICULA:
        raise ValueError('Order must be shuffle, short_to_long or staged.')
    if type(max_repeat) is not int or not 1 <= max_repeat <= MAX_REPEAT:
        raise ValueError(f'Repeats must be 1–{MAX_REPEAT}.')


def _split(prepared):
    manifest = prepared.get('split_manifest') or {}
    rows = {row['sample_id']: row for row in prepared.get('rows') or []}
    held = set(manifest.get('validation') or []) | set(manifest.get('test') or [])
    train_ids = manifest.get('train')
    train = [rows[i] for i in train_ids if i in rows] if train_ids is not None else [row for key, row in rows.items() if key not in held]
    return train, {name: [rows[i] for i in manifest.get(name) or [] if i in rows] for name in ('validation', 'test')}


def plan_quotas(components, available, total_train):
    """Training rows wanted from each source. Largest-remainder rounding keeps the total exact."""
    total = total_train or sum(available.values())
    weight_sum = sum(component['weight'] for component in components)
    exact = {c['label']: total * c['weight'] / weight_sum for c in components}
    quotas = {label: math.floor(value) for label, value in exact.items()}
    for label in sorted(exact, key=lambda key: exact[key] - quotas[key], reverse=True)[:total - sum(quotas.values())]:
        quotas[label] += 1
    return quotas


def build_mixture(components, *, total_train=None, curriculum='shuffle', max_repeat=2, seed='0'):
    """components: [{'label': str, 'name': str, 'weight': float, 'prepared': manifest}]. Returns (prepared, report)."""
    _validate(components, total_train, curriculum, max_repeat)
    rng = random.Random(f'{ALGORITHM}:{seed}')
    held_out = {'validation': [], 'test': []}
    trains = {}
    for index, component in enumerate(components):
        train, held = _split(component['prepared'])
        trains[component['label']] = (index, train)
        for name in held_out:
            held_out[name].extend((index, row) for row in held[name])
    held_digests = {content_digest(row) for name in held_out for _, row in held_out[name]}

    # Leak guard and cross-source dedup happen before quotas so shares stay honest.
    seen = set()
    leaked = duplicates = 0
    clean = {}
    for label, (index, train) in trains.items():
        kept = []
        for row in train:
            digest = content_digest(row)
            if digest in held_digests:
                leaked += 1
                continue
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            kept.append(row)
        clean[label] = (index, kept)
    available = {label: len(rows) for label, (_, rows) in clean.items()}
    if not any(available.values()):
        raise ValueError('These datasets have no training rows left after removing duplicates and held-out overlaps.')
    quotas = plan_quotas(components, available, total_train)

    selected = []
    per_source = []
    for component in components:
        label = component['label']
        index, rows = clean[label]
        want = quotas[label]
        cap = len(rows) * max_repeat
        take = min(want, cap)
        order = rows[:]
        rng.shuffle(order)
        picked = []
        for position in range(take):
            source = order[position % len(order)] if order else None
            if source is None:
                break
            copy = position // len(order)
            picked.append((index, source, copy))
        selected.extend(picked)
        per_source.append({'label': label, 'name': component.get('name', label), 'weight': component['weight'],
                           'available': len(rows), 'requested': want, 'used': len(picked),
                           'repeated': sum(1 for _, _, copy in picked if copy), 'shortfall': max(0, want - len(picked))})
    if sum(entry['used'] for entry in per_source) + sum(len(rows) for rows in held_out.values()) > MAX_ROWS:
        raise ValueError(f'The mixture would exceed {MAX_ROWS:,} rows. Choose a smaller size.')

    if curriculum == 'shuffle':
        rng.shuffle(selected)
    elif curriculum == 'short_to_long':
        rng.shuffle(selected)
        selected.sort(key=lambda item: len(row_text(item[1])))
    else:
        rng.shuffle(selected)
        selected.sort(key=lambda item: item[0])

    def materialize(index, row, copy=0):
        out = json.loads(json.dumps(row))
        if copy:
            out['sample_id'] = str(uuid.uuid5(NAMESPACE, f"{row['sample_id']}:{copy}"))
        out['source_group_id'] = f"m{index}:{row.get('source_group_id') or row['sample_id']}"
        if copy:
            provenance = dict(out.get('provenance') or {})
            provenance['parent_sample_refs'] = [*provenance.get('parent_sample_refs', []), row['sample_id']]
            provenance['transformation_revision_ref'] = ALGORITHM
            out['provenance'] = provenance
        metadata = dict(out.get('metadata') or {})
        metadata['mixture'] = {'source': components[index]['label'], 'original_sample_id': row['sample_id'], 'repeat': copy}
        out['metadata'] = metadata
        return out

    rows, manifest = [], {'train': [], 'validation': [], 'test': []}
    for index, row, copy in selected:
        item = materialize(index, row, copy)
        rows.append(item)
        manifest['train'].append(item['sample_id'])
    for name in ('validation', 'test'):
        for index, row in held_out[name]:
            item = materialize(index, row)
            rows.append(item)
            manifest[name].append(item['sample_id'])
    from contracts import validate_envelope
    for row in rows:
        try:
            validate_envelope(row)
        except Exception:
            raise ValueError('A source row is not a valid sample envelope; republish that dataset before mixing.') from None
    ids = [row['sample_id'] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Two of these datasets share sample ids; republish one of them before mixing.')

    recipe = {'algorithm': ALGORITHM, 'seed': seed, 'curriculum': curriculum, 'max_repeat': max_repeat,
              'total_train': total_train, 'components': [{'label': c['label'], 'weight': c['weight'],
              'manifest_sha256': c.get('manifest_sha256', '')} for c in components]}
    recipe_digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    report = {'train_rows': len(manifest['train']), 'validation_rows': len(manifest['validation']), 'test_rows': len(manifest['test']),
              'duplicates_removed': duplicates, 'held_out_overlap_removed': leaked, 'curriculum': curriculum, 'sources': per_source,
              'shares': {entry['label']: round(entry['used'] / max(1, len(manifest['train'])), 4) for entry in per_source}}
    prepared = {'schema_version': '1.0', 'recipe': recipe, 'recipe_digest': recipe_digest, 'rows': rows,
                'split_manifest': manifest, 'row_count': len(rows),
                'source_group_count': len({row['source_group_id'] for row in rows}), 'report': report}
    return prepared, report


def publish_mixture(*, tenant_id, project_id, name, sources, prepared):
    """Store the manifest and publish it as revision 1 (or the next revision) of the named dataset, with lineage to every source."""
    import io
    from django.db import transaction
    from django.db.models import Max
    from django.utils import timezone
    from modelanvil.artifacts.models import Artifact, Dataset, DatasetRevision, LineageEdge
    from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
    from modelanvil.data import row_sources
    payload = json.dumps(prepared, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    with transaction.atomic():
        dataset, _ = Dataset.all_objects.select_for_update().get_or_create(tenant_id=tenant_id, name=name,
            defaults={'project_id': project_id, 'description': 'Mixture of published datasets.', 'metadata': {'kind': 'mixture'}})
        if dataset.project_id and project_id and str(dataset.project_id) != str(project_id):
            raise ValueError('A dataset with this name belongs to another project. Choose another name.')
        manifest = Artifact.all_objects.create(tenant_id=tenant_id, project_id=project_id, storage_location_id='local',
            object_key=f'datasets/{dataset.dataset_id}/{uuid.uuid4()}.json', sha256=hashlib.sha256(payload).hexdigest(),
            byte_size=len(payload), media_type='application/json', metadata={'kind': 'prepared_dataset', 'mixture': True})
        upload_staged_artifact(manifest, io.BytesIO(payload), backend=artifact_storage_backend())
        latest = DatasetRevision.all_objects.filter(dataset=dataset, tenant_id=tenant_id).aggregate(number=Max('revision_no'))['number'] or 0
        report = prepared['report']
        revision = DatasetRevision.all_objects.create(tenant_id=tenant_id, project_id=project_id, dataset=dataset, revision_no=latest + 1,
            schema_version='1.0', manifest_digest=manifest.sha256, manifest_artifact=manifest, recipe_digest=prepared['recipe_digest'],
            source_snapshots=[{'revision_id': str(source.revision_id), 'manifest_sha256': source.manifest_digest} for source in sources],
            row_count=prepared['row_count'], state=DatasetRevision.State.PUBLISHED, published_at=manifest.committed_at or timezone.now(),
            metadata={'preparation_kind': ALGORITHM, 'recipe': prepared['recipe'], 'mixture_report': report,
                      'source_group_count': prepared['source_group_count'],
                      # A component's label is the id of the dataset version it came from (dataset-revisions/mix/).
                      'row_sources': row_sources.inherited(prepared, sources, lambda row: row['metadata']['mixture']['source']),
                      'split_counts': {key: len(value) for key, value in prepared['split_manifest'].items()}})
        dataset.current_revision = revision
        dataset.save(update_fields=['current_revision', 'updated_at'])
        for source in sources:
            LineageEdge.all_objects.create(tenant_id=tenant_id, parent_artifact=source.manifest_artifact, child_artifact=manifest,
                relation='mixture_component', detail={'recipe_digest': prepared['recipe_digest'], 'revision_id': str(source.revision_id)})
    return revision
