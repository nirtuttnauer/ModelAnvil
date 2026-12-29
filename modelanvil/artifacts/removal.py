"""Deleting a dataset with its versions and files, and deleting one uploaded file (``modelanvil.ops.deletion``)."""
from __future__ import annotations

import hashlib
import json

from django.db.models import Q, Sum

from modelanvil.ops.deletion import Plan, Refused, StillWorking, Unit, describe, open_ones, owner_of, rows

DATASET, FILE = 'dataset', 'file'
ENDED = ('completed', 'failed', 'cancelled')
JOB_ENDED = ('succeeded', 'failed', 'cancelled', 'interrupted')

# Records of finished work that keep working without the data: the model stays, and only the way back to its data goes.
# A person decides about these. Anything else that uses the data keeps it. A model that continued pretraining on a text
# collection checks that collection each time it loads, so it is not one of them.
LEARNED = {'runners.TrainingRun': Q(status__in=ENDED) & ~Q(recipe_type='continued_pretraining'), 'builds.ModelBuild': Q(status__in=ENDED), 'runners.ModelVersion': Q(), 'jobs.Job': Q(status__in=JOB_ENDED)}

SHOWS = ('runners.ChatConversation',)  # a chat shows the pictures it names


def dataset_unit(kind, dataset) -> Unit:
    ids = {str(dataset.dataset_id), *map(str, dataset.revisions(manager='all_objects').values_list('revision_id', flat=True))}
    count = dataset.revisions(manager='all_objects').aggregate(rows=Sum('row_count'))['rows'] or 0
    return Unit(kind, dataset.name, ids=ids, optional={'rows': count}).add('artifacts.Dataset', [dataset.pk])


def plan_for(dataset) -> tuple[Plan, list[dict], list[dict]]:
    """The plan once the finished work lets go, what was made from the data, and what still needs it."""
    first = Plan(dataset.tenant_id, [dataset_unit(DATASET, dataset)])
    learned, needed = set(), set()
    lets_go = set()
    for label, pk in first.kept.get(0, ()):
        whose = owner_of(label, pk, LEARNED)
        done = whose[0] in LEARNED and rows(whose[0]).filter(LEARNED[whose[0]], pk=whose[1]).exists()
        (learned if done else needed).add(whose)
        if done:
            lets_go.add((label, pk))
    plan = Plan(dataset.tenant_id, [dataset_unit(DATASET, dataset)], ignore=frozenset(lets_go)) if lets_go else first
    return plan, _named(ref for ref in learned if ref[0] != 'jobs.Job'), _named(needed)


def _named(refs) -> list[dict]:
    found = {describe(label, pk) for label, pk in refs}
    return [{'kind': kind, 'name': name} for kind, name in sorted(found)]


def preview(dataset) -> dict:
    """What a person sees before confirming: what goes, what was made from it, and what has to happen first."""
    plan, learned, needed = plan_for(dataset)
    files = rows('artifacts.Artifact').filter(pk__in=plan.units[0].records['artifacts.Artifact'])
    shown = {'name': dataset.name, 'versions': len(plan.units[0].records['artifacts.DatasetRevision']), 'rows': plan.units[0].optional['rows'],
             'files': files.count(), 'bytes': files.aggregate(size=Sum('byte_size'))['size'] or 0, 'learned': learned, 'needed': needed}
    return {**shown, 'digest': hashlib.sha256(json.dumps(shown, sort_keys=True).encode()).hexdigest()}


def stop_dataset(deletion) -> None:
    if (dataset := _dataset(deletion)) is not None:
        _allowed(plan_for(dataset), deletion)


def _allowed(found, deletion) -> Plan:
    plan, learned, needed = found
    if needed or (learned and not deletion.options.get('models_stay')):
        raise Refused('in_use', [item['name'] for item in needed or learned])
    return plan


def remove_dataset(deletion):
    dataset = _dataset(deletion, lock=True)
    if dataset is None:
        return [], {}
    files, counts = _allowed(plan_for(dataset), deletion).remove()
    return files, {'files': len(files), 'records': sum(counts.values())}


def _dataset(deletion, *, lock=False):
    query = rows('artifacts.Dataset').filter(tenant_id=deletion.tenant_id, dataset_id=deletion.target)
    return (query.select_for_update() if lock else query).first()


def file_unit(artifact) -> Unit:
    return Unit(FILE, ids={str(artifact.artifact_id)}).add('artifacts.Artifact', [artifact.pk])


def file_plan(artifact) -> Plan:
    return Plan(artifact.tenant_id, [file_unit(artifact)], needing=SHOWS)


def users_of(artifact) -> list[dict]:
    """What uses a file. A copy made from it (examples prepared from an upload) stands for what uses that copy."""
    found: set[tuple] = set()
    for label, pk in file_plan(artifact).kept.get(0, ()):
        copy = rows(label).filter(pk=pk).first() if label == 'artifacts.Artifact' else None
        above = file_plan(copy).kept.get(0, set()) - {('artifacts.Artifact', artifact.pk)} if copy else set()
        found |= above or {(label, pk)}
    return _named(found)


def stop_file(deletion) -> None:
    """Nothing works on a file by itself."""


def remove_file(deletion):
    artifact = rows('artifacts.Artifact').select_for_update().filter(tenant_id=deletion.tenant_id, artifact_id=deletion.target).first()
    if artifact is None:
        return [], {}
    plan = file_plan(artifact)
    if plan.kept:
        users = plan.kept[0]
        copies = rows('artifacts.Artifact').filter(pk__in=[pk for label, pk in users if label == 'artifacts.Artifact']).values('artifact_id')
        if open_ones().filter(tenant_id=deletion.tenant_id, kind=FILE, target__in=copies).count() == len(users):
            raise StillWorking  # only copies that are being deleted themselves name it, so it goes right after them
        raise Refused('in_use', [item['name'] for item in _named(users)])
    files, _ = plan.remove()
    return files, {'files': len(files)}
