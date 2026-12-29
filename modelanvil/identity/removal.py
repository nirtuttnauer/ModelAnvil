"""Deleting a project with everything in it (``modelanvil.ops.deletion``).

A project's records are the ones that point at it and the ones that exist only for those. If another project, or something
shared by the whole organization, uses one of them, the project can't be deleted until that ends: other projects never change.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache

from django.apps import apps
from django.db import models
from django.db.models import Q, Sum
from django.db.models.functions import Cast
from django.utils import timezone

from modelanvil.ops import deletion as steps
from modelanvil.ops.deletion import HISTORY, Refused, StillWorking, describe, rows

KIND = 'project'
UUID = re.compile(r'[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}')
STAYS = ('core.Deletion', 'core.AuditEvent')  # who deleted what, with ids and counts only
# Definitions without a project of their own. They go when only this project's records use them.
SHARED = {'annotation.LabelSchema': ('annotation.LabelingCampaign', 'label_schema'), 'annotation.RubricRevision': ('annotation.LabelingCampaign', 'rubric'),
          'runners.Model': ('runners.ModelVersion', 'model')}
COPIES = steps.COPIES
WORKING = ('queued', 'running')


@lru_cache(maxsize=None)
def _own_project(label: str) -> str | None:
    """The column that says which project a record belongs to."""
    names = {item.name for item in apps.get_model(label)._meta.concrete_fields}
    return 'project_id' if names & {'project', 'project_id'} else None


@lru_cache(maxsize=None)
def _public_ids(label: str) -> tuple[str, ...]:
    """The unique UUID columns other records may name this one by."""
    return tuple(item.name for item in apps.get_model(label)._meta.concrete_fields
                 if isinstance(item, models.UUIDField) and (item.unique or item.primary_key))


class Belongings:
    """The records of a project, and what outside it uses them."""

    def __init__(self, project):
        self.project, self.tenant = project, project.tenant_id
        self.records: dict[str, set] = defaultdict(set)
        self.users: set[tuple] = set()  # (table, pk) outside the project
        found = {'identity.Project': {project.pk}}
        while found:
            found = self._expand(found)
        self._files()
        self._named()

    def _add(self, label, pks) -> set:
        new = set(pks) - self.records[label]
        self.records[label] |= new
        return new

    def _expand(self, waiting) -> dict[str, set]:
        found: dict[str, set] = defaultdict(set)
        for label, pks in waiting.items():
            pks = self._add(label, pks)
            for related, name in steps._relations(label) if pks else ():
                if related in STAYS:
                    continue
                own, table = _own_project(related), rows(related)
                on_delete = apps.get_model(related)._meta.get_field(name).remote_field.on_delete
                for part in steps._parts(sorted(pks, key=str)):
                    using = table.filter(**{f'{name}__in': part})
                    if label == 'identity.Project' or (own is None and on_delete is not models.SET_NULL):
                        found[related] |= set(using.values_list('pk', flat=True))
                    elif own is None:
                        self._outside(related, using)
                    else:  # its own records are found through the project itself
                        self._outside(related, using.exclude(**{own: self.project.pk}))
        for label, (user, name) in SHARED.items():
            used = set(rows(user).filter(pk__in=found.get(user, ())).values_list(name, flat=True)) - {None}
            free = rows(label).filter(pk__in=used)
            if _own_project(label):
                free = free.filter(project=None)
            still = set(rows(user).filter(**{f'{name}__in': used}).exclude(pk__in=self.records[user] | found.get(user, set())).values_list(name, flat=True))
            found[label] |= set(free.exclude(pk__in=still).values_list('pk', flat=True))
        return {label: pks - self.records[label] for label, pks in found.items() if pks - self.records[label]}

    def _outside(self, label, using) -> None:
        if label in HISTORY:
            using = using.exclude(HISTORY[label]) if HISTORY[label] != Q() else using.none()
        self.users |= {(label, pk) for pk in using.values_list('pk', flat=True)}

    def _ids(self) -> set[str]:
        found = set()
        for label, pks in self.records.items():
            for name in _public_ids(label):
                for part in steps._parts(sorted(pks, key=str)):
                    found |= {str(value) for value in rows(label).filter(pk__in=part).values_list(name, flat=True) if value}
        return found

    def _files(self) -> None:
        """Files without a project that are stored under one of its records, such as checkpoints from before files had a project."""
        ids, found = self._ids(), set()
        for pk, key, metadata in rows('artifacts.Artifact').filter(tenant_id=self.tenant, project=None).values_list('pk', 'object_key', 'metadata'):
            made_by = ((metadata or {}).get('cpu_export') or {}).get('run_id')
            if ids & {*UUID.findall(key), str(made_by)}:
                found.add(pk)
        waiting = {'artifacts.Artifact': found} if found else {}
        while waiting:
            waiting = self._expand(waiting)

    def _named(self) -> None:
        """Records outside the project that name one of its records in text or JSON, and the saved copies that do."""
        ids = self._ids()
        for label, columns in steps._text_columns().items():
            if label in STAYS or (HISTORY.get(label) == Q() and label not in COPIES) or label == 'live.LiveChange':
                continue
            query = rows(label).filter(tenant_id=self.tenant)
            if own := _own_project(label):
                query = query.exclude(**{own: self.project.pk})
            if label in HISTORY and label not in COPIES:
                query = query.exclude(HISTORY[label])
            names = [f'{name}_text' for name in columns]
            for pk, *values in query.annotate(**{f'{name}_text': Cast(name, models.TextField()) for name in columns}).values_list('pk', *names).iterator():
                if pk not in self.records[label] and any(ids.intersection(UUID.findall(str(value))) for value in values if value):
                    if label in COPIES:
                        self.records[label].add(pk)
                    else:
                        self.users.add((label, pk))
        self.records['live.LiveChange'] |= set(rows('live.LiveChange').filter(tenant_id=self.tenant, project_id=self.project.pk).values_list('pk', flat=True))

    def files(self):
        return rows('artifacts.Artifact').filter(pk__in=self.records['artifacts.Artifact'])

    def outside(self) -> list[dict]:
        """What another project still uses, each with the project it is in."""
        found = set()
        for label, pk in self.users:
            row = rows(label).filter(pk=pk).first()
            project = getattr(row, 'project', None)
            found.add((*describe(label, pk), project.name if project else ''))
        return [{'kind': kind, 'name': name, 'project': project} for kind, name, project in sorted(found)]


def only_one(project) -> bool:
    return not rows('identity.Project').filter(tenant_id=project.tenant_id).exclude(pk=project.pk).exists()


def preview(project) -> dict:
    """What a person sees before confirming: how much of every kind goes, and what is in the way."""
    from modelanvil.ops import stored_text
    found = Belongings(project)
    kinds = []
    for kind in stored_text.KINDS:
        count = 0 if kind.workspace else sum(len(found.records.get(label, ())) for label in kind.counted)
        if count and kind.name != 'history':
            kinds.append({'kind': kind.name, 'count': count})
    live = sorted(rows('runners.ModelDeployment').filter(pk__in=found.records['runners.ModelDeployment']).values_list('name', flat=True))
    files = found.files()
    shown = {'name': project.name, 'kinds': kinds, 'live': live, 'keys': rows('identity.ApiKey').filter(pk__in=found.records['identity.ApiKey'], is_active=True).count(),
             'files': files.count(), 'bytes': files.aggregate(size=Sum('byte_size'))['size'] or 0, 'working': _working(project), 'needed': found.outside(), 'only_one': only_one(project)}
    # What the person agrees to. Counts move while people and apps use the project, so only what matters for the decision counts.
    agreed = [shown['name'], [item['kind'] for item in kinds], live, shown['needed'], shown['only_one']]
    return {**shown, 'digest': hashlib.sha256(json.dumps(agreed, sort_keys=True).encode()).hexdigest()}


def _working(project) -> int:
    from modelanvil.builds.models import ACTIVE
    return (rows('builds.ModelBuild').filter(project=project, status__in=ACTIVE).count()
            + rows('jobs.Job').filter(project=project, status__in=WORKING).count())


def _allowed(found: Belongings) -> Belongings:
    if only_one(found.project):
        raise Refused('only_one')
    if found.users:
        raise Refused('in_use', [item['name'] for item in found.outside()])
    return found


def halt(project) -> None:
    """Switch the project's keys off and end its work. Safe to repeat."""
    from modelanvil.builds import removal
    from modelanvil.builds.models import ACTIVE
    from modelanvil.jobs.models import Job
    from modelanvil.runners.training.registry import cancel_run
    rows('identity.ApiKey').filter(project=project, is_active=True).update(is_active=False)
    for build in rows('builds.ModelBuild').filter(project=project, status__in=ACTIVE):
        removal.halt(build)
    for run in rows('runners.TrainingRun').filter(project=project).exclude(status__in=('completed', 'failed', 'cancelled')):
        try:
            cancel_run(run)
        except ValueError:
            pass  # its job ended a moment ago
    jobs = rows('jobs.Job').filter(project=project)
    jobs.filter(status='queued').update(status='cancelled', desired_action=Job.DesiredAction.CANCEL)
    jobs.filter(status='running').update(desired_action=Job.DesiredAction.CANCEL)


def stop(deletion) -> None:
    from modelanvil.builds import pipeline
    project = _project(deletion)
    if project is None:
        return
    _allowed(Belongings(project))
    halt(project)
    if _working(project) or any(pipeline.claimed(build, timezone.now()) for build in rows('builds.ModelBuild').filter(project=project, claimed_until__isnull=False)):
        raise StillWorking


def remove(deletion):
    project = _project(deletion, lock=True)
    if project is None:
        return [], {}
    found = _allowed(Belongings(project))
    files = steps._keys(found.files())
    counts = steps.delete_rows(found.records)
    return steps.unshared(deletion.tenant_id, files), {'files': len(files), 'records': sum(counts.values())}


def _project(deletion, *, lock=False):
    query = rows('identity.Project').filter(tenant_id=deletion.tenant_id, pk=deletion.target)
    return (query.select_for_update() if lock else query).first()
