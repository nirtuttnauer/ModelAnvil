"""Deleting something for good: what belongs to it, what something else still uses, and removing it in steps that can stop.

A kind of deletion (a build, a dataset, a project) describes itself as ``Unit``s: a few records that go together, with
the files they own. ``Plan`` then looks for anything outside those units that refers to them, through a relation or by
naming one of their ids in a text or JSON field. A unit something else uses is kept whole, and so is what that unit
needs. A table nobody listed here counts as a use, so a new feature makes a deletion keep too much, never too little.

``run`` carries one ``Deletion`` through its steps, and any process may take over after a stop:

1. ``stopping``: work on it is stopped, and waited for, because a running step would write new records and files.
2. All records go in one transaction, which also writes down the files that have to follow.
3. ``files``: each file is removed. Removing one that is gone already is harmless, so this step can be repeated.

Only ids and counts are kept, and errors are recorded by type, because their words can quote what was deleted.
"""
from __future__ import annotations

import logging
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import timedelta
from functools import lru_cache
from itertools import product
from typing import Any, Callable

from django.apps import apps
from django.db import connection, models, transaction
from django.db.models import Q
from django.db.models.functions import Cast
from django.utils import timezone

from modelanvil.core.models import Deletion

logger = logging.getLogger(__name__)

CLAIM = timedelta(minutes=10)
WAIT = timedelta(seconds=5)  # between looks at work that is still stopping
RETRY = timedelta(minutes=1)
NEEDLES = 40  # ids searched for in one query

# Records that exist only for the record they point at, so they go with it.
PARTS = {'artifacts.DatasetRevision': ('dataset',), 'artifacts.TransferSession': ('artifact',), 'artifacts.WorkerArtifactGrant': ('attempt', 'artifact'),
         'artifacts.LineageEdge': ('parent_artifact', 'child_artifact'), 'jobs.JobAttempt': ('job',),
         'runners.TrainingCheckpoint': ('training_run',), 'runners.TrainingInsight': ('training_run',), 'runners.EvaluationRun': ('candidate_model_version',),
         'runners.EvaluationCaseResult': ('run',), 'runners.EvaluationMetric': ('run',), 'core.ImprovementDecision': ('evaluation', 'training'),
         'runners.InferenceRequest': ('model_version',), 'runners.ChatComparison': ('first_request', 'second_request'),
         'runners.ExchangeListing': ('model_version',), 'runners.ScoreCheck': ('listing',), 'runners.EvaluationSuiteVersion': (),
         'agent_access.AgentGrant': (), 'runners.ChatReplyRating': ('conversation',)}

# Records that say what happened or belong to the person's own use of something. They may name what was deleted and stay
# as they are; none of them needs it to keep working. ``when`` narrows this down to the rows that are finished.
HISTORY: dict[str, Q] = {label: Q() for label in (
    'core.AuditEvent', 'core.ActivationEvent', 'core.CleanupRun', 'core.Deletion', 'core.IdempotencyKey', 'jobs.OutboxEvent', 'live.LiveChange',
    'artifacts.DeletionTombstone', 'budgets.UsageEvent', 'budgets.UsageAdjustment', 'budgets.BudgetReservation', 'jobs.DeviceClaim', 'runners.ModelMemoryEntry',
    'runners.FailureReport', 'runners.CapturedExchange', 'runners.TrafficCapture', 'runners.ChatConversation', 'runners.ChatReplyRating',
    'runners.ChatExample', 'runners.ChatComparison', 'runners.ScoreCheck', 'runners.ConversationTestSet', 'builds.BuiltModel')}
HISTORY |= {'runners.DeploymentCanary': ~Q(status='running'), 'runners.EvaluationRun': Q(status__in=('completed', 'failed', 'cancelled')),
            'runners.EvaluationMetric': Q(), 'runners.EvaluationCaseResult': Q(),
            'runners.ImprovementCycle': Q(status__in=('promoted', 'held', 'failed'))}

# Columns that only say what a finished record was compared with or came from. The other columns of the record still count.
CAME_FROM = {'builds.ModelBuild': (Q(status__in=('completed', 'cancelled')), ('previous', 'result')),
             # A fixed blind test says which build wrote it. All versions of the model share the test, and it holds its own cases.
             'runners.EvaluationSuiteVersion': (Q(schema_id='blind_test_v1'), ('origin', 'cases'))}

# Saved answers to repeated requests and messages between services: copies, removed when they name what is deleted.
COPIES = ('core.IdempotencyKey', 'jobs.OutboxEvent')

# Columns that hold the number of a dataset version without a relation.
NUMBERED = {'builds.ModelBuild': 'dataset_revision', 'runners.ImprovementCycle': 'dataset_revision'}

# These two protect each other, so they let go before either is deleted.
LET_GO = {'runners.TrainingRun': ('recovery_parent', 'recovery_checkpoint')}


@lru_cache(maxsize=None)
def order() -> tuple[str, ...]:
    """Every table, with what points at something before it, so that no protected relation is in the way."""
    points: dict[str, set] = {}
    for table in apps.get_models():
        points[table._meta.label] = {item.related_model._meta.label for item in table._meta.concrete_fields
                                     if item.is_relation and item.remote_field.on_delete is not models.SET_NULL
                                     and item.name not in LET_GO.get(table._meta.label, ())} - {table._meta.label}
    found: list[str] = []
    while points:
        free = sorted(set(points) - set().union(*points.values()))
        if not free:
            raise RuntimeError(f'These tables protect each other: {sorted(points)}.')
        found += free
        for label in free:
            del points[label]
    return tuple(found)


def delete_rows(gone: dict[str, set]) -> Counter:
    """Delete these records of any tables. Call it inside a transaction."""
    for label, names in LET_GO.items():
        for part in _parts(sorted(gone.get(label, ()), key=str)):
            rows(label).filter(pk__in=part).update(**dict.fromkeys(names))
    for label, name in NUMBERED.items():
        for part in _parts(sorted(gone.get('artifacts.DatasetRevision', ()))):
            rows(label).filter(**{f'{name}__in': part}).update(**{name: None})
    counts: Counter = Counter()
    for label in order():
        for part in _parts(sorted(gone.get(label, ()), key=str)):
            rows(label).filter(pk__in=part).delete()
        counts[label] = len(gone.get(label, ()))
    return counts


def unshared(tenant, files) -> list[str]:
    """The files no record points at any more. A file two records point at stays until the last one is gone."""
    left: set[str] = set()
    for part in _parts(list(files)):
        left |= set(rows('artifacts.Artifact').filter(tenant_id=tenant, object_key__in=part).values_list('object_key', flat=True))
    return [key for key in files if key not in left]


class Refused(ValueError):
    """It cannot be deleted now. ``code`` says why, ``names`` what is in the way. Only their number is stored: a name could outlive what it names."""

    def __init__(self, code: str, names=()):
        super().__init__(code)
        self.code, self.names = code, list(names)


class StillWorking(Exception):
    """Something is still being stopped; look again in a moment."""


def model(label: str) -> type[models.Model]:
    return apps.get_model(label)


def rows(label: str):
    return model(label)._base_manager


@dataclass
class Unit:
    """Records that are deleted or kept together. ``ids`` are the public ids other records may name them by."""
    kind: str
    name: str = ''
    records: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    ids: set[str] = field(default_factory=set)
    optional: dict = field(default_factory=dict)  # details for the person, such as a count of rows

    def add(self, label: str, pks) -> Unit:
        self.records[label] |= set(pks)
        return self

    def expand(self) -> None:
        """Add the records that exist only for the ones already here, until there are no more."""
        waiting = {label: set(pks) for label, pks in self.records.items()}
        while waiting:
            found: dict[str, set] = defaultdict(set)
            for label, pks in waiting.items():
                for related, name in _relations(label):
                    if name in PARTS.get(related, ()):
                        new = set(rows(related).filter(**{f'{name}__in': pks}).values_list('pk', flat=True)) - self.records[related]
                        self.records[related] |= new
                        found[related] |= new
                if label == 'runners.EvaluationRun':
                    jobs = set(rows(label).filter(pk__in=pks, job__isnull=False).values_list('job_id', flat=True)) - self.records['jobs.Job']
                    self.records['jobs.Job'] |= jobs
                    found['jobs.Job'] |= jobs
            waiting = {label: pks for label, pks in found.items() if pks}


@lru_cache(maxsize=None)
def _relations(label: str) -> tuple[tuple[str, str], ...]:
    """Every (table, column) that points at this table, also the ones without a name on this side (``related_name='+'``)."""
    return tuple((item.related_model._meta.label, item.field.name) for item in model(label)._meta.get_fields(include_hidden=True)
                 if item.auto_created and not item.concrete and (item.one_to_many or item.one_to_one))


@lru_cache(maxsize=None)
def _text_columns() -> dict[str, tuple[str, ...]]:
    """The columns of every workspace table that can name an id in text or JSON."""
    found = {}
    for table in apps.get_models():
        names = {item.name for item in table._meta.concrete_fields}
        if 'tenant_id' not in names:
            continue
        columns = tuple(item.name for item in table._meta.concrete_fields
                        if isinstance(item, (models.JSONField, models.TextField, models.UUIDField)) and item.name != 'tenant_id'
                        or isinstance(item, models.CharField) and (item.max_length or 0) >= 32 and not item.choices)
        if columns:
            found[table._meta.label] = columns
    return found


def _naming(label: str, columns, tenant, needles):
    """The rows of one table that name any of these ids, with the text to look in."""
    query, wanted = rows(label).filter(tenant_id=tenant), Q()
    text = [name for name in columns if not isinstance(model(label)._meta.get_field(name), models.UUIDField)]
    exact = [name for name in columns if name not in text]
    for name in text:
        for needle in needles:
            wanted |= Q(**{f'{name}_text__contains': needle})
    for name in exact:
        wanted |= Q(**{f'{name}__in': needles})
    return query.annotate(**{f'{name}_text': Cast(name, models.TextField()) for name in text}).filter(wanted), [*(f'{name}_text' for name in text), *exact]


class Plan:
    """What goes, what stays and why, worked out from the units a kind of deletion proposes."""

    def __init__(self, tenant, units: list[Unit], *, ignore=frozenset(), needing=()):
        """``ignore`` are (table, pk) pairs that name a unit without needing it. ``needing`` are tables of ``HISTORY`` that do need what
        they name here: a chat works without the model it was with, but not without its picture."""
        self.tenant, self.units, self.ignore, self.needing = tenant, units, ignore, needing
        for unit in units:
            unit.expand()
            _add_files(tenant, unit)
        self.kept: dict[int, set] = {}  # unit index -> the records outside that use it
        self._decide()

    def _decide(self) -> None:
        owner = {(label, pk): index for index, unit in enumerate(self.units) for label, pks in unit.records.items() for pk in pks}
        users: dict[int, set] = defaultdict(set)
        for index, unit in enumerate(self.units):
            for label, pks in unit.records.items():
                for related, name in _relations(label):
                    if pks:
                        found = rows(related).filter(**{f'{name}__in': pks})
                        if model(related)._meta.get_field(name).remote_field.on_delete is models.SET_NULL:
                            found = found.exclude(pk__in=self._finished(related))
                            when, only_say = CAME_FROM.get(related, (Q(), ()))
                            if name in only_say:
                                found = found.exclude(when)
                        users[index] |= {(related, pk) for pk in found.values_list('pk', flat=True)}
            versions = unit.records.get('artifacts.DatasetRevision')
            for label, name in NUMBERED.items() if versions else ():
                users[index] |= {(label, pk) for pk in rows(label).filter(**{f'{name}__in': versions}).exclude(pk__in=self._finished(label)).values_list('pk', flat=True)}
        named = {needle: index for index, unit in enumerate(self.units) for needle in unit.ids}
        needles = sorted(named)
        for label, columns in _text_columns().items():
            if label in HISTORY and HISTORY[label] == Q() and label not in self.needing:
                continue
            when, only_say = CAME_FROM.get(label, (Q(), ()))
            looks = [(columns, ~when), (tuple(name for name in columns if name not in only_say), when)] if only_say else [(columns, Q())]
            for (look, which), start in product(looks, range(0, len(needles), NEEDLES)):
                part = needles[start:start + NEEDLES]
                query, texts = _naming(label, look, self.tenant, part)
                for pk, *values in query.filter(which).exclude(pk__in=self._finished(label)).values_list('pk', *texts):
                    text = ' '.join(str(value) for value in values)
                    for needle in part:
                        if needle in text:
                            users[named[needle]].add((label, pk))
        # A kept unit uses other units too, so go round until nothing changes.
        changed = True
        while changed:
            changed = False
            for index in range(len(self.units)):
                if index in self.kept:
                    continue
                outside = {ref for ref in users[index] - self.ignore if owner.get(ref) is None or (owner[ref] != index and owner[ref] in self.kept)}
                if outside:
                    self.kept[index], changed = outside, True

    def _finished(self, label):
        """The rows of a table that only say what happened."""
        when = HISTORY.get(label)
        if when is None or label in self.needing:
            return ()
        return rows(label).filter(when).values('pk')

    @property
    def going(self) -> list[Unit]:
        return [unit for index, unit in enumerate(self.units) if index not in self.kept]

    @property
    def staying(self) -> list[tuple[Unit, list[dict]]]:
        """The units that are kept, each with what uses it."""
        return [(self.units[index], self._reasons(found)) for index, found in sorted(self.kept.items())]

    def _reasons(self, found) -> list[dict]:
        owner = {(label, pk): unit for unit in self.units for label, pks in unit.records.items() for pk in pks}
        reasons = {}
        for label, pk in sorted(found, key=str):
            unit = owner.get((label, pk))
            kind, name = (unit.kind, unit.name) if unit else describe(label, pk)
            reasons[kind, name] = {'kind': kind, 'name': name}
        return list(reasons.values())

    def total(self, label: str) -> int:
        return len({pk for unit in self.going for pk in unit.records.get(label, ())})

    def file_rows(self):
        pks = {pk for unit in self.going for pk in unit.records.get('artifacts.Artifact', ())}
        return rows('artifacts.Artifact').filter(pk__in=pks)

    def remove(self) -> tuple[list[str], Counter]:
        """Delete every record that goes. Call it inside a transaction. Returns the files to remove after it and counts."""
        gone: dict[str, set] = defaultdict(set)
        for unit in self.going:
            for label, pks in unit.records.items():
                gone[label] |= pks
        files = _keys(self.file_rows())
        counts = delete_rows(gone)
        self._remove_copies()
        return unshared(self.tenant, files), counts

    def _remove_copies(self) -> None:
        needles = sorted({needle for unit in self.going for needle in unit.ids})
        for label in COPIES:
            for part in _parts(needles, NEEDLES):
                query, _ = _naming(label, _text_columns()[label], self.tenant, part)
                rows(label).filter(pk__in=list(query.values_list('pk', flat=True))).delete()


def _parts(items, size=500):
    return (items[start:start + size] for start in range(0, len(items), size))


def _add_files(tenant, unit: Unit) -> None:
    """The files this unit made: named after one of its ids, or the uploads its dataset was prepared from."""
    artifacts = rows('artifacts.Artifact').filter(tenant_id=tenant)
    ids = sorted(unit.ids)
    found = set()
    for part in _parts(ids, NEEDLES):
        made = Q()
        for value in part:
            made |= Q(object_key__contains=f'/{value}/') | Q(metadata__cpu_export__run_id=value)
        found |= set(artifacts.filter(made).values_list('pk', flat=True))
    revisions = rows('artifacts.DatasetRevision').filter(pk__in=unit.records.get('artifacts.DatasetRevision', ()))
    inputs = [(metadata or {}).get('input_artifact_id') for metadata in revisions.values_list('metadata', flat=True)]
    found |= set(artifacts.filter(artifact_id__in=[value for value in inputs if value]).values_list('pk', flat=True))
    found |= {pk for pk in revisions.values_list('manifest_artifact_id', flat=True) if pk}
    unit.records['artifacts.Artifact'] |= found
    unit.expand()
    unit.ids |= {str(value) for value in artifacts.filter(pk__in=found).values_list('artifact_id', flat=True)}


def _keys(artifacts) -> list[str]:
    """Every stored object behind these files, the parts of unfinished uploads included."""
    keys = set(artifacts.values_list('object_key', flat=True))
    for manifest in rows('artifacts.TransferSession').filter(artifact__in=artifacts.values('pk'), parts_purged_at__isnull=True).values_list('part_manifest', flat=True):
        keys |= {part['object_key'] for part in manifest.values() if isinstance(part, dict) and part.get('object_key')}
    return sorted(keys)


def _file_name(row) -> str:
    """The name a person gave a file. ModelAnvil names its own files by an id, which tells a person nothing."""
    name = row.object_key.rsplit('/', 1)[-1]
    try:
        uuid.UUID(name.split('.', 1)[0])
    except ValueError:
        return name
    return ''


def _model_name(row) -> str:
    from modelanvil.builds.names import display_name
    return display_name(row)


# What the person is told uses something. The screen has the words for each kind; a kind it does not know reads as "another record".
WHO: dict[str, tuple[str, Callable[[Any], str]]] = {
    'builds.ModelBuild': ('build', lambda row: f'{row.model.name} {row.version}'), 'runners.ModelDeployment': ('deployment', lambda row: row.name),
    'runners.TrainingRun': ('training', lambda row: f'{row.created_at:%Y-%m-%d %H:%M}'), 'runners.ModelVersion': ('model', _model_name),
    'artifacts.DatasetRevision': ('dataset', lambda row: row.dataset.name), 'artifacts.Dataset': ('dataset', lambda row: row.name),
    'runners.ChatConversation': ('chat', lambda row: row.title), 'runners.EvaluationRun': ('evaluation', lambda row: row.suite_version.suite.name), 'annotation.ApplicationFeedback': ('app_feedback', lambda row: ''),
    'rag.ResearchSession': ('research', lambda row: row.title), 'rag.RAGGeneration': ('research', lambda row: ''), 'data.RecipeRun': ('recipe', lambda row: ''),
    'artifacts.Artifact': ('file', _file_name), 'runners.ExchangeAdoption': ('shared', lambda row: ''), 'releases.ReleaseVersion': ('release', lambda row: row.release.name), 'annotation.LabelingCampaign': ('labeling', lambda row: row.name)}


def owner_of(label: str, pk, known) -> tuple[str, Any]:
    """A part speaks for the record it belongs to: a checkpoint names the data its training used."""
    while label not in known:
        found = next(((name, value) for name in PARTS.get(label, ()) if (value := rows(label).filter(pk=pk).values_list(name, flat=True).first())), None)
        if found is None:
            break
        label, pk = model(label)._meta.get_field(found[0]).related_model._meta.label, found[1]
    return label, pk


def describe(label: str, pk) -> tuple[str, str]:
    label, pk = owner_of(label, pk, WHO)
    kind, name = WHO.get(label, ('record', lambda row: str(row._meta.verbose_name)))
    row = rows(label).filter(pk=pk).first()
    return kind, name(row) if row else ''


# -- carrying one out -----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Kind:
    """``stop`` ends the work on the target, raising ``StillWorking`` until it has. ``remove`` deletes the records inside a
    transaction and returns the files to remove and a summary. Both may raise ``Refused``."""
    stop: Callable[[Deletion], None]
    remove: Callable[[Deletion], tuple[list[str], dict]]


def kinds() -> dict[str, Kind]:
    from modelanvil.artifacts import removal as data
    from modelanvil.builds import removal as builds
    from modelanvil.identity import removal as projects
    from modelanvil.runners import chat_removal as chats
    return {'model_build': Kind(builds.stop, builds.remove), 'dataset': Kind(data.stop_dataset, data.remove_dataset), 'file': Kind(data.stop_file, data.remove_file),
            'conversation': Kind(chats.stop, chats.remove), 'project': Kind(projects.stop, projects.remove)}


def start(kind: str, target, project, options: dict, *, tenant=None) -> Deletion:
    """Write the deletion down, or take up one that was refused before. Callers have seen that the target exists, so one that
    is marked as done did not remove it and starts over too."""
    deletion, new = Deletion.all_objects.select_for_update().get_or_create(
        tenant_id=tenant or project.tenant_id, kind=kind, target=target, defaults={'project': project, 'options': options})
    if not new:
        Deletion.all_objects.filter(pk=deletion.pk).update(next_at=timezone.now(), error='')
        if deletion.state in (Deletion.State.REFUSED, Deletion.State.DONE):
            Deletion.all_objects.filter(pk=deletion.pk).update(state=Deletion.State.STOPPING, options=options, summary={}, finished_at=None)
        deletion.refresh_from_db()
    return deletion


def carry_out(kind: str, target, project, options: dict | None = None, *, tenant=None) -> Deletion:
    """Delete something small at once. Files a stop leaves are removed by the clean-up service."""
    with transaction.atomic():
        found = start(kind, target, project, options or {}, tenant=tenant)
    run(found.pk)
    found.refresh_from_db()
    return found


def open_ones():
    return Deletion.all_objects.filter(state__in=(Deletion.State.STOPPING, Deletion.State.FILES))


def run(pk) -> Deletion | None:
    """Carry one deletion as far as it goes now. Returns it, or None when another process has it or it is not time yet."""
    now, token = timezone.now(), uuid.uuid4()
    free = Q(claimed_until__isnull=True) | Q(claimed_until__lte=now) | Q(claimed_until__gt=now + 2 * CLAIM)
    if not open_ones().filter(free, pk=pk, next_at__lte=now).update(claim=token, claimed_until=now + CLAIM):
        return None
    mine = Deletion.all_objects.filter(pk=pk, claim=token)
    deletion = mine.get()
    end: dict[str, Any] = {}
    try:
        if deletion.state == Deletion.State.STOPPING:
            step = kinds()[deletion.kind]
            step.stop(deletion)
            with transaction.atomic():
                files, summary = step.remove(deletion)
                deletion.state, deletion.files, deletion.summary = Deletion.State.FILES, files, summary
                if not mine.update(state=deletion.state, files=files, summary=summary):
                    raise StillWorking  # the claim lapsed; the process that has it now does this step
        _remove_files(deletion, mine)
        end = {'state': Deletion.State.DONE, 'files': [], 'error': '', 'finished_at': timezone.now()}
    except StillWorking:
        end = {'next_at': timezone.now() + WAIT}
    except Refused as refusal:
        end = {'state': Deletion.State.REFUSED, 'summary': {'code': refusal.code, 'count': len(refusal.names)}, 'error': ''}
    except Exception as exc:  # noqa: BLE001 - recorded for the person, and tried again
        logger.error('Deleting a %s stopped (%s). It tries again.', deletion.kind, type(exc).__name__)
        end = {'error': type(exc).__name__[:80], 'attempts': deletion.attempts + 1, 'next_at': timezone.now() + RETRY * min(30, deletion.attempts + 1)}
    mine.update(claim=None, claimed_until=None, **end)
    return Deletion.all_objects.get(pk=pk)


def _remove_files(deletion: Deletion, mine) -> None:
    from modelanvil.artifacts.storage import artifact_storage_backend
    backend, files = artifact_storage_backend(), list(deletion.files)
    while files:
        for key in files[:50]:
            backend.delete(deletion.tenant_id, key)
        files = files[50:]
        if not mine.update(files=files, claimed_until=timezone.now() + CLAIM):
            raise StillWorking
    if connection.vendor == 'sqlite' and not connection.in_atomic_block:
        with connection.cursor() as cursor:
            cursor.execute('PRAGMA wal_checkpoint(TRUNCATE)')  # a write-ahead log can still hold the old pages


def run_open() -> int:
    """Carry on every deletion that is due, for example after a restart."""
    return sum(run(pk) is not None for pk in list(open_ones().filter(next_at__lte=timezone.now()).values_list('pk', flat=True)))
