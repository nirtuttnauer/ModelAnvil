"""Deleting a build with what it made: its examples, training, model, blind test and key (``modelanvil.ops.deletion``)."""
from __future__ import annotations

import hashlib
import json

from django.db.models import Sum
from django.utils import timezone

from modelanvil.artifacts.removal import dataset_unit
from modelanvil.builds import homes, pipeline
from modelanvil.builds.models import ACTIVE, BuiltModel, ModelBuild
from modelanvil.ops.deletion import Plan, Refused, StillWorking, Unit, rows

KIND = 'model_build'
ENDED = ('completed', 'failed', 'cancelled')


def units(build, *, with_source=False) -> list[Unit]:
    """What belongs to a build, before looking at who else uses it."""
    tenant = build.tenant_id
    parts = [Unit('build', build.name, ids={str(build.build_id)}).add('builds.ModelBuild', [build.pk]).add('identity.ApiKey', _keys_of(build))]

    # The datasets this build uploaded carry its id in their name (pipeline.training_data).
    made = rows('artifacts.Dataset').filter(tenant_id=tenant, project=build.project, name__contains=f', build {build.build_id.hex[-8:]}-')
    revisions = rows('artifacts.DatasetRevision').filter(dataset__in=made)
    parts += [dataset_unit('examples', dataset) for dataset in made]

    # Its training, with attempts that ended without a model and the runs a stopped one was carried on in.
    training = rows('runners.TrainingRun').filter(tenant_id=tenant)
    runs = set(training.filter(run_id=build.training_run).values_list('pk', flat=True)) if build.training_run else set()
    runs |= set(training.filter(dataset_revision__in=revisions, output_model_version=None, status__in=('failed', 'cancelled')).values_list('pk', flat=True))
    while more := (set(training.filter(pk__in=runs, recovery_parent__isnull=False).values_list('recovery_parent', flat=True))
                   | set(training.filter(recovery_parent__in=runs).values_list('pk', flat=True))) - runs:
        runs |= more
    versions = {build.output_version_id} if build.output_version_id else set()
    for run in training.filter(pk__in=runs).select_related('job').order_by('pk'):
        ids = {str(run.run_id), *([str(run.job.job_id)] if run.job else [])}
        parts.append(Unit('training', f'{run.created_at:%Y-%m-%d %H:%M}', ids=ids, optional={'steps': run.current_step or (run.total_steps if run.status == 'completed' else 0)})
                     .add('runners.TrainingRun', [run.pk]).add('jobs.Job', [run.job_id] if run.job_id else []))
        versions |= {run.output_model_version_id} if run.output_model_version_id else set()
    parts += [_model(version) for version in rows('runners.ModelVersion').select_related('model').filter(pk__in=versions).order_by('pk')]
    if build.test_version_id:
        parts.append(_test(build))
    if with_source and build.source_revision_id:
        parts.append(dataset_unit('source', build.source_revision.dataset))
    return parts


def _keys_of(build):
    """Its key, and the ones from before it was carried on, which are switched off but carry its id, or its name in older ones."""
    names = [f'Model build {str(build.build_id)[-12:]}', f'Model build {build.name}'[:200]]
    named = rows('identity.ApiKey').filter(tenant_id=build.tenant_id, project=build.project, name__in=names, is_active=False)
    others = ModelBuild.all_objects.filter(tenant_id=build.tenant_id, agent_key__isnull=False).exclude(pk=build.pk).values('agent_key')
    return {*named.exclude(pk__in=others).values_list('pk', flat=True), *([build.agent_key_id] if build.agent_key_id else [])}


def _model(version) -> Unit:
    unit = Unit('model', version.model.name, ids={str(version.model_version_id)}).add('runners.ModelVersion', [version.pk])
    if not rows('runners.ModelVersion').filter(model=version.model_id).exclude(pk=version.pk).exists():
        unit.add('runners.Model', [version.model_id])
        unit.ids.add(str(version.model.model_id))
    return _emptied_feedback(unit, model_version=version)


def _emptied_feedback(unit, **about) -> Unit:
    """Feedback whose text was removed is only an empty record. Feedback with text counts as a use."""
    return unit.add('annotation.ApplicationFeedback', rows('annotation.ApplicationFeedback').filter(
        **about, deleted_at__isnull=False, cleanup_pending=False).values_list('pk', flat=True))


def _test(build) -> Unit:
    test = build.test_version
    unit = Unit('test', test.suite.name, ids={str(test.suite_version_id)}, optional={'cases': test.cases_count}).add('runners.EvaluationSuiteVersion', [test.pk])
    if not rows('runners.EvaluationSuiteVersion').filter(suite=test.suite_id).exclude(pk=test.pk).exists():
        unit.add('runners.EvaluationSuite', [test.suite_id])
        unit.ids.add(str(test.suite.suite_id))
    return _emptied_feedback(unit, evaluation_suite=test)


def plan_for(build, *, with_source=False, once_free=False) -> Plan:
    """``once_free`` leaves out what serves this version now. Only for showing the list: nothing goes while it is served."""
    ignore = {('runners.ModelDeployment', pk) for pk in _past_deployments(build).values_list('pk', flat=True)}
    if once_free and build.output_version_id:
        ignore |= {('runners.ModelDeployment', pk) for pk in rows('runners.ModelDeployment').filter(model_version=build.output_version_id).values_list('pk', flat=True)}
        ignore |= {('runners.DeploymentCanary', pk) for pk in _trials(build).values_list('pk', flat=True)}
    return Plan(build.tenant_id, units(build, with_source=with_source), ignore=frozenset(ignore))


def preview(build, *, with_source=False) -> dict:
    """What a person sees before confirming: what goes, what stays and why, and what has to happen first."""
    plan = plan_for(build, with_source=with_source, once_free=True)
    files = plan.file_rows().aggregate(size=Sum('byte_size'))['size'] or 0
    removed = [{'kind': unit.kind, 'name': unit.name, **unit.optional} for unit in plan.going]
    kept = [{'kind': unit.kind, 'name': unit.name, 'reason': 'in_use', 'used_by': used} for unit, used in plan.staying]
    if build.source_revision_id and not with_source:
        kept.append({'kind': 'source', 'name': build.source_revision.dataset.name, 'reason': 'yours', 'used_by': []})
    shown = {'removed': removed, 'kept': kept, 'serving': _live(build), 'trying': _tried(build), 'bytes': files, 'files': plan.file_rows().count(),
             'answers': plan.total('runners.InferenceRequest'), 'evaluations': plan.total('runners.EvaluationRun'),
             'taught': _taught(build), 'shared_copies': plan.total('runners.ExchangeListing'), 'working': build.status in ACTIVE, 'with_source': with_source}
    # What the person agrees to. Sizes and counts move while a build works, so they are left out.
    agreed = [[(item['kind'], item['name']) for item in removed], [(item['kind'], item['name'], item['used_by']) for item in kept], shown['serving'], shown['trying'], with_source]
    return {**shown, 'digest': hashlib.sha256(json.dumps(agreed, sort_keys=True).encode()).hexdigest()}


def _taught(build) -> list[int]:
    """The versions that were built from this one. They hold a copy of its training rows, which stays with them."""
    found, seen, more = [], set(), {build.pk}
    while more:
        seen |= more
        later = ModelBuild.all_objects.filter(previous__in=more).exclude(pk__in=seen).values_list('pk', 'version')
        found += [version for _, version in later]
        more = {pk for pk, _ in later}
    return sorted(found)


def _past_deployments(build):
    """Deployments that served this version before and serve another one now. Their history may name it."""
    return rows('runners.ModelDeployment').filter(tenant_id=build.tenant_id).exclude(model_version=build.output_version_id)


def serving(build) -> list[str]:
    """The deployments apps get this version's answers from now, or some of them while it is tried out."""
    return sorted({*_live(build), *_tried(build)})


def _live(build):
    version = build.output_version_id
    return list(rows('runners.ModelDeployment').filter(model_version=version).order_by('name').values_list('name', flat=True)) if version else []


def _trials(build):
    return rows('runners.DeploymentCanary').filter(candidate_version=build.output_version_id or 0, status='running')


def _tried(build):
    return list(rows('runners.ModelDeployment').filter(pk__in=_trials(build).values('deployment')).order_by('name').values_list('name', flat=True))


def holding(plan) -> list[str] | None:
    """What keeps the build itself, or None when it goes. Nothing it made is deleted without it."""
    return next(([user['name'] or user['kind'] for user in users] for unit, users in plan.staying if unit.kind == 'build'), None)


def stop(deletion) -> None:
    """End the build's work. New records and files could still appear until its runner and its training have let go."""
    build = _build(deletion)
    if build is None:
        return
    if names := serving(build):
        raise Refused('in_use', names)
    if (names := holding(plan_for(build, with_source=bool(deletion.options.get('source'))))) is not None:
        raise Refused('needed', names)
    halt(build)
    build.refresh_from_db()
    if pipeline.claimed(build, timezone.now()):
        raise StillWorking
    for run in rows('runners.TrainingRun').filter(tenant_id=build.tenant_id, run_id=build.training_run or None).select_related('job'):
        if run.status not in ENDED or (run.job and run.job.status in ('queued', 'running')):
            raise StillWorking


def halt(build) -> None:
    """Switch its key off, and cancel it when it is still going. Safe to repeat."""
    pipeline.revoke_key(build)
    # A failed build could be carried on while it is being deleted, so it counts as cancelled from here.
    ModelBuild.all_objects.filter(pk=build.pk, status__in=(*ACTIVE, 'failed')).update(status='cancelled', finished_at=build.finished_at or timezone.now())
    pipeline.stop_training(build)


def remove(deletion):
    build = _build(deletion, lock=True)
    if build is None:
        return [], {}
    if names := serving(build):
        raise Refused('in_use', names)
    plan = plan_for(build, with_source=bool(deletion.options.get('source')))
    if (names := holding(plan)) is not None:
        raise Refused('needed', names)
    home, version = build.model_id, build.output_version
    gone = {unit.kind for unit in plan.going}
    if version and 'model' in gone:
        _forget(build, str(version.model_version_id))
    files, counts = plan.remove()
    if not homes.remove_if_empty(home):
        _choose_test(home)
    return files, {'files': len(files), 'records': sum(counts.values()), 'kept': sorted({unit.kind for unit, _ in plan.staying})}


def _forget(build, version_id) -> None:
    """Take the version out of every deployment's history, so rolling back can't choose it."""
    for item in _past_deployments(build).select_for_update().filter(history__icontains=version_id):
        item.history = [entry for entry in item.history if entry.get('model_version_id') != version_id]
        item.save(update_fields=['history', 'updated_at'])


def _choose_test(home) -> None:
    """The model's test is the one of its newest version left, when its own was deleted."""
    for item in BuiltModel.all_objects.filter(pk=home, test_version=None):
        item.test_version_id = item.versions(manager='all_objects').filter(test_version__isnull=False).order_by('-version').values_list('test_version', flat=True).first()
        item.save(update_fields=['test_version', 'updated_at'])


def _build(deletion, *, lock=False):
    query = ModelBuild.all_objects.filter(tenant_id=deletion.tenant_id, build_id=deletion.target)
    return (query.select_for_update() if lock else query).first()

