"""One home for each model: which model a build is a version of, its number, its test and what is live.

docs/decisions/005-one-home-for-each-model.md has the rules. A build is given its place on its first save. Two builds
are never put under one model because they share a name; a person says so, by starting a new version or by ``join``.
"""
from __future__ import annotations

import itertools
import uuid

from django.db import transaction
from django.db.models import F

from modelanvil.builds.models import ACTIVE, BuiltModel, ModelBuild, ModelFix


class HomeError(ValueError):
    """A change to a model that is refused; the message says why."""


class NameTaken(HomeError):
    pass


def free_name(wanted, taken):
    """``wanted``, or ``wanted-2``, ``wanted-3``... when it is taken, within the length a deployment name may have."""
    endings = itertools.chain([''], (f'-{number}' for number in itertools.count(2)))
    return next(name for ending in endings if (name := wanted[:48 - len(ending)].rstrip('-') + ending) not in taken)


def _taken_names(project_id):
    from modelanvil.runners.models import ModelDeployment
    return {*BuiltModel.all_objects.filter(project_id=project_id).values_list('app_name', flat=True),
            *ModelDeployment.all_objects.filter(project_id=project_id).values_list('name', flat=True)}


def place(build):
    """Give an unsaved build its model and its number. Runs in the transaction that saves the build."""
    from modelanvil.identity.models import Project
    from modelanvil.runners.model_spec import app_name
    task = (build.spec or {}).get('task') or ''
    if build.model_id is None:
        # Holding the project's row keeps two new models from choosing the same name for apps.
        Project.all_objects.select_for_update().get(pk=build.project_id)
        build.model = BuiltModel.all_objects.create(tenant_id=build.tenant_id, project_id=build.project_id, name=build.name,
                                                    app_name=free_name(app_name(build.name, build.spec or {}), _taken_names(build.project_id)), task=task)
    elif build.model.project_id != build.project_id:
        raise HomeError('This model is in another project.')
    elif build.model.task != task:
        raise HomeError(f'This model does another kind of job ({build.model.task}), so this build ({task}) cannot be a version of it.')
    # The update holds the model's row until the build is saved, so builds started together count one after another.
    if not BuiltModel.all_objects.filter(pk=build.model_id).update(last_version=F('last_version') + 1):
        raise HomeError('This model was deleted.')
    if build.test_version_id:
        BuiltModel.all_objects.filter(pk=build.model_id).update(test_version=build.test_version_id)
    build.model.refresh_from_db()
    build.version = build.model.last_version


def build_name(model):
    """The name the model's builds carry. It stays when the model is renamed, so its tests are still recognised."""
    return model.versions.order_by('version').values_list('name', flat=True).first() or model.app_name


def trained_version(tenant_id, model_version_id):
    """The registered model with this public id, or None when there is none (any more)."""
    from modelanvil.runners.models import ModelVersion
    try:
        return ModelVersion.all_objects.filter(tenant_id=tenant_id, model_version_id=uuid.UUID(str(model_version_id))).first()
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# What is live
# ---------------------------------------------------------------------------

def build_of_version(version):
    """The build that made this trained model, or None for an imported model or a plain training run."""
    return ModelBuild.all_objects.select_related('model').filter(output_version=version).order_by('-created_at').first() if version else None


def is_next_version(version):
    """Whether a build made this trained model as the next version of a model that already had one. Only a person makes it live."""
    build = build_of_version(version)
    return bool(build and (build.result or {}).get('compared'))


def model_of_deployment(deployment):
    """The model a deployment serves: the one it is the main deployment of, or the one whose version it points at."""
    if own := BuiltModel.all_objects.filter(deployment=deployment).first():
        return own
    build = build_of_version(deployment.model_version)
    return build.model if build and build.project_id == deployment.project_id else None


def link_deployment(deployment):
    """Make this the main deployment of the model whose version it serves, unless either already has one."""
    if BuiltModel.all_objects.filter(deployment=deployment).exists():
        return
    model = model_of_deployment(deployment)
    if model is None or not BuiltModel.all_objects.filter(pk=model.pk, deployment=None).update(deployment=deployment):
        return
    if not BuiltModel.all_objects.filter(project_id=model.project_id, app_name=deployment.name).exists():
        BuiltModel.all_objects.filter(pk=model.pk).update(app_name=deployment.name)


def serving_name(model):
    """The deployment name this model's versions go live under. Never one that another model answers to."""
    from modelanvil.runners.models import ModelDeployment
    model.refresh_from_db()
    if model.deployment_id:
        return model.deployment.name
    existing = ModelDeployment.all_objects.select_related('model_version').filter(project_id=model.project_id, name=model.app_name).first()
    if existing and model_of_deployment(existing) != model:
        raise NameTaken(f'another model already answers to "{model.app_name}" in this project. Take that one out of use first, then use this version.')
    return model.app_name


def is_live(build):
    """Whether apps may get an answer from this version now: a deployment serves it, or tries it on part of its traffic."""
    from modelanvil.runners.models import DeploymentCanary, ModelDeployment
    version = build.output_version_id
    return bool(version) and (ModelDeployment.all_objects.filter(model_version=version).exists()
                              or DeploymentCanary.all_objects.filter(candidate_version=version, status='running').exists())


# ---------------------------------------------------------------------------
# Changes
# ---------------------------------------------------------------------------

def remove_if_empty(model_pk):
    """Remove a model whose last version was deleted, unless it still has a deployment. Returns whether it was removed."""
    with transaction.atomic():
        model = BuiltModel.all_objects.select_for_update().filter(pk=model_pk, deployment=None).first()
        if model is None or model.versions(manager='all_objects').exists():
            return False
        model.delete()
        return True


def join(model, other):
    """Put every version of ``other`` under ``model``, numbered by the time they were started. Only when a person asked for it."""
    if model.pk == other.pk:
        raise HomeError('Choose two different models.')
    with transaction.atomic():
        rows = {row.pk: row for row in BuiltModel.all_objects.select_for_update().filter(pk__in=(model.pk, other.pk)).order_by('pk')}
        if len(rows) != 2:
            raise HomeError('One of these models was deleted.')
        model, other = rows[model.pk], rows[other.pk]
        if model.project_id != other.project_id:
            raise HomeError('These models are in different projects.')
        if model.task != other.task:
            raise HomeError(f'These models do different kinds of jobs ({model.task} and {other.task}), so they stay apart.')
        builds = list(ModelBuild.all_objects.select_for_update().filter(model__in=(model, other)).order_by('created_at', 'pk')
                      .only('pk', 'status', 'test_version_id'))
        if any(build.status in ACTIVE for build in builds):
            raise HomeError('One of these models is being built. Wait until that build ends or cancel it first.')
        # Out of the way first: no two versions of a model may have the same number, not even in between.
        highest = max(model.last_version, other.last_version)
        for number, build in enumerate(builds, start=1):
            ModelBuild.all_objects.filter(pk=build.pk).update(model=model, version=highest + number)
        for number, build in enumerate(builds, start=1):
            ModelBuild.all_objects.filter(pk=build.pk).update(version=number)
        ModelFix.all_objects.filter(model=other).update(model=model)
        deployment, app_name = other.deployment, other.app_name
        other.deployment = None
        other.save(update_fields=['deployment', 'updated_at'])
        other.delete()
        if model.deployment_id is None and deployment:
            model.deployment, model.app_name = deployment, app_name
        model.last_version = max(highest, len(builds))
        model.test_version_id = next((build.test_version_id for build in reversed(builds) if build.test_version_id), None)
        model.save(update_fields=['deployment', 'app_name', 'last_version', 'test_version', 'updated_at'])
        return model


# ---------------------------------------------------------------------------
# Builds from before models had a home (migration 0013)
# ---------------------------------------------------------------------------

def give_homes(apps):
    """One model for each build that has none, as its version 1. Running it again finds nothing left to do.

    Takes the migration's own models, so it keeps working when these classes change."""
    Build, Built = apps.get_model('builds', 'ModelBuild')._base_manager, apps.get_model('builds', 'BuiltModel')._base_manager
    Version, Run = apps.get_model('runners', 'ModelVersion')._base_manager, apps.get_model('runners', 'TrainingRun')._base_manager
    Deployment = apps.get_model('runners', 'ModelDeployment')._base_manager
    homeless = Build.filter(model=None)
    for project_id in list(homeless.order_by().values_list('project_id', flat=True).distinct()):
        builds = [_light(build) for build in homeless.filter(project_id=project_id).order_by('created_at', 'pk')
                  .values('pk', 'tenant_id', 'name', 'spec', 'result', 'training_run', 'test_version_id', 'created_at').iterator(chunk_size=20)]
        for build in builds:
            build['output'] = _output_of(build, Version, Run)
        names, owned = {build['name'] for build in builds}, {}
        # Deployments named after a build first: when a model is live under two names, that is its main one.
        for deployment in sorted(Deployment.filter(project_id=project_id, built_model=None).order_by('created_at', 'pk'), key=lambda item: item.name not in names):
            made = [build for build in builds if build['output'] and build['output'] == deployment.model_version_id]
            # Pointed at another model by hand since: it still belongs to the last build that went live under its name.
            made = made or [build for build in builds if build['deployment'] == deployment.name]
            if made and made[-1]['pk'] not in owned:
                owned[made[-1]['pk']] = deployment
        taken = {*Built.filter(project_id=project_id).values_list('app_name', flat=True),
                 *Deployment.filter(project_id=project_id).values_list('name', flat=True)}
        for build in builds:
            deployment = owned.get(build['pk'])
            app_name = deployment.name if deployment else free_name(build['name'], taken)
            taken.add(app_name)
            home = Built.create(tenant_id=build['tenant_id'], project_id=project_id, name=build['name'], app_name=app_name, task=build['task'],
                                last_version=1, test_version_id=build['test_version_id'], deployment=deployment, created_at=build['created_at'])
            Build.filter(pk=build['pk']).update(model=home, version=1, output_version_id=build['output'])


def _light(build):
    """What a home needs from an old build, without keeping its examples and answers in memory."""
    result, spec = build.pop('result') or {}, build.pop('spec') or {}
    return {**build, 'task': spec.get('task') or '', 'trained_model': result.get('trained_model'), 'deployment': result.get('deployment')}


def _output_of(build, Version, Run):
    """The trained model of an old build, found by the id it saved or through its training run, or None when both are gone."""
    for lookup, value in ((lambda value: Version.filter(tenant_id=build['tenant_id'], model_version_id=value).values_list('pk', flat=True), build['trained_model']),
                          (lambda value: Run.filter(tenant_id=build['tenant_id'], run_id=value).values_list('output_model_version', flat=True), build['training_run'])):
        try:
            found = lookup(uuid.UUID(str(value))).first()
        except ValueError:
            continue
        if found:
            return found
    return None
