"""Models people built, each with its versions: list, open, rename, and join two that are the same model.

docs/decisions/005-one-home-for-each-model.md has the rules; modelanvil/builds/homes.py makes the changes.
"""
from django.db.models import Prefetch
from rest_framework import permissions, serializers
from rest_framework.exceptions import NotFound
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.artifacts.models import DatasetRevision
from modelanvil.builds import asking, homes, next_version, timeline, verdicts
from modelanvil.builds.models import BuiltModel, ModelBuild
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_project
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role
from modelanvil.runners.deployments import previous_version_id

LIST_LIMIT = 50
# What a version list needs. A build's examples, cases and answers are large, so they are read only for scores.
LIGHT = ('build_id', 'model', 'version', 'name', 'status', 'step', 'error', 'created_at', 'started_at', 'finished_at', 'approved_at',
         'training_run', 'dataset_revision', 'output_version__model_version_id', 'test_version__suite_version_id', 'test_version__revision_no',
         'test_version__cases_count', 'test_version__digest', 'test_version__suite__name')


def models_of_project():
    versions = ModelBuild.all_objects.select_related('output_version', 'test_version__suite').only(*LIGHT).order_by('-version')
    return (BuiltModel.objects.filter(project_id=get_active_project())
            .select_related('deployment__model_version__model', 'test_version__suite')
            .prefetch_related(Prefetch('versions', queryset=versions)))


def find(model_id):
    model = models_of_project().filter(model_id=model_id).first()
    if model is None:
        raise NotFound('Model not found in this project.')
    return model


def test_view(version):
    """A fixed test without its questions. ``digest`` is the same for two versions scored on the same questions."""
    if version is None:
        return None
    return {'id': str(version.suite_version_id), 'name': version.suite.name, 'version': version.revision_no, 'cases': version.cases_count,
            'digest': version.digest}


def scores_of(builds):
    """{build pk: its blind-test summary, or None} in one query."""
    return {build.pk: verdicts.evaluation_of(build) for build in ModelBuild.all_objects.filter(pk__in={b.pk for b in builds}).only('result')}


def live_view(model, builds):
    """What apps get when they call this model, or None when it is not live. ``version`` is null when someone pointed the
    deployment at a model that is not one of these versions."""
    deployment = model.deployment
    if deployment is None:
        return None
    numbers = {str(build.output_version.model_version_id): build.version for build in builds if build.output_version_id}
    current, previous = str(deployment.model_version.model_version_id), previous_version_id(deployment)
    since = next((entry.get('at') for entry in reversed(deployment.history) if entry.get('action') != 'settings'), None)
    return {'deployment_id': str(deployment.deployment_id), 'name': deployment.name, 'version': numbers.get(current), 'model_version_id': current,
            'model_name': deployment.model_version.model.name, 'since': since,
            'previous': {'version': numbers.get(previous), 'model_version_id': previous} if previous else None}


def version_view(build, live, scores):
    data = {'build_id': str(build.build_id), 'version': build.version, 'status': build.status, 'step': build.step, 'error': build.error,
            'live': bool(live and live['version'] == build.version), 'created_at': build.created_at, 'started_at': build.started_at,
            'finished_at': build.finished_at, 'model_version_id': str(build.output_version.model_version_id) if build.output_version_id else None,
            'training_run': build.training_run or None, 'dataset_revision': build.dataset_revision, 'test_version': test_view(build.test_version)}
    if build.pk in scores:
        data['evaluation'] = scores[build.pk]
    return data


def shown_versions(live, builds):
    """(current, latest): the live version, or else the newest finished one; and the newest version of all."""
    current = next((b for b in builds if live and b.version == live['version']), None) or next((b for b in builds if b.status == 'completed'), None)
    return current, builds[0] if builds else None


def model_view(model, *, builds, live, scores, same_name):
    current, latest = shown_versions(live, builds)
    return {'model_id': str(model.model_id), 'name': model.name, 'app_name': model.deployment.name if model.deployment_id else model.app_name,
            'task': model.task or None, 'created_at': model.created_at, 'updated_at': model.updated_at, 'versions_count': len(builds), 'live': live,
            'test_version': test_view(model.test_version),
            'current': version_view(current, live, scores) if current else None,
            'latest': version_view(latest, live, scores) if latest else None,
            # Models a person may have meant as versions of this one. Nothing joins them until someone asks.
            'same_name': [{'model_id': str(other.model_id), 'name': other.name, 'created_at': other.created_at} for other in same_name]}


def namesakes():
    """{(name, job): the models of this project with that name and job}, in one query."""
    found = {}
    for model in BuiltModel.objects.filter(project_id=get_active_project()).only('model_id', 'name', 'task', 'created_at'):
        found.setdefault((model.name.casefold(), model.task), []).append(model)
    return found


def same_name(model, by_name):
    return [other for other in by_name.get((model.name.casefold(), model.task), []) if other.pk != model.pk]


def detail(model):
    builds = list(model.versions.all())
    live, scores = live_view(model, builds), scores_of(builds)
    newest = next((b for b in builds if b.status == 'completed'), None) or (builds[0] if builds else None)
    whole = ModelBuild.all_objects.select_related('model', 'output_version').get(pk=newest.pk) if newest else None
    spec = whole.spec if whole else {}
    revisions = {revision.pk: revision for revision in
                 DatasetRevision.all_objects.filter(pk__in={b.dataset_revision for b in builds}, tenant_id=model.tenant_id).select_related('dataset')}
    datasets = {pk: {'id': str(revision.revision_id), 'name': revision.dataset.name, 'version': revision.revision_no} for pk, revision in revisions.items()}
    cases = dict(ModelBuild.all_objects.filter(pk__in=[b.pk for b in builds if b.status == 'completed']).values_list('pk', 'test_cases'))
    return {**model_view(model, builds=builds, live=live, scores=scores, same_name=same_name(model, namesakes())),
            'description': spec.get('description', ''), 'labels': spec.get('labels') or [],
            'timeline': timeline.of(model, builds, scores, {pk: revision.row_count for pk, revision in revisions.items()}),
            # The newest finished version, while a person still has to choose whether apps get it.
            'waiting_version': whole.version if whole and next_version.waits_for_choice(whole) else None,
            'versions': [{**version_view(build, live, scores), 'dataset_version': datasets.get(build.dataset_revision),
                          # How its blind test asked it, so the page and apps can ask the same way.
                          'request': asking.request_settings(cases[build.pk]) if build.pk in cases else None} for build in builds]}


class BuiltModels(APIView):
    """GET the models built in this project, newest first, each with its live or newest finished version and its newest one."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER

    def get(self, request):
        models = list(models_of_project()[:LIST_LIMIT + 1])
        rows = [(model, builds := list(model.versions.all()), live_view(model, builds)) for model in models[:LIST_LIMIT]]
        scores = scores_of([build for _, builds, live in rows for build in shown_versions(live, builds) if build])
        by_name = namesakes()
        return Response({'results': [model_view(model, builds=builds, live=live, scores=scores, same_name=same_name(model, by_name))
                                     for model, builds, live in rows], 'more_available': len(models) > LIST_LIMIT})


class BuiltModelDetail(APIView):
    """GET one model with every version. PATCH ``{"name": ...}`` renames it; apps keep calling the same name."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]

    def get_permissions(self):
        self.required_role = Role.ENGINEER if self.request.method == 'PATCH' else Role.VIEWER
        return super().get_permissions()

    def get(self, request, model_id):
        return Response(detail(find(model_id)))

    def patch(self, request, model_id):
        model, data = find(model_id), request.data if isinstance(request.data, dict) else {}
        name = ' '.join(data['name'].split()) if set(data) == {'name'} and isinstance(data['name'], str) else ''
        if not name or len(name) > 80 or not name.isprintable():
            raise serializers.ValidationError({'name': 'Send a name of 1 to 80 characters.'})
        if name != model.name:
            model.name = name
            model.save(update_fields=['name', 'updated_at'])
            record_audit('built_model.rename', 'built_model', model.model_id)
        return Response(detail(model))


class BuiltModelJoin(APIView):
    """POST ``{"model": <id>}`` moves every version of that model into this one, because a person said they are the same."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request, model_id):
        model, data = find(model_id), request.data if isinstance(request.data, dict) else {}
        try:
            other = find(serializers.UUIDField().run_validation(data.get('model')))
            joined = homes.join(model, other)
        except (homes.HomeError, serializers.ValidationError) as exc:
            raise serializers.ValidationError({'model': str(exc) if isinstance(exc, homes.HomeError) else 'Send the id of a model.'}) from None
        record_audit('built_model.join', 'built_model', joined.model_id, input_snapshot={'joined': str(other.model_id)})
        return Response(detail(find(joined.model_id)))
