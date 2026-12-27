"""Model builds: start one from a spec, watch it, approve its test cases, cancel it."""
import json
import uuid

from django.db import transaction
from django.utils import timezone
from rest_framework import permissions, serializers
from rest_framework.exceptions import NotFound
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.builds import blind_test, fixed_tests, notices, pipeline
from modelanvil.builds.models import ACTIVE, ModelBuild
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import ApiKey, Project, Role, role_at_least
from modelanvil.runners import model_spec
from modelanvil.runners.training.managed import host_status, training_allowance

SUMMARY = ('build_id', 'name', 'status', 'step', 'steps', 'review', 'deploy_policy', 'error', 'created_at', 'started_at',
           'finished_at', 'approved_at', 'approved_by', 'training_run', 'dataset_revision')


def summary(build):
    data = {key: getattr(build, key) for key in SUMMARY}
    examples = [*(build.examples or []), *(build.test_examples or [])]
    evaluation = pipeline.evaluation_of(build)
    if evaluation:
        data['steps'] = [{**step, 'note': pipeline.evaluation_note(evaluation)} if step['id'] == 'evaluate' and step['state'] == 'done' else step
                         for step in build.steps]
    worked, waited = pipeline.times(build)
    data.update(worked_seconds=worked, waited_seconds=waited, spec=build.spec, written=len(examples), kept=sum(e.get('status') == 'verified' for e in examples),
                verdict=evaluation.get('outcome') if evaluation else None, evaluation=evaluation or None,
                deployment=(build.result or {}).get('deployment'), test_version=fixed_tests.view(build.test_version) if build.test_version_id else None)
    return data


def detail(build):
    result = {**(build.result or {})}
    if evaluation := pipeline.evaluation_of(build):
        result['evaluation'] = evaluation
    if result.get('cases'):
        result['cases'] = blind_test.numbered(result['cases'])
    return {**summary(build), 'plan': build.plan, 'teacher_model': build.teacher_model, 'examples': build.examples,
            'test_cases': blind_test.numbered(build.test_cases), 'removed_cases': build.removed_cases, 'result': result, 'stalled': pipeline.stalled(build),
            'test_ready_at': pipeline.test_ready_at(build), 'awake': pipeline.awake_state(build)}


def project_or_400():
    project = Project.all_objects.filter(pk=get_active_project(), tenant_id=get_active_tenant()).first()
    if project is None:
        raise serializers.ValidationError('Select a project before starting a build.')
    return project


def chosen_test(project, version_id, spec):
    """The fixed test a build should be scored on, or None when it writes its own."""
    if version_id in (None, ''):
        return None
    try:
        return fixed_tests.find(project, uuid.UUID(str(version_id)), spec)
    except fixed_tests.VersionError as exc:
        raise serializers.ValidationError({'test_version': str(exc)}) from None
    except ValueError:
        raise serializers.ValidationError({'test_version': 'Send the id of a test version.'}) from None


def check_can_train(request, project):
    """A build trains hours after it starts, with a key that may not set up the allowance, so what it needs is settled now."""
    if ModelBuild.objects.filter(project=project, status__in=ACTIVE).count() >= 3:
        raise serializers.ValidationError('Three builds are already running in this project. Wait for one to finish or cancel one.')
    try:
        training_allowance(project.tenant_id, allow_new=role_at_least(getattr(request, 'modelanvil_role', None), Role.ADMIN))
    except ValueError as exc:
        raise serializers.ValidationError(str(exc)) from None


def check_start(request, build):
    """Check what the build needs from this computer, with the key it will work with. Returns the warnings.

    Nothing is saved yet and no row is locked: asking a connected teacher can take seconds."""
    build.agent_key = pipeline.issue_key(build, user=getattr(request.auth, 'created_by', None), role=getattr(request, 'modelanvil_role', None))
    try:
        return pipeline.check_start(build)
    except BaseException as exc:
        pipeline.revoke_key(build)
        if isinstance(exc, pipeline.StepError):
            raise serializers.ValidationError(str(exc)) from None
        raise


def find(build_id):
    try:
        build = ModelBuild.objects.filter(build_id=build_id, project_id=get_active_project()).first()
    except (ValueError, TypeError):
        build = None
    if build is None:
        raise NotFound('Model build not found in this project.')
    return build


class ModelBuilds(APIView):
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER

    def get_permissions(self):
        self.required_role = Role.ENGINEER if self.request.method == 'POST' else Role.VIEWER
        return super().get_permissions()

    def get(self, request):
        builds = ModelBuild.objects.filter(project_id=get_active_project()).select_related('test_version__suite')[:50]
        return Response({'results': [summary(build) for build in builds]})

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        if set(data) - {'spec', 'review', 'deploy', 'teacher_model', 'accept_differences', 'test_version'}:
            raise serializers.ValidationError('Send spec, and optionally review, deploy, teacher_model, test_version and accept_differences.')
        try:
            spec = model_spec.validate(data.get('spec'))
        except ValueError as exc:
            raise serializers.ValidationError({'spec': str(exc)}) from None
        if spec['task'] is None:
            raise serializers.ValidationError({'spec': 'Choose the job first: classification, guardrail, extraction or chat.'})
        review, deploy = data.get('review', 'me'), data.get('deploy', 'if_better')
        if review not in ('me', 'skip') or deploy not in ('if_better', 'never'):
            raise serializers.ValidationError('review must be me or skip; deploy must be if_better or never.')
        teacher = data.get('teacher_model') or ''
        if not isinstance(teacher, str) or len(teacher) > 128:
            raise serializers.ValidationError({'teacher_model': 'Choose a chat model id.'})
        accepted = data.get('accept_differences', [])
        if not isinstance(accepted, list) or not all(isinstance(key, str) for key in accepted):
            raise serializers.ValidationError({'accept_differences': 'Send a list, such as ["device:this_computer"].'})
        project = project_or_400()
        version = chosen_test(project, data.get('test_version'), spec)
        planned = pipeline.planned_teacher(get_active_tenant(), project.pk, teacher)
        plan = model_spec.plan(spec, host_status(), model_spec.guided_base(), pipeline.writing_pace(project.pk), planned, deploy, fixed_tests.view(version) if version else None)
        needed = model_spec.difference_keys(plan)
        if set(needed) - set(accepted):
            raise serializers.ValidationError({'accept_differences': ' '.join(row['text'] for row in model_spec.differences(plan))
                                               + f' Send accept_differences {json.dumps(needed)} once the person agrees, or change the spec.'})
        check_can_train(request, project)
        build = ModelBuild(tenant_id=get_active_tenant(), project=project, name=spec['name'], spec=spec,
                           plan=plan, work={'seconds': {}}, steps=pipeline.initial_steps(spec['task']), review=review,
                           deploy_policy=deploy, teacher_model=planned['id'], host=request.get_host(),
                           created_by=str(getattr(request.user, 'pk', '') or ''))
        if version:
            pipeline.use_version(build, version)
        if warnings := check_start(request, build):
            build.result = {'start_warnings': warnings}
        build.save()
        return Response(detail(build), status=201)


class BuildNotices(APIView):
    """Whether this desktop app shows a notification when a build ends or needs someone. ``available`` is false on a server."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]

    def get_permissions(self):
        self.required_role = Role.ENGINEER if self.request.method == 'PUT' else Role.VIEWER
        return super().get_permissions()

    def get(self, request):
        return Response({'available': notices.available(), 'enabled': notices.available() and notices.enabled()})

    def put(self, request):
        if not notices.available():
            raise NotFound('Only the desktop app shows notifications.')
        data = request.data if isinstance(request.data, dict) else {}
        if set(data) != {'enabled'} or not isinstance(data['enabled'], bool):
            raise serializers.ValidationError('Send {"enabled": true} or {"enabled": false}.')
        notices.set_enabled(data['enabled'])
        return self.get(request)


class BlindTestVersions(APIView):
    """GET the approved blind tests of this project, newest first. A new build can use one again with ``test_version``."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER

    def get(self, request):
        return Response({'results': [fixed_tests.view(version) for version in fixed_tests.versions(project_or_400()).order_by('-created_at')[:50]]})


class ModelBuildDetail(APIView):
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER

    def get(self, request, build_id):
        build = find(build_id)
        if build.status in ACTIVE:
            # Keep a watched build moving without a runner: only quick steps (polling, bookkeeping) run here.
            pipeline.advance(build.pk, heavy=False)
            build.refresh_from_db()
        return Response(detail(build))


def find_waiting(build_id):
    """The build, locked, while its blind test is open for changes and approval."""
    build = ModelBuild.objects.select_for_update().get(pk=find(build_id).pk)
    if build.status != 'waiting' or build.step != 'approve' or build.approved_at:
        raise serializers.ValidationError('This build is not waiting for approval, so its blind test cannot change.')
    return build


def actor(request):
    """Who is asking: ``name`` is the person (or the key's name), ``agent`` the connected agent acting for them, if any."""
    from modelanvil.live.identity import display_name
    grant = getattr(request.auth, 'agent_grant', None)
    return {'name': display_name(request.auth) if request.auth is not None else 'API key', 'agent': grant.client.name if grant else ''}


def actor_name(request):
    who = actor(request)
    return f'{who["name"]} ({who["agent"]})' if who['agent'] else who['name']


class ModelBuildApprove(APIView):
    """POST approves the blind test as it stands, so the build trains. Checking a test is a review, so reviewers may do it."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.REVIEWER

    @transaction.atomic
    def post(self, request, build_id):
        build = find_waiting(build_id)
        if not build.test_cases:
            raise serializers.ValidationError('The blind test is empty. Add cases or put removed ones back first.')
        build.approved_at, build.approved_by = timezone.now(), actor(request)
        fixed_tests.freeze(build)
        pipeline.approve(build)
        build.save(update_fields=['approved_at', 'approved_by', 'test_cases', 'test_version', 'status', 'step', 'steps', 'updated_at'])
        record_audit('model_build.approve_test', 'model_build', build.build_id, input_snapshot={'cases': len(build.test_cases), 'agent': build.approved_by['agent']})
        return Response(detail(build))


class ModelBuildTestCases(APIView):
    """POST adds a person's own case to a blind test that is waiting for approval."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.REVIEWER

    @transaction.atomic
    def post(self, request, build_id):
        build, data = find_waiting(build_id), request.data
        if not isinstance(data, dict) or set(data) != {'input', 'expected'}:
            raise serializers.ValidationError('Send input and expected.')
        return changed(build, 'add', lambda: blind_test.add(build, data['input'], data['expected'], actor_name(request)), status=201)


class ModelBuildTestCase(APIView):
    """PATCH corrects a case, marks it as checked or puts a removed one back; DELETE removes it. Only before approval."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.REVIEWER

    @transaction.atomic
    def patch(self, request, build_id, case_id):
        build, data = find_waiting(build_id), request.data
        if data == {'removed': False}:
            return changed(build, 'put_back', lambda: blind_test.put_back(build, case_id))
        if not isinstance(data, dict) or not data or set(data) - {'input', 'expected', 'checked'} or None in data.values() \
                or not isinstance(data.get('checked', True), bool):
            raise serializers.ValidationError('Send input, expected or checked, or {"removed": false} to put a case back.')
        return changed(build, 'edit' if {'input', 'expected'} & set(data) else 'check',
                       lambda: blind_test.edit(build, case_id, actor_name(request), message=data.get('input'), expected=data.get('expected'),
                                               checked=data.get('checked')))

    @transaction.atomic
    def delete(self, request, build_id, case_id):
        build = find_waiting(build_id)
        return changed(build, 'remove', lambda: blind_test.remove(build, case_id, actor_name(request)))


def changed(build, action, change, status=200):
    """Save one change to the blind test. The audit entry names the case, not its text."""
    try:
        case = change()
    except blind_test.CaseError as exc:
        raise serializers.ValidationError(str(exc)) from None
    build.save(update_fields=['test_cases', 'removed_cases', 'updated_at'])
    if action != 'check':
        record_audit(f'model_build.test_case.{action}', 'model_build', build.build_id, input_snapshot={'case': case['id']})
    return Response(detail(build), status=status)


class ModelBuildResume(APIView):
    """POST carries a failed build on from the step that failed; its examples, test cases and dataset are kept."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request, build_id):
        build = find(build_id)
        project = project_or_400()
        self.require_stopped(build)
        check_can_train(request, project)
        warnings = check_start(request, build)
        key = build.agent_key
        try:
            with transaction.atomic():
                build = ModelBuild.objects.select_for_update().get(pk=build.pk)  # two clicks start it once
                self.require_stopped(build)
                build.result = {**(build.result or {}), 'start_warnings': warnings}
                pipeline.resume(build, key=key)
        except serializers.ValidationError:
            ApiKey.objects.filter(pk=key.pk).update(is_active=False)
            raise
        return Response(detail(build))

    @staticmethod
    def require_stopped(build):
        if build.status != 'failed':
            raise serializers.ValidationError('Only a build that stopped on a problem can carry on.')


class ModelBuildDeploy(APIView):
    """POST ``{"outcome": "..."}`` serves a finished build that was held back. Naming the outcome shows the person saw it."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    @transaction.atomic
    def post(self, request, build_id):
        build = find(build_id)
        build = ModelBuild.objects.select_for_update().get(pk=build.pk)  # two clicks deploy it once
        evaluation = pipeline.evaluation_of(build)
        if build.status != 'completed' or not evaluation or (build.result or {}).get('deployment'):
            raise serializers.ValidationError('Only a finished, tested build that is not serving yet can be deployed here.')
        data = request.data if isinstance(request.data, dict) else {}
        if data != {'outcome': evaluation['outcome']}:
            raise serializers.ValidationError(f'Confirm the blind test outcome by sending {{"outcome": "{evaluation["outcome"]}"}}.')
        try:
            item = pipeline.use_anyway(build, actor=request.user.pk)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        record_audit('deployment.deploy', 'model_deployment', item.deployment_id,
                     input_snapshot={'name': item.name, 'model_build': str(build.build_id), 'unproven': evaluation['outcome']})
        return Response(detail(build))


class ModelBuildCancel(APIView):
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request, build_id):
        build = find(build_id)
        if build.status not in ACTIVE:
            raise serializers.ValidationError('This build has already finished.')
        build.status, build.finished_at = 'cancelled', timezone.now()
        build.save(update_fields=['status', 'finished_at', 'updated_at'])
        pipeline.revoke_key(build)
        pipeline.stop_training(build)
        return Response(detail(build))
