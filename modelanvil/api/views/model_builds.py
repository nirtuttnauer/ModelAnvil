"""Model builds: start one from a spec, watch it, approve its test cases, cancel it."""
import json
import uuid

from django.db import transaction
from django.utils import timezone
from rest_framework import permissions, serializers
from rest_framework.exceptions import NotFound
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.builds import blind_test, examples, fixed_tests, history, homes, keys, next_version, notices, own_data, pipeline, progress, removal, sent, teachers, verdicts
from modelanvil.builds.steps import deploy
from modelanvil.api.views import removals
from modelanvil.builds.models import ACTIVE, BuiltModel, ModelBuild
from modelanvil.core.models import Deletion, record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import ApiKey, Project, Role, role_at_least
from modelanvil.ops import deletion
from modelanvil.runners import model_spec
from modelanvil.runners.training.managed import host_status, training_allowance

SUMMARY = ('build_id', 'name', 'status', 'step', 'steps', 'review', 'deploy_policy', 'error', 'created_at', 'started_at',
           'finished_at', 'approved_at', 'approved_by', 'training_run', 'dataset_revision')


def summary(build):
    data = {key: getattr(build, key) for key in SUMMARY}
    data['model'] = {'id': str(build.model.model_id), 'name': build.model.name, 'version': build.version}
    written = [*(build.examples or []), *(build.test_examples or [])]
    evaluation = verdicts.evaluation_of(build)
    if evaluation:
        data['steps'] = [{**step, 'note': verdicts.evaluation_note(evaluation)} if step['id'] == 'evaluate' and step['state'] == 'done' else step
                         for step in build.steps]
    worked, waited = progress.times(build)
    data.update(worked_seconds=worked, waited_seconds=waited, source=build.source or None, split=(build.result or {}).get('split'), spec=build.spec, written=len(written), kept=sum(e.get('status') == 'verified' for e in written),
                verdict=evaluation.get('outcome') if evaluation else None, evaluation=evaluation or None,
                deployment=(build.result or {}).get('deployment'), test_version=fixed_tests.view(build.test_version) if build.test_version_id else None)
    return data


def detail(build):
    # Row lists are for the runner; the plan of a next version showed them, and its counts are in ``split``.
    result = {key: value for key, value in (build.result or {}).items() if key not in ('split_rows', 'rows', 'plan_digest')}
    if evaluation := verdicts.evaluation_of(build):
        result['evaluation'] = evaluation
    if result.get('cases'):
        result['cases'] = blind_test.numbered(result['cases'])
    going = deletion.open_ones().filter(kind=removal.KIND, tenant_id=build.tenant_id, target=build.build_id).exists()
    return {**summary(build), 'deleting': going, 'plan': build.plan, 'teacher_model': build.teacher_model, 'teacher_choice': teachers.recorded(build), 'sent': sent.shown(build), 'examples': build.examples,
            'test_cases': blind_test.numbered(build.test_cases), 'removed_cases': build.removed_cases, 'result': result, 'stalled': pipeline.stalled(build),
            'test_ready_at': pipeline.test_ready_at(build), 'awake': pipeline.awake_state(build),
            'decision': next_version.decision(build)}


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


def next_version_of(project, model_id, spec):
    """The model a build becomes the next version of, or None when it starts a new one. A shared name alone is never enough."""
    if model_id in (None, ''):
        return None
    try:
        model = BuiltModel.all_objects.filter(tenant_id=project.tenant_id, project=project, model_id=uuid.UUID(str(model_id))).first()
    except ValueError:
        model = None
    if model is None:
        raise serializers.ValidationError({'model': 'This model is not in this project.'})
    if model.task != spec['task']:
        raise serializers.ValidationError({'model': f'This model does another kind of job ({model.task}). Choose the same job, or start a new model.'})
    return model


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
    build.agent_key = keys.issue_key(build, user=getattr(request.auth, 'created_by', None), role=getattr(request, 'modelanvil_role', None))
    try:
        return pipeline.check_start(build)
    except BaseException as exc:
        keys.revoke_key(build)
        if isinstance(exc, progress.StepError):
            raise serializers.ValidationError(str(exc)) from None
        raise


def find(build_id):
    try:
        build = ModelBuild.objects.select_related('model').filter(build_id=build_id, project_id=get_active_project()).first()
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
        builds = list(ModelBuild.objects.filter(project_id=get_active_project()).select_related('model__deployment__model_version', 'test_version__suite')[:50])
        standings = next_version.standings(builds)  # needs every later version of a model in the list: newest first, no other filter
        going = set(deletion.open_ones().filter(kind=removal.KIND, tenant_id=get_active_tenant()).values_list('target', flat=True))
        return Response({'results': [{**summary(build), 'standing': standings.get(build.pk), 'deleting': build.build_id in going} for build in builds]})

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        if set(data) - {'spec', 'description', 'review', 'deploy', 'teacher_model', 'accept_differences', 'dataset_revision', 'test_version', 'model'} or ('spec' in data) == ('description' in data):
            raise serializers.ValidationError('Send spec or description, and teacher_model, and optionally dataset_revision, review, deploy, test_version, model and accept_differences.')
        revision = examples.find_revision(data['dataset_revision']) if data.get('dataset_revision') else None
        prepared = examples.read(revision) if revision else None
        try:
            if 'spec' in data:
                spec, asked = model_spec.validate(data['spec']), []
            else:
                drafted = model_spec.draft(data['description'])
                drafted = own_data.fit_spec(drafted, prepared) if prepared else drafted
                spec, asked = drafted['spec'], [item['reason'] for item in drafted['assumptions'] if item['field'] == 'task']
        except ValueError as exc:
            raise serializers.ValidationError({'spec' if 'spec' in data else 'description': str(exc)}) from None
        if spec['task'] is None:
            raise serializers.ValidationError({'spec': ' '.join(['Choose the job first: classification, guardrail, extraction or chat.', *asked])})
        project = project_or_400()
        model = next_version_of(project, data.get('model'), spec)
        if model:
            spec['name'] = homes.build_name(model)
        version = chosen_test(project, data.get('test_version'), spec)
        own = examples.describe(revision, prepared, spec, fixed_tests.asked(project, spec['name'], version.pk) if version else None) if revision else None
        if stop := next((item for item in own['checks'] if item['severity'] == 'blocking'), None) if own else None:
            raise serializers.ValidationError({'dataset_revision': stop['message']})
        review, deploy = data.get('review', 'me'), data.get('deploy', 'if_better')
        if review not in ('me', 'skip') or deploy not in ('if_better', 'never'):
            raise serializers.ValidationError('review must be me or skip; deploy must be if_better or never.')
        wanted = data.get('teacher_model') or ''
        if not isinstance(wanted, str) or len(wanted) > 128:
            raise serializers.ValidationError({'teacher_model': 'Choose a chat model id.'})
        accepted = data.get('accept_differences', [])
        if not isinstance(accepted, list) or not all(isinstance(key, str) for key in accepted):
            raise serializers.ValidationError({'accept_differences': 'Send a list, such as ["device:this_computer"].'})
        # The person's own rows can be enough. Then nobody writes anything, so there is nobody to choose.
        writes = own is None or bool(own['split']['teacher'])
        try:
            choice = teachers.choose(get_active_tenant(), project.pk, wanted) if writes else teachers.nobody()
        except ValueError as exc:
            raise serializers.ValidationError({'teacher_model': str(exc)}) from None
        if model and next_version.base_of(model):
            if data.get('deploy') == 'if_better':
                raise serializers.ValidationError({'deploy': 'This is a next version of a model, and a next version never goes live by itself: a person '
                                                             'compares it with the live one and chooses. Send deploy never.'})
            deploy = 'never'
        plan = model_spec.plan(spec, host_status(), model_spec.guided_base(), pipeline.writing_pace(project.pk), teachers.in_plan(choice), deploy, own=own,
                               fixed=fixed_tests.view(version) if version else None)
        needed = model_spec.difference_keys(plan)
        if set(needed) - set(accepted):
            raise serializers.ValidationError({'accept_differences': ' '.join(row['text'] for row in model_spec.differences(plan))
                                               + f' Send accept_differences {json.dumps(needed)} once the person agrees, or change the spec.'})
        check_can_train(request, project)
        steps = pipeline.initial_steps(spec['task'], own=bool(own))
        build = ModelBuild(tenant_id=get_active_tenant(), project=project, model=model, name=spec['name'], spec=spec,
                           plan=plan, work={'seconds': {}}, steps=steps, step=steps[0]['id'], review=review,
                           source_revision=revision, source=own['source'] if own else {},
                           deploy_policy=deploy, teacher_model=choice['model'], teacher_choice=choice, sent=sent.empty(), host=request.get_host(),
                           created_by=str(getattr(request.user, 'pk', '') or ''))
        if version:
            pipeline.use_version(build, version)
        if model:
            next_version.follow(build, model)
        if warnings := check_start(request, build):
            build.result = {**build.result, 'start_warnings': warnings}
        try:
            with transaction.atomic():
                build.save()
                history.record('start', build, review=review, deploy=deploy, dataset_revision=str(revision.revision_id) if revision else None,
                               test_version=str(version.pk) if version else None)
        except homes.HomeError as exc:  # the model was deleted while the computer was checked
            keys.revoke_key(build)
            raise serializers.ValidationError({'model': str(exc)}) from None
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


class BuildExamplesReport(APIView):
    """POST ``{"dataset_revision": ..., "spec": {...}}`` checks the person's rows for a build. Changes nothing and logs no row text."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        if set(data) != {'dataset_revision', 'spec'}:
            raise serializers.ValidationError('Send dataset_revision and spec.')
        revision = examples.find_revision(data['dataset_revision'])
        try:
            spec = model_spec.validate(data['spec'])
        except ValueError as exc:
            raise serializers.ValidationError({'spec': str(exc)}) from None
        return Response(examples.describe(revision, examples.read(revision), spec))


class BuildExamplesEdit(APIView):
    """POST leaves rows out (``exclude``: row numbers) or joins labels (``merge``: ``{"labels": [...], "into": "..."}``).

    The result is a new version of the dataset; the one it starts from stays as it is, so going back to it undoes the change."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request):
        from modelanvil.data import revise
        data = request.data if isinstance(request.data, dict) else {}
        if set(data) not in ({'dataset_revision', 'exclude'}, {'dataset_revision', 'merge'}):
            raise serializers.ValidationError('Send dataset_revision with either exclude or merge.')
        revision = examples.find_revision(data['dataset_revision'])
        if revision.dataset.project_id and str(revision.dataset.project_id) != str(get_active_project()):
            raise serializers.ValidationError({'dataset_revision': 'These examples belong to another project. Upload a copy here to change it.'})
        prepared = examples.read(revision)
        rows = own_data.rows_of(prepared)
        exclude, rename = [], {}
        if 'exclude' in data:
            wanted = data['exclude']
            if not isinstance(wanted, list) or not wanted or not all(type(number) is int for number in wanted):
                raise serializers.ValidationError({'exclude': 'Send the row numbers to leave out.'})
            if set(wanted) - {row['row'] for row in rows}:
                raise serializers.ValidationError({'exclude': 'Some of these rows are not in this version of the examples.'})
            exclude = [row['id'] for row in rows if row['row'] in set(wanted)]
        else:
            merge = data['merge'] if isinstance(data['merge'], dict) else {}
            labels, into = merge.get('labels'), merge.get('into')
            if (set(merge) != {'labels', 'into'} or not isinstance(labels, list) or not all(isinstance(label, str) for label in labels)
                    or not isinstance(into, str) or not own_data.clean(into)):
                raise serializers.ValidationError({'merge': 'Send the labels to join and the one label they become.'})
            rename = {row['id']: own_data.clean(into) for row in rows if row['answer'] in set(map(own_data.clean, labels)) - {own_data.clean(into)}}
        try:
            made = revise.publish_edit(revision, revise.edited(prepared, exclude=exclude, rename=rename, parent=revision.manifest_digest))
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        record_audit('dataset.edit', 'dataset_revision', made.revision_id,
                     input_snapshot={'parent_revision': str(revision.revision_id), 'excluded': len(exclude), 'renamed': len(rename)})
        return Response({'source': examples.source_of(made), 'previous': str(revision.revision_id), 'changed': len(exclude) or len(rename)}, status=201)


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
        progress.approve(build)
        build.save(update_fields=['approved_at', 'approved_by', 'test_cases', 'test_version', 'status', 'step', 'steps', 'updated_at'])
        history.record('approve_test', build, cases=len(build.test_cases))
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
                history.record('resume', build, step=build.step)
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
        if (build.result or {}).get('compared'):
            raise serializers.ValidationError('This is a next version. Compare it with the live one on the model page and choose there.')
        evaluation = verdicts.evaluation_of(build)
        if build.status != 'completed' or not evaluation or (build.result or {}).get('deployment'):
            raise serializers.ValidationError('Only a finished, tested build that is not live yet can be made live here.')
        data = request.data if isinstance(request.data, dict) else {}
        if data != {'outcome': evaluation['outcome']}:
            raise serializers.ValidationError(f'Confirm the blind test outcome by sending {{"outcome": "{evaluation["outcome"]}"}}.')
        try:
            item = deploy.use_anyway(build, actor=request.user.pk)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        record_audit('deployment.deploy', 'model_deployment', item.deployment_id,
                     input_snapshot={**history.facts(build), 'model_version': build.result['trained_model'], 'unproven': evaluation['outcome']})
        return Response(detail(build))


class ModelBuildCancel(APIView):
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request, build_id):
        with transaction.atomic():
            build = ModelBuild.objects.select_for_update().get(pk=find(build_id).pk)  # two clicks cancel it once
            if build.status not in ACTIVE:
                raise serializers.ValidationError('This build has already finished.')
            comparing = (build.result or {}).get('comparing_again')
            if comparing:  # its first comparison is finished and stays
                progress.finish(build, 'cancelled')
                build.save()
            else:
                build.status, build.finished_at = 'cancelled', timezone.now()
                build.save(update_fields=['status', 'finished_at', 'updated_at'])
            history.record('cancel', build, step=build.step)
        if comparing:
            return Response(detail(build))
        keys.revoke_key(build)
        pipeline.stop_work(build)
        return Response(detail(build))


class ModelBuildDeletion(APIView):
    """GET lists what deleting this build removes and keeps, or how far a deletion is. POST ``{"digest": "...", "source": false}``
    deletes it for good; the digest is the list's, so nothing goes that the person was not shown."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER

    def get_permissions(self):
        self.required_role = Role.ENGINEER if self.request.method == 'POST' else Role.VIEWER
        return super().get_permissions()

    def get(self, request, build_id):
        if found := self.begun(build_id):
            deletion.run(found.pk)  # a watched deletion moves on without waiting for the clean-up service
            found.refresh_from_db()
            if found.state != Deletion.State.REFUSED:
                return Response(removals.progress(found))
        return Response({'state': None, **removal.preview(find(build_id), with_source=request.query_params.get('source') == '1')})

    def post(self, request, build_id):
        data = request.data if isinstance(request.data, dict) else {}
        if set(data) - {'digest', 'source'} or not isinstance(data.get('digest'), str) or not isinstance(data.get('source', False), bool):
            raise serializers.ValidationError('Send the digest of the list you were shown, and optionally source.')
        source = data.get('source', False)
        found = self.begun(build_id)
        if found is None or found.state == Deletion.State.REFUSED:
            build = find(build_id)
            with transaction.atomic():
                build = ModelBuild.objects.select_for_update().get(pk=build.pk)
                shown = removal.preview(build, with_source=source)
                if used := removal.serving(build):
                    raise serializers.ValidationError(f'This version is in use as "{used[0]}". Make another version live or take it out of use first.')
                if shown['digest'] != data['digest']:
                    return Response({'state': None, 'changed': True, **shown}, status=409)
                if all(item['kind'] != 'build' for item in shown['removed']):
                    raise serializers.ValidationError('Something else still needs this build, so nothing was deleted. The list says what.')
                found = deletion.start(removal.KIND, build.build_id, build.project, {'source': source})
                removal.halt(build)  # its key stops working now, not when the background gets to it
                record_audit('model_build.delete', 'model_build', build.build_id, input_snapshot={
                    'removed': [item['kind'] for item in shown['removed']], 'kept': [item['kind'] for item in shown['kept']]})
        else:
            Deletion.all_objects.filter(pk=found.pk).update(next_at=timezone.now())  # asked again: try now
        deletion.run(found.pk)
        found.refresh_from_db()
        return Response(removals.progress(found), status=202)

    @staticmethod
    def begun(build_id):
        found = Deletion.objects.filter(kind=removal.KIND, target=build_id, project_id=get_active_project()).first()
        # An earlier version could mark a deletion as done that had removed nothing. The build is still there, so nothing was begun.
        done = found is not None and found.state == Deletion.State.DONE
        return None if done and ModelBuild.objects.filter(build_id=build_id, project_id=get_active_project()).exists() else found
