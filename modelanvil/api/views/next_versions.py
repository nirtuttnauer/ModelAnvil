"""Improving a model: its fixes, the plan and start of its next version, and the choice of what goes live."""
import uuid

from django.db import transaction
from rest_framework import permissions, serializers
from rest_framework.exceptions import NotFound
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.api.views.model_builds import actor, check_can_train, check_start, detail, find as find_build, project_or_400
from modelanvil.builds import fixes, history, next_version, pipeline, teachers
from modelanvil.builds.models import BuiltModel, ModelBuild
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role


def find(model_id):
    model = BuiltModel.objects.filter(project_id=get_active_project(), model_id=model_id).select_related('deployment__model_version').first()
    if model is None:
        raise NotFound('Model not found in this project.')
    return model


class Improving(APIView):
    """Viewers read; everything that changes a model needs an engineer."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]

    def get_permissions(self):
        self.required_role = Role.VIEWER if self.request.method == 'GET' else Role.ENGINEER
        return super().get_permissions()


def body(request, allowed, message):
    data = request.data if isinstance(request.data, dict) else {}
    if set(data) - set(allowed):
        raise serializers.ValidationError(message)
    return data


class ModelFixes(Improving):
    """GET the fixes of a model with their state, and saved examples that belong to no model.

    POST gives saved examples to the model: ``{"examples": [ids]}``, or all that were saved under one name with ``{"from": name}``.
    What this model can't learn stays without a model and comes back in ``refused`` with the reason."""

    def get(self, request, model_id):
        return Response(fixes.view(find(model_id)))

    @transaction.atomic
    def post(self, request, model_id):
        model, data = find(model_id), body(request, ('examples', 'from'), 'Send examples or from.')
        free = fixes.without_model(model.project_id).select_for_update().order_by('created_at')
        if len(data) != 1:
            raise serializers.ValidationError('Send either examples, a list of ids, or from, the name they were saved with.')
        if 'from' in data:
            if not isinstance(data['from'], str):
                raise serializers.ValidationError({'from': 'Send the name the examples were saved with.'})
            rows = list(free.filter(model_name=data['from']))
        else:
            wanted = ids(data['examples'], 'examples')
            rows = list(free.filter(example_id__in=wanted))
            if len(rows) != len(wanted):
                raise serializers.ValidationError({'examples': 'Some of these are gone or already belong to a model. Reload the list.'})
        added, refused = fixes.assign(model, rows)
        record_audit('built_model.assign_fixes', 'built_model', model.model_id, input_snapshot={'added': added, 'refused': len(refused)})
        return Response({**fixes.view(model), 'added': added, 'refused': refused})


def ids(values, name):
    try:
        found = {uuid.UUID(str(value)) for value in values} if isinstance(values, list) else set()
    except ValueError:
        found = set()
    if not found or len(found) > 1000:
        raise serializers.ValidationError({name: 'Send a list of ids.'})
    return found


class ModelFixDetail(Improving):
    """PATCH ``{"chosen": false}`` leaves a fix out of the next version; DELETE takes it from this model again and keeps the example."""

    def own(self, model_id, example_id):
        model = find(model_id)
        fix = fixes.of_model(model).filter(example__example_id=example_id).first()
        if fix is None:
            raise NotFound('This fix does not belong to this model.')
        return model, fix

    def patch(self, request, model_id, example_id):
        model, fix = self.own(model_id, example_id)
        data = body(request, ('chosen',), 'Send chosen.')
        if not isinstance(data.get('chosen'), bool):
            raise serializers.ValidationError({'chosen': 'Send true or false.'})
        fix.chosen = data['chosen']
        fix.save(update_fields=['chosen', 'updated_at'])
        return Response(fixes.view(model))

    def delete(self, request, model_id, example_id):
        model, fix = self.own(model_id, example_id)
        if fixes.learned_by(model).get(str(example_id)):
            raise serializers.ValidationError('A version of this model already learned this fix, so it stays with the model.')
        fix.delete()
        return Response(fixes.view(model))


class NextVersion(Improving):
    """POST ``{"digest": ...}`` with the choices of a preview starts exactly that version. A plan that changed since is refused."""
    allowed = ('settled', 'more_rows', 'teacher_model', 'digest')

    def plan(self, request, model):
        data = body(request, self.allowed, f'Send only {", ".join(self.allowed)}.')
        settled, more = data.get('settled') or {}, data.get('more_rows') or 0
        if not isinstance(settled, dict) or set(settled.values()) - {next_version.CORRECTION, next_version.EARLIER, next_version.BOTH}:
            raise serializers.ValidationError({'settled': 'Send {fix id: "correction", "earlier" or "both"}.'})
        teacher = None
        if more and data.get('teacher_model'):
            try:
                teacher = teachers.choose(get_active_tenant(), get_active_project(), str(data['teacher_model']))
            except ValueError as exc:
                raise serializers.ValidationError({'teacher_model': str(exc)}) from None
        make = lambda model: self.refusing(lambda: next_version.plan_for(model, settled=settled, more_rows=more, teacher=teacher))  # noqa: E731
        return make(model), make, teacher

    @staticmethod
    def refusing(work):
        try:
            return work()
        except next_version.PlanChanged as exc:
            raise serializers.ValidationError({'digest': str(exc)}) from None
        except next_version.NextVersionError as exc:
            raise serializers.ValidationError(str(exc)) from None

    def post(self, request, model_id):
        model, project = find(model_id), project_or_400()
        digest = body(request, self.allowed, f'Send only {", ".join(self.allowed)}.').get('digest')
        if already := next_version.running(model, digest) if isinstance(digest, str) and digest else None:
            return Response(detail(already))  # the second of two clicks
        plan, make, teacher = self.plan(request, model)
        if plan['digest'] != digest:
            raise serializers.ValidationError({'digest': 'This is not the plan as it is now. Look at the plan again, then start.'})
        if plan['fill'] and teacher is None:
            raise serializers.ValidationError({'teacher_model': 'Choose who writes the extra rows.'})
        check_can_train(request, project)
        build = self.refusing(lambda: next_version.draft_build(model, plan, teacher=teacher or teachers.nobody(), host=request.get_host(),
                                                               created_by=str(getattr(request.user, 'pk', '') or '')))
        if warnings := check_start(request, build):
            build.result = {**build.result, 'start_warnings': warnings}
        try:
            with transaction.atomic():
                build, started = self.refusing(lambda: next_version.start(build, plan, check=make))
                if started:
                    history.record('start', build, model=str(model.model_id), version=build.version, fixes=len(build.result['fixes']), replaced=len(build.result['replaced']))
        except BaseException:
            pipeline.revoke_key(build)
            raise
        return Response(detail(build), status=201 if started else 200)


class NextVersionPreview(NextVersion):
    """POST the choices so far and get the plan: earlier rows, fixes, contradictions, test, time. Starts and saves nothing."""
    allowed = ('settled', 'more_rows', 'teacher_model')

    def post(self, request, model_id):
        model = find(model_id)
        plan = next_version.view(model, self.plan(request, model)[0])
        return Response({**plan, 'teachers': teachers.options(get_active_tenant(), get_active_project()) if plan['rows']['more'] else []})


class Deciding(Improving):
    """A person's choice about a finished next version. An agent can show the comparison but not make the choice."""

    def person(self, request):
        who = actor(request)
        if who['agent']:
            raise serializers.ValidationError('A person chooses which version is live. Show them the comparison and ask them to open the model in ModelAnvil.')
        return {'name': who['name']}

    def change(self, build, work, record):
        """Change the build and keep who did it while its row is held, so two clicks act once and neither is saved without the other."""
        with transaction.atomic():
            row = ModelBuild.objects.select_for_update().get(pk=build.pk)
            result = NextVersion.refusing(lambda: work(row))
            row.save()
            record(row, result)
        return row


class ModelBuildUse(Deciding):
    """POST ``{"outcome": ...}`` makes this version live under the same name. Naming the outcome shows that the person saw it."""

    def post(self, request, build_id):
        build, who = find_build(build_id), self.person(request)
        outcome = (pipeline.evaluation_of(build) or {}).get('outcome') or 'not_scored'
        if body(request, ('outcome',), 'Send outcome.').get('outcome') != outcome:
            raise serializers.ValidationError({'outcome': f'Confirm the result of the comparison by sending {{"outcome": "{outcome}"}}.'})
        found = next_version.decision(build)
        if found and not found['live'] and not found['compare_again']:
            NextVersion.refusing(lambda: next_version.answers_one_case(build))
        return Response(detail(self.change(build, lambda row: next_version.use(row, actor=request.user.pk, by=who), lambda row, item: record_audit(
            'deployment.deploy', 'model_deployment', item.deployment_id, input_snapshot={**history.facts(row), 'model_version': row.result['trained_model'],
                                                                                         'version': row.version, 'outcome': outcome, 'instead_of': row.result['used']['instead_of']}))))


class ModelBuildKeep(Deciding):
    """POST keeps the version that is live. The new one stays, to try or to use later."""

    def post(self, request, build_id):
        who = self.person(request)
        return Response(detail(self.change(find_build(build_id), lambda row: next_version.keep_current(row, actor=who),
                                           lambda row, _: history.record('keep_current', row, live_version=row.result['kept']['version']))))


class ModelBuildCompare(Improving):
    """POST compares a finished version again, with the version that is live now."""

    def post(self, request, build_id):
        build = find_build(build_id)
        with transaction.atomic():
            row = ModelBuild.objects.select_for_update().get(pk=build.pk)
            NextVersion.refusing(lambda: next_version.compare_again(row))
            row.agent_key = pipeline.issue_key(row, user=getattr(request.auth, 'created_by', None), role=getattr(request, 'modelanvil_role', None))
            row.save()
            history.record('compare_again', row, version=row.version)
        return Response(detail(row))
