"""Connect a project's Hugging Face account so private and gated models can be found and downloaded."""
from django.db import transaction
from rest_framework import serializers
from rest_framework.permissions import IsAuthenticated
from django.http import HttpResponse
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.api.views.model_workspace import selected_project
from modelanvil.core.models import record_audit
from modelanvil.core.privacy import PrivacyRefused
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role
from modelanvil.runners import hub_accounts


class ConnectInput(serializers.Serializer):
    token = serializers.CharField(max_length=200, trim_whitespace=True)


class HubConnection(APIView):
    """GET shows who is connected, POST {token} connects, DELETE disconnects. The token is never returned."""
    permission_classes = [IsAuthenticated, TenantRBAC]
    http_method_names = ['get', 'post', 'delete', 'head', 'options']

    def initial(self, request, *args, **kwargs):
        self.required_role = Role.VIEWER if request.method in ('GET', 'HEAD', 'OPTIONS') else Role.ADMIN
        return super().initial(request, *args, **kwargs)

    @staticmethod
    def respond(project, status=200):
        response = Response(hub_accounts.status(project.tenant_id, project.pk), status=status)
        response['Cache-Control'] = 'no-store'
        return response

    def get(self, request):
        return self.respond(selected_project())

    @transaction.atomic
    def post(self, request):
        project = selected_project()
        if hub_accounts.status(project.tenant_id, project.pk)['source'] == 'environment':
            raise serializers.ValidationError('This project uses a token set by the installation owner. Change it in the server settings.')
        form = ConnectInput(data=request.data)
        form.is_valid(raise_exception=True)
        try:
            credential = hub_accounts.connect(project.tenant_id, project.pk, form.validated_data['token'], request.modelanvil_actor_id)
        except PrivacyRefused as exc:
            raise serializers.ValidationError({'token': f'{exc} Allow https://huggingface.co in Privacy to connect an account.'}) from exc
        except ValueError as exc:
            raise serializers.ValidationError({'token': str(exc)}) from exc
        record_audit('connect', 'hub_credential', project.pk, actor_id=request.modelanvil_actor_id,
            actor_kind=request.modelanvil_actor_kind,
            input_snapshot={'username': credential.username, 'token_role': credential.token_role, 'token_hint': credential.token_hint})
        return self.respond(project, 201)

    @transaction.atomic
    def delete(self, request):
        project = selected_project()
        removed = hub_accounts.disconnect(project.tenant_id, project.pk)
        if removed:
            record_audit('disconnect', 'hub_credential', project.pk, actor_id=request.modelanvil_actor_id,
                actor_kind=request.modelanvil_actor_kind, input_snapshot={})
        return self.respond(project)


class HubAccountModels(APIView):
    """GET the models owned by the connected account and its organizations, private ones included."""
    permission_classes = [IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER
    http_method_names = ['get', 'head', 'options']

    def get(self, request):
        project = selected_project()
        try:
            return Response(hub_accounts.account_models(project.tenant_id, project.pk))
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc


class HubDatasetInspect(APIView):
    """GET ?repo_id=owner/name: a dataset's pinned commit, licence and the files Data Lab can import."""
    permission_classes = [IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER
    http_method_names = ['get', 'head', 'options']

    def get(self, request):
        from modelanvil.runners.hub_datasets import inspect_dataset
        project = selected_project()
        try:
            return Response(inspect_dataset(request.query_params.get('repo_id'), project.tenant_id, project.pk))
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc


class HubDatasetFile(APIView):
    """GET ?repo_id&revision&filename: one bounded file at a pinned commit, for the normal Data Lab import to verify and prepare."""
    permission_classes = [IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER
    http_method_names = ['get', 'options']

    def get(self, request):
        from modelanvil.runners.hub_datasets import fetch_dataset_file
        project = selected_project()
        params = request.query_params
        try:
            result = fetch_dataset_file(params.get('repo_id'), params.get('revision'), params.get('filename'), project.tenant_id, project.pk)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc
        record_audit('fetch', 'hub_dataset_file', project.pk, actor_id=request.modelanvil_actor_id, actor_kind=request.modelanvil_actor_kind,
            input_snapshot={'repo_id': params.get('repo_id'), 'revision': params.get('revision'), 'filename': params.get('filename'),
                            'byte_size': len(result['content'])})
        response = HttpResponse(result['content'], content_type='application/octet-stream')
        response['Content-Disposition'] = f'attachment; filename="{result["filename"].replace(chr(34), "")}"'
        response['X-Source-Format'] = result['format']
        response['Access-Control-Expose-Headers'] = 'Content-Disposition, X-Source-Format'
        response['Cache-Control'] = 'no-store'
        return response


class PublishInput(serializers.Serializer):
    repo_id = serializers.CharField(max_length=200)
    private = serializers.BooleanField(default=True)


class TrainingRunHubPublish(APIView):
    """GET whether a finished run can be published; POST {repo_id, private} uploads its model files and a model card."""
    permission_classes = [IsAuthenticated, TenantRBAC]
    http_method_names = ['get', 'post', 'head', 'options']

    def initial(self, request, *args, **kwargs):
        self.required_role = Role.VIEWER if request.method in ('GET', 'HEAD', 'OPTIONS') else Role.ADMIN
        return super().initial(request, *args, **kwargs)

    def run(self, run_id):
        from rest_framework.exceptions import NotFound
        from modelanvil.identity.models import get_accessible_queryset
        from modelanvil.runners.models import TrainingRun
        project = selected_project()
        run = get_accessible_queryset(TrainingRun).filter(run_id=run_id, project_id=project.pk).first()
        if run is None:
            raise NotFound('Training run not found in this project.')
        return run

    def get(self, request, run_id):
        from django.conf import settings
        from modelanvil.runners.hub_publish import eligibility
        return Response({**eligibility(self.run(run_id)), 'public_allowed': bool(getattr(settings, 'MODELANVIL_HUB_PUBLISH_PUBLIC', False))})

    def post(self, request, run_id):
        from django.conf import settings
        from modelanvil.runners.hub_publish import PublishRefused, publish_run
        run = self.run(run_id)
        form = PublishInput(data=request.data)
        form.is_valid(raise_exception=True)
        if not form.validated_data['private'] and not getattr(settings, 'MODELANVIL_HUB_PUBLISH_PUBLIC', False):
            raise serializers.ValidationError({'private': 'Publishing from the app creates private repositories. Make it public on Hugging Face when you are ready.'})
        try:
            receipt = publish_run(run, form.validated_data['repo_id'], private=form.validated_data['private'], actor=request.modelanvil_actor_id)
        except PublishRefused as exc:
            raise serializers.ValidationError(str(exc)) from exc
        return Response(receipt, status=201)
