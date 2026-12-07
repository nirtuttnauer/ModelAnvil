"""Connect a project's Hugging Face account so private and gated models can be found and downloaded."""
from django.db import transaction
from rest_framework import serializers
from rest_framework.permissions import IsAuthenticated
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
