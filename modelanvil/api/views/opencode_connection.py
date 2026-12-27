"""Save a project's OpenCode API key, so its open models can be used without the OpenCode program."""
from django.conf import settings
from django.db import transaction
from rest_framework import serializers
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.api.views.model_workspace import selected_project
from modelanvil.core.models import ProjectPrivacyPolicy, record_audit
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role
from modelanvil.runners import opencode_key


class KeyInput(serializers.Serializer):
    # Only what an HTTP header can carry; a refusal never repeats the text.
    api_key = serializers.RegexField(r'^[\x21-\x7e]{8,500}\Z', trim_whitespace=True, write_only=True,
        error_messages={'invalid': 'That does not look like an OpenCode API key. Copy it again in full.'})


class OpenCodeConnection(APIView):
    """GET says whether a key is saved, POST {api_key} checks and saves one, DELETE removes it. The key is never returned."""
    permission_classes = [IsAuthenticated, TenantRBAC]
    http_method_names = ['get', 'post', 'delete', 'head', 'options']

    def initial(self, request, *args, **kwargs):
        self.required_role = Role.VIEWER if request.method in ('GET', 'HEAD', 'OPTIONS') else Role.ADMIN
        return super().initial(request, *args, **kwargs)

    @staticmethod
    def respond(project, status=200):
        response = Response(opencode_key.status(project.tenant_id, project.pk), status=status)
        response['Cache-Control'] = 'no-store'
        return response

    def get(self, request):
        return self.respond(selected_project())

    def post(self, request):
        project = selected_project()
        form = KeyInput(data=request.data)
        form.is_valid(raise_exception=True)
        if not settings.MODELANVIL_OPENCODE_KEYS:
            raise serializers.ValidationError({'api_key': 'The operator of this server does not allow OpenCode keys (MODELANVIL_OPENCODE_KEYS).'})
        if settings.MODELANVIL_OFFLINE or ProjectPrivacyPolicy.all_objects.filter(tenant_id=project.tenant_id, project_id=project.pk, offline=True).exists():
            raise serializers.ValidationError({'api_key': 'This project is offline, so the key cannot be checked. Turn offline mode off first.'})
        key = form.validated_data['api_key']
        try:
            covers_go = opencode_key.check(key)
            with transaction.atomic():
                credential = opencode_key.save(project.tenant_id, project.pk, key, covers_go=covers_go, actor=request.modelanvil_actor_id)
                record_audit('connect', 'opencode_credential', project.pk, actor_id=request.modelanvil_actor_id,
                    actor_kind=request.modelanvil_actor_kind, input_snapshot={'key_hint': credential.key_hint, 'covers_go': covers_go})
        except ValueError as exc:
            raise serializers.ValidationError({'api_key': str(exc)}) from None
        return self.respond(project, 201)

    @transaction.atomic
    def delete(self, request):
        project = selected_project()
        if opencode_key.remove(project.tenant_id, project.pk):
            record_audit('disconnect', 'opencode_credential', project.pk, actor_id=request.modelanvil_actor_id,
                actor_kind=request.modelanvil_actor_kind, input_snapshot={})
        return self.respond(project)
