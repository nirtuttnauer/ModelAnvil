"""Model passports: export a finished run's signed card, and check one someone sent you."""
from __future__ import annotations

import re

from django.http import HttpResponse
from django.urls import path
from rest_framework.exceptions import NotFound
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.core.models import record_audit
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role, get_accessible_queryset
from modelanvil.runners import passport as passports
from modelanvil.runners.models import TrainingRun

#: A passport is a few kilobytes; anything far bigger is not one.
MAX_VERIFY_BYTES = 512 * 1024


def _truthy(value) -> bool:
    return str(value or '').lower() in ('1', 'true', 'yes')


def _filename(passport: dict, suffix: str) -> str:
    model = passport['model']
    stem = re.sub(r'[^A-Za-z0-9._-]+', '-', f"{model['name']}-r{model['version']}").strip('-.') or 'model'
    return f'{stem}.passport.{suffix}'


def resolve_run(run_id):
    run = (get_accessible_queryset(TrainingRun).filter(run_id=run_id)
           .select_related('base_model_version__model', 'dataset_revision__dataset', 'output_model_version__model')
           .prefetch_related('checkpoints').first())
    if run is None:
        raise NotFound('Training run not found.')
    return run


class TrainingRunPassport(APIView):
    """GET the signed passport of a finished run. ``?as=markdown`` returns the README-style card instead.

    ``?examples=1`` adds the prompts and answers of failed evaluation cases; they are left out by default
    because a passport is meant to be shared.
    """

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.VIEWER

    def get(self, request, run_id):
        run = resolve_run(run_id)
        include_examples = _truthy(request.query_params.get('examples'))
        try:
            card = passports.build(run, include_examples=include_examples)
        except passports.PassportUnavailable as exc:
            return Response({'available': False, 'reason': str(exc)}, status=409)
        download = _truthy(request.query_params.get('download'))
        if download or include_examples:
            record_audit('model.passport_export', 'training_run', run.run_id, actor_id=getattr(request.user, 'pk', None),
                         actor_kind='user', input_snapshot={'digest': card['digest'], 'examples': include_examples,
                                                            'as': request.query_params.get('as') or 'json'})
        if request.query_params.get('as') == 'markdown':
            response = HttpResponse(passports.markdown(card), content_type='text/markdown; charset=utf-8')
            if download:
                response['Content-Disposition'] = f'attachment; filename="{_filename(card, "md")}"'
            return response
        response = Response(card)
        if download:
            response['Content-Disposition'] = f'attachment; filename="{_filename(card, "json")}"'
        return response


class PassportVerify(APIView):
    """POST a passport (the JSON body itself, or {"passport": {...}}) to check it was not changed after it was issued."""

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.VIEWER

    def post(self, request):
        length = int(request.META.get('CONTENT_LENGTH') or 0)
        if length > MAX_VERIFY_BYTES:
            return Response({'detail': 'That is too large to be a passport.'}, status=413)
        data = request.data
        if isinstance(data, dict) and isinstance(data.get('passport'), dict):
            data = data['passport']
        result = passports.verify(data)
        if isinstance(data, dict) and isinstance(data.get('model'), dict):
            result['model'] = {k: data['model'].get(k) for k in ('name', 'version')}
            result['issued_at'] = data.get('issued_at')
        return Response(result)


class PassportIssuer(APIView):
    """GET this installation's public signing key, so others can pin it."""

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.VIEWER

    def get(self, request):
        return Response({'schema': passports.SCHEMA, **passports.issuer_key()})


urlpatterns = [
    path('training-runs/<uuid:run_id>/passport/', TrainingRunPassport.as_view(), name='training-run-passport'),
    path('passports/verify/', PassportVerify.as_view(), name='passport-verify'),
    path('passports/issuer/', PassportIssuer.as_view(), name='passport-issuer'),
]
