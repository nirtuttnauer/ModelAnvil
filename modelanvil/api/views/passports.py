"""Model passports: export a finished run's signed card, check one someone sent you, and the private exchange."""
from __future__ import annotations

import re

from django.http import HttpResponse
from django.urls import path
from rest_framework.exceptions import NotFound
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.core.models import record_audit
from modelanvil.identity.auth import TenantRBAC
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.models import Project, Role, get_accessible_queryset, role_at_least
from modelanvil.runners import exchange
from modelanvil.runners import passport as passports
from modelanvil.runners import public_models
from modelanvil.runners.models import ExchangeAdoption, ExchangeListing, TrainingRun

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
        if result['valid'] and not result['issued_here'] and (ended := passports.identity_ended(result['key_id'], request.auth.tenant_id)):
            result['identity_replaced_at'] = ended.isoformat()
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


def _actor(request) -> str:
    return str(getattr(request, 'modelanvil_actor_id', '') or getattr(request.user, 'pk', '') or '')


def _refused(exc: Exception) -> Response:
    return Response({'detail': str(exc)}, status=409)


def _active_project():
    project_id = get_active_project()
    return Project.all_objects.filter(pk=project_id, tenant_id=get_active_tenant()).first() if project_id else None


def _listings_queryset():
    return (ExchangeListing.all_objects.filter(tenant_id=get_active_tenant(), withdrawn_at__isnull=True)
            .select_related('project', 'model_version__model', 'training_run').order_by('-created_at'))


def _payloads(listings) -> list[dict]:
    from django.db.models import Count
    project = get_active_project()
    ids = [listing.pk for listing in listings]
    counts = dict(ExchangeAdoption.all_objects.filter(listing_id__in=ids).values('listing_id')
                  .annotate(n=Count('pk')).values_list('listing_id', 'n'))
    adopted = set()
    if project:
        adopted = {str(value) for value in ExchangeAdoption.all_objects.filter(listing_id__in=ids, project_id=project)
                   .values_list('listing__listing_id', flat=True)}
    rows = [exchange.listing_json(listing, active_project_id=project, adopted=adopted, adoption_counts=counts) for listing in listings]
    if public_models.enabled():
        for row, listing in zip(rows, listings, strict=False):
            checks = public_models.checks_for(listing) if listing.published_at else []
            row['public'] = {'published_at': listing.published_at.isoformat() if listing.published_at else None,
                             'verdict': public_models.verdict(checks) if listing.published_at else None,
                             'score_checks': checks,
                             'url': f'/api/v1/public/models/{listing.listing_id}/' if listing.published_at else None}
    return rows


def _listing(listing_id):
    listing = _listings_queryset().filter(listing_id=listing_id).first()
    if listing is None:
        raise NotFound('That model is not shared.')
    return listing


class ExchangeView(APIView):
    """GET whether the exchange is on and every model shared in this organization (newest first, at most 200)."""

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.VIEWER

    def get(self, request):
        if not exchange.enabled():
            return Response({'enabled': False, 'listings': []})
        query = (request.query_params.get('q') or '').strip()
        listings = _listings_queryset()
        if query:
            from django.db.models import Q
            listings = listings.filter(Q(model_version__model__name__icontains=query) | Q(summary__icontains=query))
        return Response({'enabled': True, 'public_enabled': public_models.enabled(), 'listings': _payloads(list(listings[:200]))})


class ExchangeShare(APIView):
    """POST {training_run, summary?}: share a finished run's model with the organization."""

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.ENGINEER

    def post(self, request):
        if not exchange.enabled():
            return _refused(exchange.ExchangeRefused('The model exchange is off on this ModelAnvil.'))
        run_id = request.data.get('training_run') if isinstance(request.data, dict) else None
        try:
            run = resolve_run(run_id)
        except Exception:  # noqa: BLE001 - bad uuid and unknown run read the same
            raise NotFound('Training run not found.') from None
        active = get_active_project()
        if not active or str(run.project_id) != str(active):
            return _refused(exchange.ExchangeRefused('Share a model from the project that trained it.'))
        data = request.data if isinstance(request.data, dict) else {}
        summary = data.get('summary') if isinstance(data.get('summary'), str) else ''
        try:
            # Publishing needs a manager, so only a manager's re-share keeps a public model public with the new passport.
            keep_public = role_at_least(getattr(request, 'modelanvil_role', None), Role.MANAGER)
            listing = exchange.share(run, actor=_actor(request), summary=summary, keep_public=keep_public)
        except exchange.ExchangeRefused as exc:
            return _refused(exc)
        listing = _listing(listing.listing_id)
        return Response(_payloads([listing])[0], status=201)


class ExchangeListingView(APIView):
    """GET one shared model with its full frozen passport."""

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.VIEWER

    def get(self, request, listing_id):
        if not exchange.enabled():
            raise NotFound()
        listing = _listing(listing_id)
        return Response({**_payloads([listing])[0], 'passport': listing.passport})


class ExchangeAction(APIView):
    """POST withdraw (owner project), adopt or release (another project)."""

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.ENGINEER

    def post(self, request, listing_id, action):
        if not exchange.enabled():
            raise NotFound()
        listing = _listing(listing_id) if action != 'release' else (
            ExchangeListing.all_objects.filter(tenant_id=get_active_tenant(), listing_id=listing_id)
            .select_related('project', 'model_version__model', 'model_version__tokenizer').first())
        if listing is None:
            raise NotFound('That model is not shared.')
        project = _active_project()
        try:
            if action == 'withdraw':
                if project is None or str(project.pk) != str(listing.project_id):
                    raise exchange.ExchangeRefused('Only the project that shared a model can stop sharing it.')
                exchange.withdraw(listing, actor=_actor(request))
                return Response({'withdrawn': True})
            if project is None:
                raise exchange.ExchangeRefused('Choose the project that should use this model first.')
            if action == 'adopt':
                exchange.adopt(listing, project, actor=_actor(request))
            elif action == 'release':
                exchange.release(listing, project, actor=_actor(request))
            else:
                raise NotFound()
        except exchange.ExchangeRefused as exc:
            return _refused(exc)
        if listing.withdrawn_at is not None:
            return Response({'released': True})
        return Response(_payloads([_listing(listing_id)])[0])


class ExchangePublish(APIView):
    """POST publish, unpublish or recheck a shared model's public listing (experimental). Manager role, owner project."""

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.MANAGER

    def post(self, request, listing_id, action):
        if not public_models.enabled():
            raise NotFound()
        listing = _listing(listing_id)
        project = _active_project()
        try:
            if project is None or str(project.pk) != str(listing.project_id):
                raise exchange.ExchangeRefused('Only the project that shared a model can publish it.')
            if action == 'publish':
                public_models.publish(listing, actor=_actor(request))
            elif action == 'unpublish':
                public_models.unpublish(listing, actor=_actor(request))
            elif action == 'recheck':
                if listing.published_at is None:
                    raise exchange.ExchangeRefused('Publish the model before checking its scores.')
                public_models.recheck(listing)
            else:
                raise NotFound()
        except exchange.ExchangeRefused as exc:
            return _refused(exc)
        return Response(_payloads([_listing(listing_id)])[0])


def _published():
    return (ExchangeListing.all_objects.filter(published_at__isnull=False, withdrawn_at__isnull=True)
            .select_related('model_version').order_by('-published_at'))


class PublicModels(APIView):
    """GET every published model on this server, newest first (at most 100). No sign-in needed."""

    authentication_classes: tuple = ()
    permission_classes = (AllowAny,)

    def get(self, request):
        if not public_models.enabled():
            raise NotFound()
        return Response({'models': [public_models.public_json(listing) for listing in _published()[:100]],
                         'issuer': passports.issuer_key(), 'fresh_days': public_models.FRESH_DAYS})


class PublicModel(APIView):
    """GET one published model with its public passport. ``?as=markdown`` returns the model card."""

    authentication_classes: tuple = ()
    permission_classes = (AllowAny,)

    def get(self, request, listing_id):
        if not public_models.enabled():
            raise NotFound()
        listing = _published().filter(listing_id=listing_id).first()
        if listing is None:
            raise NotFound('That model is not published.')
        payload = public_models.public_json(listing, full=True)
        if request.query_params.get('as') == 'markdown':
            return HttpResponse(public_models.markdown(payload), content_type='text/markdown; charset=utf-8')
        return Response(payload)


urlpatterns = [
    path('training-runs/<uuid:run_id>/passport/', TrainingRunPassport.as_view(), name='training-run-passport'),
    path('passports/verify/', PassportVerify.as_view(), name='passport-verify'),
    path('passports/issuer/', PassportIssuer.as_view(), name='passport-issuer'),
    path('exchange/', ExchangeView.as_view(), name='exchange'),
    path('exchange/listings/', ExchangeShare.as_view(), name='exchange-share'),
    path('exchange/listings/<uuid:listing_id>/', ExchangeListingView.as_view(), name='exchange-listing'),
    path('exchange/listings/<uuid:listing_id>/<str:action>/', ExchangeAction.as_view(), name='exchange-action'),
    path('exchange/public/<uuid:listing_id>/<str:action>/', ExchangePublish.as_view(), name='exchange-publish'),
    path('public/models/', PublicModels.as_view(), name='public-models'),
    path('public/models/<uuid:listing_id>/', PublicModel.as_view(), name='public-model'),
]
