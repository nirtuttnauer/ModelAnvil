"""Private model exchange (experimental): projects in one organization share trained models with each other.

A project lists a finished run's model; the listing freezes the model passport at that moment so others
see exactly the evidence that was shared. Another project adopts a listing instead of training its own:
adoption is a read-only project grant on the model version, its logical model and its tokenizer, so the
model shows up in that project's model list, chat and evaluation. Stopping use removes those grants.

Off unless ``MODELANVIL_EXPERIMENTAL_EXCHANGE=1``.
"""
from __future__ import annotations

from typing import Any

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from modelanvil.runners import passport as passports

#: The resources one adoption grants, as (ProjectGrant.resource_type, attribute holding the uuid).
GRANTED = (('modelversion', 'model_version_id'), ('model', 'model_id'), ('tokenizerversion', 'tokenizer_id'))


class ExchangeRefused(Exception):
    """A person-readable reason the exchange will not do what was asked."""


def enabled() -> bool:
    return bool(getattr(settings, 'MODELANVIL_EXPERIMENTAL_EXCHANGE', False))


def require_enabled() -> None:
    if not enabled():
        raise ExchangeRefused('The model exchange is experimental. Set MODELANVIL_EXPERIMENTAL_EXCHANGE=1 to turn it on.')


def share(run, *, actor: str = '', summary: str = ''):
    """List a finished run's model for the organization. Re-sharing replaces the listing with a fresh passport."""
    from modelanvil.core.models import record_audit
    from modelanvil.runners.models import ExchangeListing
    require_enabled()
    if run.project_id is None:
        raise ExchangeRefused('Only models that belong to a project can be shared.')
    try:
        card = passports.build(run)
    except passports.PassportUnavailable as exc:
        raise ExchangeRefused(str(exc)) from exc
    summary = (summary or run.output_model_version.model.description or '').strip()[:280]
    with transaction.atomic():
        ExchangeListing.all_objects.filter(tenant_id=run.tenant_id, model_version=run.output_model_version,
                                           withdrawn_at__isnull=True).update(withdrawn_at=timezone.now())
        listing = ExchangeListing.all_objects.create(
            tenant_id=run.tenant_id, project_id=run.project_id, model_version=run.output_model_version, training_run=run,
            summary=summary, passport=card, digest=card['digest'], listed_by=str(actor or ''))
        # Projects that already use the model keep using it; their adoptions follow the new listing.
        from modelanvil.runners.models import ExchangeAdoption
        ExchangeAdoption.all_objects.filter(tenant_id=run.tenant_id, listing__model_version=run.output_model_version) \
            .exclude(listing=listing).update(listing=listing)
    record_audit('exchange.share', 'model_version', run.output_model_version.model_version_id, actor_id=actor or None,
                 actor_kind='user', input_snapshot={'digest': card['digest'], 'project': str(run.project_id)})
    return listing


def withdraw(listing, *, actor: str = '') -> None:
    """Stop offering the model to new projects. Projects that adopted it keep their access."""
    from modelanvil.core.models import record_audit
    if listing.withdrawn_at is None:
        listing.withdrawn_at = timezone.now()
        listing.save(update_fields=['withdrawn_at', 'updated_at'])
        record_audit('exchange.withdraw', 'model_version', listing.model_version.model_version_id, actor_id=actor or None,
                     actor_kind='user', input_snapshot={'listing': str(listing.listing_id)})


def _grant_targets(listing) -> list[tuple[str, Any]]:
    version = listing.model_version
    return [('modelversion', version.model_version_id), ('model', version.model.model_id),
            ('tokenizerversion', version.tokenizer.tokenizer_id)]


def adopt(listing, project, *, actor: str = ''):
    """Give ``project`` read-only use of a listed model."""
    from modelanvil.core.models import record_audit
    from modelanvil.identity.models import ProjectGrant, Role
    from modelanvil.runners.models import ExchangeAdoption
    require_enabled()
    if listing.withdrawn_at is not None:
        raise ExchangeRefused('This model is no longer shared.')
    if str(listing.project_id) == str(project.pk):
        raise ExchangeRefused('This model already belongs to this project.')
    if str(project.tenant_id) != str(listing.tenant_id):
        raise ExchangeRefused('Models are shared only inside one organization.')
    with transaction.atomic():
        for resource_type, resource_id in _grant_targets(listing):
            ProjectGrant.all_objects.get_or_create(
                tenant_id=listing.tenant_id, project_id=listing.project_id, granted_to_project=project,
                resource_type=resource_type, resource_id=resource_id, defaults={'role': Role.VIEWER})
        adoption, created = ExchangeAdoption.all_objects.get_or_create(
            tenant_id=listing.tenant_id, listing=listing, project=project, defaults={'adopted_by': str(actor or '')})
    if created:
        record_audit('exchange.adopt', 'model_version', listing.model_version.model_version_id, actor_id=actor or None,
                     actor_kind='user', input_snapshot={'listing': str(listing.listing_id), 'project': str(project.pk)})
    return adoption


def release(listing, project, *, actor: str = '') -> None:
    """Stop using an adopted model: remove the grants the adoption made and the adoption itself."""
    from modelanvil.core.models import record_audit
    from modelanvil.identity.models import ProjectGrant
    from modelanvil.runners.models import ExchangeAdoption
    with transaction.atomic():
        deleted, _ = ExchangeAdoption.all_objects.filter(tenant_id=listing.tenant_id, listing=listing, project=project).delete()
        # Another model this project still uses from the same owner can share the logical model or the tokenizer.
        still_needed = {target for other in ExchangeAdoption.all_objects.filter(
            tenant_id=listing.tenant_id, project=project, listing__project_id=listing.project_id)
            .select_related('listing__model_version__model', 'listing__model_version__tokenizer')
            for target in _grant_targets(other.listing)}
        for resource_type, resource_id in _grant_targets(listing):
            if (resource_type, resource_id) in still_needed:
                continue
            ProjectGrant.all_objects.filter(tenant_id=listing.tenant_id, project_id=listing.project_id, granted_to_project=project,
                                            resource_type=resource_type, resource_id=resource_id).delete()
    if deleted:
        record_audit('exchange.release', 'model_version', listing.model_version.model_version_id, actor_id=actor or None,
                     actor_kind='user', input_snapshot={'listing': str(listing.listing_id), 'project': str(project.pk)})


def highlights(card: dict[str, Any]) -> dict[str, Any]:
    """The few passport facts a listing row shows."""
    evaluation = (card.get('evaluations') or [None])[0]
    headline = None
    if evaluation:
        metric = next((m for m in evaluation.get('metrics') or [] if m.get('slice') == 'all'), None) or (evaluation.get('metrics') or [None])[0]
        if metric:
            base = next((m for m in evaluation.get('baseline_metrics') or []
                         if m.get('key') == metric.get('key') and m.get('slice') == metric.get('slice')), None)
            headline = {'suite': evaluation.get('suite'), 'key': metric.get('key'), 'value': metric.get('value'),
                        'baseline': base.get('value') if base else None}
    speeds = card.get('device_benchmarks') or []
    speed = next((s for s in speeds if s.get('kind') == 'inference' and s.get('value') is not None), None) \
        or next((s for s in speeds if s.get('value') is not None), None)
    base = card.get('base_model')
    data = card.get('data') or {}
    return {
        'base_model': f"{base['name']} r{base['version']}" if base else None,
        'parameters': (card.get('model') or {}).get('parameters'),
        'method': (card.get('training') or {}).get('method'),
        'dataset': f"{data['dataset']} r{data['revision']}" if data else None,
        'licenses': data.get('licenses') or [],
        'licenses_declared': bool(data.get('licenses_declared')),
        'score': headline,
        'speed': {k: speed.get(k) for k in ('kind', 'device', 'unit', 'value')} if speed else None,
        'generations': len(card.get('lineage') or []),
        'known_failures': len(card.get('known_failures') or []),
    }


def listing_json(listing, *, active_project_id=None, adopted: set[str] | None = None, adoption_counts: dict | None = None) -> dict[str, Any]:
    card = listing.passport or {}
    check = passports.verify(card)
    model = card.get('model') or {}
    key = str(listing.listing_id)
    return {
        'id': key,
        'model': {'id': str(listing.model_version.model_version_id), 'name': model.get('name') or listing.model_version.model.name,
                  'version': model.get('version') or listing.model_version.revision_no},
        'summary': listing.summary,
        'project': {'id': str(listing.project_id), 'name': listing.project.name},
        'mine': active_project_id is not None and str(listing.project_id) == str(active_project_id),
        'adopted_here': key in (adopted or set()),
        'adoptions': (adoption_counts or {}).get(listing.pk, 0),
        'listed_at': listing.created_at.isoformat(),
        'training_run': str(listing.training_run.run_id) if listing.training_run_id else None,
        'digest': listing.digest,
        'signature': {'valid': check['valid'], 'issued_here': check['issued_here'], 'key_id': check['key_id']},
        'issued_at': card.get('issued_at'),
        'highlights': highlights(card),
    }
