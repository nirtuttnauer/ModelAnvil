"""Private model exchange (experimental): projects in one organization share trained models with each other.

A project lists a finished run's model; the listing freezes the model passport at that moment so others
see exactly the evidence that was shared. Another project adopts a listing instead of training its own:
adoption is a read-only project grant on the model version, its logical model and its tokenizer, so the
model shows up in that project's model list, chat and evaluation. Stopping use removes those grants.

Off unless ``MODELANVIL_EXPERIMENTAL_EXCHANGE=1``.
"""
from __future__ import annotations

from typing import Any

from django.db import transaction
from django.utils import timezone

from modelanvil import experiments
from modelanvil.runners import passport as passports



class ExchangeRefused(Exception):
    """A person-readable reason the exchange will not do what was asked."""


def enabled() -> bool:
    return experiments.enabled('EXCHANGE')


def require_enabled() -> None:
    if not enabled():
        raise ExchangeRefused('The model exchange is experimental. Set MODELANVIL_EXPERIMENTAL_EXCHANGE=1 to turn it on.')


def share(run, *, actor: str = '', summary: str = '', keep_public: bool = True):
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
    if borrowed(run.output_model_version, run.project_id):
        raise ExchangeRefused('This model is built on files that belong to another project, so it cannot be shared from here.')
    summary = (summary or run.output_model_version.model.description or '').strip()[:280]
    with transaction.atomic():
        current = ExchangeListing.all_objects.filter(tenant_id=run.tenant_id, model_version=run.output_model_version,
                                                     withdrawn_at__isnull=True)
        was_public = current.filter(published_at__isnull=False).exists()
        current.update(withdrawn_at=timezone.now())
        listing = ExchangeListing.all_objects.create(
            tenant_id=run.tenant_id, project_id=run.project_id, model_version=run.output_model_version, training_run=run,
            summary=summary, passport=card, digest=card['digest'], listed_by=str(actor or ''))
        # Projects that already use the model keep using it; their adoptions follow the new listing.
        from modelanvil.runners.models import ExchangeAdoption
        ExchangeAdoption.all_objects.filter(tenant_id=run.tenant_id, listing__model_version=run.output_model_version) \
            .exclude(listing=listing).update(listing=listing)
    record_audit('exchange.share', 'model_version', run.output_model_version.model_version_id, actor_id=actor or None,
                 actor_kind='user', input_snapshot={'digest': card['digest'], 'project': str(run.project_id)})
    from modelanvil.runners import public_models
    if was_public and keep_public and public_models.enabled():
        # A public model stays public with the fresh passport, and its scores are checked again.
        public_models.publish(listing, actor=actor)
    return listing


def withdraw(listing, *, actor: str = '') -> None:
    """Stop offering the model to new projects. Projects that adopted it keep their access."""
    from modelanvil.core.models import record_audit
    if listing.withdrawn_at is None:
        listing.withdrawn_at = timezone.now()
        listing.save(update_fields=['withdrawn_at', 'updated_at'])
        record_audit('exchange.withdraw', 'model_version', listing.model_version.model_version_id, actor_id=actor or None,
                     actor_kind='user', input_snapshot={'listing': str(listing.listing_id)})


#: Largest manifest read when looking for the files a model is made of.
MANIFEST_SCAN_BYTES = 16 * 1024 * 1024
#: At most this many earlier generations are followed when collecting files.
MAX_GENERATIONS = 12


def _artifact_ids(value, found: set[str], depth: int = 0) -> None:
    """Every ``artifact_id`` named anywhere inside a manifest."""
    if depth > 12:
        return
    if isinstance(value, dict):
        ref = value.get('artifact_id')
        if isinstance(ref, str):
            found.add(ref)
        for item in value.values():
            _artifact_ids(item, found, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _artifact_ids(item, found, depth + 1)


def _manifest(tenant_id, artifact_id):
    import json
    import uuid
    from modelanvil.artifacts.models import Artifact
    from modelanvil.artifacts.storage import artifact_storage_backend
    try:
        uuid.UUID(str(artifact_id))
    except (TypeError, ValueError):
        return None
    artifact = Artifact.all_objects.filter(tenant_id=tenant_id, artifact_id=artifact_id, state='committed').first()
    if artifact is None or artifact.byte_size > MANIFEST_SCAN_BYTES or not str(artifact.media_type).startswith('application/json'):
        return None
    try:
        with artifact_storage_backend().open(tenant_id, artifact.object_key) as stream:
            return json.loads(stream.read(MANIFEST_SCAN_BYTES + 1))
    except Exception:  # noqa: BLE001 - an unreadable manifest just contributes no extra files
        return None


def model_files(version) -> tuple[set[str], set[str]]:
    """The artifacts and training runs a model version is made of, back through the models it was trained from.

    Using a model from another project needs read access to these: the committed manifest, every file it
    names (weights, adapters, the base weights an adapter sits on) and the run whose checkpoint it is.
    """
    from modelanvil.runners.models import TrainingRun
    artifacts: set[str] = set()
    runs: set[str] = set()
    current, seen = version, set()
    while current is not None and current.pk not in seen and len(seen) < MAX_GENERATIONS:
        seen.add(current.pk)
        metadata = current.metadata if isinstance(current.metadata, dict) else {}
        direct = {str(current.artifact_manifest_id)} if current.artifact_manifest_id else set()
        _artifact_ids(metadata.get('snapshot_manifest'), direct)
        for artifact_id in list(direct):
            _artifact_ids(_manifest(current.tenant_id, artifact_id), direct)
        artifacts |= direct
        run = (TrainingRun.all_objects.filter(tenant_id=current.tenant_id, output_model_version=current)
               .select_related('base_model_version').order_by('-created_at').first())
        if run is None:
            break
        runs.add(str(run.run_id))
        step = metadata.get('selected_checkpoint_step', run.total_steps)
        checkpoint = run.checkpoints.filter(step=step).first()
        if checkpoint is not None:
            _artifact_ids(checkpoint.weights_manifest, artifacts)
        current = run.base_model_version
    return artifacts, runs


def _placed(version) -> list[tuple[str, str, Any]]:
    """Everything a model version is made of, as (grant type, id, owning project id or None for organization-wide)."""
    from modelanvil.artifacts.models import Artifact
    from modelanvil.runners.models import TrainingRun
    artifacts, runs = model_files(version)
    placed = [('modelversion', str(version.model_version_id), version.project_id),
              ('model', str(version.model.model_id), version.model.project_id),
              ('tokenizerversion', str(version.tokenizer.tokenizer_id), version.tokenizer.project_id)]
    placed += [('trainingrun', str(run_id), project) for run_id, project in sorted(
        TrainingRun.all_objects.filter(tenant_id=version.tenant_id, run_id__in=runs).values_list('run_id', 'project_id'))]
    placed += [('artifact', str(artifact_id), project) for artifact_id, project in sorted(
        Artifact.all_objects.filter(tenant_id=version.tenant_id, artifact_id__in=artifacts).values_list('artifact_id', 'project_id'))]
    return placed


def borrowed(version, owner_project_id) -> list[tuple[str, str]]:
    """Parts of the model that belong to a third project. The owner cannot pass those on, so sharing is refused."""
    return [(kind, ref) for kind, ref, project in _placed(version)
            if project is not None and str(project) != str(owner_project_id)]


def _grant_targets(listing) -> list[tuple[str, str]]:
    """What an adopting project gets read access to: the parts the listing's project owns.

    Organization-wide parts need no grant, and a model with parts from a third project is never listed.
    """
    return [(kind, ref) for kind, ref, project in _placed(listing.model_version)
            if project is not None and str(project) == str(listing.project_id)]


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
    targets = _grant_targets(listing)
    with transaction.atomic():
        adoption, created = ExchangeAdoption.all_objects.select_for_update().get_or_create(
            tenant_id=listing.tenant_id, listing=listing, project=project, defaults={'adopted_by': str(actor or '')})
        made = list(adoption.grants or [])
        for resource_type, resource_id in targets:
            grant, new = ProjectGrant.all_objects.get_or_create(
                tenant_id=listing.tenant_id, project_id=listing.project_id, granted_to_project=project,
                resource_type=resource_type, resource_id=resource_id, defaults={'role': Role.VIEWER})
            if new:
                made.append(str(grant.pk))
        if made != list(adoption.grants or []):
            adoption.grants = made
            adoption.save(update_fields=['grants', 'updated_at'])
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
        adoption = ExchangeAdoption.all_objects.select_for_update().filter(
            tenant_id=listing.tenant_id, listing=listing, project=project).first()
        deleted = 0
        if adoption is not None:
            # Grants another adoption of this project still needs (shared base weights, for example) stay, owned by it.
            others = list(ExchangeAdoption.all_objects.select_for_update().filter(tenant_id=listing.tenant_id, project=project)
                          .exclude(pk=adoption.pk).select_related('listing__model_version__model', 'listing__model_version__tokenizer'))
            needed = {target for other in others if str(other.listing.project_id) == str(listing.project_id)
                      for target in _grant_targets(other.listing)}
            if adoption.grants:
                mine = list(ProjectGrant.all_objects.filter(tenant_id=listing.tenant_id, pk__in=adoption.grants))
            else:
                # Adopted before adoptions recorded their grants: fall back to the grants this listing's parts need.
                targets = set(_grant_targets(listing))
                mine = [grant for grant in ProjectGrant.all_objects.filter(
                    tenant_id=listing.tenant_id, project_id=listing.project_id, granted_to_project=project)
                    if (grant.resource_type, str(grant.resource_id)) in targets]
            keep = [grant for grant in mine if (grant.resource_type, str(grant.resource_id)) in needed]
            ProjectGrant.all_objects.filter(pk__in=[g.pk for g in mine if g not in keep]).delete()
            if keep:
                heir = next(other for other in others if str(other.listing.project_id) == str(listing.project_id))
                heir.grants = [*(heir.grants or []), *(str(g.pk) for g in keep)]
                heir.save(update_fields=['grants', 'updated_at'])
            adoption.delete()
            deleted = 1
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
        'known_failures': len(card.get('known_failures') or []) or int(card.get('known_failure_count') or 0),
    }


def listing_json(listing, *, active_project_id=None, adopted: set[str] | None = None, adoption_counts: dict | None = None) -> dict[str, Any]:
    card = listing.passport or {}
    check = passports.verify(card)
    model = card.get('model') or {}
    key = str(listing.listing_id)
    return {
        'id': key,
        'model': {'id': str(listing.model_version.model_version_id), 'name': model.get('name') or listing.model_version.model.name,
                  'display_name': model.get('display_name'),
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
