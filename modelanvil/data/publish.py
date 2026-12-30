"""Publish a version of a dataset for someone: an uploaded file, a mixture of versions, or a draft.

Each function checks the role and access, publishes, and writes the audit event in the same transaction. The API uses
them for the web app, builds and agents. Work that has its own event, such as a labeling room, calls the preparation in
``publication.py`` itself.
"""
from __future__ import annotations

from django.db import transaction

from modelanvil.artifacts.models import Artifact
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.data import mixing
from modelanvil.data.publication import DatasetPreparationError, publish_prepared_dataset
from modelanvil.identity.callers import Caller
from modelanvil.identity.models import Role, check_resource_access


class NotFound(ValueError):
    """The caller can't reach this dataset or file, or it does not exist. The two look the same on purpose."""


class NotUploaded(DatasetPreparationError):
    """The file is registered, but its bytes are not here yet."""


def _record(caller, revision, **more):
    record_audit('dataset.publish', 'dataset_revision', revision.revision_id, actor_id=caller.id, actor_kind=caller.kind, input_snapshot={
        'dataset': str(revision.dataset.dataset_id), 'version': revision.revision_no, 'rows': revision.row_count, **more})


@transaction.atomic
def publish_file(caller: Caller, dataset, artifact_id, **options):
    """Prepare an uploaded file as the next version of ``dataset``. ``options`` are those of ``publish_prepared_dataset``."""
    caller.require(Role.ENGINEER)
    artifact = Artifact.all_objects.filter(artifact_id=artifact_id, tenant_id=get_active_tenant()).first()
    if not check_resource_access(dataset) or not check_resource_access(artifact, dataset.project_id or get_active_project()):
        raise NotFound('No such dataset or file in this project.')
    if artifact.state != Artifact.State.COMMITTED:
        raise NotUploaded('Preparation requires a committed input artifact.')
    revision = publish_prepared_dataset(dataset, artifact, **options)
    _record(caller, revision, file=str(artifact.artifact_id))
    return revision


@transaction.atomic
def publish_mixture(caller: Caller, *, name, sources, prepared):
    """Publish a prepared mixture of dataset versions under ``name``."""
    caller.require(Role.ENGINEER)
    if not all(check_resource_access(source) for source in sources):
        raise NotFound('Choose accessible dataset versions.')
    revision = mixing.publish_mixture(tenant_id=get_active_tenant(), project_id=get_active_project() or sources[0].project_id,
                                      name=name, sources=sources, prepared=prepared)
    _record(caller, revision, mixed_from=[str(source.revision_id) for source in sources])
    return revision


@transaction.atomic
def publish_draft(caller: Caller, revision):
    """Publish a version that was saved as a draft."""
    caller.require(Role.ENGINEER)
    if not check_resource_access(revision):
        raise NotFound('No such dataset version in this project.')
    revision = type(revision).all_objects.select_for_update().get(pk=revision.pk)  # two clicks publish it once
    revision.publish()
    _record(caller, revision)
    return revision
