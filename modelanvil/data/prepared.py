"""Read the prepared rows of a published dataset version.

Builds, labeling, evaluation and the web API all read datasets through here, so access and integrity are checked the
same way for each of them.
"""
import hashlib
import json

from modelanvil.artifacts.models import Artifact, DatasetRevision, DeletionTombstone
from modelanvil.artifacts.storage import artifact_storage_backend
from modelanvil.core.tenancy import get_active_project
from modelanvil.data.publication import _read_verified_input
from modelanvil.identity.models import check_resource_access


def prepared_manifest(revision):
    """The manifest of a published revision, if this project may read it and its bytes still match the pinned digest."""
    artifact = revision.manifest_artifact
    if (revision.state != DatasetRevision.State.PUBLISHED or not artifact
            or artifact.state != Artifact.State.COMMITTED
            or not check_resource_access(artifact, get_active_project() or revision.project_id, revision.tenant_id)
            or DeletionTombstone.all_objects.filter(tenant_id=revision.tenant_id, resource_id=str(artifact.artifact_id)).exists()):
        raise ValueError('The published manifest is unavailable in this project.')
    raw = _read_verified_input(artifact, artifact_storage_backend())
    if hashlib.sha256(raw).hexdigest() != revision.manifest_digest:
        raise ValueError('The manifest bytes no longer match the pinned revision.')
    prepared = json.loads(raw)
    if not isinstance(prepared, dict) or not isinstance(prepared.get('rows'), list):
        raise ValueError('This revision does not contain an inspectable prepared manifest.')
    return prepared
