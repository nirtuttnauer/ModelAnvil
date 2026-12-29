"""The person's own examples as the API sees them: find the dataset version, read it, and describe it for a spec."""
from rest_framework import serializers
from rest_framework.exceptions import NotFound

from modelanvil.artifacts.models import DatasetRevision
from modelanvil.builds import own_data


def find_revision(value):
    """A published dataset version this caller may read, by its id or numeric key. Anything else is simply not found."""
    from modelanvil.identity.models import check_resource_access, get_accessible_queryset
    versions = get_accessible_queryset(DatasetRevision).select_related('dataset', 'manifest_artifact')
    try:
        found = versions.filter(pk=value).first() if type(value) is int else versions.filter(revision_id=serializers.UUIDField().run_validation(value)).first()
    except (serializers.ValidationError, OverflowError):
        found = None
    if found is None or not check_resource_access(found.dataset):
        raise NotFound('These examples were not found in this project.')
    return found


def read(revision):
    """The prepared rows of a version, or a refusal that says what is wrong with it."""
    from modelanvil.api.resource_inspection import prepared_manifest
    try:
        prepared = prepared_manifest(revision)
    except (ValueError, OSError) as exc:
        raise serializers.ValidationError({'dataset_revision': str(exc) if isinstance(exc, ValueError) else 'The examples could not be read.'}) from None
    if not any(row['answer'] for row in own_data.rows_of(prepared)):
        raise serializers.ValidationError({'dataset_revision': 'These examples have no answers to learn from. Choose examples with a message and an answer in each row.'})
    return prepared


def source_of(revision):
    """What a build pins about its examples: the exact version, its digest and which columns were read."""
    recipe = (revision.metadata or {}).get('recipe') or {}
    return {'dataset_id': str(revision.dataset.dataset_id), 'dataset_name': revision.dataset.name, 'revision_id': str(revision.revision_id),
            'revision_no': revision.revision_no, 'manifest_digest': revision.manifest_digest,
            'mapping': (recipe.get('extraction') or {}).get('source_mapping') or {'mode': 'auto'}}


def describe(revision, prepared, spec, asked=None):
    from modelanvil.runners.training.managed import guided_limit, guided_tokenizer
    return {'source': source_of(revision), **own_data.view(prepared, spec, guided_tokenizer(), asked, guided_limit())}
