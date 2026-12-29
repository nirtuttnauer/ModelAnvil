"""What to call a trained model: the name its owner gave the model, and which version it is.

Training writes its own technical name (such as ``smollm2-gpu-sft-<id>``) on every model it makes. Files, passports and apps
may refer to that name, so it never changes. This is the name for people, read when it is shown, so a rename reaches every
page at once. A model that no build made has none, and is shown by its technical name.
"""
from __future__ import annotations

from collections import Counter


def built_versions(ids) -> dict[str, dict]:
    """{model version id: ``{"name", "version", "made_at"}``} for the versions that a build made, in two queries at most.

    ``made_at`` is set only when another model of the project has the same name, so that people can tell the two apart.
    """
    from modelanvil.builds.models import BuiltModel, ModelBuild
    ids = {str(one) for one in ids if one}
    if not ids:
        return {}
    # Oldest first: when two builds point at one version, the newest build names it, as in ``homes.build_of_version``.
    builds = list(ModelBuild.all_objects.filter(output_version__model_version_id__in=ids).order_by('created_at', 'pk')
                  .values('output_version__model_version_id', 'model__name', 'version', 'created_at', 'project_id'))
    if not builds:
        return {}
    names = Counter((project, name.casefold()) for project, name in
                    BuiltModel.all_objects.filter(project_id__in={build['project_id'] for build in builds}).values_list('project_id', 'name'))
    return {str(build['output_version__model_version_id']): {
        'name': build['model__name'], 'version': build['version'],
        'made_at': build['created_at'].isoformat() if names[build['project_id'], build['model__name'].casefold()] > 1 else None}
        for build in builds}


def text(built, fallback='') -> str:
    """``support-sorter, version 2`` in English, for files, agents and the API. The web app words it in the person's language."""
    if not built:
        return fallback
    made = f", made {built['made_at'][:16].replace('T', ' ')} UTC" if built['made_at'] else ''
    return f"{built['name']}, version {built['version']}{made}"


def fill(versions):
    """Look up a page of model versions together, so that ``built`` does not ask once for each."""
    versions = [version for version in versions if version is not None]
    found = built_versions(version.model_version_id for version in versions)
    for version in versions:
        version._built_version = found.get(str(version.model_version_id))


def built(version) -> dict | None:
    if version is None:
        return None
    if not hasattr(version, '_built_version'):
        fill([version])
    return version._built_version


def display_name(version) -> str:
    """The name to show for a model version: the one its owner gave it, or else its technical name."""
    return text(built(version), version.model.name) if version is not None else ''


def shown(version, prefix='') -> dict:
    """The two fields that API answers carry beside the technical name."""
    return {f'{prefix}display_name': display_name(version) or None, f'{prefix}built_version': built(version)}
