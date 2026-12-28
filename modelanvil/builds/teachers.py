"""Who may write a build's examples, and what that sends where.

The person starting a build picks one teacher, or keeps everything on this computer. The choice is saved on the build
(``ModelBuild.teacher_choice``) and is the only thing the build goes by: a teacher that disappears stops the build with a
reason, and nothing else takes its place.
"""
from __future__ import annotations

import json
import uuid
from urllib.parse import urlsplit

#: What ``teacher_model`` holds to keep everything here, whichever local model turns out to be the largest.
THIS_COMPUTER = 'this_computer'
OUTSIDE = 'outside'
NOT_RECORDED = 'not_recorded'
#: The person's own rows were enough, so no teacher was asked for and none may be reached.
NOBODY = 'nobody'
#: Everything the teacher's prompts are made of (builds/teacher.py). A build never sends uploaded data.
RECEIVES = ('description', 'rules', 'labels', 'examples')
RECEIVES_WORDS = {'description': 'the description', 'rules': 'its rules', 'labels': 'its labels', 'examples': 'every example it writes'}
MOST_NAMED = 8
MOST_LOCAL = 200
#: What must stay the same for a connected model to be the one that was chosen: address, model and account.
CONNECTION = ('endpoint', 'upstream_model', 'credential_id')


def provider_of(target):
    """``(name, host)`` of the company that receives the text."""
    from modelanvil.runners import opencode
    if target['endpoint'] == opencode.ENDPOINT:
        return opencode.PROVIDER, 'opencode.ai'
    host = urlsplit(target['endpoint']).hostname or ''
    return host, host


def _option(target):
    from modelanvil.runners import model_terms
    provider, host = provider_of(target)
    return {'id': target['id'], 'where': OUTSIDE, 'name': target['name'], 'provider': provider, 'host': host,
            'endpoint': target['endpoint'], 'upstream_model': target['model'], 'credential_id': target['credential_id'], 'receives': list(RECEIVES),
            'terms': model_terms.connected(target)}


def outside(tenant, project):
    """The connected models this project allows right now, as choices."""
    from modelanvil.runners.external_inference import catalog
    return [_option(target) for target in catalog(tenant, project)]


def options(tenant, project):
    """Every answer to "who writes the examples?": this computer first, then each allowed connected model."""
    return [{'id': THIS_COMPUTER, 'where': THIS_COMPUTER, 'name': '', 'receives': [], 'model_terms': local_terms()}, *outside(tenant, project)]


def local_terms():
    """``{model id: terms}`` of the models on this computer that were not trained here."""
    from modelanvil.identity.models import get_accessible_queryset
    from modelanvil.runners import model_terms
    from modelanvil.runners.models import ModelVersion
    versions = get_accessible_queryset(ModelVersion).filter(source_training_run__isnull=True).order_by('-created_at')[:MOST_LOCAL]
    return {str(version.model_version_id): model_terms.local(version) for version in versions}


def terms_words(terms):
    """What is known about a connected model's terms, in one sentence for a caller that did not choose."""
    learns = {'yes': 'it may keep that and learn from it', 'no': 'it says it does not train on that', 'unknown': 'whether it keeps or learns from it is not known'}
    limits = {'yes': 'its terms limit training other models on its answers', 'no': 'no limit on training with its answers was found',
              'unknown': 'whether its terms limit training other models on its answers is not known'}
    return f'{learns[terms["learns_from_prompts"]]}, and {limits[terms["limits_training"]]}' + (f' ({terms["link"]})' if terms['link'] else '')


def explain(found):
    """The options in words, for a caller that did not choose."""
    lines = [f'"{THIS_COMPUTER}" uses the largest chat model on this computer and sends nothing outside']
    far = [item for item in found if item['where'] == OUTSIDE]
    received = ', '.join(RECEIVES_WORDS[kind] for kind in RECEIVES)
    lines += [f'"{item["id"]}" is {item["name"]}, outside this computer: {item["provider"]} receives {received}; {terms_words(item["terms"])}'
              for item in far[:MOST_NAMED]]
    more = f' {len(far) - MOST_NAMED} more connected models are listed under teachers by /api/v1/model-specs/draft/.' if len(far) > MOST_NAMED else ''
    return ('Choose who writes the examples and send it as teacher_model. ' + '. '.join(lines) + '.' + more
            + ' The id of a chat model on this computer works too.')


def choose(tenant, project, wanted):
    """The choice to save for ``teacher_model``. Raises ValueError when there is none, or it names nothing usable here."""
    from modelanvil.identity.models import get_accessible_queryset
    from modelanvil.runners.external_inference import installed_targets
    from modelanvil.runners.models import ModelVersion
    if not wanted:
        raise ValueError(explain(options(tenant, project)))
    if wanted == THIS_COMPUTER:
        return {'where': THIS_COMPUTER, 'model': '', 'name': '', 'receives': []}
    found = next((item for item in outside(tenant, project) if item['id'] == wanted), None)
    if found:
        return {'model': found['id'], **{key: value for key, value in found.items() if key != 'id'}}
    if any(target['id'] == wanted for target in installed_targets(tenant, project)):
        raise ValueError('This connected model is not allowed in this project now. An administrator can allow it under Privacy and data in Settings.')
    try:
        local = get_accessible_queryset(ModelVersion).select_related('model').filter(model_version_id=uuid.UUID(wanted)).first()
    except ValueError:
        local = None
    if local is None:
        raise ValueError(f'{json.dumps(wanted[:128])} is not a teacher in this project. ' + explain(options(tenant, project)))
    return {'where': THIS_COMPUTER, 'model': wanted, 'name': local.model.name, 'receives': []}


def nobody():
    """The choice of a build that has nothing to write."""
    return {'where': NOBODY, 'model': '', 'name': '', 'receives': []}


def recorded(build):
    """The choice as shown to people. Builds started before it was saved say so instead of guessing."""
    return build.teacher_choice or {'where': NOT_RECORDED}


def writer(build):
    """The teacher that wrote a build's examples, as its dataset and the model's passport name it (data/row_sources.py)."""
    from modelanvil.runners import model_terms
    from modelanvil.runners.models import ModelVersion
    choice = recorded(build)
    if choice['where'] == OUTSIDE:
        return {'id': f'{choice["host"]}/{choice["upstream_model"]}', 'where': OUTSIDE, 'name': choice['name'], 'provider': choice['provider'],
                'model': choice['upstream_model'], 'terms': choice.get('terms') or model_terms.unknown()}
    try:
        version = ModelVersion.all_objects.select_related('model').filter(tenant_id=build.tenant_id, model_version_id=uuid.UUID(build.teacher_model)).first()
    except ValueError:
        version = None
    if version is None:
        return {'id': 'not_recorded', 'where': NOT_RECORDED, 'name': '', 'provider': '', 'model': '', 'terms': model_terms.unknown()}
    source = (version.metadata or {}).get('source') or {}
    return {'id': str(version.model_version_id), 'where': THIS_COMPUTER, 'name': version.model.name, 'provider': '',
            'model': '@'.join(str(part) for part in (source.get('repo_id'), source.get('revision')) if part) or f'{version.model.name} r{version.revision_no}',
            'terms': model_terms.local(version)}


def in_plan(choice):
    """What a plan says about the teacher (model_spec.plan), or None while nobody has chosen."""
    if not choice or choice['where'] == NOBODY:
        return None
    return {'id': choice['model'], 'name': choice['name'], 'outside': choice['where'] == OUTSIDE,
            **({'provider': choice['provider']} if choice['where'] == OUTSIDE else {})}


def allowed_target(build):
    """``(endpoint, model, credential id)`` of the one connected model a build may ask, or None when nothing may leave this computer."""
    choice = build.teacher_choice or {}
    return tuple(choice[key] for key in CONNECTION) if choice.get('where') == OUTSIDE else None
