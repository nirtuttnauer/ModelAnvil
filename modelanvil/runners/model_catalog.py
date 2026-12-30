"""Public Hub discovery and immutable, tenant-scoped model acquisition."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import time
import uuid

from django.conf import settings
from django.db import transaction
from django.utils import timezone
from modelanvil.core.privacy import PrivacyRefused

from modelanvil.artifacts.models import Artifact
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.identity.models import check_resource_access
from modelanvil.runners.models import Model, ModelImport, ModelVersion, TokenizerVersion
from modelanvil.runners.training import hf_runtime
from modelanvil.runners.training.runtime import digest

MAX_BYTES = getattr(settings, 'MODELANVIL_MODEL_MAX_GIB', 8) * 1024**3
MAX_FILES = 64
AUX_NAMES = {'config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
             'special_tokens_map.json', 'tokenizer.model', 'vocab.json', 'merges.txt',
             'model.safetensors.index.json', 'adapter_config.json', 'preprocessor_config.json',
             'processor_config.json', 'chat_template.jinja', 'rl_agent_config.json'}
SPECIALIST_NAMES = {'encoder/config.json', 'tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json'}


def repo_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', value) or '..' in value:
        raise ValueError('Use a Hub model ID in owner/model form.')
    return value


def revision_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-f0-9]{40}', value):
        raise ValueError('Select an immutable 40-character commit revision.')
    return value


def hub_token(tenant, project):
    # Never inherit a workstation's ambient Hub token across tenants/projects:
    # an operator-installed token wins, then the account connected in this project.
    installed = getattr(settings, 'MODELANVIL_HUB_TOKENS', {}).get(f'{tenant}:{project}')
    if installed:
        return installed
    from modelanvil.runners.hub_accounts import stored_token
    return stored_token(tenant, project) or False


def _hub_failure(exc, tenant, project, fallback):
    """A message that says what to do for gated and private repositories, without echoing Hub error text."""
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    connected = bool(hub_token(tenant, project))
    if isinstance(exc, GatedRepoError):
        return ('This model is gated. Open it on huggingface.co with your connected account, accept its terms, then try again.'
                if connected else 'This model is gated. Connect your Hugging Face account, accept the terms on its page, then try again.')
    if isinstance(exc, RepositoryNotFoundError):
        return ('Model not found. Check the name, or that your connected Hugging Face account can see this private repository.'
                if connected else 'Model not found. If it is private, connect a Hugging Face account that can see it.')
    return fallback


def hub_client(tenant, project):
    from modelanvil.core.privacy import require_destination, install_hub_guard
    require_destination('https://huggingface.co')
    install_hub_guard()
    from huggingface_hub import HfApi
    return HfApi(endpoint='https://huggingface.co', token=hub_token(tenant, project), library_name='modelanvil')


HUB_TASKS = {'text-generation', 'image-text-to-text', 'feature-extraction', 'text-classification',
             'automatic-speech-recognition', 'text-to-speech', 'sentence-similarity', 'token-classification'}
HUB_LICENSES = {'apache-2.0', 'mit', 'llama3.2', 'llama3.1', 'llama4', 'gemma', 'cc-by-4.0', 'cc-by-nc-4.0', 'openrail', 'other'}
HUB_FORMATS = {'safetensors', 'gguf', 'mlx'}
HUB_SIZES = {'tiny': 'max:1B', 'small': 'min:1B,max:4B', 'medium': 'min:4B,max:14B', 'large': 'min:14B'}
HUB_SORTS = {'trending': 'trending_score', 'downloads': 'downloads', 'likes': 'likes', 'recent': 'last_modified'}
HUB_EXPAND = ['sha', 'pipeline_tag', 'cardData', 'config', 'gated', 'downloads', 'likes', 'safetensors',
              'gguf', 'siblings', 'tags', 'lastModified', 'library_name', 'private']
QUANT = re.compile(r'(?<![A-Za-z0-9])(I?Q[1-8](?:_[0-9A-Z]{1,3}){0,2}|BF16|F16|F32)(?=[.-]|$)', re.IGNORECASE)
STAFF_PICKS = Path(__file__).with_name('staff_picks.json')


def staff_picks():
    """The curated starting points shown before anyone searches; no network needed."""
    return json.loads(STAFF_PICKS.read_text(encoding='utf-8'))


def quantization_of(filename):
    match = QUANT.search(filename.rsplit('/', 1)[-1])
    return match.group(1).upper() if match else None


def hub_row(m):
    """Map one Hub listing to the fields the model hub shows; missing facts stay None."""
    card = m.card_data or {}
    card = card if isinstance(card, dict) else getattr(card, 'to_dict', dict)()
    config = getattr(m, 'config', None) or {}
    tags = [t for t in (getattr(m, 'tags', None) or []) if isinstance(t, str)]
    names = [s.rfilename for s in (getattr(m, 'siblings', None) or []) if isinstance(getattr(s, 'rfilename', None), str)]
    gguf_files = [n for n in names if n.endswith('.gguf') and filename_allowed(n)]
    quants = sorted({q for q in map(quantization_of, gguf_files) if q})
    variants = {}
    for name in gguf_files:
        quant = quantization_of(name)
        if quant and not re.search(r'-\d{5}-of-\d{5}\.gguf$', name) and 'mmproj' not in name.lower():
            variants.setdefault(quant, name)
    formats = [f for f in ('safetensors', 'gguf', 'mlx') if f in tags or f == 'safetensors' and any(n.endswith('.safetensors') for n in names)
               or f == 'gguf' and gguf_files or f == 'mlx' and getattr(m, 'library_name', None) == 'mlx']
    gguf = getattr(m, 'gguf', None) or {}
    safetensors = getattr(m, 'safetensors', None)
    parameters = getattr(safetensors, 'total', None) or (gguf.get('total') if isinstance(gguf, dict) else None)
    context = (gguf.get('context_length') if isinstance(gguf, dict) else None) or config.get('max_position_embeddings')
    modified = getattr(m, 'last_modified', None)
    license_value = card.get('license')
    return {'repo_id': m.id, 'revision': m.sha, 'task': m.pipeline_tag,
            'license': license_value if isinstance(license_value, str) else None, 'gated': bool(m.gated), 'private': bool(getattr(m, 'private', False)),
            'downloads': getattr(m, 'downloads', None), 'likes': getattr(m, 'likes', None),
            'architecture': config.get('model_type') or (gguf.get('architecture') if isinstance(gguf, dict) else None),
            'parameters': parameters if type(parameters) is int and parameters > 0 else None,
            'context_length': context if type(context) is int and context > 0 else None,
            'formats': formats, 'quantizations': quants, 'gguf_files': len(gguf_files),
            'gguf_variants': [{'quantization': q, 'filename': variants[q]} for q in sorted(variants)],
            'base_model': card.get('base_model') if isinstance(card.get('base_model'), str) else None,
            'last_modified': modified.isoformat() if hasattr(modified, 'isoformat') else None}


def search_models(query, tenant, project, filters=None):
    from modelanvil.core.privacy import acquisition_scope
    with acquisition_scope(tenant, project):
        return _search_models(query, tenant, project, filters)


def _search_models(query, tenant, project, filters=None):
    filters = {k: v for k, v in (filters or {}).items() if v not in (None, '')}
    query = query.strip() if isinstance(query, str) else ''
    if len(query) > 120 or not query and not filters:
        raise ValueError('Search with 1–120 characters or choose a filter.')
    for key, allowed in (('task', HUB_TASKS), ('license', HUB_LICENSES), ('format', HUB_FORMATS), ('size', HUB_SIZES), ('sort', HUB_SORTS)):
        if key in filters and filters[key] not in allowed:
            raise ValueError(f'Choose a supported {key} filter.')
    tags = [f"license:{filters['license']}"] if 'license' in filters else []
    if 'format' in filters:
        tags.append(filters['format'])
    kwargs = {'limit': 30, 'expand': HUB_EXPAND, 'sort': HUB_SORTS[filters.get('sort', 'trending' if not query else 'downloads')]}
    if query:
        kwargs['search'] = query
    if tags:
        kwargs['filter'] = tags
    if 'task' in filters:
        kwargs['pipeline_tag'] = filters['task']
    if 'size' in filters:
        kwargs['num_parameters'] = HUB_SIZES[filters['size']]
    try:
        return [hub_row(m) for m in hub_client(tenant, project).list_models(**kwargs)]
    except PrivacyRefused:
        raise
    except Exception as exc:
        raise ValueError('Model discovery is unavailable; check Hub access and connectivity.') from exc


README_MAX_BYTES = 256 * 1024
TRAINING_SOURCES = {hf_runtime.SOURCE['repo_id'], hf_runtime.GUIDED_SOURCE['repo_id'], hf_runtime.LARGE_GUIDED_SOURCE['repo_id']}


def model_card(identifier, tenant, project):
    from modelanvil.core.privacy import acquisition_scope
    with acquisition_scope(tenant, project):
        return _model_card(identifier, tenant, project)


def _benchmarks(info):
    rows = []
    for item in (getattr(info, 'eval_results', None) or [])[:60]:
        value = getattr(item, 'metric_value', None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        rows.append({'task': getattr(item, 'task_name', None) or getattr(item, 'task_type', None),
                     'dataset': getattr(item, 'dataset_name', None) or getattr(item, 'dataset_type', None),
                     'metric': getattr(item, 'metric_name', None) or getattr(item, 'metric_type', None),
                     'value': value, 'verified': bool(getattr(item, 'verified', False))})
    return rows


def _readme(identifier, revision, tenant, project):
    """The model card text at the pinned commit, capped and without YAML front matter. Missing is not an error."""
    from modelanvil.core.privacy import guarded_session
    from huggingface_hub import hf_hub_url
    token = hub_token(tenant, project)
    headers = {'Authorization': f'Bearer {token}'} if token else {}
    url = hf_hub_url(identifier, 'README.md', revision=revision, endpoint='https://huggingface.co')
    try:
        with guarded_session() as session, session.get(url, headers=headers, stream=True, timeout=(10, 10)) as response:
            if response.status_code != 200:
                return None, False
            body, truncated = b'', False
            for block in response.iter_content(chunk_size=64 * 1024):
                body += block
                if len(body) > README_MAX_BYTES:
                    body, truncated = body[:README_MAX_BYTES], True
                    break
    except PrivacyRefused:
        raise
    except Exception:
        return None, False
    text = body.decode('utf-8', errors='replace')
    if text.startswith('---'):
        end = text.find('\n---', 3)
        if end != -1:
            text = text[end + 4:].lstrip('\n')
    return text, truncated


def _model_card(identifier, tenant, project):
    identifier = repo_id(identifier)
    try:
        info = hub_client(tenant, project).model_info(identifier, files_metadata=True, timeout=15)
    except PrivacyRefused:
        raise
    except Exception as exc:
        raise ValueError(_hub_failure(exc, tenant, project, 'Model details are unavailable; check the repository name, Hub access and connectivity.')) from exc
    row = hub_row(info)
    files, variant_sizes, weights = [], {}, 0
    for item in (info.siblings or [])[:400]:
        name, size = item.rfilename, item.size if type(item.size) is int else None
        allowed = filename_allowed(name)
        quant = quantization_of(name) if name.endswith('.gguf') else None
        kind = 'gguf' if name.endswith('.gguf') else 'weights' if name.endswith('.safetensors') else 'config' if allowed else 'other'
        if kind == 'weights' and size:
            weights += size
        if quant and size:
            variant_sizes.setdefault(name, size)
        files.append({'filename': name, 'byte_size': size, 'kind': kind, 'quantization': quant, 'importable': allowed})
    for variant in row['gguf_variants']:
        variant['byte_size'] = variant_sizes.get(variant['filename'])
    readme, truncated = _readme(identifier, info.sha, tenant, project)
    card = info.card_data or {}
    card = card if isinstance(card, dict) else getattr(card, 'to_dict', dict)()
    listed = lambda key: [v for v in (card.get(key) if isinstance(card.get(key), list) else [card.get(key)]) if isinstance(v, str)][:12]
    return {**row, 'tags': [t for t in (info.tags or []) if isinstance(t, str) and ':' not in t][:24],
            'languages': listed('language'), 'datasets': listed('datasets'),
            'files': files, 'safetensors_bytes': weights or None, 'import_limit_bytes': MAX_BYTES,
            'benchmarks': _benchmarks(info), 'readme': readme, 'readme_truncated': truncated,
            'training_supported': identifier in TRAINING_SOURCES}


def filename_allowed(name):
    if isinstance(name, str) and name in SPECIALIST_NAMES:
        return True
    return isinstance(name, str) and '/' not in name and '\\' not in name and '..' not in name and (
        name in AUX_NAMES or re.fullmatch(r'(?:model(?:-\d{5}-of-\d{5})?|adapter_model|adapters)\.safetensors', name)
        or re.fullmatch(r'[A-Za-z0-9_.-]{1,160}\.gguf', name))


def inspect_model(identifier, revision, tenant, project, *, format='safetensors', filename=None):
    from modelanvil.core.privacy import acquisition_scope
    with acquisition_scope(tenant, project):
        return _inspect_model(identifier, revision, tenant, project, format=format, filename=filename)


def _inspect_model(identifier, revision, tenant, project, *, format='safetensors', filename=None):
    identifier, revision = repo_id(identifier), revision_id(revision)
    if format not in {'safetensors', 'gguf', 'mlx'}:
        raise ValueError('Select Safetensors, GGUF or MLX.')
    try:
        info = hub_client(tenant, project).model_info(identifier, revision=revision, files_metadata=True, timeout=15)
    except PrivacyRefused:
        raise
    except Exception as exc:
        raise ValueError(_hub_failure(exc, tenant, project, 'Pinned model metadata is unavailable; check revision and scoped Hub access.')) from exc
    if info.sha != revision:
        raise ValueError('Hub returned a different model revision.')
    files = {}
    for item in info.siblings:
        name = item.rfilename
        if not filename_allowed(name):
            continue
        if format == 'gguf' and name != filename or format in {'safetensors', 'mlx'} and name.endswith('.gguf'):
            continue
        size = item.size
        if type(size) is not int or size <= 0:
            raise ValueError('Selected model files need declared positive byte sizes.')
        lfs = item.lfs
        files[name] = {'byte_size': size, 'sha256': getattr(lfs, 'sha256', None) if lfs else None}
    if format in {'safetensors', 'mlx'} and ('config.json' not in files or not any(n.endswith('.safetensors') for n in files)):
        raise ValueError('The snapshot needs a configuration and safe model weights; pickle/remote code are not imported.')
    if not files or len(files) > MAX_FILES or sum(f['byte_size'] for f in files.values()) > MAX_BYTES:
        raise ValueError('Select a model with at most 64 files and 8 GiB of imported bytes.')
    if any(f['byte_size'] > 8 * 1024**2 for n, f in files.items() if not n.endswith(('.safetensors', '.gguf'))):
        raise ValueError('Auxiliary model files must fit within 8 MiB.')
    license_expression = (info.card_data or {}).get('license')
    if not isinstance(license_expression, str) or not license_expression:
        raise ValueError('Record model license evidence before importing this snapshot.')
    from modelanvil.runners.capabilities import training_memory_requirements
    training_supported = identifier == hf_runtime.SOURCE['repo_id'] and revision == hf_runtime.SOURCE['revision'] and format == 'safetensors'
    architecture=(info.config or {}).get('model_type')
    parameters=getattr(info.safetensors,'total',None)
    weight_bytes=sum(v['byte_size'] for n,v in files.items() if n.endswith(('.safetensors','.gguf')))
    chat_state=('requires_cpu_llama_cpp' if format=='gguf' else 'requires_native_mlx_runtime' if format=='mlx'
        else 'load_validation_required' if architecture in {'llama','qwen2','mistral','gemma','gemma2','gpt2'}
            and not (info.config or {}).get('quantization_config') and weight_bytes<=1024**3
            and (parameters is None or parameters<=300000000) else 'unsupported_in_current_runtime')
    return {'repo_id': identifier, 'revision': revision, 'format': format, 'files': files,
            'byte_size': sum(v['byte_size'] for v in files.values()), 'license': license_expression,
            'gated': bool(info.gated), 'task': info.pipeline_tag,
            'architecture': (info.config or {}).get('model_type'),
            'parameters_count': getattr(info.safetensors, 'total', None),
            'training_supported': training_supported,
            'runtime_actions':{'chat':chat_state,'training':'pinned_recipe_supported' if training_supported else 'unsupported_in_current_recipe'},
            'memory_requirements': {'weights_bytes': sum(v['byte_size'] for n, v in files.items() if n.endswith(('.safetensors', '.gguf'))),
                'training': training_memory_requirements(hf_runtime.RUNTIME_ID) if training_supported else None}}


@transaction.atomic
def launch_import(plan, *, name, tenant, project, pool, idempotency_key, accepted_license):
    from modelanvil.jobs.models import Job, Worker
    if not project or not check_resource_access(project, getattr(project, 'pk', project), tenant):
        raise ValueError('Select an accessible project for model acquisition.')
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 180 or not isinstance(idempotency_key, str) or not 1 <= len(idempotency_key) <= 128:
        raise ValueError('Provide a model name and an idempotency key.')
    if accepted_license != plan['license']:
        raise ValueError('Confirm the exact model license shown in the preview.')
    project_id = getattr(project, 'pk', project)
    fingerprint = digest({'plan': plan, 'name': name.strip(), 'pool': pool.pk})
    prior = ModelImport.all_objects.select_for_update().filter(tenant_id=tenant, project_id=project_id, idempotency_key=idempotency_key).first()
    if prior:
        if prior.input_digest != fingerprint:
            raise ValueError('This idempotency key belongs to different import inputs.')
        return prior
    if str(pool.tenant_id) != str(tenant) or pool.status != 'active' or not Worker.all_objects.filter(
            tenant_id=tenant, pool=pool, status__in=['available', 'busy'], capabilities__model_import=True).exists():
        raise ValueError('Select an active pool with a model-import worker.')
    require_disk_space(plan['files'], tenant, project_id)
    item = ModelImport.all_objects.create(tenant_id=tenant, project_id=project_id, name=name.strip(),
        repo_id=plan['repo_id'], revision=plan['revision'], format=plan['format'], license_expression=plan['license'],
        files=plan['files'], input_digest=fingerprint, idempotency_key=idempotency_key)
    item.job = Job.all_objects.create(tenant_id=tenant, project_id=project_id, pool=pool, name=f'Import {name.strip()}',
        payload={'type': 'model_import', 'import_id': str(item.import_id)},
        requirements={'slots': 1, 'model_import': True})
    item.save(update_fields=['job', 'updated_at'])
    return item


def _locked_live_import(context, identifier):
    from modelanvil.jobs.models import Job, JobAttempt
    attempt = JobAttempt.all_objects.select_for_update().get(pk=context.attempt.pk)
    job = Job.all_objects.select_for_update().get(pk=attempt.job_id)
    if (attempt.status != 'running' or job.status != 'running' or attempt.fencing_token != context.fencing_token
        or job.fencing_token != context.fencing_token or job.claimed_by_id != attempt.worker_id
        or not attempt.lease_expires_at or attempt.lease_expires_at <= timezone.now()
        or job.desired_action == 'cancel'):
        raise ValueError('Model import lost its lease or was cancelled; publication refused.')
    return ModelImport.all_objects.select_for_update().get(import_id=identifier, job=job, tenant_id=job.tenant_id)


def _store(stream, *, tenant, project, name, expected=None, size=None, metadata=None, media_type='application/octet-stream'):
    sha, length = hashlib.sha256(), 0
    while block := stream.read(1024 * 1024):
        length += len(block)
        if length > MAX_BYTES or size is not None and length > size:
            raise ValueError('Model bytes exceed the declared import limit.')
        sha.update(block)
    if size is not None and length != size or expected and sha.hexdigest() != expected:
        raise ValueError('Model file checksum or byte size does not match the pinned snapshot.')
    stream.seek(0)
    artifact = Artifact.all_objects.create(tenant_id=tenant, project_id=project, storage_location_id='local',
        object_key=f'model-imports/{uuid.uuid4()}/{name}', sha256=sha.hexdigest(), byte_size=length,
        media_type=media_type, metadata=metadata or {})
    upload_staged_artifact(artifact, stream, backend=artifact_storage_backend())
    return hf_runtime.file_ref(artifact)


def validate_transformer_shapes(directory, config, files):
    """Refuse structurally valid but incomplete supported text checkpoints without allocating weights."""
    if config.model_type not in {'llama','qwen2','mistral','gemma','gemma2','gpt2'} or getattr(config,'quantization_config',None) or 'adapter_config.json' in files:
        return {'validation':'safe-container-only','architecture_load_verified':False}
    bounds=[(config.num_hidden_layers,64),(config.hidden_size,8192),(config.vocab_size,256000),
        (getattr(config,'intermediate_size',None) or config.hidden_size*4,65536)]
    if any(type(n) is not int or not 1<=n<=maximum for n,maximum in bounds):
        raise ValueError('Model dimensions exceed bounded text snapshot validation.')
    import torch
    from transformers import AutoModelForCausalLM
    from safetensors import safe_open
    with torch.device('meta'):
        model=AutoModelForCausalLM.from_config(config,trust_remote_code=False)
    expected={key:tuple(value.shape) for key,value in model.state_dict().items()}
    aliases={}
    for key,value in list(model.named_parameters(remove_duplicate=False))+list(model.named_buffers(remove_duplicate=False)):
        if key in expected:aliases.setdefault(id(value),set()).add(key)
    actual={}
    for filename in files:
        if filename.endswith('.safetensors'):
            with safe_open(directory/filename,framework='pt',device='cpu') as weights:
                for key in weights.keys():
                    if key in actual:raise ValueError('Snapshot repeats tensor names across shards.')
                    actual[key]=tuple(weights.get_slice(key).get_shape())
    if (set(actual)-set(expected) or any(expected[key]!=shape for key,shape in actual.items())
            or any(not group.intersection(actual) for group in aliases.values())):
        raise ValueError('Snapshot weights are incomplete or do not match their architecture.')
    return {'validation':'architecture-tensor-shapes','tensor_count':len(actual),'architecture_load_verified':False}


def publish_files(files, *, tenant, project, name, source, format, license_expression):
    """Called under a transaction/fence; bytes were verified before entering the manifest."""
    if format in {'ocr', 'laya', 'layout'}:
        from modelanvil.runners.specialists import publish_specialist
        return publish_specialist(files, tenant=tenant, project=project, name=name,
            kind=format, license_expression=license_expression)
    from modelanvil.runners.inference import staged_snapshot
    vocab, template, config, format_validation = 1, '', {}, {}
    if format in {'safetensors', 'mlx'}:
        with staged_snapshot(files, tenant, project) as directory:
            from transformers import AutoConfig, AutoTokenizer
            from safetensors import safe_open
            for filename in files:
                if filename.endswith('.safetensors'):
                    try:
                        with safe_open(directory / filename, framework='pt', device='cpu') as weights:
                            if not list(weights.keys()):
                                raise ValueError('Model weights are empty.')
                    except Exception:
                        raise ValueError('Safetensors weights are incomplete, corrupt or empty.') from None
            parsed = AutoConfig.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
            spec = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
            vocab, template, config = len(spec), spec.chat_template or '', parsed.to_dict()
            if getattr(parsed, 'auto_map', None):
                raise ValueError('Remote-code model architectures are not supported.')
            if format=='safetensors':
                format_validation=validate_transformer_shapes(directory,parsed,files)
    elif format == 'gguf':
        with staged_snapshot(files, tenant, project) as directory:
            if len(files) != 1:
                raise ValueError('Import one GGUF file.')
            from modelanvil.runners.gguf_validation import validate_gguf
            format_validation=validate_gguf(directory / next(iter(files)))
            vocab,template=format_validation['vocabulary_size'],format_validation['chat_template']
            config={'model_type':format_validation['architecture']}
    else:
        raise ValueError('Unsupported model format.')
    if (source.get('repo_id') == hf_runtime.SOURCE['repo_id'] and source.get('revision') == hf_runtime.SOURCE['revision']
            and all(files.get(n, {}).get('sha256') == sha for n, sha in hf_runtime.FILE_HASHES.items())):
        source = dict(hf_runtime.SOURCE)
    tok = TokenizerVersion.all_objects.create(tenant_id=tenant, project_id=project,
        name=f'{name} tokenizer {uuid.uuid4().hex[:8]}', vocabulary_size=vocab, chat_template=template,
        configuration_digest=digest(files if format=='gguf' else {n: v for n, v in files.items() if not n.endswith(('.safetensors', '.gguf'))}),
        compatibility={**({'hf_snapshot': source} if source == hf_runtime.SOURCE else {'model_snapshot': source}), 'immutable_import': True})
    logical = Model.all_objects.create(tenant_id=tenant, project_id=project, name=name, intended_tasks=['text_generation'])
    manifest = {'source': source, 'files': files, 'format': format}
    ref = _store(io.BytesIO(json.dumps(manifest, sort_keys=True).encode()), tenant=tenant, project=project, name='snapshot.json')
    architecture = hf_runtime.RUNTIME_ID if source == hf_runtime.SOURCE and format == 'safetensors' else f'modelanvil.{format}.v1'
    return ModelVersion.all_objects.create(tenant_id=tenant, project_id=project, model=logical, tokenizer=tok,
        architecture_ref=architecture, artifact_manifest_id=ref['artifact_id'], license_evidence=license_expression[:64],
        metadata={'source': source, 'snapshot_manifest': ref, 'format': format, 'vocab_size': vocab, 'configuration': config,
                  'license_expression': license_expression, 'imported': True, 'load_tested': False, 'format_validation':format_validation})


GIB = 1024**3


def _cache_dir(item):
    backend = artifact_storage_backend()
    if not hasattr(backend, 'root'):
        raise ValueError('Model acquisition requires local filesystem storage.')
    backend.require()
    return backend.root / '.model-cache' / str(item.tenant_id) / str(item.project_id) / item.revision


def partial_bytes(item, name):
    try:
        path = _cache_dir(item) / (name + '.partial')
        return path.stat().st_size if path.is_file() and not path.is_symlink() else 0
    except (OSError, ValueError):
        return 0


class _HeartbeatStop:
    """Ask the job lease every two seconds whether a single-file transfer should stop."""

    def __init__(self, context):
        self.context, self.last, self.stopped = context, 0.0, False

    def is_set(self):
        if not self.stopped and time.monotonic() - self.last > 2:
            self.last = time.monotonic()
            self.stopped = not self.context.heartbeat()
        return self.stopped


def fetch_partial(item, name, pin, stop, tracker=None):
    """Network only: resume pinned HTTP bytes into the per-file cache until it reaches the pinned size."""
    from modelanvil.core.privacy import guarded_session, acquisition_scope
    from filelock import FileLock
    from huggingface_hub import hf_hub_url
    cache = _cache_dir(item)
    cache.mkdir(parents=True, exist_ok=True)
    if not cache.resolve().is_relative_to(artifact_storage_backend().root):
        raise ValueError('Model cache escapes its storage boundary.')
    partial = cache / (name + '.partial')
    if partial.is_symlink():
        raise ValueError('Model cache files cannot be symbolic links.')
    url = hf_hub_url(item.repo_id, name, revision=item.revision, endpoint='https://huggingface.co')
    token = hub_token(item.tenant_id, item.project_id)
    headers = {'Authorization': f'Bearer {token}'} if token else {}
    with FileLock(str(partial) + '.lock', timeout=1):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > pin['byte_size']:
            partial.unlink(); offset = 0
        if tracker:
            tracker.update(name, offset)
        if offset < pin['byte_size']:
            if offset:
                headers['Range'] = f'bytes={offset}-'
            with acquisition_scope(item.tenant_id, item.project_id), guarded_session() as session, session.get(url, headers=headers, stream=True, timeout=(10, 10)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise ValueError('Hub resume range does not match the partial file.')
                elif response.status_code == 200:
                    offset = 0
                else:
                    raise ValueError('Hub download returned an unsupported response.')
                with partial.open('ab' if offset else 'wb') as stream:
                    for block in response.iter_content(chunk_size=256 * 1024):
                        if stop.is_set():
                            raise ValueError('Model download cancelled or lease lost.')
                        offset += len(block)
                        if offset > pin['byte_size']:
                            raise ValueError('Downloaded bytes exceed the pinned file size.')
                        stream.write(block)
                        if tracker:
                            tracker.update(name, offset)
    return partial


def download_file(item, name, pin, context):
    """Resume pinned HTTP bytes, then verify and store them; short read timeouts keep cancellation bounded."""
    tracker = getattr(context, 'tracker', None)
    partial = fetch_partial(item, name, pin, _HeartbeatStop(context), tracker)
    try:
        with partial.open('rb') as stream:
            ref = _store(stream, tenant=item.tenant_id, project=item.project_id, name=name,
                         expected=pin['sha256'], size=pin['byte_size'])
    except ValueError:
        partial.unlink(missing_ok=True)
        raise
    # Verified bytes now live in artifact storage; the cache copy would only double disk use.
    partial.unlink(missing_ok=True)
    return ref


class DownloadTracker:
    """Display-only byte progress for one import, saved at most once a second."""

    def __init__(self, item):
        self.item = item
        self.totals = {name: pin['byte_size'] for name, pin in item.files.items()}
        self.bytes = {name: (size if name in item.acquired_files else min(partial_bytes(item, name), size))
                      for name, size in self.totals.items()}
        self.rate, self.saved_at, self.saved_bytes, self.parallel = 0.0, 0.0, sum(self.bytes.values()), 1

    def update(self, name, offset):
        self.bytes[name] = min(offset, self.totals.get(name, offset))

    def fraction(self):
        total = sum(self.totals.values())
        return min(1.0, sum(self.bytes.values()) / total) if total else 0.0

    def snapshot(self):
        done, total = sum(self.bytes.values()), sum(self.totals.values())
        return {'bytes_done': done, 'bytes_total': total, 'rate_bps': round(self.rate),
                'eta_seconds': round((total - done) / self.rate) if self.rate > 0 and done < total else None,
                'parallel': self.parallel, 'files': {n: {'bytes': self.bytes[n], 'total': t} for n, t in self.totals.items()},
                'updated_at': timezone.now().isoformat()}

    def save(self, force=False):
        now = time.monotonic()
        if not force and now - self.saved_at < 1:
            return
        done = sum(self.bytes.values())
        if self.saved_at:
            instant = max(0, done - self.saved_bytes) / max(now - self.saved_at, 1e-3)
            self.rate = instant if not self.rate else 0.3 * instant + 0.7 * self.rate
        self.saved_at, self.saved_bytes = now, done
        ModelImport.all_objects.filter(pk=self.item.pk).update(progress=self.snapshot())


class _TrackedContext:
    """The job context plus the tracker, so download_file can report bytes without a new signature."""

    def __init__(self, context, tracker):
        self.context, self.tracker = context, tracker

    def heartbeat(self, progress=None):
        alive = self.context.heartbeat(progress=self.tracker.fraction() if progress is None else progress)
        self.tracker.save()
        return alive

    def __getattr__(self, name):
        return getattr(self.context, name)


def _fetch_in_thread(item, name, pin, stop, tracker):
    from django.db import connections
    try:
        fetch_partial(item, name, pin, stop, tracker)
    finally:
        connections.close_all()


def prefetch_files(item, pending, context, tracker):
    """Fetch several files at once (network only). Failures are left to the verified sequential pass."""
    import contextvars
    import threading
    from concurrent.futures import ThreadPoolExecutor, wait
    stop = threading.Event()
    workers = min(getattr(settings, 'MODELANVIL_MODEL_IMPORT_PARALLEL', 4), len(pending))
    tracker.parallel = workers
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='model-import') as pool:
        futures = [pool.submit(contextvars.copy_context().run, _fetch_in_thread, item, name, pin, stop, tracker)
                   for name, pin in pending]
        while True:
            _, running = wait(futures, timeout=2)
            if not context.heartbeat(progress=tracker.fraction()):
                stop.set()
            tracker.save()
            if not running:
                break
    tracker.parallel = 1
    return not stop.is_set()


def model_import_executor(descriptor, context):
    identifier = descriptor.get('payload', {}).get('import_id')
    item = ModelImport.all_objects.select_related('project').get(import_id=identifier, job=context.attempt.job, tenant_id=context.attempt.tenant_id)
    if not context.heartbeat():
        return None
    tracker = DownloadTracker(item)
    tracked = _TrackedContext(context, tracker)
    pending = [(name, pin) for name, pin in item.files.items() if name not in item.acquired_files]
    large = [(name, pin) for name, pin in pending if pin['byte_size'] >= 8 * 1024**2]
    if getattr(settings, 'MODELANVIL_MODEL_IMPORT_PARALLEL', 4) > 1 and len(large) > 1:
        if not prefetch_files(item, large, context, tracker):
            return None
    for index, (name, pin) in enumerate(item.files.items()):
        if not context.heartbeat(progress=tracker.fraction() or index / len(item.files)):
            return None
        if name in item.acquired_files:
            continue
        # Per-file cache supports resume; no shared cross-tenant authenticated cache.
        try:
            ref = download_file(item, name, pin, tracked)
        except Exception:
            tracker.save(force=True)
            raise ValueError('Pinned model download failed; retry with scoped Hub access. Partial cache remains resumable.') from None
        tracker.update(name, pin['byte_size'])
        with transaction.atomic():
            item = _locked_live_import(context, identifier)
            item.acquired_files = {**item.acquired_files, name: ref}
            item.status = 'running'
            item.save(update_fields=['acquired_files', 'status', 'updated_at'])
        tracker.item = item
        tracker.save(force=True)
    if not context.heartbeat(progress=1):
        return None
    with transaction.atomic():
        item = _locked_live_import(context, identifier)
        if not item.candidate_id:
            source = {'repo_id': item.repo_id, 'revision': item.revision, 'license': item.license_expression}
            item.candidate = publish_files(item.acquired_files, tenant=item.tenant_id, project=item.project_id,
                name=item.name, source=source, format=item.format, license_expression=item.license_expression)
            _locked_live_import(context, identifier)
            item.status = 'completed'
            item.save(update_fields=['candidate', 'status', 'updated_at'])
    return None


def storage_status(tenant, project):
    """Disk the model library can use: free space, verified model bytes and resumable partial downloads."""
    import shutil
    from django.db.models import Sum
    backend = artifact_storage_backend()
    root = getattr(backend, 'root', None)
    models_bytes = Artifact.all_objects.filter(tenant_id=tenant, project_id=project, object_key__startswith='model-imports/').aggregate(total=Sum('byte_size'))['total'] or 0
    status = {'filesystem': root is not None, 'free_bytes': None, 'total_bytes': None, 'models_bytes': models_bytes, 'partial_bytes': 0, 'partial_files': 0}
    if root is None:
        return status
    try:
        usage = shutil.disk_usage(root if Path(root).exists() else Path(root).parent)
        status.update(free_bytes=usage.free, total_bytes=usage.total)
    except OSError:
        pass
    cache = Path(root) / '.model-cache' / str(tenant) / str(project)
    if cache.is_dir() and not cache.is_symlink():
        for path in cache.rglob('*.partial'):
            if path.is_file() and not path.is_symlink():
                status['partial_bytes'] += path.stat().st_size
                status['partial_files'] += 1
    return status


def require_disk_space(files, tenant, project):
    """Refuse a download that cannot finish: the cache plus the verified copy of the largest file must fit."""
    status = storage_status(tenant, project)
    if status['free_bytes'] is None or not files:
        return
    sizes = [pin['byte_size'] for pin in files.values()]
    needed = sum(sizes) + max(sizes) + GIB // 2
    if status['free_bytes'] < needed:
        raise ValueError(f'Not enough disk space: this download needs about {needed / GIB:.1f} GiB and '
                         f'{status["free_bytes"] / GIB:.1f} GiB is free. Clear partial downloads or free disk space first.')


def clear_partial_downloads(tenant, project):
    """Delete resumable partial files that no queued or running import still needs."""
    backend = artifact_storage_backend()
    root = getattr(backend, 'root', None)
    if root is None:
        return {'removed_files': 0, 'removed_bytes': 0}
    live = set(ModelImport.all_objects.filter(tenant_id=tenant, project_id=project, job__status__in=['queued', 'running']).values_list('revision', flat=True))
    cache = Path(root) / '.model-cache' / str(tenant) / str(project)
    removed, freed = 0, 0
    if cache.is_dir() and not cache.is_symlink():
        for folder in cache.iterdir():
            if folder.name in live or folder.is_symlink() or not folder.is_dir():
                continue
            for path in folder.glob('*.partial'):
                if path.is_file() and not path.is_symlink():
                    freed += path.stat().st_size; removed += 1
                    path.unlink(missing_ok=True)
    return {'removed_files': removed, 'removed_bytes': freed}


def finalize_import(job, status):
    item = ModelImport.all_objects.select_for_update().get(job=job, tenant_id=job.tenant_id)
    if status == 'succeeded' and not item.candidate_id:
        raise ValueError('A successful model import must have verified candidate bytes.')
    item.status = 'completed' if status == 'succeeded' else 'cancelled' if job.desired_action == 'cancel' else 'failed'
    item.save(update_fields=['status', 'updated_at'])


@transaction.atomic
def import_local(files, *, tenant, project, name, license_expression, idempotency_key, format=None):
    from modelanvil.runners.inference import verified_artifact
    if not isinstance(files, dict) or not 1 <= len(files) <= MAX_FILES or any(not filename_allowed(n) for n in files):
        raise ValueError('Select supported model and tokenizer files.')
    for ref in files.values():
        verified_artifact(ref, tenant, project.pk)
    format = format or ('gguf' if len(files) == 1 and next(iter(files)).endswith('.gguf') else 'safetensors')
    fingerprint = digest({'name': name, 'files': files, 'license': license_expression, 'format': format})
    prior = ModelImport.all_objects.select_for_update().filter(tenant_id=tenant, project=project, idempotency_key=idempotency_key).first()
    if prior:
        if prior.input_digest != fingerprint:
            raise ValueError('This idempotency key belongs to different import inputs.')
        return prior
    source = {'local_snapshot_sha256': digest(files), 'license': license_expression}
    candidate = publish_files(files, tenant=tenant, project=project.pk, name=name, source=source,
                              format=format, license_expression=license_expression)
    return ModelImport.all_objects.create(tenant_id=tenant, project=project, name=name, format=format,
        license_expression=license_expression, files=files, acquired_files=files,
        candidate=candidate, status='completed', input_digest=fingerprint, idempotency_key=idempotency_key)
