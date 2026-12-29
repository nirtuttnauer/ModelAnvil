"""Publish a finished fine-tune to the project's connected Hugging Face account, as model files plus a model card."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

from modelanvil.builds import names

REPO = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$')
WRITE_ROLES = {'write', 'fineGrained'}
SKIP_FILES = {'optimizer.safetensors'}


class PublishRefused(ValueError):
    pass


def _credential(tenant, project):
    from modelanvil.runners.hub_accounts import decrypt_token
    from modelanvil.runners.models import HubCredential
    credential = HubCredential.all_objects.filter(tenant_id=tenant, project_id=project).first()
    token = decrypt_token(credential.token_ciphertext) if credential else None
    if not credential or not token:
        raise PublishRefused('Connect a Hugging Face account in Models › Discover before publishing.')
    return credential, token


def eligibility(run):
    """Whether this run can be published here, and what the form should suggest. Never raises for a normal 'no'."""
    from django.conf import settings
    from modelanvil.core.privacy import project_policy
    from modelanvil.runners.models import HubCredential
    from modelanvil.runners.training.registry import is_worker_run
    reasons = []
    if run.status != 'completed' or not is_worker_run(run):
        reasons.append('Only a completed training run on a connected computer can be published.')
    policy = project_policy(run.tenant_id, run.project_id)
    if policy['offline'] or 'https://huggingface.co' not in policy['acquisition_origins']:
        reasons.append('Allow https://huggingface.co under Workspace settings › Privacy to publish.')
    if getattr(settings, 'MODELANVIL_HUB_TOKENS', {}).get(f'{run.tenant_id}:{run.project_id}'):
        reasons.append('This project uses an administrator-installed Hub token; publishing from the app needs a connected account.')
    credential = HubCredential.all_objects.filter(tenant_id=run.tenant_id, project_id=run.project_id).first()
    owners = []
    if not credential:
        reasons.append('Connect a Hugging Face account in Models › Discover first.')
    else:
        owners = [credential.username, *credential.organizations] if credential.username else []
        if credential.token_role not in WRITE_ROLES:
            reasons.append('The connected token can only read. Reconnect with a token that can write to repositories.')
    # Training runs have no name of their own; suggest one from the dataset they learned from.
    dataset = getattr(getattr(run, 'dataset_revision', None), 'dataset', None)
    label = getattr(run, 'name', None) or (f'{dataset.name}-slm' if dataset is not None else '') or 'modelanvil-model'
    name = re.sub(r'[^A-Za-z0-9._-]+', '-', label.strip()).strip('-._')[:80] or 'modelanvil-model'
    return {'can_publish': not reasons, 'reasons': reasons, 'owners': owners,
            'suggested_repo': f'{owners[0]}/{name}' if owners else None,
            'publications': (run.hardware_config or {}).get('hub_publications', [])[-5:]}


def model_card(run, bundle, repo_id, files):
    source = bundle.get('source') or {}
    base = source.get('repo_id')
    dataset = getattr(run.dataset_revision, 'dataset', None)
    from modelanvil.runners.passport import build_test, build_test_lines, row_sources, without_private_providers, writer_lines
    front = ['---', 'library_name: transformers', f'license: {str(source.get("license") or "other").lower()}',
             'tags:', '- modelanvil', '- fine-tuned', f'- {run.recipe_type.replace("_", "-")}']
    if base:
        front.append(f'base_model: {base}')
    front.append('---')
    lines = [f'# {repo_id.split("/")[1]}', '',
             f'Fine-tuned with [ModelAnvil](https://github.com/nirtuttnauer/modelanvil) from **{base or "a pinned base model"}**'
             + (f' at commit `{source.get("revision")}`' if source.get('revision') else '') + '.', '',
             '## Training', '',
             *([f'- Model: {names.display_name(run.output_model_version)}'] if names.built(run.output_model_version) else []),
             f'- Recipe: {run.recipe_type.replace("_", " ")}',
             f'- Steps: {run.total_steps}',
             f'- Dataset: {getattr(dataset, "name", "private dataset")} (version {getattr(run.dataset_revision, "revision_no", "?")}, manifest `{(run.dataset_manifest_digest or "")[:16]}`)',
             f'- ModelAnvil run: `{run.run_id}`', *writer_lines(without_private_providers(row_sources(run.dataset_revision))), *build_test_lines(build_test(run)), '',
             '## Files', '', *[f'- `{name}`' for name in sorted(files)], '',
             'Provenance, including every file\'s SHA-256, is in `modelanvil-provenance.json`. '
             'The signed model passport (data sources, evaluation results, measured speed, lineage) is in `modelanvil-passport.json`. '
             'Quality and release review are recorded separately in ModelAnvil and are not implied by this upload.', '']
    return '\n'.join(front + [''] + lines)


def publish_run(run, repo_id, *, private=True, actor=''):
    from django.conf import settings
    from modelanvil.core.models import record_audit
    from modelanvil.runners.training.registry import checkpoint_bundle, runtime_for_run
    from modelanvil.runners.models import TrainingCheckpoint
    status = eligibility(run)
    if not status['can_publish']:
        raise PublishRefused(status['reasons'][0])
    repo_id = repo_id.strip() if isinstance(repo_id, str) else ''
    if not REPO.match(repo_id) or '..' in repo_id:
        raise PublishRefused('Name the repository as owner/name.')
    if repo_id.split('/')[0] not in status['owners']:
        raise PublishRefused('Publish to your own account or one of your organizations: ' + ', '.join(status['owners']) + '.')
    credential, token = _credential(run.tenant_id, run.project_id)
    module = runtime_for_run(run)
    if not hasattr(module, 'staged_files'):
        raise PublishRefused('This kind of model cannot be published as Hugging Face files yet.')
    step = (run.output_model_version.metadata.get('selected_checkpoint_step', run.total_steps) if run.output_model_version else run.total_steps)
    try:
        bundle = checkpoint_bundle(run, run.checkpoints.get(step=step))
    except (ValueError, TrainingCheckpoint.DoesNotExist) as exc:
        raise PublishRefused('The selected checkpoint is not available to publish.') from exc
    files = {name: ref for name, ref in bundle['files'].items() if name not in SKIP_FILES}
    with module.staged_files(files, run.tenant_id, run.project_id) as directory:
        directory = Path(directory)
        license_path = Path(module.__file__).parent / 'assets' / getattr(module, 'LICENSE_ASSET', 'Apache-2.0.txt')
        if license_path.exists():
            (directory / 'LICENSE.txt').write_bytes(license_path.read_bytes())
        (directory / 'modelanvil-provenance.json').write_text(json.dumps(bundle, sort_keys=True, allow_nan=False, default=str))
        (directory / 'README.md').write_text(model_card(run, bundle, repo_id, files))
        from modelanvil.runners import passport
        try:
            (directory / 'modelanvil-passport.json').write_text(json.dumps(passport.build(run, for_public=True), sort_keys=True, ensure_ascii=False))
        except Exception:  # noqa: BLE001 - the passport is extra evidence; it never blocks a publish
            logging.getLogger(__name__).info('No passport for run %s', getattr(run, 'run_id', None), exc_info=True)
        receipt = _run_worker({'path': str(directory), 'repo_id': repo_id, 'private': bool(private), 'token': token,
                               'message': f'Add ModelAnvil fine-tune {run.run_id}',
                               'origins': list(getattr(settings, 'MODELANVIL_HUB_PUBLISH_ORIGINS', []))})
    history = [*(run.hardware_config or {}).get('hub_publications', []), {k: receipt[k] for k in ('repo_id', 'revision', 'private', 'created')}][-20:]
    run.hardware_config = {**(run.hardware_config or {}), 'hub_publications': history}
    run.save(update_fields=['hardware_config', 'updated_at'])
    record_audit('training.hub_publish', 'training_run', run.run_id, actor_id=actor or None, actor_kind='user',
                 input_snapshot={**{k: receipt[k] for k in ('repo_id', 'revision', 'private', 'created')}, 'file_count': len(receipt['files']),
                                 'username': credential.username})
    return receipt


def _run_worker(request):
    env = {k: v for k, v in os.environ.items() if k in {'PATH', 'TMPDIR', 'LANG', 'LC_ALL', 'SYSTEMROOT', 'HTTPS_PROXY', 'HTTP_PROXY', 'NO_PROXY', 'SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE'}}
    env.update(HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_XET='1')
    worker = Path(__file__).resolve().parent / 'training' / 'hub_publish_worker.py'
    try:
        result = subprocess.run([sys.executable, str(worker)], input=json.dumps(request), env=env,
                                capture_output=True, text=True, timeout=1800, check=False)
    except subprocess.TimeoutExpired as exc:
        raise PublishRefused('Publishing took too long. Try again; files already uploaded are kept.') from exc
    if result.returncode or len(result.stdout) > 65536:
        message = (result.stderr or '').strip().splitlines()[-1:] or ['']
        known = message[0] if message[0].startswith('Refused: ') else ''
        raise PublishRefused(known.removeprefix('Refused: ') or 'Hugging Face did not confirm the upload. Try again.')
    return json.loads(result.stdout)
