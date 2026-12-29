"""Model passport: one signed card that says what a trained model is and the evidence behind it.

A passport is built from records ModelAnvil already keeps for a finished training run:
the base model, the data it learned from (and the licenses declared for it), how training
went, evaluation results, measured speeds per device and the chain of earlier runs it
descends from. Nothing in it is typed in by hand.

The body is serialised as canonical JSON (sorted keys, no spaces), hashed with SHA-256 and
signed with Ed25519. Anyone holding the passport can check that it was not edited after it
was issued. The signing key is per installation: ``MODELANVIL_PASSPORT_SIGNING_KEY``
(base64 of a 32-byte seed) when set, otherwise derived from the Django secret key, so it
stays stable across restarts without a database row. Changing the main secret writes the
seed down first (core/change_key.py), so the identity stays until someone asks for a new one.

Identifying machine details (host keys, device UUIDs, worker ids) are left out on purpose.
Evaluation prompts and answers are left out unless the caller asks for examples.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
from typing import Any

from django.conf import settings
from django.utils import timezone

from modelanvil.builds import names
from modelanvil.core.decision_report import DECISIVE_CASES

SCHEMA = 'modelanvil.passport/v2'  # v2 adds build_test, the blind test of the build that made the model
SCHEMAS = ('modelanvil.passport/v1', SCHEMA)  # what verify() still accepts
MAX_LINEAGE = 12
MAX_EVALUATIONS = 10
MAX_FAILURES = 5
EXAMPLE_CHARS = 280


class PassportUnavailable(Exception):
    """The run cannot have a passport yet (not finished, or produced no model)."""


# ---------------------------------------------------------------------------
# Signing
# ---------------------------------------------------------------------------

def _decoded(text: str, name: str) -> bytes:
    raw = base64.b64decode(text)
    if len(raw) != 32:
        raise ValueError(f'{name} must be base64 of exactly 32 bytes.')
    return raw


def seed() -> bytes:
    """The operator's key, else the one ModelAnvil wrote down when its main secret changed, else one from that secret."""
    from modelanvil.core import installation_keys
    if configured := getattr(settings, 'MODELANVIL_PASSPORT_SIGNING_KEY', ''):
        return _decoded(configured, 'MODELANVIL_PASSPORT_SIGNING_KEY')
    if kept := installation_keys.read().get('passport'):
        return _decoded(kept, 'The passport key of this installation')
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=b'modelanvil-passport',
                info=b'ed25519-signing-key-v1').derive(settings.SECRET_KEY.encode())


def _private_key(raw: bytes | None = None):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    return Ed25519PrivateKey.from_private_bytes(raw or seed())


def _public_bytes(key) -> bytes:
    from cryptography.hazmat.primitives import serialization
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip('=')


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))


def key_id(public: bytes) -> str:
    return 'ed25519:' + hashlib.sha256(public).hexdigest()[:16]


def issuer_key() -> dict[str, str]:
    public = _public_bytes(_private_key().public_key())
    return {'algorithm': 'ed25519', 'key_id': key_id(public), 'public_key': _b64(public)}


def key_id_of(text: str) -> str:
    """The public name of a signing key given as base64."""
    return key_id(_public_bytes(_private_key(_decoded(text, 'The earlier passport key')).public_key()))


IDENTITY, IDENTITY_CHANGE = 'passport_identity', 'passport.identity_change'


def record_identity_change(before: str, after: str | None = None) -> dict | None:
    """Write into every workspace's history that passports are signed with another key from now on. Once per change."""
    from modelanvil.core.models import AuditEvent, record_audit, record_system_audit
    from modelanvil.core.tenancy import get_active_request
    from modelanvil.identity.models import Tenant
    change = {'from': before, 'to': after or issuer_key()['key_id']}
    if change['from'] == change['to']:
        return None
    for tenant in Tenant.objects.values_list('pk', flat=True):
        if AuditEvent.all_objects.filter(tenant_id=tenant, resource_type=IDENTITY, input_snapshot__from=before, input_snapshot__to=change['to']).exists():
            continue
        if get_active_request() is not None:
            record_audit(IDENTITY_CHANGE, IDENTITY, tenant_id=tenant, input_snapshot=change)
        else:
            record_system_audit(IDENTITY_CHANGE, IDENTITY, reason='The key change was run on this computer', tenant_id=tenant, input_snapshot=change)
    return change


def identity_ended(key: str | None, tenant):
    """When this installation stopped signing with that key, or None if it never did."""
    from modelanvil.core.models import AuditEvent
    return AuditEvent.all_objects.filter(tenant_id=tenant, resource_type=IDENTITY, input_snapshot__from=key).order_by('-created_at').values_list(
        'created_at', flat=True).first() if key else None


def canonical(body: dict[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def sign(body: dict[str, Any]) -> dict[str, Any]:
    """Return ``body`` with ``digest`` and ``signature`` added. ``body`` must not carry them already."""
    body = {k: v for k, v in body.items() if k not in ('digest', 'signature')}
    payload = canonical(body)
    key = _private_key()
    public = _public_bytes(key.public_key())
    return {**body, 'digest': 'sha256:' + hashlib.sha256(payload).hexdigest(), 'signature': {
        'algorithm': 'ed25519', 'key_id': key_id(public), 'public_key': _b64(public),
        'value': _b64(key.sign(payload)),
    }}


def verify(passport: Any) -> dict[str, Any]:
    """Check a passport's digest and signature. Never raises for bad input; says what is wrong instead."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    result = {'valid': False, 'digest_matches': False, 'signature_valid': False,
              'issued_here': False, 'key_id': None, 'reason': ''}
    if not isinstance(passport, dict) or passport.get('schema') not in SCHEMAS:
        result['reason'] = 'This is not a ModelAnvil passport this version can read.'
        return result
    signature = passport.get('signature')
    if not isinstance(signature, dict) or signature.get('algorithm') != 'ed25519':
        result['reason'] = 'The passport has no Ed25519 signature.'
        return result
    body = {k: v for k, v in passport.items() if k not in ('digest', 'signature')}
    try:
        payload = canonical(body)
        public = _unb64(str(signature.get('public_key', '')))
        value = _unb64(str(signature.get('value', '')))
    except (ValueError, TypeError):
        result['reason'] = 'The passport could not be read as canonical JSON with a base64 signature.'
        return result
    result['key_id'] = key_id(public) if len(public) == 32 else None
    result['digest_matches'] = passport.get('digest') == 'sha256:' + hashlib.sha256(payload).hexdigest()
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(value, payload)
        result['signature_valid'] = True
    except (InvalidSignature, ValueError):
        result['signature_valid'] = False
    result['issued_here'] = result['signature_valid'] and result['key_id'] == issuer_key()['key_id']
    result['valid'] = result['digest_matches'] and result['signature_valid']
    if not result['signature_valid']:
        result['reason'] = 'The signature does not match. The passport was edited after it was issued, or signed with another key.'
    elif not result['digest_matches']:
        result['reason'] = 'The digest does not match the contents.'
    elif result['issued_here']:
        result['reason'] = 'Signed by this ModelAnvil and unchanged since it was issued.'
    else:
        result['reason'] = 'Unchanged since it was issued, signed by another ModelAnvil. Trust it only if you trust that key.'
    return result


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _num(value: Any, digits: int = 4) -> float | int | None:
    if not _finite(value):
        return None
    return value if isinstance(value, int) else round(float(value), digits)


def _iso(value) -> str | None:
    return value.isoformat() if value else None


def _version_ref(version) -> dict[str, Any] | None:
    if version is None:
        return None
    metadata = version.metadata if isinstance(version.metadata, dict) else {}
    return {
        'id': str(version.model_version_id),
        'name': version.model.name,
        # What people call it. Read when the passport is issued: renaming the model later leaves a signed passport as it is.
        'display_name': names.display_name(version),
        'version': version.revision_no,
        'architecture': version.architecture_ref or None,
        'parameters': version.parameters_count,
        'license': version.license_evidence or None,
        'source_repo': metadata.get('repo_id') or metadata.get('source_repo') or None,
    }


def _source_run(version):
    from modelanvil.runners.models import TrainingRun
    if version is None:
        return None
    return (TrainingRun.all_objects.filter(tenant_id=version.tenant_id, output_model_version=version)
            .select_related('base_model_version__model', 'dataset_revision__dataset').order_by('-created_at').first())


def lineage(run) -> list[dict[str, Any]]:
    """This model and every model it was trained from, newest first, until a model with no recorded training."""
    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    current = run
    while current is not None and len(chain) < MAX_LINEAGE:
        key = str(current.run_id)
        if key in seen:
            break
        seen.add(key)
        dataset = current.dataset_revision
        output = current.output_model_version
        chain.append({
            'model': f'{output.model.name} r{output.revision_no}' if output else None,
            'display_name': names.display_name(output) or None,
            'model_id': str(output.model_version_id) if output else None,
            'trained_by_run': key,
            'method': current.recipe_type,
            'dataset': f'{dataset.dataset.name} r{dataset.revision_no}' if dataset else None,
            'completed_at': _iso(current.completed_at),
        })
        base = current.base_model_version
        parent = _source_run(base)
        if parent is None:
            if base is not None:
                ref = _version_ref(base)
                chain.append({'model': f"{ref['name']} r{ref['version']}", 'model_id': ref['id'], 'trained_by_run': None,
                              'method': 'imported' if (base.metadata or {}).get('imported') else 'registered',
                              'dataset': None, 'completed_at': None, 'source_repo': ref['source_repo']})
            break
        current = parent
    return chain


def _sources(revision) -> list[dict[str, Any]]:
    """Where the training data came from, with any license recorded for it."""
    from modelanvil.artifacts.models import DatasetRevision
    from modelanvil.data.models import SourceSnapshot
    if revision is None:
        return []
    found: list[dict[str, Any]] = []
    metadata = revision.metadata if isinstance(revision.metadata, dict) else {}
    snapshot_ids, revision_ids = [], []
    for entry in revision.source_snapshots or []:
        if isinstance(entry, dict):
            if entry.get('revision_id'):
                revision_ids.append(str(entry['revision_id']))
            elif entry.get('snapshot_id') or entry.get('source_snapshot_ref'):
                snapshot_ids.append(str(entry.get('snapshot_id') or entry.get('source_snapshot_ref')))
        elif isinstance(entry, str):
            snapshot_ids.append(entry)
    if snapshot_ids:
        for snapshot in (SourceSnapshot.all_objects.filter(tenant_id=revision.tenant_id, snapshot_id__in=snapshot_ids[:50])
                         .select_related('source')):
            detail = snapshot.detail if isinstance(snapshot.detail, dict) else {}
            found.append({'kind': snapshot.source.kind, 'name': snapshot.source.name,
                          'revision': snapshot.source_revision, 'items': snapshot.item_count,
                          'license': detail.get('license') or (snapshot.source.configuration or {}).get('license') or None,
                          'digest': snapshot.manifest_digest or None})
    if revision_ids:
        for mixed in (DatasetRevision.all_objects.filter(tenant_id=revision.tenant_id, revision_id__in=revision_ids[:50])
                      .select_related('dataset')):
            meta = mixed.metadata if isinstance(mixed.metadata, dict) else {}
            found.append({'kind': 'dataset', 'name': mixed.dataset.name, 'revision': str(mixed.revision_no),
                          'items': mixed.row_count, 'license': meta.get('license') or None,
                          'digest': mixed.manifest_digest or None})
    if not found:
        found.append({'kind': metadata.get('origin') or 'dataset', 'name': revision.dataset.name,
                      'revision': str(revision.revision_no), 'items': revision.row_count,
                      'license': metadata.get('license') or None, 'digest': revision.manifest_digest or None})
    return found


def _data(run, recipe: dict[str, Any]) -> dict[str, Any] | None:
    revision = run.dataset_revision
    if revision is None:
        return None
    sources = _sources(revision)
    licenses = sorted({s['license'] for s in sources if s.get('license')})
    return {
        'dataset': revision.dataset.name,
        'revision': revision.revision_no,
        'rows': revision.row_count,
        'manifest_digest': revision.manifest_digest or run.dataset_manifest_digest or None,
        'examples': recipe.get('examples'),
        'sources': sources,
        'licenses': licenses,
        'licenses_declared': bool(licenses) and all(s.get('license') for s in sources),
        'row_sources': row_sources(revision),
    }


def row_sources(revision):
    """Who wrote the rows and under which teachers' terms (data/row_sources.py), or None when the dataset version does not say."""
    metadata = revision.metadata if revision is not None and isinstance(revision.metadata, dict) else {}
    return metadata.get('row_sources') or None


def without_private_providers(found):
    """The record for readers outside the organization. A connected provider is known by its web address, which can be a private
    one, so only a provider with a public name keeps it. The terms stay."""
    from modelanvil.runners import opencode
    if not found:
        return found
    return {**found, 'teachers': [
        teacher if teacher.get('where') == 'this_computer' or teacher.get('provider') == opencode.PROVIDER else {**teacher, 'id': f'teacher-{number}', 'provider': ''}
        for number, teacher in enumerate(found['teachers'], 1)]}


def _training(run, report: dict[str, Any]) -> dict[str, Any]:
    recipe = report.get('recipe') or {}
    pins = (run.hardware_config or {}).get('pins') or {}
    accelerator = pins.get('accelerator') if isinstance(pins.get('accelerator'), dict) else {}
    device = accelerator.get('device') if isinstance(accelerator.get('device'), dict) else {}
    economics = None
    try:
        from modelanvil.runners.training.economics import run_economics
        economics = run_economics(run)
    except Exception:  # noqa: BLE001 - cost is optional context, never a reason to fail the passport
        economics = None
    economics = economics if isinstance(economics, dict) else {}
    return {
        'run_id': str(run.run_id),
        'method': run.recipe_type,
        'runtime': pins.get('runtime') or None,
        'device': {'backend': device.get('backend'), 'name': device.get('name')} if device else None,
        'steps': run.total_steps,
        'epochs': recipe.get('epochs'),
        'learning_rate': recipe.get('learning_rate'),
        'adapter_rank': recipe.get('adapter_rank'),
        'trainable_parameters': recipe.get('trainable_parameters'),
        'seed': run.initialization_seed,
        'early_stopping': recipe.get('early_stopping'),
        'distillation': recipe.get('distillation'),
        'verdict': report.get('verdict'),
        'best_step': report.get('best_step'),
        'best_validation_loss': _num(report.get('best_validation_loss')),
        'final_training_loss': _num(report.get('training_loss_end')),
        'duration_seconds': _num(report.get('duration_seconds'), 1),
        'cost': {'amount': _num(economics.get('cost'), 4), 'currency': economics.get('currency')} if _finite(economics.get('cost')) else None,
        'runtime_contract': pins.get('contract_digest') or None,
        'started_at': _iso(run.started_at),
        'completed_at': _iso(run.completed_at),
    }


def _evaluations(output) -> list[dict[str, Any]]:
    from modelanvil.runners.eval_executor import case_coverage, frozen_comparison
    from modelanvil.runners.models import EvaluationRun
    runs = (EvaluationRun.all_objects.filter(tenant_id=output.tenant_id, candidate_model_version=output,
                                             status=EvaluationRun.Status.COMPLETED)
            .select_related('suite_version__suite', 'baseline_model_version__model')
            .prefetch_related('metrics').order_by('-completed_at', '-created_at')[:MAX_EVALUATIONS])
    rows = []
    for evaluation in runs:
        protocol = evaluation.protocol_ref or {}
        suite = evaluation.suite_version.suite if evaluation.suite_version_id else None
        baseline = evaluation.baseline_model_version
        rows.append({
            'run_id': str(evaluation.run_id),
            'suite': suite.name if suite else None,
            'suite_version': evaluation.suite_version.revision_no if evaluation.suite_version_id else None,
            'scorer': evaluation.suite_version.scorer_type if evaluation.suite_version_id else None,
            'baseline': f'{baseline.model.name} r{baseline.revision_no}' if baseline else None,
            'baseline_display_name': names.display_name(baseline) or None,
            'completed_at': _iso(evaluation.completed_at),
            'metrics': [{'key': m.key, 'slice': m.slice_name, 'value': _num(m.value), 'cases': m.sample_count,
                         'interval': m.uncertainty_interval or None} for m in evaluation.metrics.all()],
            'baseline_metrics': [{'key': m.get('key'), 'slice': m.get('slice_name', 'all'), 'value': _num(m.get('value'))}
                                 for m in (protocol.get('baseline_metrics') or []) if isinstance(m, dict)],
            'comparable_with_baseline': bool(frozen_comparison(evaluation).get('compatible')),
            'coverage': case_coverage(evaluation),
        })
    return rows


def _device_benchmarks(run, output, report: dict[str, Any], training: dict[str, Any]) -> list[dict[str, Any]]:
    """Measured speeds only: training throughput on the device that trained it, and answers served here."""
    from modelanvil.ops.inference_telemetry import percentile, tokens_per_second
    from modelanvil.runners.models import InferenceRequest
    rows: list[dict[str, Any]] = []
    speed = report.get('tokens_per_second')
    if _finite(speed):
        device = training.get('device') or {}
        rows.append({'kind': 'training', 'device': device.get('name') or device.get('backend') or 'Training worker',
                     'backend': device.get('backend'), 'runtime': training.get('runtime'),
                     'unit': 'examples_per_second', 'value': _num(speed, 2), 'samples': len(run.metrics_log or [])})
    requests = list(InferenceRequest.all_objects.filter(tenant_id=output.tenant_id, model_version=output, status='completed')
                    .order_by('-created_at').values('usage', 'elapsed_seconds', 'provider_snapshot')[:500])
    groups: dict[str, list[dict]] = {}
    for row in requests:
        groups.setdefault('external' if row['provider_snapshot'] else 'local', []).append(row)
    for runtime, members in groups.items():
        rates = [r for r in (tokens_per_second(m['usage'], m['elapsed_seconds']) for m in members) if r is not None]
        latencies = [m['elapsed_seconds'] for m in members if _finite(m['elapsed_seconds'])]
        if not rates and not latencies:
            continue
        rows.append({'kind': 'inference', 'device': 'this ModelAnvil server' if runtime == 'local' else 'an external provider',
                     'backend': None, 'runtime': runtime, 'unit': 'tokens_per_second',
                     'value': _num(percentile(rates, 50), 2), 'latency_p50_s': _num(percentile(latencies, 50), 3),
                     'latency_p95_s': _num(percentile(latencies, 95), 3), 'samples': len(members)})
    return rows


def _clip(text: str) -> str:
    text = text or ''
    return text if len(text) <= EXAMPLE_CHARS else text[:EXAMPLE_CHARS - 1] + '…'


def _failures(output, include_examples: bool) -> list[dict[str, Any]]:
    from modelanvil.runners.models import EvaluationCaseResult, EvaluationRun
    latest = (EvaluationRun.all_objects.filter(tenant_id=output.tenant_id, candidate_model_version=output,
                                               status=EvaluationRun.Status.COMPLETED).order_by('-completed_at', '-created_at').first())
    if latest is None:
        return []
    cases = (EvaluationCaseResult.all_objects.filter(tenant_id=output.tenant_id, run=latest, passed=False)
             .order_by('score', 'case_id')[:MAX_FAILURES])
    rows = []
    for case in cases:
        row = {'case_id': case.case_id, 'slice': case.slice_name, 'score': _num(case.score),
               'reason': _clip(case.failure_reason) or None}
        if include_examples:
            row |= {'input': _clip(case.input_prompt), 'expected': _clip(case.expected_output), 'got': _clip(case.candidate_output)}
        rows.append(row)
    return rows


def build_test(run, include_examples: bool = False) -> dict[str, Any] | None:
    """The blind test of the build that made this model. None means no build tested it, never that it did badly.

    Case text stays out unless examples were asked for; ``cases_digest`` says which frozen cases were used.
    """
    from modelanvil.builds.pipeline import build_of, evaluation_of
    made_by = build_of(run)
    summary = evaluation_of(made_by) if made_by else None
    if not summary:
        return None
    # A passport is read by people who never saw the earlier versions, so it keeps to the comparison with the base model.
    judged = summary.get('against_base') or summary
    cases = (made_by.result or {}).get('cases') or []
    frozen = [{'input': c.get('input'), 'expected': c.get('expected')} for c in cases]
    row = {
        'build_id': str(made_by.build_id),
        'metric': (made_by.spec or {}).get('metric'),
        'outcome': judged['outcome'],
        'cases': summary['cases'],
        'minimum_cases': DECISIVE_CASES,
        'wins': judged['wins'],
        'losses': judged['losses'],
        'p_value': judged['p_value'],
        'model': {'passed': summary['trained_passed'], 'score': summary['trained_score'], 'range': summary['trained_range'], 'instructions': None},
        'base': {'passed': summary['base_passed'], 'score': summary['base_score'], 'range': summary['base_range'],
                 'instructions': summary.get('base_instructions')},
        'test_author': summary['test_author'],
        'test_authors': summary['test_authors'],
        'cases_digest': 'sha256:' + hashlib.sha256(canonical({'cases': _clean(frozen)})).hexdigest() if frozen else None,
        'completed_at': _iso(made_by.finished_at),
    }
    if include_examples:
        row['failures'] = [{'input': _clip(c.get('input')), 'expected': _clip(c.get('expected')), 'got': _clip(c.get('trained_answer'))}
                           for c in cases if not c.get('trained_passed')][:MAX_FAILURES]
    return row


def without_instructions(tested):
    """A build test for readers outside the project: the instructions describe the owner's job in their own words."""
    return {**{k: v for k, v in tested.items() if k != 'failures'}, 'base': {**tested['base'], 'instructions': None}}


def build(run, *, include_examples: bool = False, for_public: bool = False, now=None) -> dict[str, Any]:
    """The signed passport for one finished training run. ``for_public`` leaves out what readers outside the organization
    should not see: the build test's instructions and the addresses of private providers."""
    from modelanvil.runners.models import TrainingRun
    from modelanvil.runners.training.run_report import report as training_report
    from modelanvil.version import current_version
    if run.status != TrainingRun.Status.COMPLETED:
        raise PassportUnavailable('A passport is issued when the run finishes.')
    output = run.output_model_version
    if output is None:
        raise PassportUnavailable('This run finished without registering a model, so there is nothing to describe.')
    report = training_report(run, list(run.checkpoints.all()))
    training = _training(run, report)
    model = _version_ref(output)
    tested = build_test(run, include_examples)
    if tested and for_public:
        tested = without_instructions(tested)
    model |= {'description': output.model.description or None, 'intended_tasks': list(output.model.intended_tasks or []),
              'state': output.state}
    data = _data(run, report.get('recipe') or {})
    if data and for_public:
        data['row_sources'] = without_private_providers(data['row_sources'])
    body = {
        'schema': SCHEMA,
        'issued_at': (now or timezone.now()).isoformat(),
        'issuer': {'product': 'ModelAnvil', 'version': current_version(), **issuer_key()},
        'model': model,
        'base_model': _version_ref(run.base_model_version),
        'lineage': lineage(run),
        'data': data,
        'training': training,
        'build_test': tested,
        'evaluations': _evaluations(output),
        'device_benchmarks': _device_benchmarks(run, output, report, training),
        'known_failures': _failures(output, include_examples),
        'includes_examples': include_examples,
    }
    return sign(_clean(body))


def public_copy(card: dict[str, Any]) -> dict[str, Any]:
    """The passport as anyone may see it: failure details, examples, cost and private provider addresses left out, then signed again.

    Everything else stays as it was frozen, so the public copy and the organization's copy tell the same story.
    """
    body = {k: v for k, v in card.items() if k not in ('digest', 'signature')}
    failures = body.get('known_failures') or []
    training = dict(body.get('training') or {})
    training['cost'] = None
    if tested := body.get('build_test'):
        body['build_test'] = without_instructions(tested)
    if (body.get('data') or {}).get('row_sources'):
        body['data'] = {**body['data'], 'row_sources': without_private_providers(body['data']['row_sources'])}
    body |= {'audience': 'public', 'known_failures': [], 'known_failure_count': len(failures),
             'includes_examples': False, 'training': training}
    return sign(_clean(body))


def _clean(value):
    """Make the body canonical-JSON safe: no NaN or infinity, only plain types."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


# ---------------------------------------------------------------------------
# Markdown card
# ---------------------------------------------------------------------------

def _md(text: Any) -> str:
    return str(text).replace('|', '\\|').replace('\n', ' ') if text is not None else '—'


OUTCOME_TEXT = {
    'better': 'Better than the base model',
    'worse': 'Worse than the base model',
    'no_clear_difference': 'No clear difference from the base model',
    'too_few_cases': 'Too few cases to tell',
}
AUTHOR_TEXT = {
    'teacher': 'A teacher model wrote the test, so the score measures agreement with that teacher.',
    'person': 'A person wrote the test.',
    'both': 'A teacher model and a person wrote the test.',
    'unknown': 'Who wrote the test was not recorded.',
}


def _percent(value) -> str:
    return '—' if value is None else f'{value * 100:.0f}%'


def build_test_lines(tested) -> list[str]:
    """The build's blind test as Markdown, shared by the model card and hub uploads. Empty when no build tested the model."""
    if not tested:
        return []
    lines = ['', '## Blind test', '', f"**{OUTCOME_TEXT[tested['outcome']]}**, on {tested['cases']} cases the training never saw.", '',
             '| | Right | Score | 95% range |', '|---|---|---|---|']
    for name, side in (('This model', tested['model']), ('Base model', tested['base'])):
        spread = side.get('range')
        lines.append(f"| {name} | {side['passed']} of {tested['cases']} | {_percent(side['score'])} | "
                     f"{_percent(spread['lower'])} to {_percent(spread['upper'])} |" if spread else f"| {name} | {side['passed']} | {_percent(side['score'])} | — |")
    lines += ['', AUTHOR_TEXT.get(tested.get('test_author'), AUTHOR_TEXT['unknown']) + ' The base model was given written instructions; this model got the bare message.']
    if tested['outcome'] == 'too_few_cases':
        lines += ['', f"At least {tested['minimum_cases']} cases are needed to say which model is better."]
    else:
        lines += ['', f"Only this model was right on {tested['wins']} cases and only the base model on {tested['losses']} (exact paired test, p = {tested['p_value']:.2g})."]
    return lines


ROWS_TEXT = {
    'teacher': 'written by a teacher model',
    'person': 'written by a person',
    'uploaded': 'uploaded in a file; who wrote them was not recorded',
    'corrected': 'corrected by a person',
    'not_recorded': 'from data that does not say who wrote it',
}
LEARNS_TEXT = {'yes': 'may keep what it was sent and learn from it', 'no': 'nothing sent to it is used for training', 'unknown': 'not known whether it learns from what it was sent'}
LIMITS_TEXT = {'yes': 'its terms limit training other models on its answers', 'no': 'no limit on training with its answers was found',
               'unknown': 'not known whether its terms limit training other models on its answers'}


def writer_lines(found) -> list[str]:
    """Who wrote the training rows as Markdown, shared by the model card and hub uploads."""
    lines = ['', '### Who wrote the examples', '']
    if not found:
        return [*lines, 'Not recorded. That does not mean there are no terms to follow.']
    lines += [f"- {count} rows {ROWS_TEXT[by]}" for by, count in found['rows'].items() if count]
    for teacher in found['teachers']:
        terms = teacher.get('terms') or {}
        links = [f'[{word}]({terms[key]})' for word, key in (('terms', 'link'), ('license', 'license_link')) if terms.get(key)]
        read = f", read {terms['checked_on']}" if terms.get('checked_on') else ''
        known = '' if terms.get('reviewed') else ' **Its terms are unknown: nobody has checked them, so there may be restrictions.**'
        lines += ['', f"Teacher: **{_md(teacher.get('name') or 'not recorded')}**" + (f" (`{_md(teacher['model'])}`)" if teacher.get('model') else '')
                  + (f", asked at {_md(teacher['provider'])}" if teacher.get('provider') else ', on the computer that built the model' if teacher.get('where') == 'this_computer'
                     else ', at a provider whose address is not shown' if teacher.get('where') == 'outside' else '')
                  + (f". A person corrected {teacher['corrected']} of the rows it wrote" if teacher.get('corrected') else '')
                  + f". License: {_md(terms.get('license') or 'unknown')}{' (as recorded when the model was added)' if terms.get('declared') and terms.get('license') else ''}. {LEARNS_TEXT[terms.get('learns_from_prompts', 'unknown')].capitalize()}; "
                  + f"{LIMITS_TEXT[terms.get('limits_training', 'unknown')]}.{known}" + (f" See its {' and '.join(links)}{read}." if links else '')]
    return lines


def markdown(passport: dict[str, Any]) -> str:
    """A README-style model card for the passport, with the digest so readers can match it to the JSON."""
    model = passport['model']
    training = passport.get('training') or {}
    shown = model.get('display_name') or model['name']  # passports from before 0.5 have no display name
    lines = [
        '---',
        f"license: {model.get('license') or 'unknown'}",
        *( [f"base_model: {passport['base_model'].get('source_repo') or passport['base_model']['name']}"] if passport.get('base_model') else []),
        'tags: [modelanvil, small-language-model]',
        '---',
        '',
        f"# {_md(shown)}" if shown != model['name'] else f"# {model['name']} · version {model['version']}",
        '',
        *([f"Technical name: `{model['name']}`, version {model['version']}.", ''] if shown != model['name'] else []),
    ]
    if model.get('description'):
        lines += [model['description'], '']
    lines += [
        f"Model passport issued {passport['issued_at'][:10]} by ModelAnvil {passport['issuer']['version']}.",
        f"Digest `{passport['digest']}`, signed with key `{passport['signature']['key_id']}`.",
        '',
        '## At a glance',
        '',
        '| | |', '|---|---|',
        f"| Base model | {_md(passport['base_model']['name'] + ' r' + str(passport['base_model']['version'])) if passport.get('base_model') else 'Trained from scratch'} |",
        f"| Method | {_md(training.get('method'))} |",
        f"| Parameters | {_md(model.get('parameters'))} |",
        f"| License | {_md(model.get('license'))} |",
        f"| Training verdict | {_md(training.get('verdict'))} |",
        '',
    ]
    data = passport.get('data')
    lines += ['## Data', '']
    if data:
        lines += [f"Trained on **{_md(data['dataset'])}** revision {data['revision']} ({_md(data.get('rows'))} rows).", '',
                  '| Source | Kind | Items | License |', '|---|---|---|---|']
        lines += [f"| {_md(s['name'])} | {_md(s['kind'])} | {_md(s.get('items'))} | {_md(s.get('license') or 'not declared')} |" for s in data['sources']]
        if not data.get('licenses_declared'):
            lines += ['', '> Not every data source declares a license.']
        lines += writer_lines(data.get('row_sources'))
    else:
        lines += ['No dataset revision was recorded for this run.']
    lines += build_test_lines(passport.get('build_test'))
    lines += ['', '## Evaluation', '']
    if passport.get('evaluations'):
        lines += ['| Suite | Metric | Slice | Score | Baseline | Cases |', '|---|---|---|---|---|---|']
        for evaluation in passport['evaluations']:
            base = {(m['key'], m['slice']): m['value'] for m in evaluation.get('baseline_metrics') or []}
            for metric in evaluation['metrics']:
                lines.append(f"| {_md(evaluation['suite'])} | {_md(metric['key'])} | {_md(metric['slice'])} | {_md(metric['value'])} | "
                             f"{_md(base.get((metric['key'], metric['slice'])))} | {_md(metric['cases'])} |")
    else:
        lines += ['Not evaluated yet.']
    lines += ['', '## Measured speed', '']
    if passport.get('device_benchmarks'):
        lines += ['| Where | Kind | Speed | p50 latency | Samples |', '|---|---|---|---|---|']
        for bench in passport['device_benchmarks']:
            unit = 'examples/s' if bench['unit'] == 'examples_per_second' else 'tokens/s'
            latency = f"{bench['latency_p50_s']} s" if bench.get('latency_p50_s') is not None else '—'
            lines.append(f"| {_md(bench['device'])} | {bench['kind']} | {_md(bench.get('value'))} {unit} | {latency} | {bench['samples']} |")
    else:
        lines += ['No measured speeds yet.']
    lines += ['', '## Lineage', '']
    lines += [f"{index + 1}. {_md(step.get('model'))} ← {_md(step.get('method'))}" + (f" on {_md(step['dataset'])}" if step.get('dataset') else '')
              for index, step in enumerate(passport.get('lineage') or [])]
    if passport.get('known_failures'):
        lines += ['', '## Known failure cases', '']
        lines += [f"- `{_md(f['case_id'])}` ({_md(f['slice'])}): {_md(f.get('reason') or 'did not pass')}" for f in passport['known_failures']]
    elif passport.get('known_failure_count'):
        lines += ['', '## Known failure cases', '', f"{passport['known_failure_count']} failure cases are listed in the full passport, which stays private."]
    lines += ['', '---', '', 'Check this card with `POST /api/v1/passports/verify/` and the matching JSON passport.', '']
    return '\n'.join(lines)
