#!/usr/bin/env python3
"""Record the data behind the Storybook screens from real runs.

Storybook renders every screen against canned API responses. This script makes
those responses real instead of invented:

1. It starts a throwaway ModelAnvil install (temporary SQLite database and
   artifact directory), then drives the real HTTP API through a full journey:
   initialize a CPU character model, publish the library-policy dataset, train it
   on the local CPU worker, evaluate the result against the untrained base with
   real inference, and run CPU DPO on real preference pairs. Every response is
   recorded as the API returned it.
2. It copies the catalog responses (Dataset Bank, guided fine-tuning, specialist,
   speech and tool catalogs) from the same install.
3. It extracts measured SmolLM2 runs from the verification reports already in
   this repository (docs/engineering/verification), with each file's SHA-256 so
   a changed report is noticed.

Output: web/src/stories/recorded-data.ts. Regenerate with
    python scripts/capture_story_fixtures.py
It needs only requirements.txt (no torch, no network) and takes about a minute.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERIFICATION = ROOT / 'docs' / 'engineering' / 'verification'
OUTPUT = ROOT / 'web' / 'src' / 'stories' / 'recorded-data.ts'
LIBRARY = VERIFICATION / 'useful-local-training-2026-10-14'
MLX = VERIFICATION / 'task16-mlx-2026-11-15'
TRAINING_STEPS = 240


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    return json.loads(path.read_text())


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


# --------------------------------------------------------------------------------------------
# Measured SmolLM2 runs from the repository's verification reports.
# --------------------------------------------------------------------------------------------

def policy_answers():
    """Map each library policy (its answer text) to the questions that ask about it."""
    rows = list(csv.DictReader((LIBRARY / 'library-policy-varied.csv').open()))
    answers: dict[str, list[str]] = {}
    for row in rows:
        answers.setdefault(row['response'], []).append(row['prompt'])
    return rows, answers


def normalize(text: str) -> str:
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', text.lower())).strip()


def token_f1(candidate: str, expected: str) -> float:
    a, b = normalize(candidate).split(), normalize(expected).split()
    if not a or not b:
        return 0.0
    common = 0
    pool = list(b)
    for word in a:
        if word in pool:
            pool.remove(word)
            common += 1
    if not common:
        return 0.0
    precision, recall = common / len(a), common / len(b)
    return round(2 * precision * recall / (precision + recall), 4)


# Which policy each held-out question in trained-answers.json asks about (by the policy's answer text).
HELD_OUT = [
    ('Loans', 'Sign in to your library account and choose Renew beside your loan.'),
    ('Library cards', 'Bring photo identification and proof of address to the front desk.'),
    ('Returns', 'Return books at the front desk or place them in the outdoor return box.'),
    ('Digital books', 'Sign in to the digital catalogue using your library card number.'),
    ('Holds', 'Open Holds in your library account and choose Cancel beside the book.'),
    ('Study rooms', 'Book an available study room from the library website.'),
]


def library_evaluation():
    trained = load(LIBRARY / 'trained-answers.json')
    baseline = load(LIBRARY / 'baseline-answers.json')
    qv = load(LIBRARY / 'qv-adapter-answers.json')
    _, answers = policy_answers()
    cases = []
    for index, (slice_name, expected) in enumerate(HELD_OUT):
        assert expected in answers, expected
        question = trained[index]['question']
        assert baseline[index]['question'] == question == qv[index]['question']
        assert question not in answers[expected], 'held-out question must not be a training row'
        cases.append({
            'case_id': f'LIBRARY-{index + 1:03d}', 'slice_name': slice_name, 'input_prompt': question, 'expected_output': expected,
            'outputs': {
                'rank16_all_projections': trained[index]['answer'],
                'base_model': baseline[index]['answer'],
                'rank8_query_value': qv[index]['answer'],
            },
        })
    for case in cases:
        case['exact_match'] = {name: normalize(text) == normalize(case['expected_output']) for name, text in case['outputs'].items()}
        case['token_f1'] = {name: token_f1(text, case['expected_output']) for name, text in case['outputs'].items()}
    return cases


def mlx_benchmark():
    data = load(MLX / 'benchmark' / 'benchmark.json')
    baseline = next(r for r in data['results'] if r['config'] == 'baseline' and r['repeat'] == 0)
    reference = next(r for r in data['results'] if r['config'] == 'reference_one_sample_per_step' and r['repeat'] == 0)
    def run(result):
        return {
            'config': result['config'], 'steps': result['steps'], 'warmup_steps': result['warmup_steps'],
            'profile': result['profile'], 'held_out_loss_before': result['held_out_loss_before_training'],
            'held_out_loss_after': result['held_out_loss'], 'optimizer_state_bytes': result['optimizer_state_bytes'],
            'window': {k: result['window'][k] for k in ('samples', 'supervised_tokens', 'tokens_per_second', 'wall_seconds', 'peak_allocated_bytes')},
            'per_step': [{'step': s['step'], 'loss': round(s['loss'], 6), 'gradient_norm': round(s['gradient_norm'], 6), 'step_seconds': round(s['step_seconds'], 6),
                          'supervised_tokens': s['supervised_tokens']} for s in result['steps_detail']],
        }
    env = data['environment']
    return {
        'source': {'repo_id': env['model_source']['repo_id'], 'revision': env['model_source']['revision'], 'license': env['model_source']['license']},
        'machine': {'chip': env['chip'], 'memory_bytes': env['host_memory_bytes'], 'macos': env['macos'], 'mlx': env['packages'].get('mlx') if isinstance(env.get('packages'), dict) else None},
        'corpus': {'train_samples': 96, 'held_out_samples': data['corpus']['held_out_samples'], 'held_out_files': len(data['corpus']['held_out_source_files']), 'sha256': data['corpus']['sha256'], 'commit': data['corpus']['commit']},
        'baseline': run(baseline), 'reference': run(reference),
    }


def lora_mac():
    data = load(VERIFICATION / 'modelanvil-lora-mac-2026-10-11.json')
    def recipe(block):
        return {
            'metrics': [{k: m[k] for k in ('step', 'loss', 'post_update_loss', 'gradient_norm', 'trainable_parameters', 'total_parameters', 'tokens_per_second', 'engine_wall_seconds', 'measured_at', 'gpu_allocated_bytes')} for m in block['metrics']],
            'checkpoints': block['checkpoints'], 'runtime': block['runtime_pins']['runtime'], 'recipe': block['runtime_pins']['recipe'],
            'completion': {'prompt': block['independent_cpu']['prompt'], 'text': block['independent_cpu']['completion'], 'weights_sha256': block['independent_cpu']['weights_sha256'], 'wall_seconds': block['independent_cpu']['execution']['wall_seconds']},
            'cancel': block['recovery']['cancel'], 'archive_bytes': block['archive']['bytes'],
        }
    return {'date': data['date'], 'source': data['source'], 'corpus_rows': data['corpus']['rows'], 'lora': recipe(data['lora']), 'full_sft': recipe(data['full_sft']),
            'tokenizer_sha256': data['lora']['independent_cpu']['file_hashes']['tokenizer.json']}


def library_runs():
    small = load(LIBRARY / 'training-evidence.json')
    large_qv = load(LIBRARY / 'large-training-evidence.json')
    final = load(LIBRARY / 'final-training-evidence.json')
    download = load(LIBRARY / 'download-evidence.json')
    def screen(name):
        text = (LIBRARY / name).read_text()
        latest = re.search(r'Latest recorded loss: ([0-9.]+)', text)
        selected = re.search(r'Selected checkpoint: step (\d+) of (\d+)', text)
        validation = re.search(r'Validation loss: ([0-9.]+) before training → ([0-9.]+)', text)
        return {'latest_loss': float(latest.group(1)), 'selected_step': int(selected.group(1)), 'total_steps': int(selected.group(2)),
                'validation_before': float(validation.group(1)), 'validation_selected': float(validation.group(2))}
    return {'small_full_sft': {**small, 'screen': screen('03-training-completed.txt')},
            'large_query_value': {**large_qv, 'screen': screen('08-large-training-completed.txt')},
            'varied_data': {'screen': screen('15-varied-data-completed.txt'), 'download': download},
            'final_rank16': {**final, 'screen': screen('17-shuffled-training-completed.txt')}}


def dpo_report():
    data = load(VERIFICATION / 'task23-apple-dpo-2026-10-23' / 'numerical-report.json')
    return {'runtime': data['runtime'], 'metrics': [{k: m.get(k) for k in ('step', 'loss', 'post_update_loss', 'beta', 'policy_chosen_logp', 'policy_rejected_logp', 'reference_chosen_logp', 'reference_rejected_logp', 'gradient_norm', 'trainable_parameters', 'total_parameters')} for m in data['baseline']['metrics']],
            'cancellation': data['cancellation'], 'failed_quality_gate_passed': data['failed_quality_gate']['passed']}


def guided_classification():
    data = load(VERIFICATION / 'native-classification-2026-10-28' / 'report.json')
    return {'evaluation': data['evaluation'], 'labels': data['labels'], 'decision': data['decision'], 'export_bytes': data['export_bytes']}


def bank_acquisitions():
    data = load(VERIFICATION / 'manual-qa-2026-10-12' / 'local-bank-recovery.json')
    return {'lucide': data['recovery']['published'], 'verified_before_fault': data['recovery']['verified_before_fault'],
            'fetched_on_resume': data['recovery']['fetched_on_resume'], 'connectors': data['connectors']}


def docs_chunks():
    """Real paragraphs from the repository's engineering docs, for the retrieval screens."""
    picks = []
    for name in ('worker-operations.md', 'resumable-pages-and-data-recipes.md', 'guided-fine-tuning.md'):
        path = ROOT / 'docs' / 'engineering' / name
        if not path.exists():
            continue
        text = path.read_text()
        for paragraph in re.split(r'\n\s*\n', text):
            clean = ' '.join(paragraph.split())
            if 160 <= len(clean) <= 420 and not clean.startswith(('#', '|', '-', '*', '`', '<', '!')):
                start = text.find(paragraph)
                picks.append({'title': path.stem.replace('-', ' ').capitalize(), 'source_uri': rel(path), 'span': f'{start}:{start + len(paragraph)}', 'text': clean, 'sha256': sha256_file(path)})
                break
    return picks


def tool_trace():
    data = load(VERIFICATION / 'task32-tools-2026-10-24' / 'browser-tool-trace.json')
    turns = [t for t in data['trace'] if t['kind'] == 'model']
    result = next(t for t in data['trace'] if t['kind'] == 'tool_result')
    started = next(t for t in data['trace'] if t['kind'] == 'tool_started')
    return {'source': data['source'], 'answer': data['answer'], 'prompt': turns[0]['input']['messages'][0]['content'],
            'turns': [{'content': t['report']['content'], 'usage': t['report']['usage'], 'wall_seconds': t['report']['wall_seconds'], 'parameters': t['report']['parameters']} for t in turns],
            'call': started['call'], 'result': result['result'], 'tool': result['name']}


def arena_vote():
    data = load(VERIFICATION / 'modelanvil-arena-mac-2026-10-11.json')
    return {'vote': data['vote'], 'date': data['date'], 'responses': [{'text': r['text'], 'device': r['configuration']['device'], 'usage': r['usage']} for r in data['responses']]}


def model_pins():
    sys.path.insert(0, str(ROOT))
    text = (ROOT / 'modelanvil' / 'runners' / 'training' / 'audio_math.py').read_text()
    tool = (ROOT / 'modelanvil' / 'runners' / 'tool_runtime.py').read_text()
    speech = re.search(r"'tts': \{'repo_id': '([^']+)', 'revision': '([0-9a-f]{40})', 'license': '([^']+)'", text)
    vocoder = re.search(r"'vocoder': \{'repo_id': '([^']+)', 'revision': '([0-9a-f]{40})', 'license': '([^']+)'", text)
    qwen = re.search(r"SOURCE=\{'repo_id': '([^']+)', 'revision': '([0-9a-f]{40})', 'license': '([^']+)'", tool)
    pick = lambda m: {'repo_id': m.group(1), 'revision': m.group(2), 'license': m.group(3)}
    return {'speech': pick(speech), 'vocoder': pick(vocoder), 'tools': pick(qwen),
            'smollm2_instruct_135m': {'repo_id': 'HuggingFaceTB/SmolLM2-135M-Instruct', 'revision': '12fd25f77366fa6b3b4b768ec3050bf629380bac', 'license': 'Apache-2.0'}}


def recorded_reports():
    sources = [LIBRARY / 'library-policy-varied.csv', LIBRARY / 'trained-answers.json', LIBRARY / 'baseline-answers.json', LIBRARY / 'qv-adapter-answers.json',
               LIBRARY / 'training-evidence.json', LIBRARY / 'large-training-evidence.json', LIBRARY / 'final-training-evidence.json', LIBRARY / 'download-evidence.json',
               LIBRARY / '03-training-completed.txt', LIBRARY / '08-large-training-completed.txt', LIBRARY / '15-varied-data-completed.txt', LIBRARY / '17-shuffled-training-completed.txt',
               MLX / 'benchmark' / 'benchmark.json', VERIFICATION / 'modelanvil-lora-mac-2026-10-11.json', VERIFICATION / 'task23-apple-dpo-2026-10-23' / 'numerical-report.json', VERIFICATION / 'native-classification-2026-10-28' / 'report.json', VERIFICATION / 'manual-qa-2026-10-12' / 'local-bank-recovery.json', VERIFICATION / 'task32-tools-2026-10-24' / 'browser-tool-trace.json', VERIFICATION / 'modelanvil-arena-mac-2026-10-11.json']
    rows, _ = policy_answers()
    return {
        'provenance': {rel(p): sha256_file(p) for p in sources},
        'library_dataset': {'rows': len(rows), 'policies': len({r['response'] for r in rows}), 'sha256': sha256_file(LIBRARY / 'library-policy-varied.csv'), 'sample': rows[:6]},
        'library_evaluation': library_evaluation(), 'library_runs': library_runs(),
        'mlx': mlx_benchmark(), 'lora_mac': lora_mac(), 'dpo': dpo_report(), 'pins': model_pins(), 'guided_classification': guided_classification(), 'bank': bank_acquisitions(), 'docs_chunks': docs_chunks(), 'tool_trace': tool_trace(), 'arena': arena_vote(),
    }


# --------------------------------------------------------------------------------------------
# A real journey through the API of a throwaway install.
# --------------------------------------------------------------------------------------------

class Recorder:
    def __init__(self, client, headers):
        self.client, self.headers, self.responses = client, headers, {}

    def call(self, method, path, body=None, expect=(200, 201), record=True, **extra):
        response = getattr(self.client, method)(path, data=json.dumps(body) if body is not None else None, content_type='application/json', **self.headers, **extra)
        if response.status_code not in expect:
            raise SystemExit(f'{method.upper()} {path} -> {response.status_code}: {response.content[:800]!r}')
        data = response.json() if response.content else None
        if record and method == 'get':
            self.responses[path] = data
        return data

    def get(self, path, **kwargs):
        return self.call('get', path, **kwargs)

    def post(self, path, body=None, **kwargs):
        return self.call('post', path, body or {}, **kwargs)


def rows_of(data):
    return data['results'] if isinstance(data, dict) and 'results' in data else data


def journey(api: Recorder, tenant_pk, project_pk):
    from modelanvil.artifacts.models import Artifact, Dataset
    from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
    from modelanvil.budgets.models import BudgetPolicy
    from modelanvil.data.publication import publish_prepared_dataset
    from modelanvil.jobs.executor import execute_claim
    from modelanvil.jobs.models import Worker, WorkerPool, claim_job
    from modelanvil.runners.models import ModelVersion, RunnerManifest, TrainingRun
    from modelanvil.runners.training import runtime as general_runtime
    from modelanvil.runners.training.executor import training_worker_executor
    from modelanvil.runners.training.runtime import digest

    started = time.time()

    def make(model, **fields):
        names = {f.attname for f in model._meta.concrete_fields} | {f.name for f in model._meta.concrete_fields}
        return model.objects.create(**{k: v for k, v in fields.items() if k in names})
    base = api.post('/api/v1/model-versions/initialize-cpu/', {'name': 'Library helper', 'seed': 42, 'profile': 'cpu-character'})
    base_version = ModelVersion.all_objects.get(pk=base['model_version']['id'])

    # The library-policy dataset the SmolLM2 runs used: 60 questions over 12 policies.
    rows, _ = policy_answers()
    envelopes = []
    for index, row in enumerate(rows):
        text = row['prompt']
        envelopes.append({'schema_version': '1.0', 'sample_id': str(uuid.uuid5(uuid.NAMESPACE_URL, f'library-policy/{index}')),
                          'source_group_id': hashlib.sha256(row['response'].encode()).hexdigest()[:16],
                          'blocks': [{'block_id': 'text', 'type': 'text', 'text': text}],
                          'provenance': {'source_snapshot_ref': rel(LIBRARY / 'library-policy-varied.csv'), 'source_record_key': str(index + 2), 'content_sha256': hashlib.sha256(text.encode()).hexdigest()}})
    raw = b''.join(json.dumps(row).encode() + b'\n' for row in envelopes)
    artifact = make(Artifact, tenant_id=tenant_pk, project_id=project_pk, storage_location_id='local', object_key='library-policy.jsonl', sha256=hashlib.sha256(raw).hexdigest(), byte_size=len(raw), media_type='application/x-ndjson')
    upload_staged_artifact(artifact, io.BytesIO(raw), backend=artifact_storage_backend())
    dataset = make(Dataset, tenant_id=tenant_pk, project_id=project_pk, name='Library member questions', description='The 60 member questions from the library-policy set: 12 policies, five wordings each. Wordings of one policy stay in one split.')
    publish_prepared_dataset(dataset, artifact, validation_percent=17, test_percent=17)

    # The same 60 rows as question-and-answer text: the dataset the SmolLM2 adapter runs trained on.
    answers = [{'schema_version': '1.0', 'sample_id': str(uuid.uuid5(uuid.NAMESPACE_URL, f'library-policy-answers/{index}')),
                'source_group_id': hashlib.sha256(row['response'].encode()).hexdigest()[:16],
                'blocks': [{'block_id': 'text', 'type': 'text', 'text': f"Question: {row['prompt']}\nAnswer: {row['response']}"}],
                'provenance': {'source_snapshot_ref': rel(LIBRARY / 'library-policy-varied.csv'), 'source_record_key': str(index + 2), 'content_sha256': hashlib.sha256(f"{row['prompt']}\n{row['response']}".encode()).hexdigest()}}
               for index, row in enumerate(rows)]
    raw = b''.join(json.dumps(row).encode() + b'\n' for row in answers)
    artifact = make(Artifact, tenant_id=tenant_pk, project_id=project_pk, storage_location_id='local', object_key='library-policy-answers.jsonl', sha256=hashlib.sha256(raw).hexdigest(), byte_size=len(raw), media_type='application/x-ndjson')
    upload_staged_artifact(artifact, io.BytesIO(raw), backend=artifact_storage_backend())
    answers_dataset = make(Dataset, tenant_id=tenant_pk, project_id=project_pk, name='Library policy answers', description='60 member questions with the answer staff gave, covering 12 library policies. Wordings of one policy stay in one split.')
    publish_prepared_dataset(answers_dataset, artifact, validation_percent=10, test_percent=10)

    manifest = general_runtime.runner_manifest()
    runner = make(RunnerManifest, tenant_id=tenant_pk, project_id=project_pk, name='CPU character SFT', version='1', manifest=manifest, digest=digest(manifest), compatibility={'contract_digest': general_runtime.CONTRACT_DIGEST})
    pool = make(WorkerPool, tenant_id=tenant_pk, project_id=project_pk, name='Local CPU', queue_name='cpu-local')
    worker = make(Worker, tenant_id=tenant_pk, name='This computer (CPU)', pool=pool, slots=1, capabilities={'training_runtime': general_runtime.CONTRACT_DIGEST, 'memory_bytes': general_runtime.LIMITS['memory_bytes']})
    policy = make(BudgetPolicy, tenant_id=tenant_pk, project_id=project_pk, name='Local training steps', period='lifetime', unit='training_steps', limit_amount=2000)

    revision = next(r for r in rows_of(api.get('/api/v1/dataset-revisions/')) if r['dataset_name'] == 'Library member questions')
    payload = {'recipe_type': 'full_sft', 'tokenizer_version': base['tokenizer']['id'], 'base_model_version': base_version.pk, 'dataset_revision': revision['id'],
               'runner_manifest': runner.pk, 'pool': pool.pk, 'budget_policy_id': str(policy.policy_id), 'total_steps': TRAINING_STEPS}
    preflight = api.post('/api/v1/training-runs/preflight/', payload)
    if preflight.get('status') != 'approved':
        raise SystemExit(json.dumps(preflight, indent=1)[:3000])
    api.responses['/api/v1/training-runs/preflight/'] = preflight
    run = api.post('/api/v1/training-runs/', {**payload, 'preflight_token': preflight['preflight_token']}, HTTP_IDEMPOTENCY_KEY='story-capture-train')
    outcome = execute_claim(worker, claim_job(worker), training_worker_executor)
    assert outcome['status'] == 'succeeded', outcome
    trained = TrainingRun.all_objects.get(run_id=run['run_id'])

    # A second launch that is cancelled before the worker claims it.
    short = {**payload, 'total_steps': 60}
    preflight2 = api.post('/api/v1/training-runs/preflight/', short)
    cancelled = api.post('/api/v1/training-runs/', {**short, 'preflight_token': preflight2['preflight_token']}, HTTP_IDEMPOTENCY_KEY='story-capture-cancel')
    api.post(f"/api/v1/training-runs/{cancelled['run_id']}/cancel/")

    # Held-out questions the model never trained on, scored by exact match on real generations.
    # Complete the second half of each held-out question from its first half.
    cases = []
    for c in library_evaluation():
        words = c['input_prompt'].split()
        half = max(1, len(words) // 2)
        cases.append({'case_id': c['case_id'], 'input_prompt': ' '.join(words[:half]) + ' ', 'expected_output': ' '.join(words[half:]), 'slice': c['slice_name'],
                      'source_group_id': hashlib.sha256(c['expected_output'].encode()).hexdigest()[:16]})
    suite = api.post('/api/v1/evaluation-suites/register-cpu/', {'name': 'Library question completion', 'cases': cases, 'scorer_type': 'exact_match', 'protected_role': 'protected_eval'})
    evaluation = api.post('/api/v1/evaluation-runs/', {'suite_version': suite['id'], 'candidate_model_version': trained.output_model_version_id, 'baseline_model_version': base_version.pk})
    api.post(f"/api/v1/evaluation-runs/{evaluation['run_id']}/execute/", {'max_tokens': 24})

    # Draft a release of the trained model and a local endpoint for it (not promoted: nothing is qualified).
    from modelanvil.releases.models import Release, ReleaseVersion, ServingEndpoint
    release = make(Release, tenant_id=tenant_pk, project_id=project_pk, name='Library helper', description='CPU character model trained on the library questions.')
    release_version = make(ReleaseVersion, tenant_id=tenant_pk, project_id=project_pk, release=release, revision_no=1, model_version=trained.output_model_version,
                           candidate_ref=str(trained.output_model_version.model_version_id), status=ReleaseVersion.Status.DRAFT)
    make(ServingEndpoint, tenant_id=tenant_pk, project_id=project_pk, endpoint_key='library-helper-local', name='Library helper (this computer)')
    api.get(f'/api/v1/release-versions/{release_version.release_version_id}/sbom/')

    # Real chat completions against the trained model so inference metrics and logs have measured rows.
    for prompt in ('How do I ', 'Can I renew ', 'Where are the ', 'When does the ', 'What happens if '):
        api.call('post', '/api/v1/inference/chat/completions', {'model': str(trained.output_model_version.model_version_id),
                 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': 24, 'device': 'cpu'}, record=False, expect=(200,))
    for path in ['/api/v1/jobs/', '/api/v1/job-attempts/', '/api/v1/worker-inventory/', '/api/v1/usage-events/', '/api/v1/usage-events/summary/', '/api/v1/audit/',
                 '/api/v1/budget-reservations/', '/api/v1/release-versions/', '/api/v1/serving-endpoints/', '/api/v1/models/', '/api/v1/model-versions/', '/api/v1/tokenizers/', '/api/v1/datasets/', '/api/v1/dataset-revisions/', '/api/v1/worker-pools/',
                 '/api/v1/budget-policies/', '/api/v1/runner-manifests/', '/api/v1/training-runs/', '/api/v1/evaluation-suite-versions/', '/api/v1/evaluation-runs/']:
        api.get(path)
    for item in rows_of(api.responses['/api/v1/training-runs/']):
        api.get(f"/api/v1/training-runs/{item['run_id']}/")
    for item in rows_of(api.responses['/api/v1/evaluation-runs/']):
        api.get(f"/api/v1/evaluation-runs/{item['run_id']}/")
        api.get(f"/api/v1/evaluation-runs/{item['run_id']}/cases/")
    api.get(f"/api/v1/run-details/training/{run['run_id']}/")
    api.get(f"/api/v1/run-details/training/{run['run_id']}/attempts/")
    api.responses[f"/api/v1/training-runs/{run['run_id']}/export/"] = api.post(f"/api/v1/training-runs/{run['run_id']}/export/")
    api.responses[f"/api/v1/training-runs/{run['run_id']}/infer/"] = api.post(f"/api/v1/training-runs/{run['run_id']}/infer/", {'prompt': 'How do I ', 'max_tokens': 24}, expect=(200, 201))
    return {'elapsed_seconds': round(time.time() - started, 1), 'training_run_id': run['run_id'], 'cancelled_run_id': cancelled['run_id'], 'evaluation_run_id': evaluation['run_id']}


CATALOG_PATHS = ['/api/v1/deployment-capabilities/', '/api/v1/dataset-bank/sources/', '/api/v1/fine-tuning/options/', '/api/v1/specialists/', '/api/v1/audio/', '/api/v1/tools/']


PLATFORM_PATHS = ['/api/v1/plugins/', '/api/v1/plugins/contributions/', '/api/v1/model-imports/staff-picks/', '/api/v1/model-imports/storage/',
                  '/api/v1/hub-connection/', '/api/v1/agent-access/', '/api/v1/agent-access/grants/', '/api/v1/agent-access/servers/',
                  '/api/v1/model-builds/', '/api/v1/exchange/', '/api/v1/home-computers/', '/api/v1/home-computers/phones/']


def capture_api():
    home = tempfile.mkdtemp(prefix='modelanvil-story-capture-')
    os.environ['MODELANVIL_HOME'] = home
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'modelanvil.settings')
    sys.path.insert(0, str(ROOT))
    import django
    django.setup()
    from django.core.management import call_command
    from django.test import Client
    from modelanvil.core.tenancy import set_active_tenant
    from modelanvil.identity.models import Project
    call_command('migrate', verbosity=0)
    with open(os.devnull, 'w') as quiet:
        call_command('bootstrap_dev', verbosity=0, stdout=quiet)
    project = Project.objects.order_by('created_at').first()
    headers = {'HTTP_AUTHORIZATION': 'Bearer mkv_dev_master_key_for_local_testing_12345', 'HTTP_X_PROJECT_ID': str(project.pk)}
    api = Recorder(Client(), headers)
    set_active_tenant(project.tenant_id)
    catalog = {path: api.get(path, record=False) for path in CATALOG_PATHS}
    api.call('patch', f'/api/v1/projects/{project.pk}/', {'name': 'Library assistant', 'description': 'Fine-tune a small model to answer library policy questions.'})
    for path in ('/api/v1/tenants/', '/api/v1/teams/', '/api/v1/projects/', '/api/v1/system/resources/'):
        catalog[path] = api.get(path, record=False)
    summary = journey(api, project.tenant_id, project.pk)
    # Install three bundled plugins through the API, and turn one off, so the plugin screen has both states.
    for plugin_id in ('slm-presets', 'dataset-hygiene', 'calculator'):
        api.post('/api/v1/plugins/install/', {'bundled': plugin_id})
    api.post('/api/v1/plugins/calculator/disable/')
    for path in PLATFORM_PATHS:
        catalog[path] = api.get(path, record=False)
    # Storybook has no live server, so record the answer a ModelAnvil with live teamwork turned off gives.
    from django.test import override_settings
    with override_settings(MODELANVIL_LIVE_ENABLED=False):
        catalog['POST /api/v1/live/ticket/'] = api.post('/api/v1/live/ticket/')
    for path in ('/api/v1/observability/logs/?limit=200', '/api/v1/observability/timeline/?window=24h', '/api/v1/observability/inference/?window=24h'):
        catalog[path.split('?')[0]] = api.get(path, record=False)
    return catalog, api.responses, summary


SCRUB_KEYS = {'request_id', 'preflight_token'}


def scrub(value):
    if isinstance(value, dict):
        return {k: ('recorded-preflight-token' if k == 'preflight_token' else scrub(v)) for k, v in value.items() if k != 'request_id'}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def trim_checkpoints(responses):
    """The worker keeps a checkpoint per step; keep every 24th and the last so the file stays small."""
    for path, value in responses.items():
        runs = rows_of(value) if path == '/api/v1/training-runs/' else [value] if re.fullmatch(r'/api/v1/training-runs/[^/]+/', path) else []
        for run in runs:
            points = run.get('checkpoints') or []
            if len(points) > 12:
                last = points[-1]['step']
                run['checkpoints'] = [c for c in points if c['step'] % 24 == 0 or c['step'] == last]


def main():
    catalog, journey_responses, summary = capture_api()
    trim_checkpoints(journey_responses)
    data = {'catalog': scrub(catalog), 'journey': scrub(journey_responses), 'journey_summary': summary, 'reports': recorded_reports()}
    body = json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False)
    header = ('// Generated by scripts/capture_story_fixtures.py. Do not edit by hand.\n'
              '// Recorded from a real ModelAnvil install and from measured runs in docs/engineering/verification.\n')
    OUTPUT.write_text(f'{header}export const recorded = {body};\n')
    print(f'Wrote {rel(OUTPUT)} ({OUTPUT.stat().st_size // 1024} KB); journey {summary}')


if __name__ == '__main__':
    main()
