"""Models that builds made, for the Playwright suite: live, held back, waiting for a person, and one that stopped.

They are made straight in the database, because training needs a GPU. Their files are real but untrained, so in the API
``answering()`` stands in for the answers: the label of the message below that is most like the question. Scores are worked out from their cases by the same
rule as in a real build. Run it as ``e2e_models.py <api key>`` against the e2e server's database (scripts/e2e_server.py).

``e2e_models.py --newcomer <email> <password>`` makes the workspace of a newcomer session instead: an account, one model
that is live and one with an unclear result (docs/product/newcomer-sessions.md). It prints the workspace's ids as JSON.
"""
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'modelanvil.settings')

TRAINED = 'smollm2-gpu-sft-'  # what training names its models
LABELS = ('billing', 'access', 'technical')
MESSAGES = {
    'billing': ('I was charged twice this month', 'The invoice shows the wrong company name', 'My refund still has not arrived', 'Why did the price go up',
                'My discount code was not applied', 'Please send the receipt for May', 'It says overdue but I paid', 'Can I pay once a year instead', 'I want to change my card',
                'The tax on my bill looks wrong'),
    'access': ('The reset link never arrives', 'I am locked out of my account', 'My password stopped working', 'The code from my phone is refused', 'I lost the phone I sign in with',
               'My colleague cannot find the invitation', 'It signs me out every few minutes', 'I cannot open the admin page', 'My new email is not accepted', 'The sign-in page says no such user'),
    'technical': ('The app closes when I open a report', 'Uploads stop at ninety percent', 'The page stays white', 'Search finds nothing', 'The export file is empty',
                  'Notifications come hours late', 'The dashboard never finishes loading', 'Buttons do nothing on my tablet', 'The chart shows last year', 'Printing cuts off the last column'),
}


def cases_with(trained, base):
    """Thirty cases of which the trained and the base model get this many right, starting from opposite ends."""
    rows = [(label, MESSAGES[label][n]) for n in range(10) for label in LABELS]
    wrong = dict(zip(LABELS, ('technical', 'billing', 'access'), strict=True))
    return [{'id': f'c{n}', 'input': text, 'expected': label, 'target': label, 'author': 'teacher', 'trained_passed': n <= trained, 'base_passed': n > len(rows) - base,
             'trained_answer': label if n <= trained else wrong[label], 'base_answer': label if n > len(rows) - base else wrong[label]}
            for n, (label, text) in enumerate(rows, 1)]


def answering():
    """Patches for the API: the models below answer with a label. Every other model still runs as it is."""
    from contextlib import contextmanager
    from unittest.mock import patch
    from modelanvil.api.views import model_workspace
    from modelanvil.data.copies import similarity
    load, run = model_workspace.local_session, model_workspace.generate

    @contextmanager
    def session(version, **options):
        if version.model.name.startswith(TRAINED):
            yield {'format': 'cpu-reference', 'device': 'cpu', 'sorts': True}
        else:
            with load(version, **options) as loaded:
                yield loaded

    def generate(session, messages, **options):
        if not session.get('sorts'):
            yield from run(session, messages, **options)
            return
        asked = messages[-1]['content']
        yield {'text': max(LABELS, key=lambda label: max(similarity(text, asked) for text in MESSAGES[label]))}
        yield {'finish_reason': 'stop', 'usage': {'prompt_tokens': 8, 'completion_tokens': 1, 'total_tokens': 9}, 'elapsed_seconds': 0.1}

    return patch.multiple(model_workspace, local_session=session, generate=generate)


def main(secret=None, *, person=None):
    from django.utils import timezone
    from modelanvil.artifacts.models import Dataset, DatasetRevision
    from modelanvil.builds import asking, fixed_tests, pipeline, verdicts
    from modelanvil.builds.models import ModelBuild
    from modelanvil.core.tenancy import set_active_tenant
    from modelanvil.identity.models import ApiKey, Membership, Project, Role, Team, Tenant, User, hash_api_key
    from modelanvil.runners import deployments
    from modelanvil.runners.local_execution import initialize_character_base
    from modelanvil.runners.models import EvaluationRun, FailureReport, Model, ModelDeployment, ModelMemoryEntry, ModelVersion, TokenizerVersion, TrainingRun
    from modelanvil.runners.training.managed import training_allowance

    tenant = Tenant.objects.create(slug='newcomer', name='Practice workspace') if person else Tenant.objects.create(slug='e2e-models', name='Models workspace')
    set_active_tenant(tenant.pk)
    team = Team.all_objects.create(tenant_id=tenant.pk, name='Models', slug='models')
    project = Project.all_objects.create(tenant_id=tenant.pk, team=team, name='Support desk', slug='support-desk')
    if person:
        email, password = person
        user = User(email=email, name='Guest', advanced_tools=False)
        user.set_password(password)
        user.save()
        Membership.objects.create(tenant=tenant, user=user, role=Role.OWNER)
        training_allowance(tenant.pk, allow_new=True)
    else:
        ApiKey.objects.create(tenant=tenant, name='Models owner', role='owner', secret_hash=hash_api_key(secret))
    ids, now = {'tenant_id': tenant.pk, 'project': project}, timezone.now()
    tokenizer = TokenizerVersion.all_objects.create(**ids, name='SmolLM2 tokenizer')
    examples = Dataset.all_objects.create(**ids, name='Support messages')

    def registered(name):
        return ModelVersion.all_objects.create(**ids, model=Model.all_objects.create(**ids, name=name, intended_tasks=['chat'], description='From the e2e server'),
                                               architecture_ref='llama', tokenizer=tokenizer)

    base = registered('SmolLM2 135M Instruct')

    def build(name, hours_ago, *, model=None, status='completed', scores=None, description='Sort support messages into billing, access and technical',
              examples_used=96, questions=30, **extra):
        at = now - timedelta(hours=hours_ago)
        cases = cases_with(*(scores or (0, 0)))[:questions]
        steps = [{**step, 'state': 'done', 'started_at': at.isoformat(), 'finished_at': at.isoformat()} for step in pipeline.initial_steps('classification')]
        stopped = {'failed': 'train', 'waiting': 'approve'}.get(status)
        if stopped:
            at_step = pipeline.STEPS.index(stopped)
            for step in steps[at_step:]:
                step.update(state='pending', finished_at=None)
            steps[at_step]['state'] = status
            if stopped == 'approve':  # the examples are written while the test waits
                steps[at_step + 1].update(state='done', finished_at=at.isoformat())
        values = {'review': 'me', 'work': {'seconds': {'write': 900, 'train': 1500, 'evaluate': 120}}, 'started_at': at, 'examples': [], 'test_cases': [
            {key: case[key] for key in ('id', 'input', 'expected', 'target', 'author')} for case in cases]}
        if status != 'waiting':
            values |= {'approved_at': at, 'approved_by': {'name': 'Dana'}, 'finished_at': at + timedelta(minutes=42)}
        if status == 'completed':
            number = ModelBuild.all_objects.count() + 1
            trained = initialize_character_base(tenant=tenant.pk, project=project.pk, name=f'{TRAINED}{number:04d}', seed=number)[2]
            revision = DatasetRevision.all_objects.create(**ids, dataset=examples, revision_no=DatasetRevision.all_objects.filter(dataset=examples).count() + 1,
                                                          manifest_digest='0' * 64, row_count=examples_used, state='published', published_at=at)
            run = TrainingRun.all_objects.create(**ids, recipe_type='full_sft', status='completed', tokenizer_version=tokenizer, base_model_version=base,
                                                 dataset_revision=revision, output_model_version=trained, total_steps=30)
            values |= {'output_version': trained, 'training_run': str(run.run_id), 'dataset_revision': revision.pk,
                       'result': {'evaluation': verdicts.verdict(cases), 'cases': cases}}
        made = ModelBuild.all_objects.create(**ids, name=name, spec={'name': name, 'task': 'classification', 'metric': 'label', 'labels': list(LABELS), 'language': 'English',
                                             'description': description, 'parameters': 135_000_000, 'device': 'laptop', 'latency_ms': None, 'examples': 96, 'test_cases': 30},
                                             steps=steps, step=stopped or 'deploy', status=status, **{'model': model, **values, **extra} if model else {**values, **extra})
        made.created_at = at  # set by the database on create, so it needs a second write
        made.save(update_fields=['created_at'])
        if status == 'completed':
            fixed_tests.freeze(made)
            made.save()
        return made

    def serve(made):
        deployments.deploy(tenant=tenant.pk, project=project, name=made.model.app_name, version=made.output_version, actor='Dana', **asking.request_settings(made.test_cases))
        made.result['deployment'] = made.model.app_name
        made.save()
        went_live(made.finished_at)

    def went_live(at):
        latest = ModelMemoryEntry.all_objects.latest('pk')
        ModelMemoryEntry.all_objects.filter(pk=latest.pk).update(created_at=at)

    sorter = build('support-sorter', 60, scores=(26, 17))
    serve(sorter)
    if person:
        build('shop-questions', 12, scores=(21, 19), description='Sort questions about online orders into billing, access and technical')
        return {'tenant': str(tenant.pk), 'project': str(project.pk)}
    build('support-sorter', 30, model=sorter.model, status='failed', error='Training stopped because the computer ran out of memory. Close other programs and carry on.')
    tone = build('message-tone', 26, scores=(27, 15), description='Tell calm messages from angry ones')
    serve(tone)
    serve(build('message-tone', 20, model=tone.model, scores=(29, 14), description='Tell calm messages from angry ones'))
    build('message-tone', 3, model=tone.model, status='waiting', description='Tell calm messages from angry ones')
    build('refund-check', 12, scores=(21, 19), description='Check whether a message asks for a refund')
    build('refund-check', 5, scores=(28, 16), description='Check whether a message asks for a refund')
    # Reported from an app and compared with its base model, so every page that shows a model shows this one.
    helper = build('desk-helper', 40, scores=(25, 18))
    serve(helper)
    EvaluationRun.all_objects.create(**ids, suite_version=helper.test_version, candidate_model_version=helper.output_version, baseline_model_version=base, status='completed')
    FailureReport.all_objects.create(**ids, deployment=helper.model.deployment, deployment_name='desk-helper', model_version=helper.output_version,
                                     model_name=helper.output_version.model.name, source='app', reason='wrong', reply='billing', expires_at=now + timedelta(days=20),
                                     messages=[{'role': 'user', 'content': 'The page stays white after I sign in'}])
    # A longer history: corrections, a changed test, and a way back.
    checker = build('reply-checker', 90, scores=(24, 12), description='Check whether a reply is polite')
    serve(checker)
    better = build('reply-checker', 70, model=checker.model, scores=(28, 12), description='Check whether a reply is polite', examples_used=120)
    better.result['fixes'] = [{'id': f'fix-{n}'} for n in range(5)]
    serve(better)
    serve(build('reply-checker', 50, model=checker.model, scores=(19, 6), description='Check whether a reply is polite', examples_used=120, questions=24))
    deployments.rollback(ModelDeployment.all_objects.get(tenant_id=tenant.pk, name='reply-checker'), actor='Noa',
                         resolve_version=lambda version: ModelVersion.all_objects.filter(model_version_id=version).first())
    went_live(now - timedelta(hours=45))
    build('first-try', 8, status='failed', error='Not enough free disk space: 4 GB is free and training needs 10 GB.')
    return None


if __name__ == '__main__':
    import django
    django.setup()
    if sys.argv[1] == '--newcomer':
        print(json.dumps(main(person=sys.argv[2:4])))
    else:
        main(sys.argv[1])
