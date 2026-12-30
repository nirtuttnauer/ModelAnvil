"""Model builds: the server-side teacher, the step runner and the API."""
import itertools
import json
import re
from contextlib import ExitStack
from datetime import timedelta
from unittest.mock import Mock, patch

from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil import stay_awake
from modelanvil.builds import asking, needs, pipeline, progress, teacher, verdicts
from modelanvil.builds.steps import approve as approve_step, deploy as deploy_step, evaluate as evaluate_step, train as train_step
from modelanvil.builds.models import ModelBuild
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import model_spec
from modelanvil.runners.training.managed import BudgetPolicy, training_allowance

WORDS = itertools.count()


def fake_chat(trained=True):
    """A stand-in teacher: messages carry their label as [label], reviewers read it back."""
    def chat(messages, max_tokens, temperature):
        system, user = messages[0]['content'], messages[-1]['content']
        if 'diverse test data' in system:
            return json.dumps([{'name': 'tone', 'values': ['angry', 'calm']}, {'name': 'channel', 'values': ['email', 'chat']}])
        if 'write the one message they send' in system:
            label = re.search(r'correct label is "([^"]+)"', user)
            n = next(WORDS)
            return f'[{label.group(1) if label else "help"}] case{n} alpha{n} beta{n} gamma{n}'
        if 'careful reviewer' in system:
            label = re.search(r'Message:\n\[([^\]]+)\]', user)
            return f'LABEL: {label.group(1) if label else "pass"}\nREASON: fits'
        if system.startswith('You are an assistant'):
            return 'Sure, here is how.'
        label = re.search(r'^\[([^\]]+)\]', user)
        return label.group(1) if trained and label else 'not sure'
    return chat


class TeacherTests(SimpleTestCase):
    brief = {'mode': 'label', 'task': 'Sort tickets', 'rules': '', 'labels': ['billing', 'bugs', 'other'], 'language': 'English', 'count': 24}

    def test_writes_balanced_verified_examples(self):
        written = teacher.write_examples(self.brief, fake_chat())
        kept = [e for e in written['examples'] if e['status'] == 'verified']
        self.assertEqual(len(kept), 24)
        self.assertEqual({e['target'] for e in kept}, {'billing', 'bugs', 'other'})
        self.assertTrue(all(e['answer'] == e['target'] for e in kept))

    def test_rejects_examples_reviewers_disagree_with(self):
        def doubtful(messages, max_tokens, temperature):
            return 'LABEL: other\nREASON: unclear' if 'careful reviewer' in messages[0]['content'] else fake_chat()(messages, max_tokens, temperature)
        examples = teacher.write_examples(self.brief, doubtful)['examples']
        self.assertTrue(all(e['status'] == 'verified' for e in examples if e['target'] == 'other'))
        self.assertTrue(all(e['status'] == 'rejected' and e['rewritten'] for e in examples if e['target'] != 'other'))

    def test_hold_out_keeps_every_label_in_the_test(self):
        examples = teacher.write_examples(self.brief, fake_chat())['examples']
        train, test = teacher.hold_out(examples)
        self.assertEqual(len(test), 5)
        self.assertEqual(len(train) + len(test), 24)
        self.assertEqual({e['target'] for e in test}, {'billing', 'bugs', 'other'})

    def test_parse_verdict_matches_multiword_labels(self):
        self.assertEqual(teacher.parse_verdict('LABEL: Not urgent\nREASON: x', 'strict', ['urgent', 'not urgent'])['label'], 'not urgent')
        self.assertEqual(teacher.parse_verdict('LABEL: **pass**', 'lenient')['label'], 'pass')
        self.assertEqual(teacher.parse_verdict('maybe', 'lenient')['label'], 'unclear')

    def test_needs_dimensions_and_labels(self):
        with self.assertRaises(teacher.TeacherError):
            teacher.write_examples({**self.brief, 'labels': ['only']}, fake_chat())
        with self.assertRaises(teacher.TeacherError):
            teacher.write_examples(self.brief, lambda *args: 'no json here')

    def test_the_blind_test_is_planned_on_top_of_the_training_examples(self):
        for count in (24, 48):
            brief = {**self.brief, 'count': count + 30, 'test': 30}
            examples = teacher.write_examples(brief, fake_chat())['examples']
            train, test = teacher.split_planned(examples, brief)
            self.assertEqual((len(train), len(test)), (count, 30))
            for part, each in ((test, 10), (train, count // 3)):
                self.assertEqual({label: sum(e['target'] == label for e in part) for label in brief['labels']}, dict.fromkeys(brief['labels'], each))
            again = teacher.split_planned(json.loads(json.dumps(examples)), brief)[1]
            self.assertEqual([e['input'] for e in again], [e['input'] for e in test])

    def test_a_short_blind_test_keeps_training_alive(self):
        brief = {**self.brief, 'count': 54, 'test': 30}
        examples = [{'input': f'{label} {i}', 'target': label, 'status': 'verified'} for label in brief['labels'] for i in range(9)]
        train, test = teacher.split_planned(examples, brief)
        self.assertEqual((len(train), len(test)), (12, 15))
        self.assertEqual({e['target'] for e in train}, {e['target'] for e in test})


def scored(both=0, wins=0, losses=0, neither=0, **extra):
    """Scored blind cases: how many both models got right, only the trained one, only the base one, and neither."""
    pairs = [(True, True)] * both + [(False, True)] * wins + [(True, False)] * losses + [(False, False)] * neither
    return [{'input': f'message {i}', 'expected': 'billing', 'target': 'billing', 'base_answer': 'x', 'trained_answer': 'y',
             'base_passed': base, 'trained_passed': trained, **extra} for i, (base, trained) in enumerate(pairs)]


OUTCOME_CASES = {'better': scored(both=20, wins=10), 'worse': scored(both=20, losses=10),
                 'no_clear_difference': scored(both=20, wins=5, neither=5), 'too_few_cases': scored(wins=10)}


class VerdictTests(SimpleTestCase):
    def build(self, cases, evaluation=None):
        return ModelBuild(result={'evaluation': evaluation or verdicts.verdict(cases), 'cases': cases})

    def test_builds_and_evaluation_reports_agree(self):
        from modelanvil.core.decision_report import build_report
        for wins, losses, both in ((6, 0, 24), (5, 0, 25), (0, 6, 24), (12, 3, 40), (10, 0, 19), (0, 0, 30)):
            cases = scored(both=both, wins=wins, losses=losses)
            rows = {side: [{'case_id': str(i), 'passed': case[f'{side}_passed'], 'slice_name': 'all'} for i, case in enumerate(cases)] for side in ('trained', 'base')}
            report = build_report(candidate_rows=rows['trained'], baseline_rows=rows['base'], evidence_level='integrated_execution', status='completed')
            with self.subTest(wins=wins, losses=losses):
                verdict = verdicts.verdict(cases)
                self.assertEqual([verdict[k] for k in ('outcome', 'wins', 'losses', 'p_value')], [report[k] for k in ('outcome', 'wins', 'losses', 'p_value')])

    def test_a_stored_win_on_nine_cases_now_reads_too_few(self):
        cases = scored(both=4, wins=5)
        old = {'outcome': 'better', 'cases': 9, 'base_passed': 4, 'trained_passed': 9, 'wins': 5, 'losses': 0, 'base_score': 0.444, 'trained_score': 1.0}
        for kept in (cases, []):
            summary = verdicts.evaluation_of(self.build(kept, old))
            self.assertEqual((summary['outcome'], summary['trained_passed'], summary['base_passed']), ('too_few_cases', 9, 4))
            self.assertEqual((summary['test_author'], summary['test_authors']), ('unknown', None))  # never guessed

    def test_ranges_and_author_come_with_the_scores(self):
        summary = verdicts.evaluation_of(self.build(scored(both=20, wins=10, author='teacher')))
        self.assertEqual((summary['test_author'], summary['test_authors']), ('teacher', {'teacher': 30, 'person': 0}))
        self.assertLess(summary['base_range']['upper'], 0.85)
        self.assertGreater(summary['trained_range']['lower'], 0.85)
        mixed = scored(both=20, author='teacher') + scored(wins=10, author='person')
        self.assertEqual(verdicts.evaluation_of(self.build(mixed))['test_author'], 'both')
        self.assertIsNone(verdicts.evaluation_of(ModelBuild(result={})))


@override_settings(ALLOWED_HOSTS=['testserver'])
class BuildFlowTests(TestCase):
    def setUp(self):
        reset_context()
        self.tenant = Tenant.objects.create(name='Builds', slug='builds')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='Builds', slug='builds')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='Builds', slug='builds')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='engineer', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        self.spec = model_spec.draft('Sort support tickets into billing, bugs and other')['spec']
        self.spec['examples'] = 24
        training_allowance(self.tenant.pk, allow_new=True)
        # What a build needs from the computer has its own tests (test_needs.py).
        for module, name, value in ((pipeline, 'check_start', []), (needs, 'wait_for_disk', None)):
            patcher = patch.object(module, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_fresh_workspace_is_settled_before_the_teacher_starts(self):
        BudgetPolicy.all_objects.all().delete()
        refused = self.client.post('/api/v1/model-builds/', {'spec': self.spec, 'teacher_model': 'this_computer'}, format='json')
        self.assertEqual(refused.status_code, 400)
        self.assertIn('training allowance', refused.content.decode())
        self.assertFalse(ModelBuild.all_objects.exists())
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='admin', role=Role.ADMIN, secret_hash=hashed)
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        self.start()
        # The build's own engineer key passes the check that stopped it at training.
        self.assertTrue(training_allowance(self.tenant.pk, allow_new=False).enabled)
        BudgetPolicy.all_objects.update(enabled=False)
        self.assertEqual(self.client.post('/api/v1/model-builds/', {'spec': self.spec, 'teacher_model': 'this_computer'}, format='json').status_code, 400)

    def test_a_failed_build_carries_on_with_what_it_made(self):
        from modelanvil.agent_access import tools
        build_id = self.start(review='skip')['build_id']
        url = f'/api/v1/model-builds/{build_id}/resume/'
        self.assertEqual(self.client.post(url, {}, format='json').status_code, 400)  # not failed
        runs = iter([{'status': 'failed'}, {'status': 'completed', 'total_steps': 30, 'latest_loss': 0.4}])
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), \
             patch.object(asking, 'chat_with', return_value=fake_chat()) as chat, \
             patch.object(train_step, 'trained_models', return_value=('trained', 'base')), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}) as upload, \
             patch.object(tools, 'start_fine_tune', side_effect=[{'run': {'run_id': r}, 'steps': 30} for r in ('r1', 'r2')]), \
             patch.object(tools, 'get_training_run', side_effect=lambda ctx, args: next(runs)):
            failed = self.run_until(build_id, status='failed')
            self.assertEqual(failed.step, 'train')
            asked = chat.call_count
            resumed = self.client.post(url, {}, format='json')
            self.assertEqual(resumed.status_code, 200, resumed.content)
            self.assertEqual((resumed.json()['status'], resumed.json()['error'], resumed.json()['finished_at']), ('running', '', None))
            self.assertEqual(self.client.post(url, {}, format='json').status_code, 400)  # a second click
            build = self.run_until(build_id, step='evaluate')
        self.assertEqual((build.training_run, build.examples, build.test_cases), ('r2', failed.examples, failed.test_cases))
        self.assertEqual((upload.call_count, chat.call_count), (1, asked))
        self.assertNotEqual(build.agent_key_id, failed.agent_key_id)
        self.assertTrue(ApiKey.objects.get(pk=build.agent_key_id).is_active)

    def start(self, **extra):
        response = self.client.post('/api/v1/model-builds/', {'spec': self.spec, 'teacher_model': 'this_computer', **extra}, format='json')
        self.assertEqual(response.status_code, 201, response.data)
        return response.data

    def run_until(self, build_id, step=None, status=None, limit=20):
        for _ in range(limit):
            build = ModelBuild.all_objects.get(build_id=build_id)
            if (step and build.step == step) or (status and build.status == status):
                return build
            pipeline.advance(build.pk)
        self.fail(f'Build stopped at {build.step} ({build.status}): {build.error}')

    def test_a_build_runs_from_examples_to_deployment(self):
        from modelanvil.agent_access import tools
        data = self.start(deploy='if_better')
        self.assertEqual(data['status'], 'queued')
        self.assertEqual([s['id'] for s in data['steps']], list(pipeline.STEPS))
        key = ApiKey.objects.get(pk=ModelBuild.all_objects.get(build_id=data['build_id']).agent_key_id)
        self.assertEqual((key.project_id, key.role), (self.project.pk, Role.ENGINEER))
        self.assertIsNotNone(key.expires_at)
        runs = iter([{'status': 'running', 'current_step': 3, 'total_steps': 30}, {'status': 'completed', 'total_steps': 30, 'latest_loss': 0.4}])
        chats = {'teacher': fake_chat(), 'trained': fake_chat(), 'base': fake_chat(trained=False)}
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), \
             patch.object(asking, 'chat_with', side_effect=lambda ctx, model, **options: chats[model]), \
             patch.object(train_step, 'trained_models', return_value=('trained', 'base')), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}) as upload, \
             patch.object(tools, 'start_fine_tune', return_value={'run': {'run_id': 'r1'}, 'steps': 30}) as start, \
             patch.object(tools, 'get_training_run', side_effect=lambda ctx, args: next(runs)), \
             patch.object(tools, 'deploy_model', return_value={}) as deploy:
            build = self.run_until(data['build_id'], status='waiting')
            self.assertEqual(build.step, 'approve')
            self.assertEqual(len(build.test_cases), 30)
            self.assertEqual((build.examples, build.approved_at), ([], None))  # a person can decide before the long writing step
            build = pipeline.advance(build.pk)  # meanwhile the training examples are written
            self.assertEqual((build.status, build.step, len(build.examples)), ('waiting', 'approve', 24))
            self.assertIn('once the blind test is approved', progress.step_of(build, 'write')['note'])
            self.assertIsNone(pipeline.advance(build.pk))  # nothing left to do, and it never trains first
            chats['teacher'] = None  # approving late needs no more writing
            detail = self.client.get(f'/api/v1/model-builds/{data["build_id"]}/').data
            self.assertEqual((detail['kept'], len(detail['test_cases'])), (54, 30))
            approved = self.client.post(f'/api/v1/model-builds/{data["build_id"]}/approve/')
            self.assertEqual((approved.status_code, approved.data['step']), (200, 'train'))
            build = self.run_until(data['build_id'], status='completed')
        rows = [json.loads(line) for line in upload.call_args.args[1]['content'].splitlines()]
        self.assertEqual(len(rows), 24)
        test_inputs = {case['input'] for case in build.test_cases}
        self.assertFalse(test_inputs & {row['messages'][0]['content'] for row in rows}, 'test cases must never be trained on')
        self.assertEqual(start.call_args.args[1], {'dataset_revision': 7})
        self.assertEqual(build.result['evaluation']['outcome'], 'better')
        self.assertEqual((build.result['evaluation']['trained_passed'], build.result['evaluation']['base_passed']), (30, 0))
        deploy.assert_called_once()
        self.assertEqual(deploy.call_args.args[1], {'name': self.spec['name'], 'model_version': 'trained', 'temperature': 0.0, 'max_tokens': 64})
        self.assertEqual([s['state'] for s in build.steps], ['done', 'done', 'done', 'done', 'done', 'skipped', 'done'])
        self.assertFalse(ApiKey.objects.get(pk=build.agent_key_id).is_active)

    def finish_with(self, chats, description, **extra):
        """Run a build of this description to the end; returns it and the deploy mock."""
        from modelanvil.agent_access import tools
        self.spec = {**model_spec.draft(description)['spec'], 'examples': 24}
        data = self.start(review='skip', **extra)

        def chat_with(ctx, model, timings=None, **options):
            def chat(*args):
                if timings is not None:
                    timings.append(0.25)
                return chats[model](*args)
            return chat
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), \
             patch.object(asking, 'chat_with', side_effect=chat_with), \
             patch.object(train_step, 'trained_models', return_value=('trained', 'base')), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}), \
             patch.object(tools, 'start_fine_tune', return_value={'run': {'run_id': 'r1'}, 'steps': 30}), \
             patch.object(tools, 'get_training_run', return_value={'status': 'completed', 'total_steps': 30}), \
             patch.object(tools, 'deploy_model', return_value={}) as deploy:
            return self.run_until(data['build_id'], status='completed'), deploy

    def test_previews_show_answers_side_by_side_and_never_deploy(self):
        """Even when the trained model repeats the expected answer word for word and deploying was asked for."""
        chats = {'teacher': fake_chat(), 'trained': lambda *args: 'Sure, here is how.', 'base': lambda *args: 'no idea'}
        for description in ('Answer customer questions about our return policy', 'Extract the order number and the date from emails as JSON'):
            with self.subTest(description=description):
                build, deploy = self.finish_with(chats, description, deploy='if_better')
                deploy.assert_not_called()
                self.assertEqual(build.deploy_policy, 'if_better')
                self.assertNotIn('evaluation', build.result)
                self.assertEqual(build.result['preview']['cases'], len(build.test_cases))
                for case in build.result['cases']:
                    self.assertEqual((case['trained_answer'], case['base_answer']), ('Sure, here is how.', 'no idea'))
                    self.assertFalse({'base_passed', 'trained_passed', 'base_score', 'trained_score'} & set(case))
                self.assertEqual(progress.step_of(build, 'deploy')['state'], 'skipped')
                self.assertIn('preview', progress.step_of(build, 'deploy')['note'])
                self.assertNotRegex(' '.join(step['note'] for step in build.steps[4:]), r'%|passed|better|worse')
                detail = self.client.get(f'/api/v1/model-builds/{build.build_id}/').data
                self.assertEqual((detail['verdict'], detail['evaluation'], detail['deployment']), (None, None, None))
                for body in ({}, {'outcome': 'better'}, {'outcome': None}):
                    self.assertEqual(self.client.post(f'/api/v1/model-builds/{build.build_id}/deploy/', body, format='json').status_code, 400)

    def test_a_requested_speed_is_timed_and_never_fails_the_model(self):
        chats = {'teacher': fake_chat(), 'trained': fake_chat(), 'base': fake_chat(trained=False)}
        build, _ = self.finish_with(chats, 'Sort support tickets into billing, bugs and other in under 100 ms')
        speed = build.result['speed']
        self.assertEqual((speed['requested_ms'], speed['median_ms'], speed['answers']), (100, 250, len(build.test_cases)))
        self.assertTrue(speed['computer'])
        self.assertEqual(build.result['evaluation']['trained_passed'], len(build.test_cases))
        self.assertNotIn('answer_seconds', build.result)
        build, _ = self.finish_with(chats, 'Sort support tickets into billing, bugs and other')
        self.assertNotIn('speed', build.result)

    def test_differences_need_one_confirmation(self):
        self.spec = {**model_spec.draft('A 300M model that sorts tickets into billing, bugs and other on a phone')['spec'], 'examples': 24}
        refused = self.client.post('/api/v1/model-builds/', {'spec': self.spec, 'teacher_model': 'this_computer'}, format='json')
        self.assertEqual(refused.status_code, 400)
        self.assertIn('300M', refused.content.decode())
        self.assertIn('run on this computer', refused.content.decode())
        self.assertFalse(ModelBuild.all_objects.exists())
        self.assertEqual(self.client.post('/api/v1/model-builds/', {'spec': self.spec, 'accept_differences': 'yes', 'teacher_model': 'this_computer'}, format='json').status_code, 400)
        phone_only = {'spec': self.spec, 'accept_differences': ['device:this_computer'], 'teacher_model': 'this_computer'}
        self.assertEqual(self.client.post('/api/v1/model-builds/', phone_only, format='json').status_code, 400)
        other_model = {'spec': self.spec, 'accept_differences': ['device:this_computer', 'model_size:1'], 'teacher_model': 'this_computer'}
        self.assertEqual(self.client.post('/api/v1/model-builds/', other_model, format='json').status_code, 400)
        started = self.start(accept_differences=model_spec.difference_keys(model_spec.plan(self.spec)))
        self.assertEqual([row['code'] for row in started['plan']['comparison']], ['model_size', 'device'])

    def test_a_build_that_never_deploys_says_so_in_its_plan(self):
        details = lambda started: {step['id']: step for step in started['plan']['steps']}['deploy']['detail']  # noqa: E731
        self.assertIn('does not go live by itself', details(self.start(deploy='never')))
        self.assertIn('without asking you', details(self.start(deploy='if_better')))

    def test_a_person_is_asked_before_a_model_goes_live_unless_they_chose_otherwise(self):
        started = self.start()
        self.assertEqual(started['deploy_policy'], 'never')
        details = lambda plan: {step['id']: step for step in plan['steps']}['deploy']['detail']  # noqa: E731
        self.assertIn('does not go live by itself', details(started['plan']))
        draft = self.client.post('/api/v1/model-specs/draft/', {'spec': self.spec}, format='json').data
        self.assertIn('does not go live by itself', details(draft['plan']))

    def test_a_build_needs_a_chosen_job(self):
        spec = model_spec.draft('Help me with customers')['spec']
        response = self.client.post('/api/v1/model-builds/', {'spec': spec, 'teacher_model': 'this_computer'}, format='json')
        self.assertEqual(response.status_code, 400)
        self.assertIn('Choose the job first', response.content.decode())

    def test_no_deploy_without_a_clear_win(self):
        from modelanvil.agent_access import tools
        data = self.start(review='skip')
        chats = {'teacher': fake_chat(), 'trained': fake_chat(trained=False), 'base': fake_chat(trained=False)}
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), \
             patch.object(asking, 'chat_with', side_effect=lambda ctx, model, **options: chats[model]), \
             patch.object(train_step, 'trained_models', return_value=('trained', 'base')), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}), \
             patch.object(tools, 'start_fine_tune', return_value={'run': {'run_id': 'r1'}, 'steps': 30}), \
             patch.object(tools, 'get_training_run', return_value={'status': 'completed', 'total_steps': 30}), \
             patch.object(tools, 'deploy_model') as deploy:
            build = self.run_until(data['build_id'], status='completed')
        deploy.assert_not_called()
        self.assertEqual(build.result['evaluation']['outcome'], 'no_clear_difference')
        self.assertEqual(progress.step_of(build, 'approve')['state'], 'skipped')
        self.assertIn('no clear difference', build.steps[-1]['note'])

    def test_only_a_better_outcome_deploys_by_itself(self):
        from modelanvil.agent_access import tools
        build = ModelBuild.all_objects.get(build_id=self.start()['build_id'])
        for policy in ('if_better', 'never'):
            for outcome, cases in OUTCOME_CASES.items():
                build.deploy_policy, build.step = policy, 'deploy'
                build.steps = [{**step, 'state': 'pending'} for step in build.steps]
                build.result = {'trained_model': 'trained', 'evaluation': verdicts.verdict(cases), 'cases': cases}
                self.assertEqual(build.result['evaluation']['outcome'], outcome)
                with self.subTest(policy=policy, outcome=outcome), patch.object(tools, 'deploy_model', return_value={}) as deploy:
                    deploy_step.Deploy().run(build, object())
                    goes_live = policy == 'if_better' and outcome == 'better'
                    self.assertEqual(deploy.call_count, int(goes_live))
                    self.assertEqual(build.steps[-1]['state'], 'done' if goes_live else 'skipped')
                    if outcome != 'better':
                        self.assertEqual(build.steps[-1]['note'], verdicts.HELD_BACK[outcome])
                    elif policy == 'never':
                        self.assertIn('only when a person chooses it', build.steps[-1]['note'])

    def held_back(self, outcome='too_few_cases'):
        from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion, TrainingRun
        tenant = self.tenant.pk
        tokenizer = TokenizerVersion.all_objects.create(tenant_id=tenant, name='tok', vocabulary_size=16)
        model = Model.all_objects.create(tenant_id=tenant, name='tickets')
        base, version = [ModelVersion.all_objects.create(tenant_id=tenant, model=model, revision_no=n, tokenizer=tokenizer, architecture_ref='llama') for n in (1, 2)]
        run = TrainingRun.all_objects.create(tenant_id=tenant, base_model_version=base, tokenizer_version=tokenizer, output_model_version=version,
                                             recipe_type='lora_adapter', status='completed')
        cases = OUTCOME_CASES[outcome]
        build = ModelBuild.all_objects.get(build_id=self.start()['build_id'])
        build.status, build.step, build.training_run = 'completed', 'deploy', str(run.run_id)
        build.result = {'trained_model': str(version.model_version_id), 'evaluation': verdicts.verdict(cases), 'cases': cases}
        build.save()
        return build, version

    def test_a_person_can_use_a_held_back_model_and_the_history_says_so(self):
        from modelanvil.runners.models import ModelDeployment
        build, version = self.held_back()
        url = f'/api/v1/model-builds/{build.build_id}/deploy/'
        with patch('modelanvil.runners.capabilities.model_capabilities', return_value={'chat': {'eligible': True, 'reason': ''}}):
            for body in ({}, {'outcome': 'better'}, {'outcome': 'too_few_cases', 'extra': 1}):
                refused = self.client.post(url, body, format='json')
                self.assertEqual(refused.status_code, 400)
                self.assertIn('too_few_cases', refused.content.decode())
            done = self.client.post(url, {'outcome': 'too_few_cases'}, format='json')
            self.assertEqual(done.status_code, 200, done.content)
            self.assertEqual(self.client.post(url, {'outcome': 'too_few_cases'}, format='json').status_code, 400)  # once is enough
        self.assertEqual(done.json()['deployment'], build.name)
        self.assertIn('because a person chose to', done.json()['steps'][-1]['note'])
        entry = ModelDeployment.all_objects.get(name=build.name).history[-1]
        self.assertEqual((entry['chosen_by'], entry['unproven']), ('person', 'too_few_cases'))
        self.assertEqual(verdicts.unproven_outcome(verdicts.maker(version)), 'too_few_cases')

    def test_a_viewer_cannot_use_a_held_back_model(self):
        build, _ = self.held_back()
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='viewer', role=Role.VIEWER, secret_hash=hashed)
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        self.assertEqual(self.client.post(f'/api/v1/model-builds/{build.build_id}/deploy/', {'outcome': 'too_few_cases'}, format='json').status_code, 403)

    def test_a_failed_step_fails_the_build_with_its_reason(self):
        from modelanvil.agent_access import tools
        data = self.start(review='skip')
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), \
             patch.object(asking, 'chat_with', return_value=fake_chat()), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}), \
             patch.object(tools, 'start_fine_tune', side_effect=tools.ToolError('Compute is not available for fine-tuning right now.')):
            build = self.run_until(data['build_id'], status='failed')
        self.assertEqual(build.step, 'train')
        self.assertIn('Compute is not available', build.error)
        self.assertFalse(ApiKey.objects.get(pk=build.agent_key_id).is_active)

    def test_a_restarted_build_keeps_the_examples_already_written(self):
        data = self.start(review='skip')
        chat, calls = fake_chat(), []

        def stops_midway(messages, max_tokens, temperature):
            calls.append(1)
            if len(calls) == 32:
                raise KeyboardInterrupt  # the app was closed: nothing gets to tidy up
            return chat(messages, max_tokens, temperature)
        build = ModelBuild.all_objects.get(build_id=data['build_id'])
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')):
            with patch.object(asking, 'chat_with', return_value=stops_midway), self.assertRaises(KeyboardInterrupt):
                pipeline.advance(build.pk)
            build.refresh_from_db()
            saved = [e['input'] for e in build.test_examples]
            self.assertEqual(len(saved), 10)  # 1 call to plan, then 3 for each example
            self.assertIsNone(build.claimed_until)  # let go on the way out, so the next runner starts at once
            with patch.object(asking, 'chat_with', return_value=chat) as chat_with:
                build = pipeline.advance(build.pk)
                self.assertEqual((build.step, len(build.test_examples)), ('approve', 30), build.error)
                self.assertEqual([e['input'] for e in build.test_examples[:10]], saved)
                self.assertEqual(chat_with.call_args.kwargs['seed'], asking.build_seed(build) + pipeline.TEST_SEED + 10 * pipeline.SEEDS_PER_EXAMPLE)
                build = self.run_until(data['build_id'], step='train')
        self.assertEqual(sorted(case['expected'] for case in build.test_cases), sorted(['billing', 'bugs', 'other'] * 10))
        self.assertEqual(sorted(e['target'] for e in build.examples), sorted(['billing', 'bugs', 'other'] * 8))
        self.assertEqual([case['input'] for case in build.test_cases[:10]], saved)
        self.assertFalse({e['input'] for e in build.examples} & {case['input'] for case in build.test_cases})

    def test_lopsided_examples_stop_the_build_before_training(self):
        """A weak teacher called almost everything one label; the trained model then gave that answer to everything."""
        def one_track(messages, max_tokens, temperature):
            if 'careful reviewer' in messages[0]['content']:
                return 'LABEL: bugs\nREASON: it sounds technical'
            return fake_chat()(messages, max_tokens, temperature)
        data = self.start(review='skip')
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), patch.object(asking, 'chat_with', return_value=one_track):
            build = self.run_until(data['build_id'], status='failed')
        self.assertEqual((build.step, build.examples), ('test', []))  # said within minutes, before the long writing step
        self.assertIn('billing: 0, other: 0; at least 4 each', build.error)
        self.assertIn('stronger teacher', build.error)
        self.assertLessEqual(len(build.test_examples), 90)

    def test_training_waits_for_a_busy_computer(self):
        from modelanvil.agent_access import tools
        data = self.start(review='skip')
        busy = tools.ToolError('Running the preflight check failed (HTTP 400): Validation failed.',
                               {'error': {'details': [{'message': 'The selected local device is busy; retry preflight when it finishes.'}]}})
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), \
             patch.object(asking, 'chat_with', return_value=fake_chat()), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}) as upload, \
             patch.object(tools, 'start_fine_tune', side_effect=[busy, {'run': {'run_id': 'r1'}, 'steps': 30}]):
            build = self.run_until(data['build_id'], step='train')
            for _ in range(2):
                pipeline.advance(build.pk)
            build.refresh_from_db()
            self.assertEqual((build.status, build.training_run), ('running', ''))
            self.assertIn('carries on by itself', progress.step_of(build, 'train')['note'])
            build = pipeline.advance(build.pk)
        self.assertEqual(build.training_run, 'r1')
        upload.assert_called_once()

    def test_a_refused_training_run_says_why(self):
        from modelanvil.agent_access import tools
        from modelanvil.runners.training.preflight_report import STORAGE_UNKNOWN
        data = self.start(review='skip')
        too_long = 'Prepare nonempty samples of 2–128 actual tokenizer tokens; samples are never truncated.'
        report = {'status': 'blocked', 'checks': [
            {'check': 'team', 'blocking': False, 'reason': 'A warning that blocks nothing.'},
            {'check': 'pinned-inputs', 'blocking': True, 'reason': too_long},
            {'check': 'storage', 'blocking': True, 'reason': STORAGE_UNKNOWN}]}
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), \
             patch.object(asking, 'chat_with', return_value=fake_chat()), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}), \
             patch.object(tools, 'start_fine_tune', side_effect=tools.refused_by_preflight(report)):
            build = self.run_until(data['build_id'], step='train')
            while build.status == 'running':
                build = pipeline.advance(build.pk)
        self.assertEqual(build.status, 'failed')
        self.assertEqual(build.error, f'The preflight check did not approve this run. {too_long}')

    def test_a_build_nobody_is_running_says_so(self):
        data = self.start()
        url = f'/api/v1/model-builds/{data["build_id"]}/'
        self.assertFalse(self.client.get(url).data['stalled'])
        rows = ModelBuild.all_objects.filter(build_id=data['build_id'])
        rows.update(updated_at=timezone.now() - timedelta(minutes=5))
        self.assertTrue(self.client.get(url).data['stalled'])
        other = self.start()
        ModelBuild.all_objects.filter(build_id=other['build_id']).update(claimed_until=timezone.now() + timedelta(minutes=5))
        self.assertFalse(self.client.get(url).data['stalled'], 'its turn comes after the build being worked on')

    def awake_after(self, build_id, step):
        """One runner pass where the current step does ``step``: (state while it ran, state after the pass, what the person is told)."""
        seen = []
        row = ModelBuild.all_objects.get(build_id=build_id)

        def run(build, ctx):
            seen.append(stay_awake.builds.state)
            return step(build)
        with patch.object(pipeline.KINDS[pipeline.work_step(row) or row.step], 'run', run):
            pipeline.run_due()
        row.refresh_from_db()
        return seen, stay_awake.builds.state, pipeline.awake_state(row)

    def test_the_computer_is_kept_awake_only_while_a_build_works(self):
        holder = stay_awake.StayAwake('test')
        holder._start = Mock(side_effect=lambda: setattr(holder, '_process', Mock(poll=lambda: None)) or True)

        def refuse(build):
            raise progress.StepError('Not enough examples.')

        def busy(build):
            raise progress.Paused

        def cancel(build):
            ModelBuild.all_objects.filter(pk=build.pk).update(status='cancelled')
        with patch.object(stay_awake, 'builds', holder):
            pipeline.run_due()
            self.assertEqual(holder.state, '', 'nothing to build, nothing asked')
            first = self.start()['build_id']
            self.assertEqual(self.awake_after(first, lambda b: None), (['on'], 'on', 'on'))
            detail = self.client.get(f'/api/v1/model-builds/{first}/').data
            self.assertEqual(detail['awake'], 'on')
            # While the test waits to be approved the training examples are still written, and that is work.
            rows = ModelBuild.all_objects.filter(build_id=first)
            rows.update(step='approve')
            self.assertEqual(self.awake_after(first, lambda b: approve_step.Approve().run(b, None)), (['on'], 'on', 'on'))
            # Then it only waits for a person: let go in the same pass, and stay off in the next one.
            self.assertEqual(self.awake_after(first, lambda b: progress.mark(b, 'write', 'done')), (['on'], 'released', 'released'))
            self.assertEqual(rows.get().status, 'waiting')
            self.assertEqual(self.awake_after(first, lambda b: None), ([], 'released', 'released'))
            # A second build that works holds it again, whatever the first is waiting for.
            second = self.start()['build_id']
            self.assertEqual(self.awake_after(second, lambda b: None), (['on'], 'on', 'on'))
            # A busy computer is a short wait at first; after half an hour it may sleep.
            self.assertEqual(self.awake_after(second, busy)[1:], ('on', 'on'))
            with patch.object(pipeline.timezone, 'now', return_value=timezone.now() + timedelta(minutes=29)):
                self.assertEqual(self.awake_after(second, busy)[1:], ('on', 'on'))
            with patch.object(pipeline.timezone, 'now', return_value=timezone.now() + timedelta(minutes=31)):
                self.assertEqual(self.awake_after(second, busy)[1:], ('released', 'released'))
            self.assertEqual(self.awake_after(second, lambda b: progress.mark(b, 'test', 'running', 'Back to work.'))[1:], ('on', 'on'))
            self.assertEqual(self.awake_after(second, refuse), (['on'], 'released', None))  # failed
            third = self.start()['build_id']
            self.assertEqual(self.awake_after(third, cancel), (['on'], 'released', None))

    def test_a_pass_that_breaks_lets_the_computer_sleep(self):
        self.start()
        holder = stay_awake.StayAwake('test')
        holder._start = Mock(return_value=True)
        with patch.object(stay_awake, 'builds', holder), patch.object(pipeline, 'advance', side_effect=RuntimeError('database is locked')):
            with self.assertRaises(RuntimeError):
                pipeline.run_due()
        self.assertEqual(holder.state, 'released')

    def clock(self):
        """A clock the test moves: ``wait(seconds, asleep)`` passes time, which the working clock does not see while asleep."""
        start, passed = timezone.now(), {'wall': 0.0, 'work': 0.0}

        def wait(seconds, asleep=False):
            passed['wall'] += seconds
            passed['work'] += 0 if asleep else seconds
        for target, name, value in ((pipeline.timezone, 'now', lambda: start + timedelta(seconds=passed['wall'])), (progress, 'work_clock', lambda: passed['work'])):
            fake = patch.object(target, name, side_effect=value)
            fake.start(); self.addCleanup(fake.stop)
        return wait

    def night(self, wait, interrupt=lambda step: None):
        """A build of 40 minutes: 10 writing, 25 training (looked at every 5 seconds), 5 scoring. Returns (worked, waited) seconds."""
        from modelanvil.agent_access import tools
        started = self.start(review='skip')['build_id']
        rows = ModelBuild.all_objects.filter(build_id=started)

        def questions(step, count):
            def run(build, ctx):
                for done in range(count):
                    if done == count // 2:
                        interrupt(step)
                    progress.renew(build)
                    wait(10)
                if step == 'write':
                    build.examples = [{'input': f'Message {n}', 'answer': 'bugs', 'split': 'train'} for n in range(24)]
                progress.move_on(build, step)
            return run
        looks = {'n': 0}

        def look(ctx, args):
            looks['n'] += 1
            return {'status': 'completed', 'total_steps': 30} if looks['n'] > 300 else {'status': 'running'}
        steps = {'test': lambda b, ctx: progress.move_on(b, 'test'), 'write': questions('write', 60), 'evaluate': questions('evaluate', 30)}
        with ExitStack() as stack, patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7}}), \
             patch.object(tools, 'start_fine_tune', return_value={'run': {'run_id': 'r1'}, 'steps': 30}), \
             patch.object(train_step, 'trained_models', return_value=('trained', 'base')), patch.object(tools, 'get_training_run', side_effect=look):
            for step, run in steps.items():
                stack.enter_context(patch.object(pipeline.KINDS[step], 'run', run))
            for _ in range(400):
                try:
                    build = pipeline.advance(rows.get().pk)
                except KeyboardInterrupt:
                    continue  # the runner starts again
                if build is None or build.status != 'running':
                    break
                if build.step == 'train':
                    if looks['n'] == 150:
                        interrupt('train')
                    wait(5)
        build = rows.get()
        self.assertEqual(build.status, 'completed', build.error)
        return progress.times(build)

    def test_a_build_stopped_for_an_hour_reports_the_same_working_time(self):
        wait = self.clock()
        plain, waited = self.night(wait)
        self.assertAlmostEqual(plain, 40 * 60, delta=60)
        self.assertLess(waited, 60)
        for where in ('write', 'train', 'evaluate'):
            for asleep in (True, False):
                stops = []

                def hour(step, where=where, asleep=asleep, stops=stops):
                    if step == where and not stops:
                        stops.append(1)
                        wait(3600, asleep)
                        if not asleep and step != 'train':
                            raise KeyboardInterrupt  # the app was closed for an hour and starts again
                with self.subTest(where=where, asleep=asleep):
                    ModelBuild.all_objects.all().delete()
                    worked, waited = self.night(wait, hour)
                    again = 300 if where == 'write' else 150  # these stand-in steps start over; the real ones carry on
                    extra = again if not asleep and where != 'train' else 0
                    self.assertAlmostEqual(worked - extra, plain, delta=0.05 * plain)
                    self.assertAlmostEqual(waited, 3600, delta=120)

    def test_waiting_for_a_person_or_a_busy_computer_is_not_work(self):
        wait = self.clock()
        build = ModelBuild.all_objects.get(build_id=self.start()['build_id'])

        def busy(b, ctx):
            wait(1)
            raise progress.Paused
        with patch.object(pipeline.KINDS['test'], 'run', busy), self.assertNoLogs('modelanvil', 'INFO'):
            for _ in range(100):
                pipeline.advance(build.pk)
                wait(5)
        with patch.object(pipeline.KINDS['test'], 'run', lambda b, ctx: progress.move_on(b, 'test')), self.assertLogs('modelanvil', 'INFO') as logs:
            pipeline.advance(build.pk)
        self.assertEqual([r.levelname for r in logs.records], ['INFO'])  # one line for the whole wait
        self.assertRegex(logs.output[0], r'waited 59\d s for a busy computer or a full disk \(100 tries\)')
        ModelBuild.all_objects.filter(pk=build.pk).update(step='approve')
        pipeline.advance(build.pk)
        wait(3600)
        data = self.client.get(f'/api/v1/model-builds/{build.build_id}/').data
        self.assertEqual(data['status'], 'waiting')
        self.assertAlmostEqual(data['worked_seconds'], 100, delta=2)  # the tries themselves
        self.assertAlmostEqual(data['waited_seconds'], 3600 + 500, delta=2)

    def test_a_build_from_before_working_time_was_counted_still_shows(self):
        build = ModelBuild.all_objects.get(build_id=self.start()['build_id'])
        ModelBuild.all_objects.filter(pk=build.pk).update(work={}, started_at=timezone.now() - timedelta(hours=2))
        with patch.object(pipeline.KINDS['test'], 'run', lambda b, ctx: progress.move_on(b, 'test')):
            pipeline.advance(build.pk)
        for data in (self.client.get(f'/api/v1/model-builds/{build.build_id}/').data, self.client.get('/api/v1/model-builds/').data['results'][0]):
            self.assertEqual((data['worked_seconds'], data['waited_seconds']), (None, None))
            self.assertTrue(data['started_at'])

    def test_a_build_shows_as_running_during_the_first_slow_call(self):
        build_id = self.start()['build_id']
        seen = []

        def slow(ctx, build):
            row = self.client.get(f'/api/v1/model-builds/{build_id}/').data  # what the browser reads meanwhile
            seen.append((row['status'], row['steps'][0]['state'], bool(row['started_at'])))
            return 'teacher', ''
        with patch.object(pipeline, 'pick_teacher', side_effect=slow), patch.object(asking, 'chat_with', return_value=fake_chat()):
            pipeline.advance(ModelBuild.all_objects.get(build_id=build_id).pk)
        self.assertEqual(seen, [('running', 'running', True)])

    def test_an_old_answer_about_sleep_is_not_repeated(self):
        build = ModelBuild.all_objects.get(build_id=self.start()['build_id'])
        self.assertIsNone(pipeline.awake_state(build))  # no runner has said anything yet
        for state in ('on', 'unsupported'):
            build.awake = {'state': state, 'at': timezone.now().isoformat()}
            self.assertEqual(pipeline.awake_state(build), state)
        build.awake['at'] = (timezone.now() - progress.CLAIM).isoformat()
        self.assertIsNone(pipeline.awake_state(build))

    def test_cancel_and_limits(self):
        data = self.start()
        self.assertEqual(self.client.post(f'/api/v1/model-builds/{data["build_id"]}/cancel/').data['status'], 'cancelled')
        self.assertIsNone(pipeline.advance(ModelBuild.all_objects.get(build_id=data['build_id']).pk))
        self.assertEqual(self.client.post(f'/api/v1/model-builds/{data["build_id"]}/approve/').status_code, 400)
        for _ in range(3):
            self.start()
        self.assertEqual(self.client.post('/api/v1/model-builds/', {'spec': self.spec, 'teacher_model': 'this_computer'}, format='json').status_code, 400)
        self.assertEqual(len(self.client.get('/api/v1/model-builds/').data['results']), 4)

    def test_cancelling_mid_step_ends_cancelled_not_failed(self):
        data = self.start(review='skip')
        build = ModelBuild.all_objects.get(build_id=data['build_id'])

        def write_then_cancel(b, ctx):
            ModelBuild.all_objects.filter(pk=b.pk).update(status='cancelled')
            raise progress.StepError('Only 3 examples passed review.')
        with patch.object(pipeline.KINDS['test'], 'run', write_then_cancel):
            build = pipeline.advance(build.pk)
        self.assertEqual((build.status, build.error), ('cancelled', ''))
        self.assertEqual(ModelBuild.all_objects.get(pk=build.pk).status, 'cancelled')

    def test_cancelling_while_training_is_being_queued_stops_that_training(self):
        data = self.start(review='skip')
        build = ModelBuild.all_objects.get(build_id=data['build_id'])

        def queue_then_cancel(b, ctx):
            b.training_run = '0190a1b2-0000-7000-8000-000000000001'
            ModelBuild.all_objects.filter(pk=b.pk).update(status='cancelled')
        with patch.object(pipeline.KINDS['test'], 'run', queue_then_cancel), patch.object(train_step, 'stop_training') as stop:
            build = pipeline.advance(build.pk)
        self.assertEqual(build.status, 'cancelled')
        self.assertEqual(stop.call_args.args[0].training_run, '0190a1b2-0000-7000-8000-000000000001')

    def test_key_is_extended_when_a_build_moves_again(self):
        data = self.start(review='skip')
        build = ModelBuild.all_objects.get(build_id=data['build_id'])
        ApiKey.objects.filter(pk=build.agent_key_id).update(expires_at=timezone.now() + timedelta(minutes=5))
        with patch.object(pipeline.KINDS['test'], 'run', lambda b, ctx: None):
            pipeline.advance(build.pk)
        self.assertGreater(ApiKey.objects.get(pk=build.agent_key_id).expires_at, timezone.now() + timedelta(days=2))

    def test_specs_cannot_ask_for_a_pattern_metric(self):
        body = {'spec': {**self.spec, 'metric': 'regex'}}
        self.assertEqual(self.client.post('/api/v1/model-builds/', body, format='json').status_code, 400)

    def test_answers_get_room_for_the_longest_expected_reply(self):
        self.assertEqual(asking.answer_tokens([{'expected': 'billing'}]), 64)
        self.assertEqual(asking.answer_tokens([{'expected': 'x' * 300}]), 200)
        self.assertEqual(asking.answer_tokens([{'expected': 'x' * 5000}]), 256)

    def test_the_same_model_can_be_built_twice(self):
        """The dataset's name was taken by the first build, so the second one stopped at training, hours in."""
        from modelanvil.agent_access import tools
        from modelanvil.artifacts.models import Dataset, DatasetRevision

        def upload(ctx, args):
            dataset = Dataset.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name=args['name'])
            revision = DatasetRevision.all_objects.create(tenant_id=self.tenant.pk, project=self.project, dataset=dataset, revision_no=1,
                                                          manifest_digest='x', state='published', row_count=2)
            return {'revision': {'id': revision.pk, 'row_count': 2}}
        examples = [{'input': f'case {n}', 'answer': 'bugs', 'target': 'bugs', 'split': 'train', 'status': 'verified'} for n in range(2)]
        builds = [ModelBuild.all_objects.get(build_id=self.start()['build_id']) for _ in range(2)]
        with patch.object(tools, 'upload_dataset', side_effect=upload) as uploads:
            for build in builds:
                build.examples = examples
            first, second = (train_step.training_data(build, None, 'teacher examples', teacher.training_jsonl(build.examples)) for build in builds)
            self.assertNotEqual(first, second)
            # Stopped after the upload and before saving: the same dataset is found again.
            self.assertEqual(train_step.training_data(builds[0], None, 'teacher examples', teacher.training_jsonl(builds[0].examples)), first)
            self.assertEqual(uploads.call_count, 2)
            # Stopped before the data was prepared: the empty dataset is left alone.
            DatasetRevision.all_objects.filter(pk=first[0]).delete()
            self.assertNotEqual(train_step.training_data(builds[0], None, 'teacher examples', teacher.training_jsonl(builds[0].examples)), first)
            self.assertTrue(uploads.call_args.args[1]['name'].endswith(' 2'))

    def test_a_claim_from_before_the_clock_was_set_back_does_not_lock_a_build(self):
        build = ModelBuild.all_objects.get(build_id=self.start()['build_id'])
        now = timezone.now()
        for claimed_until, taken in ((now + progress.CLAIM / 2, False), (now + timedelta(hours=5), True), (now - timedelta(seconds=1), True)):
            ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=claimed_until)
            self.assertEqual(pipeline.claim(build.pk) is not None, taken, claimed_until - now)

    def test_rejects_bad_requests_and_viewers(self):
        for body in ({'spec': {**self.spec, 'task': 'x'}}, {'spec': self.spec, 'review': 'later'}, {'spec': self.spec, 'extra': 1}):
            self.assertEqual(self.client.post('/api/v1/model-builds/', body, format='json').status_code, 400)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='viewer', role=Role.VIEWER, secret_hash=hashed)
        viewer = APIClient()
        viewer.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        self.assertEqual(viewer.post('/api/v1/model-builds/', {'spec': self.spec, 'teacher_model': 'this_computer'}, format='json').status_code, 403)
        self.assertEqual(viewer.get('/api/v1/model-builds/').status_code, 200)
        self.assertEqual(self.client.get('/api/v1/model-builds/00000000-0000-0000-0000-000000000000/').status_code, 404)

    def test_a_refused_model_call_shows_its_reason_not_internal_error(self):
        from modelanvil.agent_access import tools
        data = self.start(review='skip')
        base_prompts = []

        def base(messages, max_tokens, temperature):
            base_prompts.append(messages[0])
            return 'access'

        def broken(messages, max_tokens, temperature):
            raise tools.ToolError('Chatting with the model failed (HTTP 400): Not enough free disk space to load the model.')
        chats = {'teacher': fake_chat(), 'trained': broken, 'base': base}
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), \
             patch.object(asking, 'chat_with', side_effect=lambda ctx, model, **options: chats[model]), \
             patch.object(train_step, 'trained_models', return_value=('trained', 'base')), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}), \
             patch.object(tools, 'start_fine_tune', return_value={'run': {'run_id': 'r1'}, 'steps': 30}), \
             patch.object(tools, 'get_training_run', return_value={'status': 'completed', 'total_steps': 30}):
            build = self.run_until(data['build_id'], status='failed')
        self.assertEqual(build.step, 'evaluate')
        self.assertIn('Not enough free disk space', build.error)
        self.assertNotIn('internal error', build.error)
        self.assertEqual(base_prompts[0]['role'], 'system')


class RealRunFindingsTests(SimpleTestCase):
    """Problems found running a build for real on a laptop with a 1.7B teacher."""
    brief = {'mode': 'label', 'task': 'Sort support tickets', 'rules': '', 'labels': ['billing', 'access', 'technical'],
             'language': 'English', 'count': 6}

    def test_dimensions_split_over_several_arrays_are_all_read(self):
        text = ('[{"name": "topic", "values": ["refund", "login"]}]\n[{"name": "tone", "values": ["calm", "angry"]}]\n'
                'Also: {"name": "length", "values": ["short", "long"]}')
        self.assertEqual([d['name'] for d in teacher.parse_dimensions(text)], ['topic', 'tone', 'length'])

    def test_dimensions_keyed_by_their_name_are_read(self):
        self.assertEqual(teacher.parse_dimensions('{"topic": ["refund", "login"], "tone": ["calm", "angry"]}'),
                         [{'name': 'topic', 'values': ['refund', 'login']}, {'name': 'tone', 'values': ['calm', 'angry']}])
        self.assertEqual(teacher.parse_dimensions('{"ways": [{"kind": "topic"}, {"kind": "tone"}]}'), [])

    def test_an_unusable_description_is_asked_again_as_plain_lines(self):
        replies = ['Here are some ways:\n1. Topic\n2. Tone', 'Here you go:\n1. **Topic**: refunds, logins, crashes.\n- Tone: calm; angry\nTone: value, value']
        asked = []

        def chat(messages, max_tokens, temperature):
            asked.append((messages[1]['content'], max_tokens))
            return replies[len(asked) - 1]
        self.assertEqual(teacher.describe_dimensions(self.brief, chat),
                         [{'name': 'Topic', 'values': ['refunds', 'logins', 'crashes']}, {'name': 'Tone', 'values': ['calm', 'angry']}])
        self.assertIn('Reply as [{', asked[0][0])
        self.assertIn('Reply exactly like this', asked[1][0])
        self.assertTrue(all(limit <= 256 for _, limit in asked))

    def test_a_description_is_asked_three_times_and_stops_when_cancelled(self):
        for cancelled, calls in ((False, 3), (True, 1)):
            chat = Mock(return_value='Sorry, I cannot do that.')
            with self.subTest(cancelled=cancelled):
                if cancelled:
                    self.assertEqual(teacher.write_examples(self.brief, chat, cancelled=lambda: True), {'dimensions': [], 'examples': []})
                else:
                    self.assertRaises(teacher.TeacherError, teacher.write_examples, self.brief, chat)
                self.assertEqual(chat.call_count, calls)

    def test_messages_that_describe_themselves_are_caught(self):
        leaks = ('The customer support representative assigned this support ticket to the access team.',
                 'Selected label: access', 'The technician is addressing the support ticket from a user\'s perspective.',
                 'Please route this to the access team, I cannot log in.')
        for message in leaks:
            with self.subTest(message=message):
                self.assertTrue(teacher.gives_away(message, self.brief, 'access'))
        for message in ('I was charged twice this month.', 'I am a new user and cannot log in.', 'The user portal crashes when I upload.'):
            with self.subTest(message=message):
                self.assertEqual(teacher.gives_away(message, self.brief, 'access'), '')
        self.assertEqual(teacher.gives_away('Selected label: x', {**self.brief, 'mode': 'assistant'}, 'help'), '')

    def test_english_word_checks_only_judge_english_jobs(self):
        hebrew = {**self.brief, 'labels': ['חיוב', 'גישה', 'תקלה'], 'language': 'Hebrew'}
        spanish = {**self.brief, 'labels': ['facturación', 'acceso', 'team'], 'language': 'Spanish'}
        for brief, message, target in ((hebrew, 'חויבתי פעמיים החודש, מה קורה עם החשבון שלי?', 'חיוב'), (hebrew, 'האפליקציה Category Manager לא נפתחת', 'תקלה'),
                                       (spanish, 'Me cobraron dos veces este mes.', 'facturación'), (spanish, 'No puedo entrar en Microsoft Team, team queue', 'team')):
            with self.subTest(message=message):
                self.assertEqual(teacher.gives_away(message, brief, target), '')
                self.assertEqual(teacher.not_a_message(message), '')
        self.assertTrue(teacher.gives_away('Selected label: access', self.brief, 'access'))
        self.assertTrue(teacher.not_a_message("Sorry, I can't assist with that."), 'a teacher can refuse in English in any job')

    def test_a_describing_message_is_rewritten_and_never_kept(self):
        def chat(messages, max_tokens, temperature):
            system, user = messages[0]['content'], messages[-1]['content']
            if 'write the one message they send' in system:
                target = re.search(r'correct label is "([^"]+)"', user).group(1)
                if 'Reviewers objected' in user:
                    return f'[{target}] my own words {next(WORDS)} here {next(WORDS)}'
                return f'The customer assigned this ticket to the {target} team.'
            return fake_chat()(messages, max_tokens, temperature)
        examples = teacher.write_examples(self.brief, chat)['examples']
        self.assertTrue(all(e['status'] == 'verified' and e['rewritten'] for e in examples))
        self.assertFalse(any('customer' in e['input'] for e in examples))

    def test_assistant_refusals_and_outlines_are_not_messages(self):
        for text in ("Sorry, I can't assist with that.", "I'm sorry, but I cannot help with this request.", 'As an AI language model, I have no bill.',
                     'I. This is a billing concern because I need to pay. II.'):
            with self.subTest(text=text):
                self.assertTrue(teacher.not_a_message(text))
        for text in ("Sorry, I can't log in to my account.", 'Sorry to bother you, can you help with my bill?', "Your team couldn't help me last week."):
            with self.subTest(text=text):
                self.assertEqual(teacher.not_a_message(text), '')

    def test_a_label_the_reviewers_rarely_accept_gets_more_attempts(self):
        brief, rejected = {**self.brief, 'count': 24}, []

        def picky(messages, max_tokens, temperature):
            answer = fake_chat()(messages, max_tokens, temperature)
            if 'careful reviewer' in messages[0]['content'] and 'LABEL: access' in answer and len(rejected) < 24:
                rejected.append(1)
                return 'LABEL: technical\nREASON: unsure'
            return answer
        saved = []
        examples = teacher.write_examples(brief, picky, progress=lambda done, items, dims: saved.append((list(items), dims)))['examples']
        self.assertEqual(teacher.short_labels(brief, examples), {})
        self.assertGreater(len(examples), 24)
        self.assertTrue(all(e['target'] == 'access' for e in examples[24:]))
        items, dims = saved[-2]  # interrupted during the extra attempts: the last one is planned the same way again
        resumed = teacher.write_examples(brief, picky, dimensions=dims, done=items)['examples']
        self.assertEqual((len(resumed), resumed[-1]['value']), (len(examples), examples[-1]['value']))

    def test_the_blind_test_never_takes_a_label_out_of_training(self):
        kept = [{'input': f'{label} {i}', 'target': label, 'status': 'verified'} for label, n in (('technical', 16), ('billing', 4), ('access', 4)) for i in range(n)]
        train, test = teacher.hold_out(kept)
        self.assertEqual({e['target'] for e in train}, {e['target'] for e in test})
        counts = [sum(e['target'] == label for e in teacher.balanced(train)) for label in ('technical', 'billing', 'access')]
        self.assertLessEqual(max(counts), 3 * min(counts))
        self.assertGreaterEqual(min(counts), 2)

    def test_blind_test_prefers_messages_that_do_not_spell_out_their_label(self):
        examples = [{'input': f'{"billing problem" if i % 2 else "I was charged"} {i}', 'target': 'billing', 'status': 'verified'} for i in range(10)]
        examples += [{'input': f'cannot sign in {i}', 'target': 'access', 'status': 'verified'} for i in range(10)]
        _, test = teacher.hold_out(examples)
        self.assertFalse(any('billing' in e['input'] for e in test))

    def test_sampled_teacher_calls_get_new_seeds_and_greedy_calls_none(self):
        from modelanvil.agent_access import tools
        seen = []
        with patch.object(tools, '_chat', side_effect=lambda *a, seed=None, device=None: seen.append(seed) or {'reply': 'x'}):
            chat = asking.chat_with(object(), 'teacher', seed=100)
            chat([], 10, 0.9); chat([], 10, 0.9); chat([], 10, 0.0)
            asking.chat_with(object(), 'model')([], 10, 0.9)
        self.assertEqual(seen, [100, 101, None, None])

    def test_models_run_on_the_gpu_they_share_and_move_to_the_cpu_together(self):
        from modelanvil.agent_access import tools
        rows = [{'id': 'base', 'devices': ['cpu', 'mps:0']}, {'id': 'trained', 'devices': ['cpu', 'mps:0']}, {'id': 'gguf', 'devices': ['cpu']},
                {'id': 'provider', 'devices': ['external']}]
        ctx = type('Ctx', (), {'ok': lambda self, *a, **k: {'data': rows}})()
        self.assertEqual(asking.gpu_for(ctx, 'base', 'trained'), 'mps:0')
        for models in (('base', 'gguf'), ('provider',), ('unknown',)):
            self.assertIsNone(asking.gpu_for(ctx, *models))
        seen, place = [], {'device': 'mps:0'}

        def refuses_gpu(ctx, model, *args, seed=None, device=None):
            seen.append((model, device))
            if device:
                raise tools.ToolError('MPS process memory headroom is insufficient for this snapshot.')
            return {'reply': 'x'}
        with patch.object(tools, '_chat', side_effect=refuses_gpu):
            asking.chat_with(ctx, 'base', place=place)([], 10, 0.0)
            asking.chat_with(ctx, 'trained', place=place)([], 10, 0.0)
        self.assertEqual(seen, [('base', 'mps:0'), ('base', None), ('trained', None)])
        self.assertTrue(place['moved'])

    def test_a_failure_that_is_not_about_the_gpu_does_not_move_the_night_to_the_cpu(self):
        from modelanvil.agent_access import tools
        place, seen = {'device': 'mps:0'}, []

        def too_long(ctx, model, *args, seed=None, device=None):
            seen.append(device)
            raise tools.ToolError('Chat failed (HTTP 400): Validation failed.', {'error': {'details': 'Prompt and output must fit within 2048 tokens'}})
        with patch.object(tools, '_chat', side_effect=too_long), patch.object(asking.time, 'sleep'), self.assertRaises(tools.ToolError):
            asking.chat_with(object(), 'base', place=place)([], 10, 0.0)
        self.assertEqual((seen, place), (['mps:0', 'mps:0'], {'device': 'mps:0'}))

    def test_strict_label_scoring_fails_replies_that_only_mention_the_label(self):
        from modelanvil.runners.task_metrics import score
        config = verdicts.scorer_config({'metric': 'label', 'labels': ['billing', 'access', 'technical']})
        self.assertFalse(score('Dear user, I understand you have trouble with your account access.', 'access', 'label', config)[1])
        self.assertTrue(score('Access.', 'access', 'label', config)[1])

    def test_base_model_is_told_the_job(self):
        spec = model_spec.draft('Sort support tickets into billing, access and technical, in English.')['spec']
        self.assertIn('billing, access, technical', evaluate_step.base_instructions(spec))
        self.assertIn('label only', evaluate_step.base_instructions(spec))
