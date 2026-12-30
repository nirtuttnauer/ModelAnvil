"""From corrected answers to a new live version, over the API. Datasets, plans and deployments are real; only the models are stand-ins."""
import json
import uuid
from unittest.mock import patch

from modelanvil.agent_access import tools
from modelanvil.api import test_model_deployments
from modelanvil.artifacts.models import DatasetRevision, LineageEdge
from modelanvil.builds import asking, fixes, homes, next_version, pipeline, progress, teacher, test_own_data, verdicts
from modelanvil.builds.steps import evaluate as evaluate_step, train as train_step
from modelanvil.builds.models import BuiltModel, ModelBuild, ModelFix
from modelanvil.builds.test_own_data import LABELS, message
from modelanvil.builds.tests import scored
from modelanvil.core.models import AuditEvent
from modelanvil.identity.models import ApiKey, Role
from modelanvil.runners.models import ChatExample, DeploymentCanary, Model, ModelDeployment, ModelVersion, TokenizerVersion

PATH = '/api/v1/deployments/'
CAN_CHAT = patch('modelanvil.runners.capabilities.model_capabilities', return_value={'chat': {'eligible': True, 'reason': ''}})


class Improving(test_own_data.OwnBuildTests):
    """A live first version with 170 rows, and a way to run the next ones."""

    def setUp(self):
        super().setUp()
        self.tokenizer = TokenizerVersion.all_objects.create(tenant_id=self.tenant.pk, name='tok', vocabulary_size=16)
        self.family = Model.all_objects.create(tenant_id=self.tenant.pk, name='tickets')
        self.base = self.registered()
        self.answers = {}  # what each registered model says to a message, instead of the truth
        self.first = self.finish(self.post('model-builds', {'description': 'Sort support tickets for our team', 'dataset_revision': self.upload()['id'], 'review': 'skip', 'deploy': 'never'}, 201)['build_id'])
        self.model = self.first.model
        with CAN_CHAT:
            self.post(f'model-builds/{self.first.build_id}/deploy', {'outcome': 'better'})
        self.url = f'built-models/{self.model.model_id}'

    def registered(self):
        number = max(ModelVersion.all_objects.filter(model=self.family).values_list('revision_no', flat=True), default=0) + 1
        return ModelVersion.all_objects.create(tenant_id=self.tenant.pk, model=self.family, revision_no=number, tokenizer=self.tokenizer, architecture_ref='llama')

    def reply(self, model, messages):
        asked = messages[-1]['content']
        if model == str(self.base.model_version_id):
            return 'not sure'
        return self.answers.get(model, {}).get(asked) or self.truth().get(asked, 'bugs')

    def finish(self, build_id, until='completed', wrong=None, status='completed', limit=30):
        """Run a build to its end; ``wrong`` is what its new model answers wrongly."""
        made, self.asked = self.registered(), []
        self.answers[str(made.model_version_id)] = wrong or {}

        def chat_with(ctx, model, **options):
            def chat(messages, *args):
                self.asked.append((model, messages[-1]['content']))
                return self.reply(model, messages)
            return chat

        def train(ctx, args):
            self.trained_on = DatasetRevision.all_objects.get(pk=args['dataset_revision'])
            return {'run': {'run_id': str(uuid.uuid4())}, 'steps': 30}
        with patch.object(tools, 'rows', return_value=[]), patch.object(asking, 'gpu_for', return_value=None), \
             patch.object(asking, 'chat_with', side_effect=chat_with), \
             patch.object(train_step, 'trained_models', return_value=(str(made.model_version_id), str(self.base.model_version_id))), \
             patch.object(tools, 'start_fine_tune', side_effect=train), \
             patch.object(tools, 'get_training_run', return_value={'status': status, 'total_steps': 30}), \
             patch.object(tools, 'deploy_model', side_effect=AssertionError('a next version must never deploy itself')):
            for _ in range(limit):
                build = ModelBuild.all_objects.get(build_id=build_id)
                if build.status not in ('queued', 'running') or build.step == until:
                    break
                pipeline.advance(build.pk)
        return ModelBuild.all_objects.select_related('model', 'output_version').get(build_id=build_id)

    def correct(self, text, answer, code=200, given='bugs'):
        row = self.post('failures', {'deployment': self.first.name, 'messages': [{'role': 'user', 'content': text}], 'reply': given}, 201)
        self.post(f'failures/{row["failure_id"]}/train', {'reply': answer}, code)
        return row['failure_id']

    def ten_fixes(self, start=1000):
        for n in range(start, start + 10):
            self.correct(message(n), 'billing')
            self.items.append((message(n), 'billing'))

    def preview(self, code=200, **choices):
        return self.post(f'{self.url}/next-version/preview', choices, code)

    def begin(self, plan=None, code=201, **choices):
        return self.post(f'{self.url}/next-version', {'digest': (plan or self.preview(**choices))['digest'], **choices}, code)

    def get(self, path):
        response = self.client.get(f'/api/v1/{path}/')
        self.assertEqual(response.status_code, 200, response.content)
        return response.json()

    def states(self):
        return {key: count for key, count in self.get(f'{self.url}/fixes')['counts'].items() if count}


# Only the tests below: the ones of the fixture run in their own module.
for name in [name for name in dir(Improving) if name.startswith('test_')]:
    setattr(Improving, name, None)


class FixTests(Improving):
    def test_a_correction_belongs_to_the_model_that_answered(self):
        report = self.correct(message(1000), 'billing')
        found = self.get(f'{self.url}/fixes')
        self.assertEqual([(row['message'], row['answer'], row['state'], row['version'], row['report_id']) for row in found['fixes']],
                         [(message(1000), 'billing', 'chosen', None, report)])
        self.assertEqual(self.get(f'failures/{report}')['status'], 'trained')  # where opening the fix leads
        one = f'{self.url}/fixes/{found["fixes"][0]["id"]}'
        self.assertEqual(self.client.patch(f'/api/v1/{one}/', {'chosen': False}, format='json').json()['counts'], {'waiting': 1, 'chosen': 0, 'building': 0, 'used': 0})
        self.assertEqual(self.preview()['fixes'], 0)
        gone = self.client.delete(f'/api/v1/{one}/').json()
        self.assertEqual((gone['fixes'], gone['unassigned']['groups']), ([], [{'name': f'Fix for {self.first.name}', 'count': 1}]))
        self.assertEqual(ChatExample.all_objects.count(), 1)

    def test_old_examples_wait_until_a_person_gives_them_to_a_model(self):
        def old(text, answer, name='Fix for sorter'):
            return ChatExample.all_objects.create(tenant_id=self.tenant.pk, project=self.project, model_name=name,
                                                  messages=[{'role': 'user', 'content': text}, {'role': 'assistant', 'content': answer}])
        tested = self.first.test_cases[0]['input']
        single = old('delta one two', 'other', 'By hand')
        for text, answer in (('kappa one two', 'Billing'), ('lambda one two', 'refunds'), (tested, 'billing')):
            old(text, answer)
        found = self.get(f'{self.url}/fixes')
        self.assertEqual((found['fixes'], found['unassigned']['groups']), ([], [{'name': 'Fix for sorter', 'count': 3}, {'name': 'By hand', 'count': 1}]))
        self.assertEqual(ModelFix.all_objects.count(), 0)
        made = self.post(f'{self.url}/fixes', {'from': 'Fix for sorter'})
        self.assertEqual((made['added'], len(made['refused']), made['counts']['chosen']), (1, 2, 1))
        reasons = {row['message']: row['reason'] for row in made['refused']}
        self.assertIn('not one of this model\'s labels', reasons['lambda one two'])
        self.assertIn('may not train on its own test', reasons[tested])
        self.assertEqual(self.post(f'{self.url}/fixes', {'examples': [str(single.example_id)]})['added'], 1)
        self.post(f'{self.url}/fixes', {'examples': [str(single.example_id)]}, 400)  # it has a model now
        self.assertEqual([row['answer'] for row in self.preview()['added']], ['billing', 'other'])

    def test_joining_two_models_keeps_the_fixes_of_both(self):
        self.correct(message(1000), 'billing')
        other = BuiltModel.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='twin', app_name='twin', task='classification')
        self.post(f'built-models/{other.model_id}/join', {'model': str(self.model.model_id)})
        self.assertEqual(ModelFix.all_objects.get().model, other)


class NextVersionTests(Improving):
    def test_ten_fixes_become_a_version_that_a_person_makes_live(self):
        self.ten_fixes()
        before = DatasetRevision.all_objects.get(pk=self.first.dataset_revision)
        self.assertIsNone(self.get(self.url)['waiting_version'])  # a first version has no such choice
        plan = self.preview()
        self.assertEqual(plan, self.preview())
        self.assertEqual((ModelBuild.all_objects.count(), plan['version'], plan['ready'], plan['few_fixes']), (1, 2, True, False))
        self.assertEqual(plan['rows'], {'before': 170, 'kept': 170, 'fixes': 10, 'more': 0, 'total': 180})
        self.assertEqual((plan['compared']['kind'], plan['compared']['version'], plan['test']['version'], plan['test']['cases']), ('live', 1, 1, 30))
        self.assertEqual(plan['job'], {key: self.first.spec[key] for key in ('task', 'labels', 'language')})

        started = self.begin(plan)
        again = self.begin(plan, code=200)  # the second of two clicks
        self.assertEqual((again['build_id'], ModelBuild.all_objects.count()), (started['build_id'], 2))
        self.assertEqual((started['model']['version'], started['deploy_policy'], started['test_version']['id']),
                         (2, 'never', str(ModelBuild.all_objects.get(pk=self.first.pk).test_version.suite_version_id)))
        self.assertEqual(self.states(), {'building': 10})
        broken = self.first.test_cases[0]['input']
        build = self.finish(started['build_id'], wrong={broken: 'nonsense'})
        self.assertEqual((build.status, build.error), ('completed', ''))
        self.assertEqual({step['id']: step['state'] for step in build.steps},
                         {'test': 'skipped', 'approve': 'skipped', 'write': 'skipped', 'train': 'done', 'evaluate': 'done', 'package': 'skipped', 'deploy': 'skipped'})
        self.assertEqual(self.trained_on.row_count, 180)
        kinds = self.trained_on.metadata['row_sources']['rows']
        self.assertEqual((kinds['uploaded'], kinds['corrected'], kinds['not_recorded']), (170, 10, 0))
        self.assertTrue(LineageEdge.all_objects.filter(relation='build_training_rows', parent_artifact=before.manifest_artifact).exists())
        after = DatasetRevision.all_objects.get(pk=self.first.dataset_revision)
        self.assertEqual((after.manifest_digest, after.updated_at), (before.manifest_digest, before.updated_at))

        detail = self.get(f'model-builds/{build.build_id}')
        self.assertEqual((detail['evaluation']['against'], detail['evaluation']['wins'], detail['evaluation']['losses'], detail['verdict']), ('live', 0, 1, 'no_clear_difference'))
        self.assertEqual([detail['result']['learned'][key] for key in ('asked', 'right')], [10, 10])
        self.assertNotIn('rows', detail['result'])
        self.assertEqual((self.states(), {row['version'] for row in self.get(f'{self.url}/fixes')['fixes']}), ({'used': 10}, {2}))
        self.assertEqual(self.preview()['base']['version'], 1)  # version 1 is still the live one
        self.assertEqual(self.live(), 1)
        self.assertEqual(detail['decision'], {'name': 'sort-support-tickets-team', 'live': False, 'live_version': 1, 'something_live': True, 'compare_again': False, 'kept': None, 'stopped': None})

        self.assertEqual(self.get(self.url)['waiting_version'], 2)  # the model page says so before anything else
        self.assertEqual(self.standings(), {1: ('live', self.first.name), 2: ('waiting', None)})  # and so does Home
        deployment = ModelDeployment.all_objects.get()  # a trial, or another name, answers apps too
        trial = DeploymentCanary.all_objects.create(tenant_id=self.tenant.pk, project=self.project, deployment=deployment, candidate_version=build.output_version, percent=10)
        self.assertEqual(self.standings()[2], ('trying', None, 10))
        DeploymentCanary.all_objects.filter(pk=trial.pk).update(status='rolled_back')
        other = ModelDeployment.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='by-hand', model_version=build.output_version)
        self.assertEqual(self.standings(), {1: ('live', self.first.name), 2: ('live', 'by-hand')})
        other.delete()
        kept = self.post(f'model-builds/{build.build_id}/keep', {})
        self.assertEqual(self.standings(), {1: ('live', self.first.name), 2: ('kept_other', None)})
        self.assertIsNone(self.get(self.url)['waiting_version'])
        self.assertEqual((kept['decision']['kept']['version'], self.live()), (1, 1))
        self.use(build, {'outcome': 'better'}, 400)
        used = self.use(build, {'outcome': 'no_clear_difference'})
        self.assertEqual((self.live(), used['decision']['live'], used['decision']['kept'], used['deployment']), (2, True, None, self.first.name))
        self.assertEqual(self.standings(), {1: ('was_live', None), 2: ('live', self.first.name)})  # only one version is live
        self.assertIn('chosen by', used['steps'][-1]['note'])
        entry = ModelDeployment.all_objects.get().history[-1]
        self.assertEqual((entry['chosen_by'], entry['unproven']), ('person', 'no_clear_difference'))
        event = AuditEvent.all_objects.filter(action='deployment.deploy').latest('pk')
        self.assertEqual((event.actor_type, event.input_snapshot['version'], event.input_snapshot['instead_of']), ('key', 2, 1))
        self.assertEqual(event.input_snapshot['destination'], {'where': 'this_computer'})
        self.use(build, {'outcome': 'no_clear_difference'}, 400)  # once

        more = self.preview()  # version 3 starts from version 2 and learns nothing twice
        self.assertEqual((more['base']['version'], more['rows']['before'], more['fixes'], more['ready']), (2, 180, 0, False))
        self.begin(more, code=400)

    def standings(self):
        return {row['model']['version']: tuple(row['standing'].values()) for row in self.get('model-builds')['results']}

    def live(self):
        return self.get(self.url)['live']['version']

    def use(self, build, body, code=200, reply='billing'):
        def chat_with(ctx, model, **options):
            def chat(messages, *args):
                self.tried = (model, messages[-1]['content'])
                if isinstance(reply, Exception):
                    raise reply
                return reply
            return chat
        with CAN_CHAT, patch.object(asking, 'chat_with', side_effect=chat_with):
            return self.post(f'model-builds/{build.build_id}/use', body, code)

    def second(self, **more):
        self.correct(message(1000), 'billing')
        return self.finish(self.begin()['build_id'], **more)

    def test_switching_keeps_the_name_settings_and_keys_and_a_failed_load_changes_nothing(self):
        ModelDeployment.all_objects.update(system_prompt='Be brief.', temperature=0.3, max_tokens=40)
        build, keys = self.second(), ApiKey.objects.filter(is_active=True).count()
        for reply, words in ((tools.ToolError('weights are damaged'), 'did not load, so nothing was changed'), ('  ', 'empty answer'), (progress.Paused(), 'busy')):
            self.assertIn(words, json.dumps(self.use(build, {'outcome': 'no_clear_difference'}, 400, reply)))
            self.assertEqual(self.live(), 1)
        before = ModelDeployment.all_objects.get()
        self.assertEqual(self.get(self.url)['waiting_version'], 2)
        self.use(build, {'outcome': 'no_clear_difference'})
        self.assertIsNone(self.get(self.url)['waiting_version'])
        ModelDeployment.all_objects.update(model_version=before.model_version)  # after going back it was already chosen once
        self.assertIsNone(self.get(self.url)['waiting_version'])
        ModelDeployment.all_objects.update(model_version=build.output_version)
        now = ModelDeployment.all_objects.get()
        self.assertEqual(self.tried, (str(build.output_version.model_version_id), build.test_cases[0]['input']))
        self.assertEqual([getattr(now, key) for key in ('pk', 'name', 'system_prompt', 'temperature', 'max_tokens')],
                         [before.pk, before.name, 'Be brief.', 0.3, 40])
        self.assertEqual((self.live(), ApiKey.objects.filter(is_active=True).count()), (2, keys))

    def test_a_worse_version_is_used_only_when_a_person_says_so(self):
        wrong = {case['input']: 'nonsense' for case in self.first.test_cases[:10]}
        build = self.second(wrong=wrong)
        self.assertEqual(verdicts.evaluation_of(build)['outcome'], 'worse')
        self.assertIn('worse', json.dumps(self.use(build, {}, 400)))
        done = self.use(build, {'outcome': 'worse'})
        self.assertEqual((done['result']['used']['outcome'], done['result']['used']['by']['name'], done['result']['used']['instead_of']), ('worse', 'key', 1))

    def test_an_agent_cannot_choose_and_no_request_makes_a_next_version_deploy_itself(self):
        build = self.second()
        with patch('modelanvil.api.views.next_versions.actor', return_value={'name': 'Dana', 'agent': 'Helper'}):
            self.assertIn('A person chooses', json.dumps(self.use(build, {'outcome': 'no_clear_difference'}, 400)))
        self.post(f'model-builds/{build.build_id}/deploy', {'outcome': 'no_clear_difference'}, 400)
        self.assertEqual([homes.is_next_version(item.output_version) for item in (self.first, build)], [False, True])
        with patch('modelanvil.identity.models.ApiKey.agent_grant', True, create=True), CAN_CHAT:
            body = {'name': self.first.name, 'model_version': str(build.output_version.model_version_id)}
            self.assertIn('a person chooses', json.dumps(self.post('deployments', body, 400)))
        body = {'spec': self.first.spec, 'dataset_revision': self.upload(name='more')['id'], 'review': 'skip', 'model': str(self.model.model_id)}
        refused = self.post('model-builds', {**body, 'deploy': 'if_better'}, 400)
        self.assertIn('never goes live by itself', json.dumps(refused))
        third = ModelBuild.all_objects.get(build_id=self.post('model-builds', body, 201)['build_id'])
        self.assertEqual((third.deploy_policy, third.result['compared']['version'], third.previous), ('never', 1, self.first))
        ModelBuild.all_objects.filter(pk=third.pk).update(deploy_policy='if_better')  # even a build saved with the old rule
        self.assertEqual(progress.step_of(self.finish(third.build_id), 'deploy')['state'], 'skipped')
        self.assertEqual(self.live(), 1)

    def test_another_live_version_needs_a_new_comparison(self):
        build = self.second()
        self.assertIn('already compared', json.dumps(self.post(f'model-builds/{build.build_id}/compare', {}, 400)))
        other = self.registered()
        ModelDeployment.all_objects.update(model_version=other)
        self.assertTrue(self.get(f'model-builds/{build.build_id}')['decision']['compare_again'])
        self.assertIn('Compare them again', json.dumps(self.use(build, {'outcome': 'no_clear_difference'}, 400)))
        # A comparison that breaks leaves the version and its earlier result as they were.
        self.post(f'model-builds/{build.build_id}/compare', {})
        self.assertEqual(self.states(), {'used': 1})
        with patch.object(evaluate_step, 'opponent', side_effect=progress.StepError('The disk was unplugged.')):
            pipeline.advance(build.pk)
        broken = self.get(f'model-builds/{build.build_id}')
        self.assertEqual((broken['status'], broken['evaluation']['against_version'], broken['decision']['compare_again']), ('completed', 1, True))
        self.assertEqual(broken['decision']['stopped'], 'The disk was unplugged.')
        # Stopping it does the same.
        self.post(f'model-builds/{build.build_id}/compare', {})
        self.assertEqual(self.post(f'model-builds/{build.build_id}/cancel', {})['status'], 'completed')
        self.post(f'model-builds/{build.build_id}/compare', {})
        self.answers[str(other.model_version_id)] = {case['input']: 'nonsense' for case in build.test_cases[:10]}
        done = self.finish(build.build_id)
        self.assertEqual((done.status, verdicts.evaluation_of(done)['outcome'], next_version.decision(done)['compare_again']), ('completed', 'better', False))
        self.assertIn(str(other.model_version_id), {model for model, _ in self.asked})
        self.assertIsNone(verdicts.evaluation_of(done)['against_version'])  # it is no version of this model
        self.use(done, {'outcome': 'better'})

    def test_the_first_version_can_be_deleted_after_later_ones(self):
        """The fixed test, which every version shares, still says which build wrote it. That is no reason to keep that build."""
        self.ten_fixes()
        second = self.finish(self.begin()['build_id'])
        self.use(second, {'outcome': 'no_clear_difference'})
        self.ten_fixes(2000)
        third = self.finish(self.begin()['build_id'])
        self.first.refresh_from_db()
        self.assertEqual({third.test_version_id, second.test_version_id}, {self.first.test_version_id})
        self.assertIn(str(self.first.build_id), json.dumps(self.first.test_version.origin))
        path = f'model-builds/{self.first.build_id}/deletion'
        shown = self.get(path)
        self.assertIn('build', [item['kind'] for item in shown['removed']])
        self.assertEqual([item['kind'] for item in shown['kept'] if item['reason'] != 'yours'], ['test'])
        self.assertEqual(self.post(path, {'digest': shown['digest'], 'source': False}, 202)['state'], 'done')
        self.assertFalse(ModelBuild.all_objects.filter(pk=self.first.pk).exists())
        self.assertEqual(self.get(f'model-builds/{third.build_id}')['status'], 'completed')
        self.ten_fixes(3000)
        self.assertEqual(self.finish(self.begin()['build_id']).status, 'completed')

    def test_a_failed_or_cancelled_build_gives_its_fixes_back_and_resuming_adds_none_twice(self):
        self.ten_fixes()
        failed = self.finish(self.begin()['build_id'], status='failed')
        self.assertEqual((failed.status, self.states()), ('failed', {'chosen': 10}))
        data = failed.dataset_revision
        self.post(f'model-builds/{failed.build_id}/resume', {})
        self.assertEqual(self.states(), {'building': 10})
        done = self.finish(failed.build_id)
        self.assertEqual((done.status, done.dataset_revision, self.trained_on.row_count, self.states()), ('completed', data, 180, {'used': 10}))
        self.assertEqual(len({fix['id'] for fix in done.result['fixes']}), 10)
        self.ten_fixes(2000)
        cancelled = self.begin()
        self.assertEqual(cancelled['model']['version'], 3)
        self.post(f'model-builds/{cancelled["build_id"]}/cancel', {})
        self.assertEqual(self.states(), {'chosen': 10, 'used': 10})

    def test_a_contradiction_is_settled_first_and_a_changed_plan_is_looked_at_again(self):
        text, label = next((text, label) for text, label in self.items if text not in {case['input'] for case in self.first.test_cases} and label == 'bugs')
        self.correct(text.upper(), 'billing')
        plan = self.preview()
        self.assertEqual((plan['open_conflicts'], plan['ready'], plan['conflicts'][0]['earlier'][0]['answer']), (1, False, 'bugs'))
        self.begin(plan, code=400)
        settled = {'settled': {plan['conflicts'][0]['fix']: 'correction'}}
        good = self.preview(**settled)
        self.assertEqual((good['rows']['kept'], good['rows']['fixes'], good['replaced'][0]['source']['version'], good['replaced'][0]['by']),
                         (169, 1, 1, plan['conflicts'][0]['fix']))
        self.post(f'{self.url}/next-version', {'digest': plan['digest'], **settled}, 400)  # a plan of other choices
        self.correct(message(1000), 'billing')
        self.assertIn('Look at the plan again', json.dumps(self.begin(good, code=400, **settled)))
        self.assertEqual(ModelBuild.all_objects.count(), 1)
        build = self.finish(self.begin(**settled)['build_id'])
        rows = {row['blocks'][0]['text']: row['blocks'][1]['text'] for row in self.trained_rows()}
        self.assertEqual((rows[text.upper()], text in rows, len(rows)), ('billing', False, 171))
        self.assertEqual(build.result['replaced'][0]['answer'], 'bugs')

    def test_a_plan_that_changes_while_the_computer_is_checked_is_not_started(self):
        self.ten_fixes()
        plan = self.preview()
        with patch('modelanvil.api.views.next_versions.check_start', side_effect=lambda *args: ModelFix.all_objects.first().delete() and None):
            self.assertIn('Something changed', json.dumps(self.begin(plan, code=400)))
        self.assertEqual(ModelBuild.all_objects.count(), 1)

    def test_more_rows_are_written_only_when_asked_for(self):
        plan = self.preview(more_rows=12)
        self.assertEqual((plan['rows']['more'], plan['rows']['total'], plan['ready']), (12, 182, True))
        self.assertIn('Choose who writes', json.dumps(self.begin(plan, code=400, more_rows=12)))
        choices = {'more_rows': 12, 'teacher_model': 'this_computer'}
        started = self.begin(**choices)
        self.assertEqual((started['split']['fill'], started['review']), ({label: 4 for label in started['spec']['labels']}, 'skip'))

        def write(brief, chat, *, taken, **options):
            self.assertEqual(brief['wanted'], {label: 4 for label in LABELS})
            self.assertEqual(len(set(taken())), 200)  # it may repeat neither a row nor a test case
            return {'examples': [{'input': message(3000 + n), 'answer': LABELS[n % 3], 'target': LABELS[n % 3], 'status': 'verified'} for n in range(12)]}
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), patch.object(teacher, 'write_examples', side_effect=write):
            build = self.finish(started['build_id'])
        self.assertEqual((build.status, build.error, self.trained_on.row_count), ('completed', '', 182))
        self.assertEqual(self.trained_on.metadata['row_sources']['rows']['teacher'], 12)

    def test_what_a_next_version_needs(self):
        ModelBuild.all_objects.filter(pk=self.first.pk).update(dataset_revision=None)
        self.assertIn('no longer available', json.dumps(self.preview(400)))
        ModelDeployment.all_objects.all().delete()
        ModelBuild.all_objects.filter(pk=self.first.pk).update(status='failed')
        self.assertIn('no finished version', json.dumps(self.preview(400)))
        self.assertEqual(self.client_for(self.project, Role.VIEWER).post(f'/api/v1/{self.url}/next-version/', {}, format='json').status_code, 403)
        self.assertEqual(self.client_for(self.new_project('else')).get(f'/api/v1/{self.url}/fixes/').status_code, 404)

    def test_without_a_live_version_the_newest_finished_one_is_the_opponent(self):
        self.correct(message(1000), 'billing')
        ModelDeployment.all_objects.all().delete()
        build = self.finish(self.begin()['build_id'])
        self.assertEqual(verdicts.evaluation_of(build)['against'], 'previous')
        self.assertIn('version before it', verdicts.outcome_words({'outcome': 'better', 'against': 'previous'}))
        self.assertEqual(next_version.decision(build)['something_live'], False)
        self.use(build, {'outcome': 'no_clear_difference'})
        self.assertEqual(self.live(), 2)

    def test_fixes_learned_by_another_branch_are_offered_again(self):
        self.second()  # version 2 is not live, so version 3 starts from version 1 and does not have them
        self.assertEqual((self.states(), self.preview()['fixes']), ({'used': 1}, 1))
        self.assertEqual(fixes.learned_by(self.model)[str(ChatExample.all_objects.get().example_id)][0][0], 2)


class AppKeyTests(test_model_deployments.DeploymentApiTests):
    """One app, one key, one model name: the old version, the new one and the old one again answer, from real (tiny) models."""

    def test_an_app_notices_a_switch_and_a_rollback_only_in_the_answers(self):
        def build(number, output, **result):
            version = ModelVersion.all_objects.get(model_version_id=output)
            cases = [{**case, 'trained_answer': ''} for case in scored(both=20, wins=10)]  # untrained weights say nothing
            row = ModelBuild(tenant_id=self.project.tenant_id, project=self.project, model=getattr(self, 'home', None), name='support-bot', status='completed', step='deploy',
                             spec={'task': 'classification', 'labels': ['a', 'b'], 'metric': 'label'}, steps=pipeline.initial_steps('classification'), output_version=version,
                             test_cases=cases, result={'trained_model': output, 'evaluation': verdicts.verdict(cases), 'cases': cases, **result})
            row.save()
            return row
        self.deploy(self.first, max_tokens=4)
        self.home = build(1, self.first).model
        BuiltModel.all_objects.filter(pk=self.home.pk).update(deployment=ModelDeployment.all_objects.get(), app_name='support-bot')
        second = build(2, self.second, compared={'kind': 'live', 'model': self.first, 'version': 1})

        def app():
            reply = self.chat('support-bot')
            self.assertEqual(reply.status_code, 200, reply.content)
            return reply['X-ModelAnvil-Deployment'].split('model=')[1]
        self.assertEqual(app(), self.first)
        used = self.client.post(f'/api/v1/model-builds/{second.build_id}/use/', {'outcome': 'better'}, format='json')
        self.assertEqual(used.status_code, 200, used.content)
        self.assertEqual((app(), ModelDeployment.all_objects.get().max_tokens), (self.second, 4))
        back = self.client.post(f'{PATH}support-bot/rollback/', {}, format='json')
        self.assertEqual(back.status_code, 200, back.content)
        self.assertEqual(app(), self.first)


for name in [name for name in dir(AppKeyTests) if name.startswith('test_') and name not in vars(AppKeyTests)]:
    setattr(AppKeyTests, name, None)
