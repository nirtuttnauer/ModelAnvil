"""Each decision about a build leaves one event: which teacher, who receives the text, and nothing that was written."""
import json
from unittest.mock import patch

from modelanvil.builds import asking
from modelanvil.builds.steps import deploy
from modelanvil.builds import tests as flow
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.test_blind_test import BlindTestCase
from modelanvil.builds.test_teacher_choice import LISTING, ChoiceFixture
from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context
from modelanvil.runners.models import ModelDeployment

HERE = {'where': 'this_computer'}


def events(prefix='model_build.'):
    reset_context()
    return list(AuditEvent.all_objects.filter(action__startswith=prefix).order_by('pk'))


class DecisionTests(BlindTestCase):
    def post(self, path, code=200):
        response = self.client.post(f'{self.url}{path}/', {}, format='json')
        self.assertEqual(response.status_code, code, response.content)

    def test_start_approve_resume_and_cancel_write_one_event_each_even_when_asked_twice(self):
        build = self.waiting()
        self.post('approve')
        self.post('approve', 400)
        ModelBuild.all_objects.filter(pk=build.pk).update(status='failed')
        self.post('resume')
        self.post('resume', 400)
        self.post('cancel')
        self.post('cancel', 400)
        found = events()
        self.assertEqual([event.action for event in found],
                         ['model_build.start', 'model_build.approve_test', 'model_build.resume', 'model_build.cancel'])
        for event in found:
            self.assertEqual((event.resource_id, event.actor_name), (build.build_id, 'engineer'))
            self.assertEqual((event.input_snapshot['teacher'], event.input_snapshot['destination']), ({'where': 'this_computer', 'model': ''}, HERE))
        self.assertEqual((found[0].input_snapshot['review'], found[0].input_snapshot['deploy']), ('me', 'never'))
        self.assertEqual((found[1].input_snapshot['cases'], found[2].input_snapshot['step']), (3, 'write'))

    def test_the_events_hold_no_name_description_or_example(self):
        build = self.waiting()
        self.post('approve')
        self.post('cancel')
        written = json.dumps([event.input_snapshot for event in events()])
        for text in (build.name, build.spec['description'], build.examples[0]['input'], build.test_cases[0]['input'], *build.spec['labels']):
            self.assertNotIn(text, written)


class OutsideTeacherTests(ChoiceFixture):
    def test_a_connected_teacher_is_named_with_who_receives_the_text(self):
        self.start(self.target)
        event, = events()
        self.assertEqual(event.input_snapshot['teacher'], {'where': 'outside', 'model': 'far-1'})
        self.assertEqual(event.input_snapshot['destination'], {
            'where': 'outside', 'provider': 'api.provider.example', 'host': 'api.provider.example',
            'receives': ['description', 'rules', 'labels', 'examples']})
        self.assertNotIn('Far Model', json.dumps(event.input_snapshot))  # the name a person typed

    def test_a_refused_start_leaves_no_event(self):
        self.assertEqual(self.client.post(LISTING, {'spec': self.spec}, format='json').status_code, 400)
        self.assertEqual(events(), [])


class PutIntoUseTests(BlindTestCase):
    """The build deploys its own model in the background, or a person does it by hand."""
    held_back = flow.BuildFlowTests.held_back

    def setUp(self):
        super().setUp()
        chat = patch('modelanvil.runners.capabilities.model_capabilities', return_value={'chat': {'eligible': True, 'reason': ''}})
        chat.start()
        self.addCleanup(chat.stop)

    def check(self, build, version, actor):
        event, = events('deployment.deploy')
        self.assertEqual(event.resource_id, ModelDeployment.all_objects.get().deployment_id)
        self.assertEqual({key: event.input_snapshot[key] for key in ('model_build', 'model_version', 'destination')},
                         {'model_build': str(build.build_id), 'model_version': str(version.model_version_id), 'destination': HERE})
        self.assertEqual((event.actor_type, event.actor_name), ('key', actor))
        self.assertNotIn(build.name, json.dumps(event.input_snapshot))

    def test_the_background_step_writes_one_event_even_when_it_runs_again(self):
        build, version = self.held_back('better')
        ModelBuild.all_objects.filter(pk=build.pk).update(deploy_policy='if_better')
        for _ in range(2):  # the runner stopped before it could save that it had deployed
            reset_context()
            deploy.Deploy().run(ModelBuild.all_objects.get(pk=build.pk), asking.context_for(build))
        self.check(build, version, build.agent_key.name)

    def test_a_person_who_uses_a_held_back_model_writes_one_event(self):
        build, version = self.held_back()
        for code in (200, 400):
            response = self.client.post(f'/api/v1/model-builds/{build.build_id}/deploy/', {'outcome': 'too_few_cases'}, format='json')
            self.assertEqual(response.status_code, code, response.content)
        self.check(build, version, 'engineer')
