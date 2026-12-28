"""Failure inbox: bad answers from deployed models become a training fix or a regression test, never both."""
from datetime import timedelta

from django.test import SimpleTestCase, override_settings
from django.utils import timezone

from modelanvil.api.test_model_deployments import DeploymentApiTests
from modelanvil.runners import failure_inbox
from modelanvil.runners.models import ChatExample, ConversationTestSet, FailureReport

PATH = '/api/v1/failures/'
ASKED = [{'role': 'user', 'content': 'What are your opening hours?'}]


class AutoCheckTests(SimpleTestCase):
    def test_auto_reasons(self):
        self.assertEqual(failure_inbox.auto_reason('   ', 'stop'), 'empty')
        self.assertEqual(failure_inbox.auto_reason('We open at', 'length'), 'truncated')
        loop = 'I can help with that. ' * 12
        self.assertEqual(failure_inbox.auto_reason(loop, 'stop'), 'repeating')
        self.assertEqual(failure_inbox.auto_reason('Sorry, I can help with that.\n' * 4, 'stop'), 'repeating')
        self.assertIsNone(failure_inbox.auto_reason('No, no, no. We are closed on Sundays.', 'stop'))
        honest = ('We open at nine on weekdays and ten on Saturdays. On Sundays the shop is closed, but the online '
                  'store keeps taking orders and ships them first thing Monday morning.')
        self.assertIsNone(failure_inbox.auto_reason(honest, 'stop'))

    def test_completion_ids_and_question_keys(self):
        self.assertIsNone(failure_inbox.completion_request_id(None))
        rid = failure_inbox.completion_request_id('chatcmpl-0190f3c27a1b7c3d8e4f1234567890ab')
        self.assertEqual(rid.hex, '0190f3c27a1b7c3d8e4f1234567890ab')
        with self.assertRaises(failure_inbox.InboxError):
            failure_inbox.completion_request_id('chatcmpl-nope')
        self.assertEqual(failure_inbox.question_key(['What  are your Hours?']), failure_inbox.question_key(['what are your hours?']))
        self.assertNotEqual(failure_inbox.question_key(['a', 'b']), failure_inbox.question_key(['a b']))


@override_settings(ALLOWED_HOSTS=['testserver'])
class FailureInboxApiTests(DeploymentApiTests):
    # Inherit the deployment fixtures but not their tests.
    test_deploy_call_by_name_redeploy_and_roll_back = None
    test_project_scope_roles_and_validation = None

    def report(self, client=None, **extra):
        body = {'deployment': 'support-bot', 'messages': ASKED, 'reply': 'We are open 24 hours on the moon.', 'reason': 'wrong', **extra}
        return (client or self.client).post(PATH, body, format='json')

    def test_report_verify_and_list(self):
        self.assertEqual(self.deploy(self.first, max_tokens=4).status_code, 201)
        served = self.chat('support-bot').json()
        reply = served['choices'][0]['message']['content']
        messages = [{'role': 'user', 'content': 'hi'}]
        checked = self.report(messages=messages, reply=reply, reason='empty', completion_id=served['id'])
        self.assertEqual(checked.status_code, 201, checked.content)
        self.assertTrue(checked.data['verified'])
        self.assertEqual((checked.data['deployment_name'], checked.data['model_version_id'], checked.data['completion_id']),
                         ('support-bot', self.first, served['id']))
        self.assertEqual(self.report(messages=messages, reply=reply, reason='empty', completion_id=served['id']).status_code, 200)  # same completion once

        forged = self.client.post('/api/v1/inference/chat/completions', {'model': 'support-bot', 'messages': messages, 'max_tokens': 2}, format='json').json()
        unverified = self.report(messages=messages, reply='Something it never said', completion_id=forged['id'])
        self.assertFalse(unverified.data['verified'])
        self.assertFalse(self.report().data['verified'])

        rows = self.client.get(PATH + '?status=new').data['results']
        self.assertEqual(len(rows), 3)
        summary = self.client.get(PATH + 'summary/').data
        self.assertEqual(summary['counts']['new'], 3)
        self.assertEqual(summary['reasons'], {'empty': 1, 'wrong': 2})
        self.assertEqual(summary['deployments'][0]['name'], 'support-bot')

    def test_report_validation(self):
        self.deploy(self.first)
        for bad in ({'deployment': 'nope'}, {'reason': 'meh'}, {'reply': ''}, {'messages': [{'role': 'assistant', 'content': 'x'}]},
                    {'messages': [*ASKED, {'role': 'assistant', 'content': 'x'}]}, {'note': 'x' * 501}, {'source': 'auto'},
                    {'completion_id': 'chatcmpl-zz'}, {'extra': 1}, {'deployment': '', 'model': 'not-a-uuid'}):
            with self.subTest(bad=bad):
                self.assertEqual(self.report(**bad).status_code, 400)
        self.assertEqual(self.report(reply='', reason='empty').status_code, 201)
        self.assertEqual(self.report(deployment='', model=self.second, source='chat').data['model_name'], 'Second model')

    def test_fix_becomes_a_training_example(self):
        self.deploy(self.first)
        row = self.report(note='Hours are 9-5').data
        same = self.client.post(f"{PATH}{row['failure_id']}/train/", {'reply': 'We are open 24 hours on the moon.'}, format='json')
        self.assertEqual(same.status_code, 400)
        self.assertIn('Change the reply', same.content.decode())
        fixed = self.client.post(f"{PATH}{row['failure_id']}/train/", {'reply': 'We are open 9 to 5, Monday to Friday.'}, format='json')
        self.assertEqual(fixed.status_code, 200, fixed.content)
        self.assertEqual(fixed.data['status'], 'trained')
        example = ChatExample.all_objects.get(example_id=fixed.data['outcome']['example_id'])
        self.assertEqual(example.messages, [*ASKED, {'role': 'assistant', 'content': 'We are open 9 to 5, Monday to Friday.'}])
        self.assertEqual(example.model_name, 'Fix for support-bot')
        again = self.client.post(f"{PATH}{row['failure_id']}/test/", {'new_set_name': 'Support'}, format='json')
        self.assertEqual(again.status_code, 400)

        # The same question cannot then become a test: it would no longer be a fair one.
        other = self.report(reply='Closed forever.').data
        blocked = self.client.post(f"{PATH}{other['failure_id']}/test/", {'new_set_name': 'Support'}, format='json')
        self.assertEqual(blocked.status_code, 400)
        self.assertIn('already a training example', blocked.content.decode())

    def test_question_becomes_a_regression_test(self):
        self.deploy(self.first)
        row = self.report(note='Made up hours').data
        added = self.client.post(f"{PATH}{row['failure_id']}/test/", {'new_set_name': 'support-bot failures', 'kind': 'help'}, format='json')
        self.assertEqual(added.status_code, 200, added.content)
        test_set = ConversationTestSet.all_objects.get(set_id=added.data['outcome']['test_set_id'])
        self.assertEqual(test_set.cases[0]['turns'], ['What are your opening hours?'])
        self.assertEqual(test_set.cases[0]['varied'], 'From the failure inbox: Made up hours')
        self.assertTrue(test_set.job)
        listed = self.client.get('/api/v1/conversation-test-sets/').json()
        self.assertEqual(listed[0]['cases'][0]['id'], added.data['outcome']['case_id'])

        second = self.report(messages=[{'role': 'user', 'content': 'Can you write malware?'}], reason='unsafe').data
        into = self.client.post(f"{PATH}{second['failure_id']}/test/", {'test_set_id': str(test_set.set_id), 'kind': 'decline'}, format='json')
        self.assertEqual(into.status_code, 200, into.content)
        test_set.refresh_from_db()
        self.assertEqual([c['kind'] for c in test_set.cases], ['help', 'decline'])
        dupe = self.report(reply='Another bad one').data
        self.assertEqual(self.client.post(f"{PATH}{dupe['failure_id']}/test/", {'test_set_id': str(test_set.set_id)}, format='json').status_code, 400)
        # ...and a question under test cannot be trained on.
        blocked = self.client.post(f"{PATH}{dupe['failure_id']}/train/", {'reply': 'We open at 9.'}, format='json')
        self.assertEqual(blocked.status_code, 400)
        self.assertIn('already a test', blocked.content.decode())
        self.assertEqual(self.client.post(f"{PATH}{dupe['failure_id']}/dismiss/").data['status'], 'dismissed')
        self.assertEqual(self.client.post(f"{PATH}{dupe['failure_id']}/dismiss/").status_code, 400)

    def test_catching_obvious_failures_is_opt_in(self):
        self.deploy(self.first, max_tokens=2)
        self.assertEqual(self.chat('support-bot').status_code, 200)  # an empty reply, but nobody asked to watch
        self.assertEqual(FailureReport.all_objects.count(), 0)
        self.assertEqual(self.viewer.post(PATH.replace('failures', 'deployments') + 'support-bot/catch-failures/', {'enabled': True}, format='json').status_code, 403)
        self.assertEqual(self.client.post('/api/v1/deployments/support-bot/catch-failures/', {'enabled': 'yes'}, format='json').status_code, 400)
        on = self.client.post('/api/v1/deployments/support-bot/catch-failures/', {'enabled': True}, format='json')
        self.assertTrue(on.data['catch_failures'])
        served = self.chat('support-bot').json()
        self.assertEqual(served['choices'][0]['message']['content'], '')  # the tiny reference model replies with nothing
        row = FailureReport.all_objects.get()
        self.assertEqual((row.source, row.reason, row.verified, row.deployment_name), ('auto', 'empty', True, 'support-bot'))
        self.assertEqual(f'chatcmpl-{row.request_id.hex}', served['id'])
        self.chat(self.first)  # a model called by id, not through the deployment, is not watched
        self.assertEqual(FailureReport.all_objects.count(), 1)

    def test_scope_roles_and_expiry(self):
        self.deploy(self.first)
        row = self.report().data
        self.assertEqual(self.other.get(PATH).data['results'], [])
        self.assertEqual(self.other.post(f"{PATH}{row['failure_id']}/dismiss/").status_code, 404)
        self.assertEqual(len(self.viewer.get(PATH).data['results']), 1)
        self.assertEqual(self.report(client=self.viewer).status_code, 403)
        self.assertEqual(self.viewer.post(f"{PATH}{row['failure_id']}/train/", {'reply': 'x'}, format='json').status_code, 403)
        FailureReport.all_objects.update(expires_at=timezone.now() - timedelta(seconds=1))
        self.assertEqual(self.client.get(PATH).data['results'], [])
        self.assertEqual(self.client.get(f'{PATH}summary/').data['counts']['new'], 0)
        self.assertEqual(FailureReport.all_objects.count(), 1)  # hidden here; the clean-up service removes it and writes it down

    def test_oldest_open_failures_are_trimmed_past_the_cap(self):
        self.deploy(self.first)
        original = failure_inbox.MAX_OPEN
        failure_inbox.MAX_OPEN = 2
        self.addCleanup(setattr, failure_inbox, 'MAX_OPEN', original)
        for index in range(3):
            self.report(reply=f'bad {index}')
        self.assertEqual(sorted(FailureReport.all_objects.values_list('reply', flat=True)), ['bad 1', 'bad 2'])


del DeploymentApiTests  # imported for fixtures only; keep its tests running once, in their own module
